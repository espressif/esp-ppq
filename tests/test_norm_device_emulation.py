"""Device fixed-point emulation tests for LayerNormalization, RMSNormalization, and LpNormalization.

Verifies that esp-ppq's Norm forward emulators match esp-dl's C / ESP32-P4 /
ESP32-S3 fixed-point kernels (rounding policies, 15-bit scale decomposition,
s1/s2 allocation, Scheme-B LayerNorm bias shift paths, legacy RMSNorm FP32
scale, S3 LpNorm s8 min_shift=8, S3 InnerKeep 16B-lane tile-shared shift vs
P4/C per-channel shift, STE backward, export quant_type contracts, and fallback
rules).
"""

import math
import struct

import pytest
import torch
import torch.nn.functional as F

from esp_ppq.core import (
    NetworkFramework,
    QuantizationStates,
    QuantizationVisibility,
    RoundingPolicy,
    TargetPlatform,
)
from esp_ppq.executor import TorchExecutor
from esp_ppq.executor.op.torch.default import (
    LayerNorm_forward,
    LpNormalization_forward,
    RMSNormalization_forward,
    _decompose_norm_gain,
    _int64_shift_and_round,
    _layernorm_quantization,
    _lpnorm_quantization,
    _rmsnorm_quantization,
    _rmsnorm_torch,
    _u64_to_fp32,
)
from esp_ppq.IR import BaseGraph, QuantableOperation
from esp_ppq.parser.espdl.espdl_graph_utils import get_inverse_transpose
from esp_ppq.parser.espdl.espdl_typedef import EspQuantType, ExporterPatternInfo
from esp_ppq.parser.espdl.export_patterns import InsertQuantTypePattern
from esp_ppq.parser.espdl.layout_patterns import (
    infer_graph_export_perms,
    infer_var_export_perm,
    reset_graph_layout,
)
from esp_ppq.quantization.quantizer.EspdlQuantizer import (
    EspdlCHPreInt16Quantizer,
    EspdlCInt16Quantizer,
    EspdlCQuantizer,
    EspdlCW8A16Quantizer,
    EspdlHPreInt16Quantizer,
    EspdlInt16Quantizer,
    EspdlQuantizer,
    EspdlS3HPreInt16Quantizer,
    EspdlS3Int16Quantizer,
    EspdlS3Quantizer,
    EspdlS3W8A16Quantizer,
    EspdlW8A16Quantizer,
)

_ALL_ESPDL_PLATFORMS = (
    (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
    (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
    (TargetPlatform.ESPDL_H_PRE_INT16, EspdlHPreInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
    (TargetPlatform.ESPDL_W8A16, EspdlW8A16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
    (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_S3_H_PRE_INT16, EspdlS3HPreInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_S3_W8A16, EspdlS3W8A16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_C_H_PRE_INT16, EspdlCHPreInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    (TargetPlatform.ESPDL_C_W8A16, EspdlCW8A16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
)


# ---------------------------------------------------------------------------
# Scalar pure-Python references mirroring esp-dl C/PIE kernels
# ---------------------------------------------------------------------------
def _f32(val: float) -> float:
    return struct.unpack('<f', struct.pack('<f', float(val)))[0]


def _pow2_f32_ref(exponent: int) -> float:
    if exponent > 127:
        return struct.unpack('<f', struct.pack('<I', 0x7F7FFFFF))[0]
    if exponent < -149:
        return 0.0
    return _f32(math.ldexp(1.0, exponent))


def _f32_bits(val: float) -> int:
    return struct.unpack('<I', struct.pack('<f', float(val)))[0]


def _u64_to_f32_ref(val: int) -> float:
    hi = _f32((val >> 32) & 0xFFFFFFFF)
    lo = _f32(val & 0xFFFFFFFF)
    return _f32(_f32(hi * 4294967296.0) + lo)


def _round_scalar_fp(val: float, rounding: RoundingPolicy) -> int:
    if rounding == RoundingPolicy.ROUND_HALF_EVEN:
        return int(round(_f32(val)))
    if rounding == RoundingPolicy.ROUND_HALF_UP:
        return int(math.floor(_f32(_f32(val) + 0.5)))
    raise ValueError(rounding)


def _shift_round_scalar(val: int, shift: int, rounding: RoundingPolicy) -> int:
    if shift == 0:
        return val
    half = 1 << (shift - 1)
    if rounding == RoundingPolicy.ROUND_HALF_EVEN:
        q = val >> shift
        rem = val & ((half << 1) - 1)
        return q + (1 if (rem + (q & 1)) > half else 0)
    if rounding == RoundingPolicy.ROUND_HALF_UP:
        return (val + half) >> shift
    raise ValueError(rounding)


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return lo if val < lo else (hi if val > hi else val)


def _ref_rmsnorm_quant(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    axis: int,
    bits: int,
    x_scale: float,
    w_scale: float | None,
    y_scale: float,
    rounding: RoundingPolicy,
) -> torch.Tensor:
    """Scalar reference directly mirroring esp-dl dl_rmsnorm_c.cpp."""
    qmin, qmax = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    pos_axis = axis + x.ndim if axis < 0 else axis
    outer = math.prod(x.shape[:pos_axis]) if pos_axis > 0 else 1
    inner = math.prod(x.shape[pos_axis:])
    x_2d = x.float().reshape(outer, inner)
    w_1d = scale.float().reshape(inner)

    e_x = int(round(math.log2(x_scale)))
    e_y = int(round(math.log2(y_scale)))
    scale_x = _pow2_f32_ref(e_x)
    inv_n = _f32(1.0 / _f32(float(inner)))
    inv_n_is2 = _f32(inv_n * _f32(scale_x * scale_x))
    eps_f = _f32(eps)

    out_rows = []
    for r in range(outer):
        x_codes = [
            _clamp_int(_round_scalar_fp(_f32(x_2d[r, j].item()) / _f32(x_scale), rounding), qmin, qmax)
            for j in range(inner)
        ]
        sumsq = sum(v * v for v in x_codes)
        sumsq_f = _u64_to_f32_ref(sumsq)
        ms_eps = _f32(_f32(sumsq_f * inv_n_is2) + eps_f)
        rms = _f32(math.sqrt(ms_eps))

        if w_scale is None:
            rms_gain = _f32(_pow2_f32_ref(e_x - e_y) / rms)
            row = []
            for j in range(inner):
                prod = _f32(_f32(_f32(float(x_codes[j])) * rms_gain) * _f32(w_1d[j].item()))
                y_code = _clamp_int(_round_scalar_fp(prod, rounding), qmin, qmax)
                row.append(_f32(float(y_code) * _f32(y_scale)))
            out_rows.append(row)
            continue

        w_codes = [
            _clamp_int(_round_scalar_fp(_f32(w_1d[j].item()) / _f32(w_scale), rounding), qmin, qmax)
            for j in range(inner)
        ]
        g_rms = _f32(scale_x / rms)
        bits_u32 = _f32_bits(g_rms)
        e_rms = ((bits_u32 >> 23) & 0xFF) - 126
        m_row = ((((bits_u32 >> 8) & 0x7FFF) | 0x8000) + 1) >> 1
        if m_row == 32768:
            m_row = 16384
            e_rms += 1

        k_bits_plus1 = 9 if bits == 8 else 17
        e_w = int(round(math.log2(w_scale)))
        s_total_base = 15 - (e_w - e_y)
        s1_min = max(0, min(4 - e_rms, k_bits_plus1))
        s_total = s_total_base - e_rms
        if s_total >= 0:
            s1 = _clamp_int(max(s1_min, s_total - 14), 0, 31)
            s2 = _clamp_int(s_total - s1, 0, 31)
            s1 = _clamp_int(s_total - s2, 0, 31)
        else:
            s1 = 0
            s2 = max(s_total, -31)

        row = []
        for j in range(inner):
            u = _clamp_int(_shift_round_scalar(x_codes[j] * m_row, s1, rounding), -32768, 32767)
            acc = u * w_codes[j]
            if s2 < 0:
                y_code = _clamp_int(acc << (-s2), qmin, qmax)
            else:
                y_code = _clamp_int(_shift_round_scalar(acc, s2, rounding), qmin, qmax)
            row.append(_f32(float(y_code) * _f32(y_scale)))
        out_rows.append(row)

    return torch.tensor(out_rows, dtype=torch.float32).reshape(x.shape).to(dtype=x.dtype)


def _ref_decompose_lpnorm(g: float, min_shift: int) -> tuple[int, int]:
    bits = _f32_bits(g)
    if (bits & 0x80000000) != 0 or (bits & 0x7FFFFFFF) == 0 or (bits & 0x7FFFFFFF) > 0x7F800000:
        return 0, min_shift
    if (bits & 0x7FFFFFFF) == 0x7F800000:
        return 32767, min_shift
    exp_ieee = (bits >> 23) & 0xFF
    m = ((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1
    if m == 32768:
        m = 16384
        exp_ieee += 1
    shift = 141 - exp_ieee
    if shift < min_shift:
        return 32767, min_shift
    return m, min(shift, 31)


def _ref_lpnorm_quant(
    x: torch.Tensor,
    p: int,
    axis: int,
    bits: int,
    x_scale: float,
    y_scale: float,
    rounding: RoundingPolicy,
    min_shift: int,
    tile_shared_shift: bool = False,
) -> torch.Tensor:
    """Scalar reference directly mirroring esp-dl dl_lpnorm_c.cpp / P4 (per-channel) and S3 (tile-shared)."""
    qmin, qmax = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    pos_axis = axis + x.ndim if axis < 0 else axis
    outer = math.prod(x.shape[:pos_axis]) if pos_axis > 0 else 1
    reduce_len = x.shape[pos_axis]
    inner = math.prod(x.shape[pos_axis + 1 :]) if pos_axis + 1 < x.ndim else 1
    x_3d = x.float().reshape(outer, reduce_len, inner)
    e_y = int(round(math.log2(y_scale)))
    out_scale = _pow2_f32_ref(-e_y)

    out = torch.zeros((outer, reduce_len, inner), dtype=torch.float32)
    x_codes = [
        [
            [
                _clamp_int(_round_scalar_fp(_f32(x_3d[o, r, c].item()) / _f32(x_scale), rounding), qmin, qmax)
                for c in range(inner)
            ]
            for r in range(reduce_len)
        ]
        for o in range(outer)
    ]

    if inner == 1 or not tile_shared_shift:
        for o in range(outer):
            for c in range(inner):
                acc = sum(
                    abs(x_codes[o][r][c]) if p == 1 else x_codes[o][r][c] * x_codes[o][r][c] for r in range(reduce_len)
                )
                if acc == 0:
                    continue
                acc_f = _u64_to_f32_ref(acc)
                norm = acc_f if p == 1 else _f32(math.sqrt(acc_f))
                m_c, shift = _ref_decompose_lpnorm(_f32(out_scale / norm), min_shift)
                for r in range(reduce_len):
                    y_code = _clamp_int(_shift_round_scalar(x_codes[o][r][c] * m_c, shift, rounding), qmin, qmax)
                    out[o, r, c] = _f32(float(y_code) * _f32(y_scale))
    else:
        tile_w = 16 if bits == 8 else 8
        for o in range(outer):
            for c0 in range(0, inner, tile_w):
                tw = min(tile_w, inner - c0)
                m_tile = [0] * tw
                s_arr = [31] * tw
                s_tile = 31
                for c in range(tw):
                    acc = sum(
                        abs(x_codes[o][r][c0 + c]) if p == 1 else x_codes[o][r][c0 + c] * x_codes[o][r][c0 + c]
                        for r in range(reduce_len)
                    )
                    if acc > 0:
                        acc_f = _u64_to_f32_ref(acc)
                        norm = acc_f if p == 1 else _f32(math.sqrt(acc_f))
                        mc, sc = _ref_decompose_lpnorm(_f32(out_scale / norm), min_shift)
                        m_tile[c] = mc
                        s_arr[c] = sc
                        if sc < s_tile:
                            s_tile = sc
                if s_tile < min_shift:
                    s_tile = min_shift
                for c in range(tw):
                    if m_tile[c] > 0:
                        ds = s_arr[c] - s_tile
                        if ds >= 16:
                            m_tile[c] = 0
                        elif ds > 0:
                            m_tile[c] = (m_tile[c] + (1 << (ds - 1))) >> ds
                for r in range(reduce_len):
                    for c in range(tw):
                        y_code = _clamp_int(
                            _shift_round_scalar(x_codes[o][r][c0 + c] * m_tile[c], s_tile, rounding),
                            qmin,
                            qmax,
                        )
                        out[o, r, c0 + c] = _f32(float(y_code) * _f32(y_scale))

    return out.reshape(x.shape).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Graph / op builders
# ---------------------------------------------------------------------------
def _quantized_rmsnorm(
    platform: TargetPlatform,
    quantizer_cls,
    x_shape=(2, 4),
    scale_shape=(4,),
    axis=-1,
    eps=1e-5,
    scales=(0.125, 0.125, 0.125),
    fp32_scale=False,
    activate=True,
):
    graph = BaseGraph(name='rmsnorm_emul', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=list(x_shape))
    scale = graph.create_variable(name='scale', value=torch.ones(scale_shape), is_parameter=True)
    y = graph.create_variable(name='y', shape=list(x_shape))
    op = graph.create_operation(
        op_type='RMSNormalization',
        name='rmsnorm',
        platform=platform,
        inputs=[x, scale],
        outputs=[y],
        attributes={'axis': axis, 'epsilon': eps, 'stash_type': 1},
    )
    cfg = quantizer_cls(graph).init_quantize_config(op)
    tqcs = cfg.input_quantization_config + cfg.output_quantization_config
    for tqc, s in zip(tqcs, scales):
        if activate:
            tqc.scale = torch.tensor(s)
            tqc.offset = torch.tensor(0.0)
            tqc.state = QuantizationStates.ACTIVATED
    if fp32_scale:
        cfg.input_quantization_config[1].state = QuantizationStates.FP32
    return QuantableOperation(convert_from=op, quantize_config=cfg, platform=platform)


def _quantized_lpnorm(
    platform: TargetPlatform,
    quantizer_cls,
    x_shape=(2, 4),
    axis=-1,
    p=2,
    scales=(0.125, 0.0625),
    activate=True,
):
    graph = BaseGraph(name='lpnorm_emul', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=list(x_shape))
    y = graph.create_variable(name='y', shape=list(x_shape))
    op = graph.create_operation(
        op_type='LpNormalization',
        name='lpnorm',
        platform=platform,
        inputs=[x],
        outputs=[y],
        attributes={'axis': axis, 'p': p},
    )
    cfg = quantizer_cls(graph).init_quantize_config(op)
    tqcs = cfg.input_quantization_config + cfg.output_quantization_config
    for tqc, s in zip(tqcs, scales):
        if activate:
            tqc.scale = torch.tensor(s)
            tqc.offset = torch.tensor(0.0)
            tqc.state = QuantizationStates.ACTIVATED
    return QuantableOperation(convert_from=op, quantize_config=cfg, platform=platform)


# ===========================================================================
# RMSNormalization tests
# ===========================================================================
def test_rmsnorm_quantization_all_espdl_platforms():
    for platform, quantizer_cls, expected_bits, expected_rounding in _ALL_ESPDL_PLATFORMS:
        op = _quantized_rmsnorm(platform, quantizer_cls, scales=(0.25, 0.125, 0.0625))
        quant = _rmsnorm_quantization(op)
        assert quant is not None, platform
        bits, x_s, w_s, y_s, cfgs = quant
        assert bits == expected_bits, platform
        assert (x_s, w_s, y_s) == (0.25, 0.125, 0.0625), platform
        assert all(c.rounding == expected_rounding for c in cfgs), platform


def test_rmsnorm_uncalibrated_and_fp32_keep_float_reference():
    x = torch.tensor([[0.5, -0.25, 1.0, -1.5]], dtype=torch.float64)
    w = torch.tensor([1.0, 0.5, 1.5, 0.25], dtype=torch.float64)
    expected = _rmsnorm_torch(x, w, 1e-5, 1, 1)

    # Uncalibrated (INITIAL)
    op_init = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, activate=False)
    assert _rmsnorm_quantization(op_init) is None
    got_init = RMSNormalization_forward(op_init, [x, w])
    assert got_init.dtype == torch.float64
    assert torch.equal(got_init, expected)

    # Partial FP32 on activation input keeps float reference
    op_partial = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op_partial.input_quant_config[0].state = QuantizationStates.FP32
    assert _rmsnorm_quantization(op_partial) is None
    assert torch.equal(RMSNormalization_forward(op_partial, [x, w]), expected)


def test_rmsnorm_mixed_bitwidth_raises():
    x = torch.randn(2, 4)
    w = torch.ones(4)

    op = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.input_quant_config[1].num_of_bits = 16
    with pytest.raises(ValueError, match='share one bit width'):
        RMSNormalization_forward(op, [x, w])

    op_out = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op_out.output_quant_config[0].num_of_bits = 16
    with pytest.raises(ValueError, match='share one bit width'):
        RMSNormalization_forward(op_out, [x, w])

    op_32 = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    for cfg in op_32.input_quant_config + op_32.output_quant_config:
        cfg.num_of_bits = 32
    with pytest.raises(ValueError, match='share one bit width'):
        RMSNormalization_forward(op_32, [x, w])


@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    ],
)
def test_rmsnorm_quantized_scale_matches_c_reference(platform, quantizer_cls, bits, rounding):
    torch.manual_seed(42)
    scales = (2.0**-4, 2.0**-5, 2.0**-3)
    # Test multi-dim normalization (axis=1 on 3D input)
    x = torch.randn(3, 2, 5) * 3.0
    w = torch.randn(2, 5) * 1.5
    op = _quantized_rmsnorm(
        platform, quantizer_cls, x_shape=(3, 2, 5), scale_shape=(2, 5), axis=1, eps=1e-5, scales=scales
    )
    got = RMSNormalization_forward(op, [x, w])
    expected = _ref_rmsnorm_quant(x, w, 1e-5, 1, bits, scales[0], scales[1], scales[2], rounding)
    assert torch.equal(got, expected), (platform, (got - expected).abs().max().item())


def test_rmsnorm_platform_rounding_distinguishes_p4_and_s3():
    """Find/verify a tie case where P4 half-even and S3 half-up produce distinct codes."""
    # x_codes = [1, 1, 1, 1], w_codes = [1, 3, 5, 7], x_scale = w_scale = y_scale = 0.125.
    # Let's use a seeded tensor with many rows so tie differences are guaranteed deterministically.
    gen = torch.Generator().manual_seed(12345)
    x = torch.randn(32, 8, generator=gen) * 2.0
    w = torch.randn(8, generator=gen) * 1.5
    scales = (2.0**-5, 2.0**-5, 2.0**-4)

    op_p4 = _quantized_rmsnorm(
        TargetPlatform.ESPDL_INT8, EspdlQuantizer, x_shape=(32, 8), scale_shape=(8,), scales=scales
    )
    op_s3 = _quantized_rmsnorm(
        TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, x_shape=(32, 8), scale_shape=(8,), scales=scales
    )
    op_c = _quantized_rmsnorm(
        TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, x_shape=(32, 8), scale_shape=(8,), scales=scales
    )

    got_p4 = RMSNormalization_forward(op_p4, [x, w])
    got_s3 = RMSNormalization_forward(op_s3, [x, w])
    got_c = RMSNormalization_forward(op_c, [x, w])

    ref_p4 = _ref_rmsnorm_quant(x, w, 1e-5, -1, 8, *scales, RoundingPolicy.ROUND_HALF_EVEN)
    ref_s3 = _ref_rmsnorm_quant(x, w, 1e-5, -1, 8, *scales, RoundingPolicy.ROUND_HALF_UP)

    assert torch.equal(got_p4, ref_p4)
    assert torch.equal(got_s3, ref_s3)
    assert torch.equal(got_c, got_s3)
    assert not torch.equal(got_p4, got_s3)


@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    ],
)
def test_rmsnorm_legacy_fp32_scale_matches_f32w_kernel(platform, quantizer_cls, bits, rounding):
    torch.manual_seed(7)
    x = torch.randn(4, 6) * 2.5
    w = torch.randn(6) * 1.25
    scales = (2.0**-4, 1.0, 2.0**-4)
    op = _quantized_rmsnorm(platform, quantizer_cls, x_shape=(4, 6), scale_shape=(6,), scales=scales, fp32_scale=True)
    quant = _rmsnorm_quantization(op)
    assert quant is not None and quant[2] is None
    got = RMSNormalization_forward(op, [x, w])
    expected = _ref_rmsnorm_quant(x, w, 1e-5, -1, bits, scales[0], None, scales[2], rounding)
    assert torch.equal(got, expected)


def test_rmsnorm_ste_preserves_device_forward_and_torch_backward():
    op = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    x = torch.tensor([[0.5, -0.25, 1.0, -0.75], [-0.5, 0.75, -0.125, 0.25]], requires_grad=True)
    w = torch.tensor([1.0, 0.5, 1.5, 0.25], requires_grad=True)

    with torch.no_grad():
        device_val = RMSNormalization_forward(op, [x.detach(), w.detach()])

    y = RMSNormalization_forward(op, [x, w])
    assert torch.equal(y, device_val)
    y.sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    _rmsnorm_torch(x_ref, w_ref, 1e-5, 1, 1).sum().backward()
    assert torch.allclose(x.grad, x_ref.grad)
    assert torch.allclose(w.grad, w_ref.grad)

    # Non-finite input must still yield finite emulated forward via clamped int codes.
    x_inf = torch.tensor([[0.5, float('inf'), -0.25, 0.0]], requires_grad=True)
    w_inf = torch.tensor([1.0, 0.5, 0.25, 1.0], requires_grad=True)
    y_inf = RMSNormalization_forward(op, [x_inf, w_inf])
    assert torch.isfinite(y_inf).all()


def test_rmsnorm_env_var_enables_emulation_on_non_espdl_platform(monkeypatch):
    op = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.platform = TargetPlatform.PPL_CUDA_INT8
    x = torch.tensor([[0.5, -0.25, 0.75, -0.125]])
    w = torch.tensor([1.0, 0.5, 1.5, 0.25])

    monkeypatch.delenv('ESPDL_RMSNORM_DEVICE_EMULATE', raising=False)
    assert _rmsnorm_quantization(op) is None
    assert torch.equal(RMSNormalization_forward(op, [x, w]), _rmsnorm_torch(x, w, 1e-5, 1, 1))

    monkeypatch.setenv('ESPDL_RMSNORM_DEVICE_EMULATE', '1')
    assert _rmsnorm_quantization(op) is not None
    expected = _ref_rmsnorm_quant(x, w, 1e-5, -1, 8, 0.125, 0.125, 0.125, RoundingPolicy.ROUND_HALF_EVEN)
    assert torch.equal(RMSNormalization_forward(op, [x, w]), expected)


def test_rmsnorm_runs_through_torch_executor():
    graph = BaseGraph(name='rmsnorm_exec', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=[1, 4])
    w_val = torch.tensor([1.0, 0.5, 1.5, 0.25])
    w = graph.create_variable(name='scale', value=w_val.clone(), is_parameter=True)
    rms_out = graph.create_variable(name='rms_out', shape=[1, 4])
    y = graph.create_variable(name='y', shape=[1, 4])
    graph.inputs['x'] = x
    graph.outputs['rms_out'] = rms_out
    graph.outputs['y'] = y

    rms_op = graph.create_operation(
        op_type='RMSNormalization',
        name='rms',
        platform=TargetPlatform.ESPDL_INT8,
        inputs=[x, w],
        outputs=[rms_out],
        attributes={'axis': -1, 'epsilon': 1e-5, 'stash_type': 1},
    )
    relu_op = graph.create_operation(
        op_type='Relu', name='relu', platform=TargetPlatform.ESPDL_INT8, inputs=[rms_out], outputs=[y]
    )
    quantizer = EspdlQuantizer(graph)
    for plain in (rms_op, relu_op):
        cfg = quantizer.init_quantize_config(plain)
        for tqc in cfg.input_quantization_config + cfg.output_quantization_config:
            tqc.scale = torch.tensor(0.125)
            tqc.offset = torch.tensor(0.0)
            tqc.state = QuantizationStates.ACTIVATED
        qop = QuantableOperation(convert_from=plain, quantize_config=cfg, platform=TargetPlatform.ESPDL_INT8)
        graph.operations[plain.name] = qop
        for var in qop.inputs + qop.outputs:
            if var.source_op is plain:
                var.source_op = qop
            for i, dest in enumerate(var.dest_ops):
                if dest is plain:
                    var.dest_ops[i] = qop

    executor = TorchExecutor(graph=graph, device='cpu')
    x_in = torch.tensor([[0.5, -0.25, 0.75, -0.125]])
    got_rms, got_relu = executor.forward(inputs=[x_in + 0.02], output_names=['rms_out', 'y'])
    expected = _ref_rmsnorm_quant(x_in, w_val, 1e-5, -1, 8, 0.125, 0.125, 0.125, RoundingPolicy.ROUND_HALF_EVEN)
    assert torch.equal(got_rms, expected)
    assert torch.equal(got_relu, torch.relu(expected))


# ===========================================================================
# LpNormalization tests
# ===========================================================================
def test_lpnorm_quantization_all_espdl_platforms():
    for platform, quantizer_cls, expected_bits, expected_rounding in _ALL_ESPDL_PLATFORMS:
        op = _quantized_lpnorm(platform, quantizer_cls, scales=(0.25, 0.0625))
        quant = _lpnorm_quantization(op)
        assert quant is not None, platform
        bits, x_s, y_s, cfgs = quant
        assert bits == expected_bits, platform
        assert (x_s, y_s) == (0.25, 0.0625), platform
        assert all(c.rounding == expected_rounding for c in cfgs), platform


def test_lpnorm_uncalibrated_fp32_and_unsupported_p_keep_float_reference():
    x = torch.tensor([[0.5, -0.25, 1.0, -1.5]], dtype=torch.float64)
    expected_p2 = F.normalize(x, p=2, dim=-1)

    op_init = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, activate=False)
    assert _lpnorm_quantization(op_init) is None
    got = LpNormalization_forward(op_init, [x])
    assert got.dtype == torch.float64
    assert torch.equal(got, expected_p2)

    op_partial = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op_partial.output_quant_config[0].state = QuantizationStates.FP32
    assert _lpnorm_quantization(op_partial) is None
    assert torch.equal(LpNormalization_forward(op_partial, [x]), expected_p2)

    # p=3 is not handled by integer kernels -> float fallback
    op_p3 = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, p=3)
    assert torch.equal(LpNormalization_forward(op_p3, [x]), F.normalize(x, p=3, dim=-1))


def test_lpnorm_mixed_bitwidth_raises():
    x = torch.randn(2, 4)
    op = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.output_quant_config[0].num_of_bits = 16
    with pytest.raises(ValueError, match='share one bit width'):
        LpNormalization_forward(op, [x])

    op_32 = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    for cfg in op_32.input_quant_config + op_32.output_quant_config:
        cfg.num_of_bits = 32
    with pytest.raises(ValueError, match='share one bit width'):
        LpNormalization_forward(op_32, [x])


@pytest.mark.parametrize('p', [1, 2])
@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding,min_shift',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN, 0),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN, 0),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP, 8),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP, 0),
        (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP, 0),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP, 0),
    ],
)
def test_lpnorm_inner_reduce_matches_c_reference(p, platform, quantizer_cls, bits, rounding, min_shift):
    gen = torch.Generator().manual_seed(99 + p)
    x = torch.randn(6, 7, generator=gen) * 2.0
    # Include an all-zero row to exercise acc == 0 handling.
    x[2].zero_()
    scales = (2.0**-4, 2.0**-7)
    op = _quantized_lpnorm(platform, quantizer_cls, x_shape=(6, 7), axis=-1, p=p, scales=scales)
    got = LpNormalization_forward(op, [x])
    expected = _ref_lpnorm_quant(x, p, -1, bits, scales[0], scales[1], rounding, min_shift)
    assert torch.equal(got, expected), (platform, p)
    assert torch.equal(got[2], torch.zeros(7))


def test_lpnorm_s3_s8_min_shift_8_differs_from_c_s8_min_shift_0():
    """Verify ESP32-S3 s8 uses tile-shared shift with min_shift=8 while P4/C use per-channel shift."""
    # InnerKeep with two channels in one 16-lane tile (y_scale=2^-9 -> out_scale=512):
    # - Channel 0: L1=1 -> g=512 -> shift=5 (clamped to min_shift=8 on S3, kept at 5 on P4/C).
    # - Channel 1: 200 rows of code 120 -> L1=24000 -> g=512/24000=0.021333 -> m=22370, shift=20.
    #   - Exact / P4 / C (per-channel shift): 120 * 22370 / 2^20 = 2.56 -> code 3.
    #   - S3 (tile-shared s_tile=8, ds=12): m_aligned=(22370+2048)>>12=5 -> (120*5+128)>>8 = code 2.
    #   - Unclamped tile-shared (min_shift=0, s_tile=5, ds=15): m_aligned=1 -> (120*1+16)>>5 = code 4.
    x = torch.zeros(1, 200, 2)
    x[0, 0, 0] = 1.0
    x[0, :, 1] = 120.0
    scales = (1.0, 2.0**-9)

    op_s3 = _quantized_lpnorm(
        TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, x_shape=(1, 200, 2), axis=1, p=1, scales=scales
    )
    op_c = _quantized_lpnorm(
        TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, x_shape=(1, 200, 2), axis=1, p=1, scales=scales
    )
    op_p4 = _quantized_lpnorm(
        TargetPlatform.ESPDL_INT8, EspdlQuantizer, x_shape=(1, 200, 2), axis=1, p=1, scales=scales
    )

    got_s3 = LpNormalization_forward(op_s3, [x])
    got_c = LpNormalization_forward(op_c, [x])
    got_p4 = LpNormalization_forward(op_p4, [x])

    ref_s3 = _ref_lpnorm_quant(
        x, 1, 1, 8, scales[0], scales[1], RoundingPolicy.ROUND_HALF_UP, min_shift=8, tile_shared_shift=True
    )
    ref_s3_unclamped = _ref_lpnorm_quant(
        x, 1, 1, 8, scales[0], scales[1], RoundingPolicy.ROUND_HALF_UP, min_shift=0, tile_shared_shift=True
    )
    ref_c = _ref_lpnorm_quant(
        x, 1, 1, 8, scales[0], scales[1], RoundingPolicy.ROUND_HALF_UP, min_shift=0, tile_shared_shift=False
    )
    ref_p4 = _ref_lpnorm_quant(
        x, 1, 1, 8, scales[0], scales[1], RoundingPolicy.ROUND_HALF_EVEN, min_shift=0, tile_shared_shift=False
    )
    assert torch.equal(got_s3, ref_s3)
    assert torch.equal(got_c, ref_c)
    assert torch.equal(got_p4, ref_p4)
    # Verify distinct results across all 3 modes: unclamped tile (4), S3 min_shift=8 tile (2), P4/C per-channel (3).
    assert torch.equal(ref_s3_unclamped[0, :, 1], torch.full((200,), 4.0 * scales[1]))
    assert torch.equal(got_s3[0, :, 1], torch.full((200,), 2.0 * scales[1]))
    assert torch.equal(got_c[0, :, 1], torch.full((200,), 3.0 * scales[1]))
    assert torch.equal(got_p4[0, :, 1], torch.full((200,), 3.0 * scales[1]))
    assert not torch.equal(got_s3, got_c)


@pytest.mark.parametrize('p', [1, 2])
@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding,min_shift,tile_shared_shift',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN, 0, False),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN, 0, False),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP, 8, True),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP, 0, True),
        (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP, 0, False),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP, 0, False),
    ],
)
def test_lpnorm_inner_keep_matches_reference(p, platform, quantizer_cls, bits, rounding, min_shift, tile_shared_shift):
    gen = torch.Generator().manual_seed(2026 + p)
    # inner_stride = 20 exercises full + tail tiles on S3 (tile=16/8) and per-channel shifts on P4/C.
    x = torch.randn(2, 4, 20, generator=gen) * 2.0
    # Make channel 0 tiny and channel 1 large so ds > 0 (tile-shared on S3, per-channel on P4/C); zero out channel 17.
    x[:, :, 0] *= 0.05
    x[:, :, 17].zero_()
    scales = (2.0**-5, 2.0**-7)

    op = _quantized_lpnorm(platform, quantizer_cls, x_shape=(2, 4, 20), axis=1, p=p, scales=scales)
    got = LpNormalization_forward(op, [x])
    expected = _ref_lpnorm_quant(
        x, p, 1, bits, scales[0], scales[1], rounding, min_shift, tile_shared_shift=tile_shared_shift
    )
    assert torch.equal(got, expected), (platform, p)
    assert torch.equal(got[:, :, 17], torch.zeros(2, 4))


def test_lpnorm_inner_keep_s16_8lane_tile_and_ds_ge_16_zeroing():
    """Guard S3 8-lane tile ds >= 16 zeroing vs P4/C per-channel shift precision (no B-03)."""
    # Shape (1, 2, 16), axis=1, p=1, s16:
    # Tile 0 = channels 0..7, Tile 1 = channels 8..15.
    # Channel 0: tiny norm (code [1, 0] -> L1=1) -> smallest shift s_0.
    # Channel 1: huge norm (codes [32767, 32767] -> L1=65534) -> s_1 - s_0 = 16 -> zeroed on S3 only!
    # Channel 8: same huge norm (codes [32767, 32767]) in Tile 1 -> non-zero on all platforms.
    x_scale = 1.0
    y_scale = 2.0**-14
    x = torch.zeros(1, 2, 16)
    x[0, 0, 0] = 1.0
    x[0, 0, 1] = 32767.0
    x[0, 1, 1] = 32767.0
    x[0, 0, 8] = 32767.0
    x[0, 1, 8] = 32767.0

    for platform, quantizer_cls, rounding, tile_shared in (
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, RoundingPolicy.ROUND_HALF_EVEN, False),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, RoundingPolicy.ROUND_HALF_UP, True),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, RoundingPolicy.ROUND_HALF_UP, False),
    ):
        op = _quantized_lpnorm(platform, quantizer_cls, x_shape=(1, 2, 16), axis=1, p=1, scales=(x_scale, y_scale))
        got = LpNormalization_forward(op, [x])
        expected = _ref_lpnorm_quant(
            x, 1, 1, 16, x_scale, y_scale, rounding, min_shift=0, tile_shared_shift=tile_shared
        )
        assert torch.equal(got, expected), platform
        if tile_shared:
            # S3 TIE728 zeroes Channel 1 (ds >= 16 sharing Tile 0 with Channel 0).
            assert torch.equal(got[0, :, 1], torch.zeros(2)), platform
        else:
            # P4 (ESP.SRCMB.S16.Q.QACC) and C preserve full 15-bit per-channel precision (~0.5).
            assert got[0, 0, 1].item() > 0.49, platform
        # Channel 8 sits in Tile 1 (8-lane s16 tile), so it keeps ~0.5 on every platform.
        assert got[0, 0, 8].item() > 0.49, platform


def test_lpnorm_platform_rounding_distinguishes_p4_and_c():
    """Exact halfway ties: x_codes=[1, -3, 12], L1=16, y_scale=2^-3 -> g=0.5, m=2^14, shift=15."""
    x = torch.tensor([[1.0, -3.0, 12.0]])
    scales = (1.0, 2.0**-3)

    op_p4 = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, x_shape=(1, 3), axis=-1, p=1, scales=scales)
    op_c = _quantized_lpnorm(TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, x_shape=(1, 3), axis=-1, p=1, scales=scales)

    got_p4 = LpNormalization_forward(op_p4, [x])
    got_c = LpNormalization_forward(op_c, [x])
    # x_code=1 -> 0.5: P4 half-even -> 0, C half-up -> 1.
    # x_code=-3 -> -1.5: P4 half-even -> -2, C half-up -> -1.
    assert torch.equal(got_p4, torch.tensor([[0.0, -0.25, 0.75]]))
    assert torch.equal(got_c, torch.tensor([[0.125, -0.125, 0.75]]))
    assert not torch.equal(got_p4, got_c)


@pytest.mark.parametrize('p', [1, 2])
def test_lpnorm_ste_preserves_device_forward_and_torch_backward(p):
    op = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, x_shape=(2, 4), axis=-1, p=p)
    x = torch.tensor([[0.5, -0.25, 1.0, -0.75], [-0.5, 0.75, -0.125, 0.25]], requires_grad=True)

    with torch.no_grad():
        device_val = LpNormalization_forward(op, [x.detach()])

    y = LpNormalization_forward(op, [x])
    assert torch.equal(y, device_val)
    y.sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    F.normalize(x_ref, p=p, dim=-1).sum().backward()
    assert torch.allclose(x.grad, x_ref.grad)

    # Non-finite input must still yield finite emulated forward via clamped int codes.
    x_inf = torch.tensor([[0.5, float('inf'), -0.25, 0.0]], requires_grad=True)
    y_inf = LpNormalization_forward(op, [x_inf])
    assert torch.isfinite(y_inf).all()


def test_lpnorm_env_var_enables_emulation_on_non_espdl_platform(monkeypatch):
    op = _quantized_lpnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.platform = TargetPlatform.PPL_CUDA_INT8
    x = torch.tensor([[0.5, -0.25, 0.75, -0.125]])

    monkeypatch.delenv('ESPDL_LPNORM_DEVICE_EMULATE', raising=False)
    assert _lpnorm_quantization(op) is None
    assert torch.equal(LpNormalization_forward(op, [x]), F.normalize(x, p=2, dim=-1))

    monkeypatch.setenv('ESPDL_LPNORM_DEVICE_EMULATE', '1')
    assert _lpnorm_quantization(op) is not None
    expected = _ref_lpnorm_quant(x, 2, -1, 8, 0.125, 0.0625, RoundingPolicy.ROUND_HALF_EVEN, min_shift=0)
    assert torch.equal(LpNormalization_forward(op, [x]), expected)


def test_lpnorm_runs_through_torch_executor():
    graph = BaseGraph(name='lpnorm_exec', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=[1, 4])
    lp_out = graph.create_variable(name='lp_out', shape=[1, 4])
    y = graph.create_variable(name='y', shape=[1, 4])
    graph.inputs['x'] = x
    graph.outputs['lp_out'] = lp_out
    graph.outputs['y'] = y

    lp_op = graph.create_operation(
        op_type='LpNormalization',
        name='lp',
        platform=TargetPlatform.ESPDL_INT8,
        inputs=[x],
        outputs=[lp_out],
        attributes={'axis': -1, 'p': 2},
    )
    relu_op = graph.create_operation(
        op_type='Relu', name='relu', platform=TargetPlatform.ESPDL_INT8, inputs=[lp_out], outputs=[y]
    )
    quantizer = EspdlQuantizer(graph)
    for plain in (lp_op, relu_op):
        cfg = quantizer.init_quantize_config(plain)
        for tqc in cfg.input_quantization_config + cfg.output_quantization_config:
            tqc.scale = torch.tensor(0.0625)
            tqc.offset = torch.tensor(0.0)
            tqc.state = QuantizationStates.ACTIVATED
        qop = QuantableOperation(convert_from=plain, quantize_config=cfg, platform=TargetPlatform.ESPDL_INT8)
        graph.operations[plain.name] = qop
        for var in qop.inputs + qop.outputs:
            if var.source_op is plain:
                var.source_op = qop
            for i, dest in enumerate(var.dest_ops):
                if dest is plain:
                    var.dest_ops[i] = qop

    executor = TorchExecutor(graph=graph, device='cpu')
    x_in = torch.tensor([[0.5, -0.25, 0.75, -0.125]])
    got_lp, got_relu = executor.forward(inputs=[x_in + 0.01], output_names=['lp_out', 'y'])
    expected = _ref_lpnorm_quant(x_in, 2, -1, 8, 0.0625, 0.0625, RoundingPolicy.ROUND_HALF_EVEN, min_shift=0)
    assert torch.equal(got_lp, expected)
    assert torch.equal(got_relu, torch.relu(expected))


# ===========================================================================
# LayerNormalization Scheme-B tests
# ===========================================================================
def _ref_layernorm_scheme_b(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    eps: float,
    bits: int,
    x_scale: float,
    w_scale: float,
    b_scale: float | None,
    y_scale: float,
    rounding: RoundingPolicy,
) -> torch.Tensor:
    """Scalar reference directly mirroring esp-dl dl_layernorm_c.cpp (Scheme B)."""
    qmin, qmax = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    n = x.shape[-1]
    x_2d = x.float().reshape(-1, n)
    w_1d = w.float().reshape(n)
    b_1d = b.float().reshape(n) if b is not None else None
    has_bias = b_1d is not None

    e_x = int(round(math.log2(x_scale)))
    e_w = int(round(math.log2(w_scale)))
    e_y = int(round(math.log2(y_scale)))
    e_b = int(round(math.log2(b_scale))) if has_bias else 0

    scale_x = _pow2_f32_ref(e_x)
    inv_n = _f32(1.0 / _f32(float(n)))
    inv_n2_is2 = _f32(_f32(inv_n * inv_n) * _f32(scale_x * scale_x))
    eps_f = _f32(eps)
    s_total_base = 15 - (e_w - e_y)
    e_b_minus_y = (e_b - e_y) if has_bias else -1024
    s2_max = _clamp_int(14 + (e_y - e_b), 8, 20) if has_bias else 14
    k_bits_plus1 = 9 if bits == 8 else 17

    w_codes = [
        _clamp_int(_round_scalar_fp(_f32(w_1d[j].item()) / _f32(w_scale), rounding), qmin, qmax) for j in range(n)
    ]
    b_codes = (
        [_clamp_int(_round_scalar_fp(_f32(b_1d[j].item()) / _f32(b_scale), rounding), qmin, qmax) for j in range(n)]
        if has_bias
        else None
    )

    out_rows = []
    for r in range(x_2d.shape[0]):
        x_codes = [
            _clamp_int(_round_scalar_fp(_f32(x_2d[r, j].item()) / _f32(x_scale), rounding), qmin, qmax)
            for j in range(n)
        ]
        sum_val = sum(x_codes)
        sumsq = sum(v * v for v in x_codes)
        mean_q = _f32(_f32(float(sum_val)) * inv_n)
        var_num = max(0, n * sumsq - sum_val * sum_val)
        var_eps = _f32(_f32(_u64_to_f32_ref(var_num) * inv_n2_is2) + eps_f)
        g_std = _f32(scale_x / _f32(math.sqrt(var_eps)))

        bits_u32 = _f32_bits(g_std)
        e_std = ((bits_u32 >> 23) & 0xFF) - 126
        m_row = ((((bits_u32 >> 8) & 0x7FFF) | 0x8000) + 1) >> 1
        if m_row == 32768:
            m_row = 16384
            e_std += 1

        s1_min = _clamp_int(4 - e_std, 0, k_bits_plus1)
        s_total = s_total_base - e_std
        if s_total >= 0:
            s1 = _clamp_int(max(s1_min, s_total - s2_max), 0, 31)
            s2 = _clamp_int(s_total - s1, 0, 31)
            s1 = _clamp_int(s_total - s2, 0, 31)
        else:
            s1 = 0
            s2 = max(s_total, -31)
        c_mean = _round_scalar_fp(_f32(-mean_q * _f32(float(m_row))), rounding)
        delta_b = (s2 if s2 >= 0 else 0) + e_b_minus_y

        row = []
        for j in range(n):
            u = _clamp_int(_shift_round_scalar(x_codes[j] * m_row + c_mean, s1, rounding), -32768, 32767)
            acc = u * w_codes[j]
            if s2 < 0:
                acc <<= -s2
            if b_codes is not None:
                if delta_b >= 0:
                    acc += b_codes[j] << min(delta_b, 47)
                elif -delta_b < 16:
                    acc += _shift_round_scalar(b_codes[j], -delta_b, rounding)
            y_code = _clamp_int(acc if s2 < 0 else _shift_round_scalar(acc, s2, rounding), qmin, qmax)
            row.append(_f32(float(y_code) * _f32(y_scale)))
        out_rows.append(row)

    return torch.tensor(out_rows, dtype=torch.float32).reshape(x.shape).to(dtype=x.dtype)


def _quantized_layernorm_emul(platform, quantizer_cls, x_shape, scales, has_bias=True, eps=1e-5):
    n = x_shape[-1]
    graph = BaseGraph(name='ln_scheme_b', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=list(x_shape))
    w = graph.create_variable(name='w', value=torch.ones(n), is_parameter=True)
    inputs = [x, w]
    if has_bias:
        inputs.append(graph.create_variable(name='b', value=torch.zeros(n), is_parameter=True))
    y = graph.create_variable(name='y', shape=list(x_shape))
    op = graph.create_operation(
        op_type='LayerNormalization',
        name='ln',
        platform=platform,
        inputs=inputs,
        outputs=[y],
        attributes={'axis': -1, 'epsilon': eps},
    )
    cfg = quantizer_cls(graph).init_quantize_config(op)
    for tqc, s in zip(cfg.input_quantization_config + cfg.output_quantization_config, scales):
        tqc.scale = torch.tensor(s)
        tqc.offset = torch.tensor(0.0)
        tqc.state = QuantizationStates.ACTIVATED
    return QuantableOperation(convert_from=op, quantize_config=cfg, platform=platform)


@pytest.mark.parametrize('has_bias', [True, False])
@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    ],
)
def test_layernorm_scheme_b_matches_c_reference(has_bias, platform, quantizer_cls, bits, rounding):
    gen = torch.Generator().manual_seed(314 + bits)
    x = torch.randn(4, 37, generator=gen) * 2.5 + 3.0
    w = torch.randn(37, generator=gen) * 1.5
    b = torch.randn(37, generator=gen) * 0.75 if has_bias else None
    scales = (2.0**-4, 2.0**-5, 2.0**-5, 2.0**-4) if has_bias else (2.0**-4, 2.0**-5, 2.0**-4)
    op = _quantized_layernorm_emul(platform, quantizer_cls, (4, 37), scales, has_bias=has_bias)
    values = [x, w, b] if has_bias else [x, w]
    got = LayerNorm_forward(op, values)
    expected = _ref_layernorm_scheme_b(
        x,
        w,
        b,
        1e-5,
        bits,
        scales[0],
        scales[1],
        scales[2] if has_bias else None,
        scales[-1],
        rounding,
    )
    assert torch.equal(got, expected), (platform, has_bias)


@pytest.mark.parametrize('b_exp', [-36, -22, -16, 12, 20, 40])
@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    ],
)
def test_layernorm_scheme_b_extreme_delta_b_paths(b_exp, platform, quantizer_cls, bits, rounding):
    """Exercise delta_b < 0 (r < 16 and r >= 16 zeroing) and delta_b > 14 (left shift up to 47)."""
    gen = torch.Generator().manual_seed(2718 + abs(b_exp))
    x = torch.randn(3, 16, generator=gen) * 2.0
    w = torch.randn(16, generator=gen) * 1.2
    b_scale = 2.0**b_exp
    b = torch.randn(16, generator=gen) * (b_scale * 20.0)
    scales = (2.0**-4, 2.0**-4, b_scale, 2.0**-4)
    op = _quantized_layernorm_emul(platform, quantizer_cls, (3, 16), scales, has_bias=True)
    got = LayerNorm_forward(op, [x, w, b])
    expected = _ref_layernorm_scheme_b(x, w, b, 1e-5, bits, scales[0], scales[1], scales[2], scales[3], rounding)
    assert torch.equal(got, expected), (platform, b_exp)


def _quantized_layernorm_4d(platform, quantizer_cls, has_bias=True, scales=None):
    chosen = (0.125,) * (4 if has_bias else 3) if scales is None else tuple(scales)
    return _quantized_layernorm_emul(platform, quantizer_cls, (1, 4), chosen, has_bias=has_bias)


def _plain_layernorm():
    graph = BaseGraph(name='layernorm_fp32', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=[2, 4])
    scale = graph.create_variable(name='scale', value=torch.ones(4), is_parameter=True)
    bias = graph.create_variable(name='bias', value=torch.zeros(4), is_parameter=True)
    y = graph.create_variable(name='y', shape=[2, 4])
    return graph.create_operation(
        op_type='LayerNormalization',
        name='layernorm',
        platform=TargetPlatform.FP32,
        inputs=[x, scale, bias],
        outputs=[y],
        attributes={'axis': -1, 'epsilon': 1e-5},
    )


def test_layernorm_quantization_all_espdl_platforms():
    for platform, quantizer_cls, expected_bits, expected_rounding in _ALL_ESPDL_PLATFORMS:
        op = _quantized_layernorm_4d(platform, quantizer_cls, has_bias=True)
        quant = _layernorm_quantization(op, has_bias=True)
        assert quant is not None, platform
        scales, configs, bits = quant
        assert scales == [0.125, 0.125, 0.125, 0.125], platform
        assert bits == expected_bits, platform
        assert all(cfg.num_of_bits == expected_bits for cfg in configs), platform
        assert all(cfg.rounding == expected_rounding for cfg in configs), platform


def test_float_layernorm_keeps_multidimensional_scale():
    op = _plain_layernorm()
    x = torch.randn(2, 3, 4)
    weight = torch.randn(3, 4)
    bias = torch.randn(3, 4)
    got = LayerNorm_forward(op, [x, weight, bias])
    expected = torch.nn.functional.layer_norm(x, weight.shape, weight, bias, 1e-5)
    assert torch.equal(got, expected)


def test_integer_layernorm_rejects_non_vector_scale():
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    x = torch.randn(2, 4)
    weight = torch.randn(1, 4)
    bias = torch.randn(4)
    with pytest.raises(ValueError, match='only normalizes the last dimension'):
        LayerNorm_forward(op, [x, weight, bias])


def test_unquantized_layernorm_matches_torch_and_keeps_float64():
    op = _plain_layernorm()
    x = torch.randn(2, 4, dtype=torch.float64)
    weight = torch.randn(4, dtype=torch.float64)
    bias = torch.randn(4, dtype=torch.float64)
    got = LayerNorm_forward(op, [x, weight, bias])
    expected = torch.nn.functional.layer_norm(x, weight.shape, weight, bias, 1e-5)
    assert got.dtype == torch.float64
    assert torch.equal(got, expected)


def test_layernorm_integer_forward_keeps_device_values_and_torch_backward():
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer)
    x = torch.randn(2, 4, requires_grad=True)
    weight = torch.randn(4, requires_grad=True)
    bias = torch.randn(4, requires_grad=True)
    with torch.no_grad():
        device_value = LayerNorm_forward(op, [x, weight, bias])
    y = LayerNorm_forward(op, [x, weight, bias])
    assert torch.equal(y, device_value)
    y.sum().backward()

    x_ref = x.detach().requires_grad_(True)
    weight_ref = weight.detach().requires_grad_(True)
    bias_ref = bias.detach().requires_grad_(True)
    torch.nn.functional.layer_norm(x_ref, weight_ref.shape, weight_ref, bias_ref, 1e-5).sum().backward()
    assert torch.allclose(x.grad, x_ref.grad)
    assert torch.allclose(weight.grad, weight_ref.grad)
    assert torch.allclose(bias.grad, bias_ref.grad)


def test_integer_layernorm_ste_masks_nonfinite_reference_forward():
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer)
    x = torch.tensor([[0.5, float('inf'), -0.25, 0.0]], dtype=torch.float32, requires_grad=True)
    weight = torch.tensor([1.0, 0.5, 0.25, 1.0], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor([0.125, 0.0, -0.125, 0.25], dtype=torch.float32, requires_grad=True)

    with torch.no_grad():
        device_value = LayerNorm_forward(op, [x.detach(), weight.detach(), bias.detach()])
        reference = torch.nn.functional.layer_norm(x.detach(), weight.shape, weight.detach(), bias.detach(), 1e-5)
    assert not torch.isfinite(reference).all(), 'test setup must produce non-finite fp32 reference'

    y = LayerNorm_forward(op, [x, weight, bias])
    assert torch.equal(y.detach(), device_value)
    assert torch.isfinite(y).all()

    y.sum().backward()
    x_ref = x.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    ref = torch.nn.functional.layer_norm(x_ref, weight_ref.shape, weight_ref, bias_ref, 1e-5)
    ref.sum().backward()
    for tensor, reference_grad in ((x, x_ref.grad), (weight, weight_ref.grad), (bias, bias_ref.grad)):
        assert tensor.grad is not None
        assert reference_grad is not None
        assert torch.equal(~torch.isfinite(tensor.grad), ~torch.isfinite(reference_grad))


_LN_X = torch.tensor([[0.5, -0.25, 0.125, -0.125]])
_LN_WEIGHT = torch.tensor([1.0, 0.5, 0.25, 1.0])
_LN_BIAS = torch.tensor([0.125, 0.0, -0.125, 0.25])
# Frozen device codes at scale 0.125, half-even. Regenerating these from
# LayerNorm_forward would hide a change in the integer kernel.
_LN_CODES = {
    (8, True): torch.tensor([[1.625, -0.5, -0.125, -0.375]]),
    (8, False): torch.tensor([[1.5, -0.5, 0.0, -0.625]]),
    (16, True): torch.tensor([[1.625, -0.5, -0.125, -0.375]]),
    (16, False): torch.tensor([[1.5, -0.5, 0.0, -0.625]]),
}


def _assert_layernorm_ste(op, with_bias):
    x = _LN_X.clone().requires_grad_(True)
    weight = _LN_WEIGHT.clone().requires_grad_(True)
    bias = _LN_BIAS.clone().requires_grad_(True) if with_bias else None
    values = [x, weight] if bias is None else [x, weight, bias]
    with torch.no_grad():
        device_value = LayerNorm_forward(op, [t.detach() for t in values])
    y = LayerNorm_forward(op, values)
    assert torch.equal(y, device_value)
    y.sum().backward()
    tracked = [x, weight] if bias is None else [x, weight, bias]
    for tensor in tracked:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_p4_integer_layernorm_codes_and_ste():
    cases = (
        (8, True, TargetPlatform.ESPDL_INT8, EspdlQuantizer),
        (8, False, TargetPlatform.ESPDL_INT8, EspdlQuantizer),
        (16, True, TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer),
        (16, False, TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer),
    )
    for bits, with_bias, platform, quantizer_cls in cases:
        op = _quantized_layernorm_4d(platform, quantizer_cls, has_bias=with_bias)
        values = [_LN_X, _LN_WEIGHT] if not with_bias else [_LN_X, _LN_WEIGHT, _LN_BIAS]
        got = LayerNorm_forward(op, values)
        assert torch.equal(got, _LN_CODES[(bits, with_bias)]), (bits, with_bias, got)
        _assert_layernorm_ste(op, with_bias)


# Halfway values at scale 0.125. half-even and half-up disagree on the third code.
_LN_TIE_X = torch.tensor([[5.5625, 2.1875, 0.1875, -3.6875]])
_LN_TIE_EVEN = torch.tensor([[1.5, 0.125, -0.125, -1.125]])
_LN_TIE_UP = torch.tensor([[1.5, 0.125, -0.25, -1.125]])
# These codes sit outside the int8 range, so the int8 row clamps and the int16 row does not.
_LN_WIDE_X = torch.tensor([[80.0, -80.0, 20.0, -20.0]])
_LN_WIDE_WEIGHT = torch.ones(4)
_LN_WIDE_BIAS = torch.zeros(4)
_LN_WIDE_8 = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
_LN_WIDE_16 = torch.tensor([[1.375, -1.375, 0.375, -0.375]])


def test_layernorm_platform_rounding_changes_codes():
    cases = (
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, _LN_TIE_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, _LN_TIE_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, _LN_TIE_UP),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, _LN_TIE_UP),
    )
    for platform, quantizer_cls, expected in cases:
        op = _quantized_layernorm_4d(platform, quantizer_cls, has_bias=True)
        got = LayerNorm_forward(op, [_LN_TIE_X, _LN_WEIGHT, _LN_BIAS])
        assert torch.equal(got, expected), (platform, got)


def test_int16_layernorm_codes_differ_from_int8_when_input_exceeds_int8():
    cases = (
        (8, TargetPlatform.ESPDL_INT8, EspdlQuantizer, _LN_WIDE_8),
        (16, TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, _LN_WIDE_16),
        (8, TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, _LN_WIDE_8),
        (16, TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, _LN_WIDE_16),
    )
    for bits, platform, quantizer_cls, expected in cases:
        op = _quantized_layernorm_4d(platform, quantizer_cls, has_bias=True)
        got = LayerNorm_forward(op, [_LN_WIDE_X, _LN_WIDE_WEIGHT, _LN_WIDE_BIAS])
        assert torch.equal(got, expected), (bits, platform, got)
        assert not torch.equal(_LN_WIDE_8, _LN_WIDE_16)


_LN_DISTINCT_SCALES = (0.03125, 0.0078125, 0.0625, 0.015625)
_LN_DISTINCT_X = torch.tensor([[0.03, 0.06, -0.02, -0.07]])
_LN_DISTINCT_WEIGHT = torch.tensor([0.3, 0.1, 0.2, 0.4])
_LN_DISTINCT_BIAS = torch.tensor([0.05, -0.05, 0.1, -0.1])
_LN_DISTINCT_CODES = torch.tensor([[0.25, 0.0625, 0.0, -0.625]])


def test_layernorm_distinct_scales_are_read_from_matching_tensor():
    cases = (
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer),
    )
    for platform, quantizer_cls in cases:
        op = _quantized_layernorm_4d(platform, quantizer_cls, scales=_LN_DISTINCT_SCALES)
        got = LayerNorm_forward(op, [_LN_DISTINCT_X, _LN_DISTINCT_WEIGHT, _LN_DISTINCT_BIAS])
        assert torch.equal(got, _LN_DISTINCT_CODES), (platform, got)
        swapped = (_LN_DISTINCT_SCALES[1], _LN_DISTINCT_SCALES[0], *_LN_DISTINCT_SCALES[2:])
        exchanged = _quantized_layernorm_4d(platform, quantizer_cls, scales=swapped)
        changed = LayerNorm_forward(exchanged, [_LN_DISTINCT_X, _LN_DISTINCT_WEIGHT, _LN_DISTINCT_BIAS])
        assert not torch.equal(changed, got), platform


@pytest.mark.parametrize(
    ('platform', 'quantizer_cls', 'dtype'),
    [
        (TargetPlatform.ESPDL_H_PRE_INT16, EspdlHPreInt16Quantizer, torch.float64),
        (TargetPlatform.ESPDL_W8A16, EspdlW8A16Quantizer, torch.float32),
        (TargetPlatform.ESPDL_S3_H_PRE_INT16, EspdlS3HPreInt16Quantizer, torch.float64),
        (TargetPlatform.ESPDL_S3_W8A16, EspdlS3W8A16Quantizer, torch.float32),
    ],
)
def test_layernorm_remaining_platforms_match_distinct_scale_codes(platform, quantizer_cls, dtype):
    op = _quantized_layernorm_4d(platform, quantizer_cls, scales=_LN_DISTINCT_SCALES)
    values = [tensor.to(dtype) for tensor in (_LN_DISTINCT_X, _LN_DISTINCT_WEIGHT, _LN_DISTINCT_BIAS)]
    got = LayerNorm_forward(op, values)
    assert got.dtype == dtype
    assert torch.equal(got, _LN_DISTINCT_CODES.to(dtype)), (platform, got)


def test_mixed_bitwidth_layernorm_raises_instead_of_silent_float_fallback():
    legal = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    exported_legal = InsertQuantTypePattern().export(legal, BaseGraph(name='unused'))
    assert exported_legal.attributes['quant_type'] == EspQuantType.S8

    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.input_quant_config[0].num_of_bits = 16
    with pytest.raises(ValueError, match='share one bit width'):
        LayerNorm_forward(op, [_LN_X, _LN_WEIGHT, _LN_BIAS])
    with pytest.raises(ValueError, match='share one bit width'):
        InsertQuantTypePattern().export(op, BaseGraph(name='unused'))

    output_wide = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    output_wide.output_quant_config[0].num_of_bits = 16
    with pytest.raises(ValueError, match='share one bit width'):
        InsertQuantTypePattern().export(output_wide, BaseGraph(name='unused'))

    op_unsupported = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    for config in op_unsupported.input_quant_config + op_unsupported.output_quant_config:
        config.num_of_bits = 32
    with pytest.raises(ValueError, match='share one bit width'):
        LayerNorm_forward(op_unsupported, [_LN_X, _LN_WEIGHT, _LN_BIAS])
    with pytest.raises(ValueError, match='share one bit width'):
        InsertQuantTypePattern().export(op_unsupported, BaseGraph(name='unused'))


def test_partial_fp32_layernorm_stays_float_in_simulation_and_refuses_export():
    """A tensor left at FP32 keeps the float reference. Export must not stamp an integer kernel."""
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.input_quant_config[1].state = QuantizationStates.FP32
    x = torch.tensor([[0.5, -0.25, 1.0, -1.5]])
    weight = torch.tensor([1.0, 0.5, 1.5, 0.25])
    bias = torch.tensor([0.0, 0.1, -0.1, 0.2])
    got = LayerNorm_forward(op, [x, weight, bias])
    expected = torch.nn.functional.layer_norm(x, weight.shape, weight, bias, 1e-5)
    assert torch.equal(got, expected)
    with pytest.raises(ValueError, match='float reference'):
        InsertQuantTypePattern().export(op, BaseGraph(name='unused'))
    assert 'quant_type' not in op.attributes


def test_custom_tqc_bitwidth_override_aligns_layernorm_simulation_and_export():
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    for config in op.input_quant_config + op.output_quant_config:
        config.num_of_bits = 16
        config.quant_min = -32768
        config.quant_max = 32767
    quant = _layernorm_quantization(op, has_bias=True)
    assert quant is not None
    _scales, _configs, bits = quant
    assert bits == 16
    got = LayerNorm_forward(op, [_LN_WIDE_X, _LN_WIDE_WEIGHT, _LN_WIDE_BIAS])
    assert torch.equal(got, _LN_WIDE_16)
    exported = InsertQuantTypePattern().export(op, BaseGraph(name='unused'))
    assert exported.attributes['quant_type'] == EspQuantType.S16


def test_env_var_enables_layernorm_emulation_on_non_espdl_platform(monkeypatch):
    op = _quantized_layernorm_4d(TargetPlatform.ESPDL_INT8, EspdlQuantizer)
    op.platform = TargetPlatform.PPL_CUDA_INT8

    monkeypatch.delenv('ESPDL_LAYERNORM_DEVICE_EMULATE', raising=False)
    assert _layernorm_quantization(op, has_bias=True) is None
    float_out = LayerNorm_forward(op, [_LN_X, _LN_WEIGHT, _LN_BIAS])
    expected_float = torch.nn.functional.layer_norm(_LN_X, _LN_WEIGHT.shape, _LN_WEIGHT, _LN_BIAS, 1e-5)
    assert torch.equal(float_out, expected_float)
    assert not torch.equal(float_out, _LN_CODES[(8, True)])

    monkeypatch.setenv('ESPDL_LAYERNORM_DEVICE_EMULATE', '1')
    assert _layernorm_quantization(op, has_bias=True) is not None
    emulated_out = LayerNorm_forward(op, [_LN_X, _LN_WEIGHT, _LN_BIAS])
    assert torch.equal(emulated_out, _LN_CODES[(8, True)])


def _build_layernorm_relu_graph(platform, quantizer_cls, scale_value=0.125):
    graph = BaseGraph(name='layernorm_executor', built_from=NetworkFramework.ONNX)
    x = graph.create_variable(name='x', shape=[1, 4])
    weight = graph.create_variable(name='scale', value=_LN_WEIGHT.clone(), is_parameter=True)
    bias = graph.create_variable(name='bias', value=_LN_BIAS.clone(), is_parameter=True)
    ln_out = graph.create_variable(name='ln_out', shape=[1, 4])
    y = graph.create_variable(name='y', shape=[1, 4])
    graph.inputs['x'] = x
    graph.outputs['ln_out'] = ln_out
    graph.outputs['y'] = y
    ln_op = graph.create_operation(
        op_type='LayerNormalization',
        name='layernorm',
        platform=platform,
        inputs=[x, weight, bias],
        outputs=[ln_out],
        attributes={'axis': -1, 'epsilon': 1e-5},
    )
    relu_op = graph.create_operation(
        op_type='Relu',
        name='relu',
        platform=platform,
        inputs=[ln_out],
        outputs=[y],
    )
    quantizer = quantizer_cls(graph)
    for plain in (ln_op, relu_op):
        cfg = quantizer.init_quantize_config(plain)
        for tqc in cfg.input_quantization_config + cfg.output_quantization_config:
            tqc.scale = torch.tensor(scale_value)
            tqc.offset = torch.tensor(0.0)
            tqc.state = QuantizationStates.ACTIVATED
        quant_op = QuantableOperation(convert_from=plain, quantize_config=cfg, platform=platform)
        graph.operations[plain.name] = quant_op
        for var in quant_op.inputs + quant_op.outputs:
            if var.source_op is plain:
                var.source_op = quant_op
            for idx, dest in enumerate(var.dest_ops):
                if dest is plain:
                    var.dest_ops[idx] = quant_op
    return graph


def test_layernorm_runs_through_torch_executor_and_feeds_downstream_op():
    graph = _build_layernorm_relu_graph(TargetPlatform.ESPDL_INT8, EspdlQuantizer, scale_value=0.125)
    executor = TorchExecutor(graph=graph, device='cpu')
    ln_out, relu_out = executor.forward(inputs=[_LN_X + 0.02], output_names=['ln_out', 'y'])
    expected = _LN_CODES[(8, True)]
    assert torch.equal(ln_out, expected)
    assert torch.equal(relu_out, torch.relu(expected))

    hpre_graph = _build_layernorm_relu_graph(
        TargetPlatform.ESPDL_H_PRE_INT16, EspdlHPreInt16Quantizer, scale_value=0.125
    )
    hpre_executor = TorchExecutor(graph=hpre_graph, device='cpu')
    hpre_ln, hpre_relu = hpre_executor.forward(inputs=[_LN_X + 0.02], output_names=['ln_out', 'y'])
    expected_16 = _LN_CODES[(16, True)]
    assert torch.equal(hpre_ln, expected_16)
    assert torch.equal(hpre_relu, torch.relu(expected_16))


def test_norm_fixed_point_helper_edge_cases():
    # 1) _u64_to_fp32 hi/lo split on val >= 2^32 (differs from direct float64->float32 cast by 1 ULP).
    big_val = 0x180000281  # 2^32 + 2^31 + 512 + 129
    got_f32 = _u64_to_fp32(torch.tensor([big_val], dtype=torch.int64))
    assert float(got_f32.item()) == _u64_to_f32_ref(big_val)
    assert _f32_bits(float(got_f32.item())) != _f32_bits(float(big_val))

    # 2) _decompose_norm_gain mantissa carry overflow (m_row == 32768 -> 16384, e_gain + 1).
    # Choose fp32 with all 15 top mantissa bits set and round bit set (0x3FFFFFFF = 1.9999999f -> carry to 2.0).
    near_two = struct.unpack('<f', struct.pack('<I', 0x3FFFFFFF))[0]
    m_row, e_gain = _decompose_norm_gain(torch.tensor([near_two], dtype=torch.float32))
    assert int(m_row.item()) == 16384
    assert int(e_gain.item()) == 2  # unbiased exp of 2.0 (128 - 126)

    # 3) _int64_shift_and_round with shift == 0 and unsupported rounding policy.
    vals = torch.tensor([-123456, 0, 789012], dtype=torch.int64)
    zeros = torch.zeros_like(vals)
    for policy in (RoundingPolicy.ROUND_HALF_EVEN, RoundingPolicy.ROUND_HALF_UP):
        assert torch.equal(_int64_shift_and_round(vals, zeros, policy), vals)
    with pytest.raises(ValueError, match='Unsupported ESP-DL integer shift rounding policy'):
        _int64_shift_and_round(vals, torch.ones_like(vals), RoundingPolicy.ROUND_HALF_DOWN)


# ===========================================================================
# LpNormalization export-layout alignment (CB-01) tests
# ===========================================================================
def _wrap_quantable(graph: BaseGraph, op, platform: TargetPlatform, quantizer_cls, scales):
    cfg = quantizer_cls(graph).init_quantize_config(op)
    tqcs = cfg.input_quantization_config + cfg.output_quantization_config
    for tqc, s in zip(tqcs, scales):
        tqc.scale = torch.tensor(s)
        tqc.offset = torch.tensor(0.0)
        tqc.state = QuantizationStates.ACTIVATED
    qop = QuantableOperation(convert_from=op, quantize_config=cfg, platform=platform)
    graph.operations[op.name] = qop
    for var in qop.inputs + qop.outputs:
        if var.source_op is op:
            var.source_op = qop
        for idx, dest in enumerate(var.dest_ops):
            if dest is op:
                var.dest_ops[idx] = qop
    return qop


def _create_var(graph: BaseGraph, name: str, shape):
    var = graph.create_variable(name=name)
    var.shape = list(shape)
    return var


def _build_conv_lpnorm_graph(
    x_shape,
    axis: int,
    p: int,
    platform: TargetPlatform,
    quantizer_cls,
    x_scale: float,
    y_scale: float,
    kernel_1d: bool = False,
):
    """Build identity 1x1 Conv -> LpNormalization graph for layout-parity verification."""
    graph = BaseGraph(name='conv_lpnorm', built_from=NetworkFramework.ONNX)
    channels = x_shape[1]
    x = _create_var(graph, 'x', x_shape)
    w_shape = (channels, channels, 1) if kernel_1d else (channels, channels, 1, 1)
    w_val = torch.eye(channels, dtype=torch.float32).reshape(w_shape)
    w = graph.create_variable(name='conv_w', value=w_val, is_parameter=True)
    conv_out = _create_var(graph, 'conv_out', x_shape)
    y = _create_var(graph, 'y', x_shape)
    graph.inputs['x'] = x
    graph.outputs['y'] = y

    conv_attrs = (
        {'kernel_shape': [1], 'strides': [1], 'pads': [0, 0], 'dilations': [1], 'group': 1}
        if kernel_1d
        else {'kernel_shape': [1, 1], 'strides': [1, 1], 'pads': [0, 0, 0, 0], 'dilations': [1, 1], 'group': 1}
    )
    conv_op = graph.create_operation(
        op_type='Conv',
        name='conv',
        platform=platform,
        inputs=[x, w],
        outputs=[conv_out],
        attributes=conv_attrs,
    )
    lp_op = graph.create_operation(
        op_type='LpNormalization',
        name='lpnorm',
        platform=platform,
        inputs=[conv_out],
        outputs=[y],
        attributes={'axis': axis, 'p': p},
    )
    _wrap_quantable(graph, conv_op, platform, quantizer_cls, (x_scale, 1.0, x_scale))
    lp_qop = _wrap_quantable(graph, lp_op, platform, quantizer_cls, (x_scale, y_scale))
    return graph, lp_qop


def _actual_exported_layout(graph: BaseGraph, op_name: str):
    """Run real reset_graph_layout on a copy and return (input_perm, rewritten_axis)."""
    copy = graph.copy()
    info = ExporterPatternInfo()
    info.reset()
    try:
        reset_graph_layout(copy)
        exported_op = copy.operations[op_name]
        in_perm = info.get_var_permute(exported_op.inputs[0].name)
        return list(in_perm), int(exported_op.attributes['axis'])
    finally:
        info.reset()


def test_lpnorm_after_conv2d_matches_exported_nhwc_inner_reduce():
    """CB-01 regression: S3 Conv2d -> LpNorm(axis=1, p=1, int16) runs InnerReduce in NHWC on device."""
    # Shape (1, 4, 3, 5), axis=1, p=1, int16 on S3 (tile-shared shift), x_scale=1.0, y_scale=2^-4:
    # - Pixel (0, 0) has L1 = 1 -> tiny shift; pixel (0, 1) has [16384]*4 -> L1 = 65536 (ds >= 16).
    # - Under NCHW InnerKeep (inner_stride=15), pixel (0, 1) shares an 8-lane s16 tile with (0, 0)
    #   and gets zeroed to [0, 0, 0, 0] on S3.
    # - After AxisTransformPattern exports NHWC with axis=3, device runs InnerReduce (inner_stride=1),
    #   so pixel (0, 1) produces code [4, 4, 4, 4] (value [0.25]*4).
    x_scale = 1.0
    y_scale = 2.0**-4
    x = torch.zeros(1, 4, 3, 5, dtype=torch.float32)
    x[0, 0, 0, 0] = 1.0
    x[0, :, 0, 1] = 16384.0

    graph, lp_qop = _build_conv_lpnorm_graph(
        x_shape=(1, 4, 3, 5),
        axis=1,
        p=1,
        platform=TargetPlatform.ESPDL_S3_INT16,
        quantizer_cls=EspdlS3Int16Quantizer,
        x_scale=x_scale,
        y_scale=y_scale,
    )

    exported_perm, exported_axis = _actual_exported_layout(graph, 'lpnorm')
    assert exported_perm == [0, 2, 3, 1]
    assert exported_axis == 3
    assert infer_var_export_perm(lp_qop.inputs[0]) == [0, 2, 3, 1]
    assert infer_graph_export_perms(graph)['conv_out'] == [0, 2, 3, 1]

    # Reference on the exact NHWC tensor & axis that esp-dl executes on device.
    expected_nhwc = _ref_lpnorm_quant(
        x.permute(exported_perm),
        p=1,
        axis=exported_axis,
        bits=16,
        x_scale=x_scale,
        y_scale=y_scale,
        rounding=RoundingPolicy.ROUND_HALF_UP,
        min_shift=0,
        tile_shared_shift=True,
    )
    expected_nchw = expected_nhwc.permute(get_inverse_transpose(exported_perm)).contiguous()
    # Sanity check that S3 NCHW InnerKeep really differs on pixel (0, 1).
    wrong_nchw = _ref_lpnorm_quant(
        x,
        p=1,
        axis=1,
        bits=16,
        x_scale=x_scale,
        y_scale=y_scale,
        rounding=RoundingPolicy.ROUND_HALF_UP,
        min_shift=0,
        tile_shared_shift=True,
    )
    assert torch.equal(wrong_nchw[0, :, 0, 1], torch.zeros(4))
    assert torch.equal(expected_nchw[0, :, 0, 1], torch.full((4,), 4.0 * y_scale))

    # 1) Full TorchExecutor path (calibration / eval / export_test_values=True).
    executor = TorchExecutor(graph=graph, device='cpu')
    [got_exec] = executor.forward(inputs=[x])
    assert torch.equal(got_exec, expected_nchw)
    assert torch.equal(got_exec.permute(exported_perm), expected_nhwc)

    # 2) Direct op forward without TorchBackendContext (uses infer_var_export_perm).
    got_direct = LpNormalization_forward(lp_qop, [x])
    assert torch.equal(got_direct, expected_nchw)

    # 3) STE backward still preserves NHWC emulated forward and smooth F.normalize grad.
    x_grad = x.clone().requires_grad_(True)
    y_ste = LpNormalization_forward(lp_qop, [x_grad])
    assert torch.equal(y_ste.detach(), expected_nchw)
    y_ste.sum().backward()
    x_ref = x.clone().requires_grad_(True)
    F.normalize(x_ref, p=1, dim=1).sum().backward()
    assert torch.allclose(x_grad.grad, x_ref.grad)


@pytest.mark.parametrize('axis', [0, 1, 2, 3])
@pytest.mark.parametrize('p', [1, 2])
def test_lpnorm_after_conv2d_all_axes_match_exported_nhwc_kernel(axis, p):
    """Verify every axis (including axis=3 -> NHWC InnerKeep dev_axis=2) matches exported layout."""
    x_scale = 1.0
    y_scale = 2.0**-7
    gen = torch.Generator().manual_seed(777 + axis * 10 + p)
    x = (torch.randn(1, 4, 3, 5, generator=gen) * 30.0).round().clamp(-120, 120)
    # Create high dynamic range across lanes to expose any InnerReduce vs InnerKeep mismatch.
    x[0, 0, 0, 0] = 1.0
    x[0, :, 0, 1] = 120.0
    x[0, 1, :, :] = 120.0

    graph, lp_qop = _build_conv_lpnorm_graph(
        x_shape=(1, 4, 3, 5),
        axis=axis,
        p=p,
        platform=TargetPlatform.ESPDL_INT8,
        quantizer_cls=EspdlQuantizer,
        x_scale=x_scale,
        y_scale=y_scale,
    )
    exported_perm, exported_axis = _actual_exported_layout(graph, 'lpnorm')
    expected_nhwc = _ref_lpnorm_quant(
        x.permute(exported_perm),
        p=p,
        axis=exported_axis,
        bits=8,
        x_scale=x_scale,
        y_scale=y_scale,
        rounding=RoundingPolicy.ROUND_HALF_EVEN,
        min_shift=0,
        tile_shared_shift=False,
    )
    expected_nchw = expected_nhwc.permute(get_inverse_transpose(exported_perm)).contiguous()

    executor = TorchExecutor(graph=graph, device='cpu')
    [got_exec] = executor.forward(inputs=[x])
    assert torch.equal(got_exec, expected_nchw)
    assert torch.equal(LpNormalization_forward(lp_qop, [x]), expected_nchw)


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_lpnorm_after_conv1d_all_axes_match_exported_nwc_kernel(axis):
    x_scale = 1.0
    y_scale = 2.0**-7
    x = torch.zeros(1, 4, 6, dtype=torch.float32)
    x[0, 0, 0] = 1.0
    x[0, :, 1] = 120.0
    x[0, 2, :] = 60.0

    graph, lp_qop = _build_conv_lpnorm_graph(
        x_shape=(1, 4, 6),
        axis=axis,
        p=1,
        platform=TargetPlatform.ESPDL_S3_INT8,
        quantizer_cls=EspdlS3Quantizer,
        x_scale=x_scale,
        y_scale=y_scale,
        kernel_1d=True,
    )
    exported_perm, exported_axis = _actual_exported_layout(graph, 'lpnorm')
    assert exported_perm == [0, 2, 1]
    expected_nwc = _ref_lpnorm_quant(
        x.permute(exported_perm),
        p=1,
        axis=exported_axis,
        bits=8,
        x_scale=x_scale,
        y_scale=y_scale,
        rounding=RoundingPolicy.ROUND_HALF_UP,
        min_shift=8,
        tile_shared_shift=True,
    )
    expected_ncw = expected_nwc.permute(get_inverse_transpose(exported_perm)).contiguous()

    executor = TorchExecutor(graph=graph, device='cpu')
    [got_exec] = executor.forward(inputs=[x])
    assert torch.equal(got_exec, expected_ncw)
    assert torch.equal(LpNormalization_forward(lp_qop, [x]), expected_ncw)


def test_infer_export_perms_matches_reset_graph_layout_across_patterns():
    """Verify read-only perm inference matches reset_graph_layout on Passive/Add/Concat/Slice/Reduce/Reshape."""
    # Graph:
    #   x (1,4,3,5) -> Conv -> Relu -> Add(skip=x) -> Concat(conv_out, x)
    #                                              -> Slice(const axes=[2]) -> Lp1
    #                                              -> Slice(no axes) -> Lp2
    #                                              -> ReduceSum(axes=[2], keepdims=0) -> Lp3
    #                                              -> Reshape(1,4,3,5) -> Lp4
    graph = BaseGraph(name='layout_parity', built_from=NetworkFramework.ONNX)
    x = _create_var(graph, 'x', [1, 4, 3, 5])
    w = graph.create_variable(name='w', value=torch.ones(4, 4, 1, 1), is_parameter=True)
    conv_out = _create_var(graph, 'conv_out', [1, 4, 3, 5])
    relu_out = _create_var(graph, 'relu_out', [1, 4, 3, 5])
    add_out = _create_var(graph, 'add_out', [1, 4, 3, 5])
    cat_out = _create_var(graph, 'cat_out', [1, 8, 3, 5])
    slice_const_out = _create_var(graph, 'slice_const_out', [1, 4, 2, 5])
    slice_noaxes_out = _create_var(graph, 'slice_noaxes_out', [1, 4, 2, 5])
    red_out = _create_var(graph, 'red_out', [1, 4, 5])
    reshape_out = _create_var(graph, 'reshape_out', [1, 4, 3, 5])
    graph.inputs['x'] = x

    graph.create_operation(
        op_type='Conv',
        name='conv',
        inputs=[x, w],
        outputs=[conv_out],
        attributes={'kernel_shape': [1, 1], 'strides': [1, 1], 'pads': [0, 0, 0, 0], 'dilations': [1, 1], 'group': 1},
    )
    graph.create_operation(op_type='Relu', name='relu', inputs=[conv_out], outputs=[relu_out])
    graph.create_operation(op_type='Add', name='add', inputs=[relu_out, x], outputs=[add_out])
    graph.create_operation(
        op_type='Concat', name='concat', inputs=[conv_out, x], outputs=[cat_out], attributes={'axis': 1}
    )

    s_starts = graph.create_variable(name='s_starts', value=torch.tensor([0], dtype=torch.int64), is_parameter=True)
    s_ends = graph.create_variable(name='s_ends', value=torch.tensor([2], dtype=torch.int64), is_parameter=True)
    s_axes = graph.create_variable(name='s_axes', value=torch.tensor([2], dtype=torch.int64), is_parameter=True)
    graph.create_operation(
        op_type='Slice', name='slice_const', inputs=[add_out, s_starts, s_ends, s_axes], outputs=[slice_const_out]
    )

    s2_starts = graph.create_variable(
        name='s2_starts', value=torch.tensor([0, 0, 0, 0], dtype=torch.int64), is_parameter=True
    )
    s2_ends = graph.create_variable(
        name='s2_ends', value=torch.tensor([1, 4, 2, 5], dtype=torch.int64), is_parameter=True
    )
    graph.create_operation(
        op_type='Slice', name='slice_noaxes', inputs=[add_out, s2_starts, s2_ends], outputs=[slice_noaxes_out]
    )

    red_axes = graph.create_variable(name='red_axes', value=torch.tensor([2], dtype=torch.int64), is_parameter=True)
    graph.create_operation(
        op_type='ReduceSum',
        name='reduce',
        inputs=[add_out, red_axes],
        outputs=[red_out],
        attributes={'keepdims': 0},
    )

    r_shape = graph.create_variable(
        name='r_shape', value=torch.tensor([1, 4, 3, 5], dtype=torch.int64), is_parameter=True
    )
    graph.create_operation(op_type='Reshape', name='reshape', inputs=[add_out, r_shape], outputs=[reshape_out])

    for name, v in (
        ('cat_out', cat_out),
        ('slice_const_out', slice_const_out),
        ('slice_noaxes_out', slice_noaxes_out),
        ('red_out', red_out),
        ('reshape_out', reshape_out),
    ):
        graph.outputs[name] = v

    # Confirm read-only: ExporterPatternInfo singleton stays untouched.
    info = ExporterPatternInfo()
    info.reset()
    inferred = infer_graph_export_perms(graph)
    assert info.var_permute == {}
    assert s_axes.value.tolist() == [2]
    assert red_axes.value.tolist() == [2]

    # Run real reset_graph_layout on a copy and verify exact parity for every activation variable.
    copy = graph.copy()
    try:
        reset_graph_layout(copy)
        expected_vars = [
            'x',
            'conv_out',
            'relu_out',
            'add_out',
            'cat_out',
            'slice_const_out',
            'slice_noaxes_out',
            'red_out',
            'reshape_out',
        ]
        for vname in expected_vars:
            actual = info.get_var_permute(vname)
            assert inferred[vname] == actual, (vname, inferred[vname], actual)
            if vname != 'x':
                assert infer_var_export_perm(graph.variables[vname]) == actual, vname
    finally:
        info.reset()

    assert inferred['add_out'] == [0, 2, 3, 1]
    assert inferred['cat_out'] == [0, 2, 3, 1]
    assert inferred['slice_const_out'] == [0, 2, 3, 1]
    assert inferred['slice_noaxes_out'] == [0, 1, 2, 3]
    assert inferred['red_out'] == [0, 2, 1]
    assert inferred['reshape_out'] == [0, 1, 2, 3]


@pytest.mark.parametrize('conv_first', [True, False])
def test_lpnorm_graph_input_fanout_matches_reset_graph_layout_order(conv_first):
    """When graph input x fans out to Conv and LpNorm, TorchExecutor follows reset_graph_layout order."""
    x_scale = 1.0
    y_scale = 2.0**-4
    x = torch.zeros(1, 4, 3, 5, dtype=torch.float32)
    x[0, 0, 0, 0] = 1.0
    x[0, :, 0, 1] = 16384.0

    graph = BaseGraph(name=f'fanout_{conv_first}', built_from=NetworkFramework.ONNX)
    xv = _create_var(graph, 'x', [1, 4, 3, 5])
    w = graph.create_variable(name='w', value=torch.eye(4).reshape(4, 4, 1, 1), is_parameter=True)
    conv_out = _create_var(graph, 'conv_out', [1, 4, 3, 5])
    lp_out = _create_var(graph, 'lp_out', [1, 4, 3, 5])
    graph.inputs['x'] = xv
    graph.outputs['conv_out'] = conv_out
    graph.outputs['lp_out'] = lp_out

    def _add_conv():
        op = graph.create_operation(
            op_type='Conv',
            name='conv',
            platform=TargetPlatform.ESPDL_S3_INT16,
            inputs=[xv, w],
            outputs=[conv_out],
            attributes={
                'kernel_shape': [1, 1],
                'strides': [1, 1],
                'pads': [0, 0, 0, 0],
                'dilations': [1, 1],
                'group': 1,
            },
        )
        _wrap_quantable(graph, op, TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, (x_scale, 1.0, x_scale))

    def _add_lp():
        op = graph.create_operation(
            op_type='LpNormalization',
            name='lpnorm',
            platform=TargetPlatform.ESPDL_S3_INT16,
            inputs=[xv],
            outputs=[lp_out],
            attributes={'axis': 1, 'p': 1},
        )
        _wrap_quantable(graph, op, TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, (x_scale, y_scale))

    if conv_first:
        _add_conv()
        _add_lp()
    else:
        _add_lp()
        _add_conv()

    exported_perm, exported_axis = _actual_exported_layout(graph, 'lpnorm')
    expected_dev = _ref_lpnorm_quant(
        x.permute(exported_perm),
        p=1,
        axis=exported_axis,
        bits=16,
        x_scale=x_scale,
        y_scale=y_scale,
        rounding=RoundingPolicy.ROUND_HALF_UP,
        min_shift=0,
        tile_shared_shift=True,
    )
    expected_nchw = expected_dev.permute(get_inverse_transpose(exported_perm)).contiguous()

    executor = TorchExecutor(graph=graph, device='cpu')
    _, got_lp = executor.forward(inputs=[x], output_names=['conv_out', 'lp_out'])
    assert torch.equal(got_lp, expected_nchw)
    if conv_first:
        assert exported_perm == [0, 2, 3, 1] and exported_axis == 3
        assert torch.equal(got_lp[0, :, 0, 1], torch.full((4,), 4.0 * y_scale))
    else:
        assert exported_perm == [0, 1, 2, 3] and exported_axis == 1
        assert torch.equal(got_lp[0, :, 0, 1], torch.zeros(4))


@pytest.mark.parametrize(
    'platform,quantizer_cls,bits,rounding',
    [
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_S3_INT16, EspdlS3Int16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT8, EspdlCQuantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_C_INT16, EspdlCInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_UP),
    ],
)
def test_layernorm_and_rmsnorm_small_and_negative_s_total(platform, quantizer_cls, bits, rounding):
    """B-04 regression: cover both 0 <= s_total < s1_min (e_w - e_y >= 12) and s_total < 0 (sparse rows)."""
    n = 32
    # Case 1: 0 <= s_total < s1_min (e_w = 0, e_y = -13 for int16 / e_w = 0, e_y = -12 for int8)
    e_x = -12 if bits == 16 else -5
    e_y = -13 if bits == 16 else -12
    x_scale, w_scale, y_scale = 2.0**e_x, 1.0, 2.0**e_y
    x = torch.arange(-16, 16, dtype=torch.float32).reshape(1, n) * (200.0 * x_scale if bits == 16 else 4.0 * x_scale)
    w = torch.ones(n, dtype=torch.float32)

    op_ln = _quantized_layernorm_emul(platform, quantizer_cls, (1, n), (x_scale, w_scale, y_scale), has_bias=False)
    got_ln = LayerNorm_forward(op_ln, [x, w])
    ref_ln = _ref_layernorm_scheme_b(x, w, None, 1e-5, bits, x_scale, w_scale, None, y_scale, rounding)
    assert torch.equal(got_ln, ref_ln)
    # Must match true float32 LayerNorm scale (not halved by clamping s1 back to s1_min).
    qmax_c1 = (1 << (bits - 1)) - 1
    qmin_c1 = -(1 << (bits - 1))
    fp_ln = F.layer_norm(x, (n,), weight=w, eps=1e-5).clamp(qmin_c1 * y_scale, qmax_c1 * y_scale)
    assert (got_ln - fp_ln).abs().max().item() <= 2.0 * y_scale

    op_rms = _quantized_rmsnorm(
        platform, quantizer_cls, x_shape=(1, n), scale_shape=(n,), scales=(x_scale, w_scale, y_scale)
    )
    got_rms = RMSNormalization_forward(op_rms, [x, w])
    ref_rms = _ref_rmsnorm_quant(x, w, 1e-5, -1, bits, x_scale, w_scale, y_scale, rounding)
    assert torch.equal(got_rms, ref_rms)

    # Case 2: s_total < 0 (ultra-low-variance sparse row with large e_w - e_y = 14)
    n_sp = 64
    e_x_sp = -10 if bits == 16 else -8
    e_w_sp = 0 if bits == 16 else 6
    e_y_sp = -14 if bits == 16 else -8
    xs, ws, ys = 2.0**e_x_sp, 2.0**e_w_sp, 2.0**e_y_sp
    x_sp = torch.zeros(1, n_sp, dtype=torch.float32)
    x_sp[0, 0] = xs
    x_sp[0, 1] = -xs
    w_sp = torch.full((n_sp,), ws, dtype=torch.float32)
    b_sp = torch.tensor([((i % 7) - 3) * ys for i in range(n_sp)], dtype=torch.float32)

    for has_bias in (False, True):
        scales_ln = (xs, ws, ys, ys) if has_bias else (xs, ws, ys)
        op_ln_sp = _quantized_layernorm_emul(
            platform, quantizer_cls, (1, n_sp), scales_ln, has_bias=has_bias, eps=1e-12
        )
        got_sp = LayerNorm_forward(op_ln_sp, [x_sp, w_sp, b_sp] if has_bias else [x_sp, w_sp])
        ref_sp = _ref_layernorm_scheme_b(
            x_sp, w_sp, b_sp if has_bias else None, 1e-12, bits, xs, ws, ys if has_bias else None, ys, rounding
        )
        assert torch.equal(got_sp, ref_sp)
        # Non-zero spikes saturate to qmax / qmin; zero lanes stay 0 (or exact b_sp[i] with bias).
        qmax = (1 << (bits - 1)) - 1
        qmin = -(1 << (bits - 1))
        assert got_sp[0, 0].item() == pytest.approx(qmax * ys)
        assert got_sp[0, 1].item() == pytest.approx(qmin * ys)
        if has_bias:
            assert torch.equal(got_sp[0, 2:], b_sp[2:])
        else:
            assert torch.equal(got_sp[0, 2:], torch.zeros(n_sp - 2))

    op_rms_sp = _quantized_rmsnorm(
        platform, quantizer_cls, x_shape=(1, n_sp), scale_shape=(n_sp,), eps=1e-12, scales=(xs, ws, ys)
    )
    got_rms_sp = RMSNormalization_forward(op_rms_sp, [x_sp, w_sp])
    ref_rms_sp = _ref_rmsnorm_quant(x_sp, w_sp, 1e-12, -1, bits, xs, ws, ys, rounding)
    assert torch.equal(got_rms_sp, ref_rms_sp)
    assert got_rms_sp[0, 0].item() == pytest.approx(((1 << (bits - 1)) - 1) * ys)
    assert got_rms_sp[0, 1].item() == pytest.approx(-(1 << (bits - 1)) * ys)


def test_rmsnorm_f32w_eps0_zero_row_returns_zero_without_nan():
    """X-02 regression: f32w emulator maps 0 * inf = NaN to 0, matching dl::tool::round_and_saturate."""
    for platform, quantizer_cls in (
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer),
    ):
        op = _quantized_rmsnorm(
            platform,
            quantizer_cls,
            x_shape=(2, 4),
            scale_shape=(4,),
            eps=0.0,
            scales=(0.125, 0.125, 0.125),
            fp32_scale=True,
        )
        x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 0.5, -0.5]], dtype=torch.float32)
        w = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
        got = RMSNormalization_forward(op, [x, w])
        assert not torch.isnan(got).any()
        assert torch.equal(got[0], torch.zeros(4))


def test_rmsnorm_internal_visibility_scale_routes_to_f32w_and_initial_stays_float():
    """O-04 regression: ACTIVATED+INTERNAL scale matches export's f32w path; INITIAL stays uncalibrated."""
    op = _quantized_rmsnorm(
        TargetPlatform.ESPDL_INT8,
        EspdlQuantizer,
        x_shape=(1, 4),
        scale_shape=(4,),
        eps=1e-5,
        scales=(0.125, 1.0, 0.0625),
    )
    op.input_quant_config[1].visibility = QuantizationVisibility.INTERNAL

    quant = _rmsnorm_quantization(op)
    assert quant is not None and quant[2] is None  # routed to f32w (w_scale is None)

    x = torch.tensor([[-1.0, 0.5, 0.25, -0.75]], dtype=torch.float32)
    w = torch.tensor([1.05, 1.05, 1.05, 1.05], dtype=torch.float32)
    got_internal = RMSNormalization_forward(op, [x, w])

    op_fp32 = _quantized_rmsnorm(
        TargetPlatform.ESPDL_INT8,
        EspdlQuantizer,
        x_shape=(1, 4),
        scale_shape=(4,),
        eps=1e-5,
        scales=(0.125, 1.0, 0.0625),
        fp32_scale=True,
    )
    got_fp32 = RMSNormalization_forward(op_fp32, [x, w])
    assert torch.equal(got_internal, got_fp32)

    # Uncalibrated INITIAL (default visibility) must still return None and keep float reference.
    op_init = _quantized_rmsnorm(
        TargetPlatform.ESPDL_INT8,
        EspdlQuantizer,
        x_shape=(1, 4),
        scale_shape=(4,),
        eps=1e-5,
        scales=(0.125, 1.0, 0.0625),
    )
    op_init.input_quant_config[1].state = QuantizationStates.INITIAL
    assert _rmsnorm_quantization(op_init) is None


def test_lpnorm_layout_infer_matches_export_with_constant_op_weight():
    """O-03 regression: infer_graph_export_perms folds Constant ops like EspdlExporter.prepare_graph."""
    graph = BaseGraph(name='constant_conv_lpnorm_fanout', built_from=NetworkFramework.ONNX)
    xv = _create_var(graph, 'x', [1, 4, 3, 5])
    w_var = _create_var(graph, 'conv_w', [4, 4, 1, 1])
    conv_out = _create_var(graph, 'conv_out', [1, 4, 3, 5])
    lp_out = _create_var(graph, 'lp_out', [1, 4, 3, 5])
    graph.inputs['x'] = xv
    graph.outputs['conv_out'] = conv_out
    graph.outputs['lp_out'] = lp_out

    # Weight comes from a Constant op placed before Conv, while LpNorm is created after Conv.
    # Naive graph.topological_sort() visits LpNorm (0 upstream) before Conv (1 upstream: Constant);
    # EspdlExporter folds Constant into a parameter first, so Conv runs before LpNorm and sets NHWC.
    graph.create_operation(
        op_type='Constant',
        name='const_w',
        platform=TargetPlatform.FP32,
        inputs=[],
        outputs=[w_var],
        attributes={'value': torch.ones(4, 4, 1, 1)},
    )
    graph.create_operation(
        op_type='Conv',
        name='conv0',
        platform=TargetPlatform.ESPDL_INT16,
        inputs=[xv, w_var],
        outputs=[conv_out],
        attributes={'kernel_shape': [1, 1], 'strides': [1, 1], 'pads': [0, 0, 0, 0], 'dilations': [1, 1], 'group': 1},
    )
    graph.create_operation(
        op_type='LpNormalization',
        name='lpnorm',
        platform=TargetPlatform.ESPDL_INT16,
        inputs=[xv],
        outputs=[lp_out],
        attributes={'axis': 1, 'p': 1},
    )

    perms = infer_graph_export_perms(graph)

    # Mirror EspdlExporter.prepare_graph's Constant removal before reset_graph_layout.
    copy = graph.copy()
    for cop in [op for op in copy.operations.values() if op.type == 'Constant']:
        v = cop.outputs[0]
        v._is_parameter = True
        v.value = cop.attributes['value']
        copy.remove_operation(cop, keep_coherence=True)
    exported_perm, exported_axis = _actual_exported_layout(copy, 'lpnorm')

    assert exported_perm == [0, 2, 3, 1] and exported_axis == 3
    assert perms['x'] == exported_perm


def test_rmsnorm_f32w_extreme_exponent_diff_saturates_to_flt_max():
    """O-06 regression: f32w scale_factor matches dl::pow2_f32 (FLT_MAX for e_x - e_y >= 128, not inf)."""
    e_x, e_y = 60, -70  # e_x - e_y = 130 > 127, while scale_x^2 = 2^120 stays finite in fp32
    x_scale = math.ldexp(1.0, e_x)
    y_scale = math.ldexp(1.0, e_y)
    # rms ≈ 6.32 * 2^60, so FLT_MAX / rms ≈ 2^65.3 while inf / rms would overflow to inf.
    x = torch.tensor([[8.0 * x_scale, -8.0 * x_scale, 4.0 * x_scale, -4.0 * x_scale]], dtype=torch.float32)
    w = torch.tensor([math.ldexp(1.0, -65), math.ldexp(2.0, -65), math.ldexp(1.0, -65), math.ldexp(2.0, -65)])
    for platform, quantizer_cls, bits, rounding in (
        (TargetPlatform.ESPDL_INT8, EspdlQuantizer, 8, RoundingPolicy.ROUND_HALF_EVEN),
        (TargetPlatform.ESPDL_S3_INT8, EspdlS3Quantizer, 8, RoundingPolicy.ROUND_HALF_UP),
        (TargetPlatform.ESPDL_INT16, EspdlInt16Quantizer, 16, RoundingPolicy.ROUND_HALF_EVEN),
    ):
        op = _quantized_rmsnorm(
            platform,
            quantizer_cls,
            x_shape=(1, 4),
            scale_shape=(4,),
            eps=1e-5,
            scales=(x_scale, 1.0, y_scale),
            fp32_scale=True,
        )
        got = RMSNormalization_forward(op, [x, w])
        ref = _ref_rmsnorm_quant(x, w, 1e-5, -1, bits, x_scale, None, y_scale, rounding)
        assert torch.isfinite(got).all()
        assert torch.equal(got, ref), platform
        # Verify non-saturated finite codes (inf would have saturated every lane to ±qmax).
        qmax = (1 << (bits - 1)) - 1
        assert (got.abs() < qmax * y_scale).all()


def test_rmsnorm_export_bitwidth_check_uses_raw_scale_config():
    """O-05 / O-08 regression: RMSNorm scale width check mirrors QuantVariableToIntPattern config selection."""
    # Parameter scale: QuantVariableToIntPattern exports using raw cfg, even when dominated by 8-bit cfg.
    op = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, scales=(0.125, 0.125, 0.125))
    scale_cfg = op.input_quant_config[1]
    scale_cfg.num_of_bits = 16
    scale_cfg.dominated_by = op.input_quant_config[0]
    with pytest.raises(ValueError, match='quantized scale to match activation bit width'):
        InsertQuantTypePattern().export(op, BaseGraph(name='unused'))

    # Non-parameter scale (O-08): QuantVariableToIntPattern derives dtype from cfg.dominated_by.
    # Raw 16-bit dominated by 8-bit -> exported as INT8, matching 8-bit output (must pass).
    op_nonparam_ok = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, scales=(0.125, 0.125, 0.125))
    op_nonparam_ok.inputs[1].is_parameter = False
    op_nonparam_ok.input_quant_config[1].num_of_bits = 16
    op_nonparam_ok.input_quant_config[1].dominated_by = op_nonparam_ok.input_quant_config[0]
    InsertQuantTypePattern().export(op_nonparam_ok, BaseGraph(name='unused'))

    # Raw 8-bit dominated by 16-bit -> exported as INT16, mismatching 8-bit output (must reject via shared activation rule).
    op_nonparam_bad = _quantized_rmsnorm(TargetPlatform.ESPDL_INT8, EspdlQuantizer, scales=(0.125, 0.125, 0.125))
    op_nonparam_bad.inputs[1].is_parameter = False
    dom_16 = op_nonparam_bad.input_quant_config[0].copy()
    dom_16.num_of_bits = 16
    op_nonparam_bad.input_quant_config[1].dominated_by = dom_16
    with pytest.raises(ValueError, match='input and output activations to share one bit width'):
        InsertQuantTypePattern().export(op_nonparam_bad, BaseGraph(name='unused'))
