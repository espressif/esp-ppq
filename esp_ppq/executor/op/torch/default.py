import math
import operator
import os
from functools import reduce
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import _VF

from esp_ppq.core import (
    ESPDL_QUANT_PLATFORMS,
    ESPDL_S3_PLATFORMS,
    GRU_FLATTEN_WEIGHT_ATTRIB,
    LSTM_FLATTEN_WEIGHT_ATTRIB,
    DataType,
    QuantizationStates,
    QuantizationVisibility,
    RoundingPolicy,
    TargetPlatform,
    convert_any_to_python_primary_type,
)
from esp_ppq.IR import Operation
from esp_ppq.log import NaiveLogger
from esp_ppq.utils import process_attribute
from esp_ppq.utils.round import ppq_tensor_round

from .base import *
from .espdl_attention import (
    ESPDL_ATTENTION_LAYOUTS,
    _decode_layout,
    _extract_sym_scale,
    compose_causal_into_mask,
    espdl_attention_eligible,
    espdl_attention_forward,
    espdl_attention_head_attrs_ineligible_reason,
)
from .espdl_rotary_embedding import espdl_rotary_embedding_forward

# Reference:
# onnx op: https://github.com/onnx/onnx/blob/master/docs/Operators.md
# torch func: https://pytorch.org/docs/stable/nn.functional.html

logger = NaiveLogger.get_logger('PPQ')


def convert_onnx_pads_to_torch(onnx_pads: List[int], mode: str = None) -> List[int]:
    # Convert padding from onnx format to torch format
    # onnx format: [x1_begin, x2_begin, ... , x1_end, x2_end, ...]
    # torch format [xn_begin, xn_end, ... , x2_begin, x2_end, x1_begin, x1_end]
    if onnx_pads is None:
        return 0
    if isinstance(onnx_pads, int):
        return onnx_pads

    # check pads dimension
    if mode is not None:
        if mode == '1d':
            assert len(onnx_pads) == 2, f'1d Operation needs 2-d padding value, while your padding value is {onnx_pads}'
        elif mode == '2d':
            assert len(onnx_pads) == 4, f'2d Operation needs 4-d padding value, while your padding value is {onnx_pads}'
        elif mode == '3d':
            assert len(onnx_pads) == 6, f'3d Operation needs 6-d padding value, while your padding value is {onnx_pads}'

    middle = len(onnx_pads) // 2
    onnx_pad_begin, onnx_pad_end = onnx_pads[:middle], onnx_pads[middle:]
    onnx_pad_begin, onnx_pad_end = onnx_pad_begin[::-1], onnx_pad_end[::-1]

    torch_pads = []
    for begin, end in zip(onnx_pad_begin, onnx_pad_end):
        torch_pads.extend([begin, end])

    if mode is None:
        return torch_pads
    # check if we can merge torch pads
    if len(torch_pads) == 2:
        p1, p2 = torch_pads
        if p1 == p2:
            torch_pads = [p1]
    if len(torch_pads) == 4:
        p1, p2, p3, p4 = torch_pads
        if p1 == p2 and p3 == p4:
            torch_pads = [p1, p3]
    if len(torch_pads) == 6:
        p1, p2, p3, p4, p5, p6 = torch_pads
        if p1 == p2 and p3 == p4 and p5 == p6:
            torch_pads = [p1, p3, p5]
    return torch_pads


def Abs_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Absolute takes one input data (Tensor) and produces one output data (Tensor)
    where the absolute is, y = abs(x), is applied to the tensor elementwise.

    Inputs
        X (differentiable) : T
            Input tensor

    Outputs
        Y (differentiable) : T
            Output tensor

    Args:
        op (Operation): _description_
        values (List[torch.Tensor]): _description_
        ctx (TorchBackendContext, optional): _description_. Defaults to None.

    Returns:
        torch.Tensor: _description_
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return x.abs()


def _microsoft_attention_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Packed QKV projection followed by multi-head attention (com.microsoft.Attention).

    Attributes
        num_heads : int (required)
            Number of attention heads.
        qkv_hidden_sizes : list of ints
            Hidden size of Q, K and V. Only equal sizes are implemented.
        unidirectional : int (default is 0)
            Only 0 is implemented.

    Inputs (3 - 6)
        input (differentiable) : T
            Input tensor of shape [batch, sequence, input_hidden].
        weight (differentiable) : T
            Packed QKV projection weight.
        bias (differentiable) : T
            Packed QKV projection bias.
        mask_index (optional) : I
            Not implemented.
        past (optional) : T
            Not implemented.
        extra_add (optional, differentiable) : T
            Added to the attention scores before softmax.

    Outputs
        output (differentiable) : T
            Output tensor of shape [batch, sequence, hidden].
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=6)
    num_heads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='num_heads', compulsive=True)
    qkv_hidden_sizes = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='qkv_hidden_sizes', default=None)
    unidirectional = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='unidirectional', default=0)
    if unidirectional != 0:
        raise NotImplementedError('com.microsoft.Attention with unidirectional != 0 is not implemented.')

    input, weight, bias = values[:3]
    mask_index = values[3] if len(values) >= 4 else None
    past = values[4] if len(values) >= 5 else None
    extra_add = values[5] if len(values) >= 6 else None

    if mask_index is not None or past is not None:
        raise NotImplementedError('com.microsoft.Attention with mask_index / past is not implemented.')

    packed_hidden = int(weight.shape[-1]) // 3
    if qkv_hidden_sizes is None:
        HIDDEN_SIZE = packed_hidden
    elif isinstance(qkv_hidden_sizes, (list, tuple)):
        sizes = [int(s) for s in qkv_hidden_sizes]
        if not sizes:
            HIDDEN_SIZE = packed_hidden
        elif len(sizes) != 3 or len(set(sizes)) != 1:
            raise NotImplementedError(
                f'com.microsoft.Attention {op.name}: asymmetric qkv_hidden_sizes {sizes} is not implemented.'
            )
        else:
            HIDDEN_SIZE = sizes[0]
    else:
        size = int(qkv_hidden_sizes)
        HIDDEN_SIZE = size if size > 0 else packed_hidden

    BATCHSIZE = input.shape[0]
    NUM_OF_HEADS = num_heads
    HEAD_SIZE = HIDDEN_SIZE // NUM_OF_HEADS

    qkv = torch.matmul(input, weight) + bias
    q = qkv[:, :, HIDDEN_SIZE * 0 : HIDDEN_SIZE * 1]
    k = qkv[:, :, HIDDEN_SIZE * 1 : HIDDEN_SIZE * 2]
    v = qkv[:, :, HIDDEN_SIZE * 2 : HIDDEN_SIZE * 3]

    q = q.reshape(BATCHSIZE, -1, NUM_OF_HEADS, HEAD_SIZE).permute(0, 2, 1, 3)
    k = k.reshape(BATCHSIZE, -1, NUM_OF_HEADS, HEAD_SIZE).permute(0, 2, 1, 3)
    v = v.reshape(BATCHSIZE, -1, NUM_OF_HEADS, HEAD_SIZE).permute(0, 2, 1, 3)

    scale = HEAD_SIZE**-0.5
    attn_score = q @ k.transpose(-2, -1) * scale
    if extra_add is not None:
        attn_score = attn_score + extra_add
    attn_score = torch.softmax(attn_score, dim=-1)

    feat = (attn_score @ v).transpose(1, 2).reshape(BATCHSIZE, -1, HIDDEN_SIZE)
    return feat


def _onnx23_attention_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Scaled dot-product attention for ai.onnx::Attention (opset 23).

    4-D BHND is [batch, heads, sequence, head_dim]. 4-D BNHD is
    [batch, sequence, heads, head_dim] and is transposed to BHND around SDPA.
    A 3-D input is [batch, sequence, heads * head_dim] in either layout.

    Attributes
        is_causal : int (default is 0)
            When 1, apply an upper-left causal mask (key index j <= query index i)
            before the additive mask.
        kv_num_heads : int (default is 0)
            Number of key and value heads. 0 takes the count from a 4-D shape.
        q_num_heads : int (default is 0)
            Number of query heads. 0 takes the count from a 4-D shape.
        qk_matmul_output_mode : int (default is 0)
            Only 0 (no extra QK output) is implemented.
        scale : float
            Multiplier of QK^T. The default is 1/sqrt(head_dim).
        softcap : float (default is 0.0)
            Only 0 is implemented.

    Inputs (3 - 7)
        Q (differentiable) : T
            Query.
        K (differentiable) : T
            Key.
        V (differentiable) : T
            Value. head_dim must match Q and K.
        attn_mask (optional, differentiable) : T
            Bool mask (True keeps the score) or a float additive mask.
        past_key (optional) : T
            Not implemented.
        past_value (optional) : T
            Not implemented.
        nonpad_kv_seqlen (optional) : T
            Not implemented.

    Outputs
        Y (differentiable) : T
            Same rank as Q.
    """
    import math as _math

    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=7)

    q, k, v = values[0], values[1], values[2]
    attn_mask = values[3] if len(values) >= 4 else None
    past_key = values[4] if len(values) >= 5 else None
    past_value = values[5] if len(values) >= 6 else None
    nonpad_kv_seqlen = values[6] if len(values) >= 7 else None

    if past_key is not None or past_value is not None:
        raise NotImplementedError(
            f'ai.onnx::Attention {op.name}: past_key / past_value (KV cache) '
            'is not supported by esp-ppq. Emit the cache via graph-level '
            'Concat/Slice instead.'
        )
    if nonpad_kv_seqlen is not None:
        raise NotImplementedError(
            f'ai.onnx::Attention {op.name}: nonpad_kv_seqlen external cache is not supported yet.'
        )

    raw_layout = 'BHND'
    if op.attributes and op.attributes.get('layout') is not None:
        raw_layout = op.attributes.get('layout')
    layout = _decode_layout(raw_layout)
    if layout not in ESPDL_ATTENTION_LAYOUTS:
        raise ValueError(
            f'ai.onnx::Attention {op.name}: layout must be one of {sorted(ESPDL_ATTENTION_LAYOUTS)}, got {layout!r}.'
        )

    head_reason = espdl_attention_head_attrs_ineligible_reason(
        op.attributes,
        [tuple(t.shape) for t in (q, k, v)],
        layout,
    )
    if head_reason:
        raise ValueError(f'ai.onnx::Attention {op.name}: {head_reason}')

    q_num_heads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='q_num_heads', default=0)
    kv_num_heads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='kv_num_heads', default=0)
    is_causal = int(GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='is_causal', default=0))
    softcap = float(GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='softcap', default=0.0))
    attr_scale = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='scale', default=None)
    qk_mode = int(GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='qk_matmul_output_mode', default=0))

    if softcap != 0.0:
        raise NotImplementedError(f'ai.onnx::Attention {op.name}: softcap != 0 is not supported yet.')
    if qk_mode != 0:
        raise NotImplementedError(f'ai.onnx::Attention {op.name}: qk_matmul_output_mode != 0 is not supported.')

    def _to_4d(t: torch.Tensor, num_heads: int, name: str) -> torch.Tensor:
        if t.ndim == 4:
            return t
        if t.ndim != 3:
            raise ValueError(f'ai.onnx::Attention {op.name}: {name} must be 3-D or 4-D, got {tuple(t.shape)}')
        if num_heads <= 0:
            raise ValueError(f'ai.onnx::Attention {op.name}: 3-D {name} needs num_heads attribute')
        B, L, hidden = t.shape
        if hidden % num_heads != 0:
            raise ValueError(
                f'ai.onnx::Attention {op.name}: {name} hidden={hidden} not divisible by num_heads={num_heads}'
            )
        head_size = hidden // num_heads
        return t.reshape(B, L, num_heads, head_size).permute(0, 2, 1, 3).contiguous()

    def _bhnd(t: torch.Tensor) -> torch.Tensor:
        if layout == 'BNHD' and t.ndim == 4:
            return t.transpose(1, 2).contiguous()
        return t

    q, k, v = _bhnd(q), _bhnd(k), _bhnd(v)
    q4 = _to_4d(q, q_num_heads, 'Q')
    k4 = _to_4d(k, kv_num_heads, 'K')
    v4 = _to_4d(v, kv_num_heads, 'V')

    h_q, h_kv = int(q4.shape[1]), int(k4.shape[1])
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f'ai.onnx::Attention {op.name}: Hq must be a multiple of Hkv; got Hq={h_q}, Hkv={h_kv}')

    # Reject v_head_size != head_size and Q/K head_dim mismatch here so the
    # error names the op instead of surfacing deep in SDPA.
    head_size = int(q4.shape[-1])
    if int(k4.shape[-1]) != head_size:
        raise ValueError(
            f'ai.onnx::Attention {op.name}: K head_dim ({k4.shape[-1]}) must equal Q head_dim ({head_size}).'
        )
    v_head_size = int(v4.shape[-1])
    if v_head_size != head_size:
        raise NotImplementedError(
            f'ai.onnx::Attention {op.name}: v_head_size={v_head_size} != '
            f'head_size={head_size} is not supported (esp-ppq requires the '
            f'value head_dim to match the query/key head_dim).'
        )

    if h_kv != h_q:  # GQA/MQA head broadcast for a single F.SDPA call
        group = h_q // h_kv
        k4 = k4.repeat_interleave(group, dim=1)
        v4 = v4.repeat_interleave(group, dim=1)

    scale = 1.0 / _math.sqrt(head_size) if attr_scale is None else float(attr_scale)

    if attn_mask is not None and attn_mask.dtype == torch.bool:
        attn_mask = torch.zeros_like(attn_mask, dtype=q4.dtype).masked_fill(~attn_mask, float('-inf'))
    elif attn_mask is not None:
        attn_mask = attn_mask.to(q4.dtype)

    attn_mask, sdpa_causal = compose_causal_into_mask(attn_mask, bool(is_causal), q4, k4)

    out = torch.nn.functional.scaled_dot_product_attention(
        q4,
        k4,
        v4,
        attn_mask=attn_mask,
        dropout_p=0.0,
        is_causal=sdpa_causal,
        scale=scale,
    )

    if q.ndim == 3:  # 3-D in -> 3-D out
        B, Lq, _ = q.shape
        return out.permute(0, 2, 1, 3).reshape(B, Lq, h_q * v_head_size).contiguous()
    if layout == 'BNHD':
        return out.transpose(1, 2).contiguous()
    return out


def Attention_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Dispatch Attention to com.microsoft.Attention, ESP-DL Attention, or ai.onnx::Attention."""
    attrs = op.attributes or {}
    is_msft = 'qkv_hidden_sizes' in attrs or (
        'q_num_heads' not in attrs
        and 'kv_num_heads' not in attrs
        and len(op.inputs) > 1
        and getattr(op.inputs[1], 'is_parameter', False)
        and len(values) > 1
        and values[1] is not None
        and getattr(values[1], 'ndim', None) == 2
    )
    if is_msft:
        return _microsoft_attention_forward(op, values, ctx, **kwargs)
    if espdl_attention_eligible(op, [tuple(v.shape) for v in values[:3]]):
        return espdl_attention_forward(op, values, ctx, **kwargs)
    return _onnx23_attention_forward(op, values, ctx, **kwargs)


def RotaryEmbedding_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Run the ESP-DL RoPE reference or its calibrated P4 integer emulator."""
    return espdl_rotary_embedding_forward(op, values, ctx=ctx, **kwargs)


def Conv_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """The convolution operator consumes an input tensor and a filter, and
    computes the output.

    Attributes
        auto_pad : string (default is NOTSET)
            auto_pad must be either NOTSET, SAME_UPPER, SAME_LOWER or VALID. Where default value is NOTSET,
            which means explicit padding is used.

            SAME_UPPER or SAME_LOWER mean pad the input so that
                `output_shape[i] = ceil(input_shape[i] / strides[i])` for each axis `i`.
            The padding is split between the two sides equally or almost equally
                (depending on whether it is even or odd).
            In case the padding is an odd number,
                the extra padding is added at the end for SAME_UPPER and at the beginning for SAME_LOWER.

        dilations : list of ints
            dilation value along each spatial axis of the filter.
            If not present, the dilation defaults is 1 along each spatial axis.

        group : int (default is 1)
            number of groups input channels and output channels are divided into.

        kernel_shape : list of ints
            The shape of the convolution kernel. If not present, should be inferred from input W.

        pads : list of ints
            Padding for the beginning and ending along each spatial axis,
            it can take any value greater than or equal to 0.

            The value represent the number of pixels added to the beginning and end part of the corresponding axis.
            `pads` format should be as follow [x1_begin, x2_begin...x1_end, x2_end,...],
            where xi_begin the number of pixels added at the beginning of axis `i` and xi_end,
            the number of pixels added at the end of axis `i`.

            This attribute cannot be used simultaneously with auto_pad attribute.
            If not present, the padding defaults to 0 along start and end of each spatial axis.

        strides : list of ints
            Stride along each spatial axis. If not present, the stride defaults is 1 along each spatial axis.

    Inputs (2 - 3)
        X (differentiable) : T
            Input data tensor from previous layer;
            has size (N x C x H x W), where N is the batch size,
            C is the number of channels, and H and W are the height and width.
            Note that this is for the 2D image. Otherwise the size is (N x C x D1 x D2 ... x Dn).

            Optionally, if dimension denotation is in effect,
            the operation expects input data tensor to arrive
                with the dimension denotation of [DATA_BATCH, DATA_CHANNEL, DATA_FEATURE, DATA_FEATURE ...].

        W (differentiable) : T
            The weight tensor that will be used in the convolutions;
            has size (M x C/group x kH x kW), where C is the number of channels,
            and kH and kW are the height and width of the kernel,
            and M is the number of feature maps. For more than 2 dimensions,
            the kernel shape will be (M x C/group x k1 x k2 x ... x kn),
                where (k1 x k2 x ... kn) is the dimension of the kernel.
            Optionally, if dimension denotation is in effect,
                the operation expects the weight tensor to arrive with the dimension
                denotation of [FILTER_OUT_CHANNEL, FILTER_IN_CHANNEL, FILTER_SPATIAL, FILTER_SPATIAL ...].

            Assuming zero based indices for the shape array,
            X.shape[1] == (W.shape[1] * group) == C and W.shape[0] mod G == 0.

            Or in other words FILTER_IN_CHANNEL multiplied by the number of groups should be
            equal to DATA_CHANNEL and the number of feature maps M should be a multiple of the number of groups G.

        B (optional, differentiable) : T
            Optional 1D bias to be added to the convolution, has size of M.

    Outputs
        Y (differentiable) : T
            Output data tensor that contains the result of the convolution.
            The output dimensions are functions of the kernel size, stride size, and pad lengths.

    Args:
        op ([type]): [description]
        input_value ([type]): [description]
        device ([type], optional): [description]. Defaults to None.

    Returns:
        [type]: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    groups = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='group', default=1)
    onnx_pads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='pads', default=0)
    dilation = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='dilations', default=1)
    stride = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='strides', default=1)
    auto_pad = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='auto_pad', default='NOTSET')

    x, w = values[:2]
    b = values[2] if len(values) > 2 else None

    ndim = w.ndim

    # conv - 1d
    if ndim in {2, 3}:
        if auto_pad != 'NOTSET':
            raise NotImplementedError(f'auto_pad must be "NOTSET" with 1-d conv {op.name}')
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='1d')
        if isinstance(torch_pads, list) and len(torch_pads) == 2:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.conv1d(
            input=x, weight=w, bias=b, groups=groups, padding=torch_pads, dilation=dilation, stride=stride
        )

    # conv - 2d
    elif ndim == 4:
        process_attribute(op.attributes, values[0].shape[2:], values[1].shape[2:])
        onnx_pads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='pads', default=0)
        # onnx pads format[top, left, bottom, right] to torch pads format[left, right, top, bottom]
        if isinstance(onnx_pads, list) and len(onnx_pads) == 4:
            p_left, p_right, p_top, p_bottom = onnx_pads[1], onnx_pads[3], onnx_pads[0], onnx_pads[2]
            # torch does not support padding contains 4 value, there is a fix of it.
            if p_left == p_right and p_top == p_bottom:
                onnx_pads = [p_top, p_left]
            else:
                x = F.pad(x, pad=[p_left, p_right, p_top, p_bottom])
                onnx_pads = 0

        output = F.conv2d(input=x, weight=w, bias=b, groups=groups, padding=onnx_pads, dilation=dilation, stride=stride)

    # conv - 3d
    elif ndim == 5:
        if auto_pad != 'NOTSET':
            raise NotImplementedError(f'auto_pad must be "NOTSET" with 3-d conv {op.name}')
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='3d')
        if isinstance(torch_pads, list) and len(torch_pads) == 6:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.conv3d(
            input=x, weight=w, bias=b, groups=groups, padding=torch_pads, dilation=dilation, stride=stride
        )

    else:
        raise ValueError(f'Operation {op.name} is invalid, {ndim}-d input is not supported.')
    return output


def ConvTranspose_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """The convolution transpose operator consumes an input tensor and a
    filter, and computes the output.

    If the pads parameter is provided the shape of the output is calculated via the following equation:

        output_shape[i] = stride[i] * (input_size[i] - 1) + output_padding[i] + ((kernel_shape[i] - 1) * dilations[i] + 1) - pads[start_i] - pads[end_i]
        output_shape can also be explicitly specified in which case pads values are
            auto generated using these equations:

    total_padding[i] = stride[i] * (input_size[i] - 1) + output_padding[i] + ((kernel_shape[i] - 1) * dilations[i] + 1) - output_shape[i]

    If (auto_pads == SAME_UPPER):
        pads[start_i] = total_padding[i]/2;
        pads[end_i] = total_padding[i] - (total_padding[i]/2)
    Else:
        pads[start_i] = total_padding[i] - (total_padding[i]/2);
        pads[end_i] = (total_padding[i]/2).

    Attributes
        auto_pad : string (default is NOTSET)
        auto_pad must be either NOTSET, SAME_UPPER, SAME_LOWER or VALID. Where default value is NOTSET,
            which means explicit padding is used. SAME_UPPER or SAME_LOWER mean pad the input so that
            `output_shape[i] = input_shape[i] * strides[i]` for each axis `i`.
        The padding is split between the two sides equally or almost equally
            (depending on whether it is even or odd).
        In case the padding is an odd number,
            the extra padding is added at the end for SAME_UPPER and at the beginning for SAME_LOWER.

        dilations : list of ints
        dilation value along each spatial axis of the filter.
            If not present, the dilation defaults to 1 along each spatial axis.

        group : int (default is 1)
        number of groups input channels and output channels are divided into.

        kernel_shape : list of ints
        The shape of the convolution kernel. If not present, should be inferred from input W.

        output_padding : list of ints
        Additional elements added to the side with higher coordinate indices in the output.
            Each padding value in "output_padding" must be less than the corresponding stride/dilation dimension.
            By default, this attribute is a zero vector.
        Note that this attribute doesn't directly affect the computed output values.
            It only controls the selection of the computed values,
            so changing this attribute only adds or removes output elements.
        If "output_shape" is explicitly provided,
            "output_padding" does not contribute additional size to "output_shape"
            but participates in the computation of the needed padding amount.
            This is also called adjs or adjustment in some frameworks.

        output_shape : list of ints
        The shape of the output can be explicitly set which will cause pads values to be auto generated.
        If output_shape is specified pads values are ignored. See doc for details for equations to generate pads

        pads : list of ints
        Padding for the beginning and ending along each spatial axis,
            it can take any value greater than or equal to 0.
        The value represent the number of pixels added to the beginning and end part of the corresponding axis.
        `pads` format should be as follow [x1_begin, x2_begin...x1_end, x2_end,...],
            where xi_begin the number of pixels added at the beginning of axis `i` and xi_end,
            the number of pixels added at the end of axis `i`.
        This attribute cannot be used simultaneously with auto_pad attribute.
        If not present, the padding defaults to 0 along start and end of each spatial axis.

        strides : list of ints
        Stride along each spatial axis. If not present, the stride defaults to 1 along each spatial axis.

    Inputs (2 - 3)
        X (differentiable) : T
        Input data tensor from previous layer; has size (N x C x H x W),
            where N is the batch size, C is the number of channels, and H and W are the height and width.
            Note that this is for the 2D image. Otherwise the size is (N x C x D1 x D2 ... x Dn)

        W (differentiable) : T
        The weight tensor that will be used in the convolutions; has size (C x M/group x kH x kW),
        where C is the number of channels, and kH and kW are the height and width of the kernel,
            and M is the number of feature maps.
        For more than 2 dimensions, the weight shape will be (C x M/group x k1 x k2 x ... x kn),
            where (k1 x k2 x ... x kn) is the dimension of the kernel.
        The number of channels in the output should be equal to
            W.shape[1] * group (assuming zero based indices of the shape array)

        B (optional, differentiable) : T
        Optional 1D bias to be added to the convolution, has size of M.

    Outputs
        Y (differentiable) : T
        Output data tensor that contains the result of the convolution.
        The output dimensions are functions of the kernel size, stride size, pad lengths and group count.
        The number of channels in the output should be equal to
            W.shape[1] * group (assuming zero based indices of the shape array)

    Type Constraints
        T : tensor(float16), tensor(float), tensor(double)
        Constrain input and output types to float tensors.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    process_attribute(op.attributes, values[0].shape[2:], values[1].shape[2:], 'ConvTranspose')
    groups = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='group', default=1)
    onnx_pads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='pads', default=0)
    dilation = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='dilations', default=1)
    stride = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='strides', default=1)
    output_padding = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='output_padding', default=0)

    x, w = values[:2]
    b = values[2] if len(values) > 2 else None
    ndim = x.ndim

    # 2d conv transpose
    if ndim == 4:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='2d')
        if isinstance(torch_pads, list) and len(torch_pads) == 2:
            output = F.conv_transpose2d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=torch_pads,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )
        else:
            output = F.conv_transpose2d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=0,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )

            p1, p2, p3, p4 = torch_pads
            _, _, h, w = output.shape
            output = output[:, :, 0 + p1 : h - p2, 0 + p3 : w - p4]

    # 1d conv transpose
    elif ndim in {2, 3}:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='1d')
        if isinstance(torch_pads, list) and len(torch_pads) == 1:
            output = F.conv_transpose1d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=torch_pads,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )
        else:
            output = F.conv_transpose1d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=0,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )

            p1, p2 = torch_pads
            _, _, h = output.shape
            output = output[:, :, 0 + p1 : h - p2]

    # 3d conv transpose
    elif ndim == 5:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='3d')
        if isinstance(torch_pads, list) and len(torch_pads) == 3:
            output = F.conv_transpose3d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=torch_pads,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )
        else:
            output = F.conv_transpose3d(
                input=x,
                weight=w,
                bias=b,
                groups=groups,
                padding=0,
                dilation=dilation,
                stride=stride,
                output_padding=output_padding,
            )

            p1, p2, p3, p4, p5, p6 = torch_pads
            _, _, d, h, w = output.shape
            output = output[:, :, 0 + p1 : d - p2, 0 + p3 : h - p4, 0 + p5 : w - p6]
    else:
        raise ValueError(f'Operation {op.name} is invalid, {ndim}-d input is not supported.')
    return output


def MaxPool2d_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    process_attribute(op.attributes, values[0].shape[2:])

    [x] = values
    onnx_pads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='pads', default=0)
    dilation = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='dilations', default=1)
    stride = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='strides', default=None)
    ceil_mode = bool(GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='ceil_mode', default=False))
    if op.type == 'GlobalMaxPool':
        kernel_size = x.size()[2:]
    else:
        kernel_size = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='kernel_shape', compulsive=True)

    ndim = x.ndim
    # pool - 3d
    if ndim == 5:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='3d')
        if isinstance(torch_pads, list) and len(torch_pads) != 3:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.max_pool3d(
            x, kernel_size=kernel_size, padding=torch_pads, dilation=dilation, stride=stride, ceil_mode=ceil_mode
        )

    elif ndim == 4:
        # onnx pads format[top, left, bottom, right] to torch pads format[left, right, top, bottom]
        if isinstance(onnx_pads, list) and len(onnx_pads) == 4:
            p_left, p_right, p_top, p_bottom = onnx_pads[1], onnx_pads[3], onnx_pads[0], onnx_pads[2]
            # torch does not support padding contains 4 value, there is a fix of it.
            if p_left == p_right and p_top == p_bottom:
                onnx_pads = [p_top, p_left]
            else:
                x = F.pad(x, pad=convert_onnx_pads_to_torch(onnx_pads), value=float("-inf"))
                onnx_pads = 0

        output = F.max_pool2d(
            x, kernel_size=kernel_size, padding=onnx_pads, dilation=dilation, stride=stride, ceil_mode=ceil_mode
        )

    elif ndim in {2, 3}:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='1d')
        if isinstance(torch_pads, list) and len(torch_pads) != 1:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.max_pool1d(
            x, kernel_size=kernel_size, padding=torch_pads, dilation=dilation, stride=stride, ceil_mode=ceil_mode
        )
    else:
        raise ValueError(f'Operation {op.name} is invalid, {ndim}-d input is not supported.')
    return output


def BatchNormalization_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=5, max_num_of_input=5)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_data, weight, bias, running_mean, running_var = values

    # Default momentum in pytorch is 0.1 while onnx is 0.9, caffe is 0.999
    op_attr = {'eps': op.attributes.get('epsilon', 1e-05), 'momentum': 1 - op.attributes.get('momentum', 0.9)}
    output = F.batch_norm(input_data, running_mean, running_var, weight=weight, bias=bias, **op_attr)
    return output


def Mul_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Performs element-wise binary multiplication (with Numpy-style
    broadcasting support).

    This operator supports multidirectional (i.e., Numpy-style) broadcasting; for more details please check the doc.

    (Opset 14 change): Extend supported types to include uint8, int8, uint16, and int16.

    Inputs
        A (differentiable) : T
            First operand.

        B (differentiable) : T
            Second operand.

    Outputs
        C (differentiable) : T
            Result, has same element type as two inputs

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    multiplicand, multiplier = values
    return multiplicand * multiplier


def MultiHeadAttention_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Multi-head attention with separate Q, K, V and output projections.

    The simplified form (fewer than 11 inputs) is not implemented. embed_dim
    and num_heads are required, and embed_dim must be divisible by num_heads.

    Attributes
        embed_dim : int (required)
            Total embedding size.
        num_heads : int (required)
            Number of attention heads.

    Inputs (11)
        query (differentiable) : T
            Query.
        key (differentiable) : T
            Key.
        value (differentiable) : T
            Value.
        q_weight, q_bias, k_weight, k_bias, v_weight, v_bias : T
            Per-projection weight and bias.
        out_weight, out_bias : T
            Output projection weight and bias.

    Outputs
        output (differentiable) : T
            Attention output.
    """
    if len(values) != 11:
        raise NotImplementedError('Not implement simplified MultiHeadAttention')

    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    q_in, k_in, v_in, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b = values
    embed_dim = op.attributes.get('embed_dim')
    num_heads = op.attributes.get('num_heads')

    if embed_dim is None or num_heads is None:
        raise ValueError('Cannot fetch embed_dim or num_heads')

    # setup parameters
    batch_size = q_in.shape[0]
    head_dim = embed_dim // num_heads
    scale = head_dim**-0.5

    xq = F.linear(q_in, q_w, q_b)
    xk = F.linear(k_in, k_w, k_b)
    xv = F.linear(v_in, v_w, v_b)

    B, N, _ = xq.shape

    q = xq.reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)
    k = xk.reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)
    v = xv.reshape(B, N, num_heads, head_dim).permute(0, 2, 1, 3)

    energy = (q @ k.transpose(-2, -1)) * scale
    attn = energy.softmax(dim=-1)

    feat = (attn @ v).transpose(1, 2).reshape(batch_size, -1, embed_dim)
    out = F.linear(feat, o_w, o_b)

    return out


def Add_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Performs element-wise binary addition (with Numpy-style broadcasting
    support).

    This operator supports multidirectional (i.e., Numpy-style) broadcasting;
        for more details please check the doc.

    (Opset 14 change): Extend supported types to include uint8, int8, uint16, and int16.

    Inputs
        A (differentiable) : T
            First operand.
        B (differentiable) : T
            Second operand.

    Outputs
        C (differentiable) : T
            Result, has same element type as two inputs

    Args:
        op (Operation): [description]
        input_values (list): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    a, b = values
    return a + b


def And_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    a, b = values
    return a & b


def Or_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    a, b = values
    return a | b


def Xor_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    a, b = values
    return a ^ b


def Eltwise_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    if op.type == 'Add':
        assert len(values) == 2
        output = torch.add(*values).float()
    elif op.type == 'Sub':
        assert len(values) == 2
        output = torch.sub(*values).float()
    elif op.type == 'Mul':
        assert len(values) == 2
        output = torch.mul(*values).float()
    elif op.type == 'Div':
        assert len(values) == 2
        version = torch.__version__
        if version < '1.5.0' or version >= '1.7.0':
            if values[0].dtype in [torch.int32, torch.int64] and values[1].dtype in [torch.int32, torch.int64]:
                if values[0].dtype == torch.int64 or values[1].dtype[1] == torch.int64:
                    output = torch.floor_divide(*values).long()
                else:
                    output = torch.floor_divide(*values).int()
            else:
                output = torch.div(*values)
        else:
            if values[0].dtype in [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]:
                output = torch.floor_divide(*values).int()
            else:
                output = torch.div(*values)
    elif op.type == 'Max':
        output = values[0]
        for v in values[1:]:
            output = torch.maximum(output, v)
    elif op.type == 'Min':
        output = values[0]
        for v in values[1:]:
            output = torch.minimum(output, v)
    else:
        logger.warning('Not Eltwise op, return input as output')
        output = values
    return output


# TODO: shape might contain 0, needs better solution
def Reshape_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Reshape the input tensor similar to numpy.reshape. First input is the
    data tensor, second input is a shape tensor which specifies the output
    shape. It outputs the reshaped tensor.

    At most one dimension of the new shape can be -1.
    In this case, the value is inferred from the size of the tensor and the remaining dimensions.
    A dimension could also be 0, in which case the actual dimension value is unchanged (i.e. taken from the input tensor).
    If 'allowzero' is set, and the new shape includes 0,
        the dimension will be set explicitly to zero (i.e. not taken from input tensor)

    Attributes
        allowzero : int (default is 0)
        (Optional) By default, when any value in the 'shape' input is equal to zero
            the corresponding dimension value is copied from the input tensor dynamically.

        allowzero=1 indicates that if any value in the 'shape' input is set to zero,
            the zero value is honored, similar to NumPy.
    Inputs
        data (differentiable) : T
            An input tensor.

        shape (non-differentiable) : tensor(int64)
            Specified shape for output.

    Outputs
        reshaped (differentiable) : T
            Reshaped data.

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    data, shape = values
    shape = shape.cpu()

    # Avoid the element 0 in the shape that comes with onnx, such as [0,-1]
    shape = [shape[i] if shape[i] != 0 else data.shape[i] for i in range(len(shape))]

    # If the element in shape is a tensor, convert it to a value, for example,
    # convert [1, tensor(-1)] to [1, -1]
    shape = [shape[i].item() if hasattr(shape[i], 'item') else shape[i] for i in range(len(shape))]
    return data.reshape(shape)


def AveragePool_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    process_attribute(op.attributes, values[0].shape[2:])

    [x] = values
    onnx_pads = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='pads', default=0)
    stride = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='strides', default=None)
    ceil_mode = bool(GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='ceil_mode', default=False))
    if op.type == 'GlobalAveragePool':
        kernel_size = x.size()[2:]
    else:
        kernel_size = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='kernel_shape', compulsive=True)

    ndim = x.ndim
    # pool 1d
    if ndim == 3:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='1d')
        if isinstance(torch_pads, list) and len(torch_pads) != 1:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.avg_pool1d(x, kernel_size=kernel_size, padding=torch_pads, stride=stride, ceil_mode=ceil_mode)
        return output
    # pool 2d
    if ndim == 4:
        # onnx pads format[top, left, bottom, right] to torch pads format[left, right, top, bottom]
        if isinstance(onnx_pads, list) and len(onnx_pads) == 4:
            p_left, p_right, p_top, p_bottom = onnx_pads[1], onnx_pads[3], onnx_pads[0], onnx_pads[2]
            # torch does not support padding contains 4 value, there is a fix of it.
            if p_left == p_right and p_top == p_bottom:
                onnx_pads = [p_top, p_left]
            else:
                x = F.pad(x, pad=[p_left, p_right, p_top, p_bottom])
                onnx_pads = 0

        output = F.avg_pool2d(x, kernel_size=kernel_size, padding=onnx_pads, stride=stride, ceil_mode=ceil_mode)
        return output
    # pool 3d
    elif ndim == 5:
        torch_pads = convert_onnx_pads_to_torch(onnx_pads=onnx_pads, mode='3d')
        if isinstance(torch_pads, list) and len(torch_pads) != 3:
            x = F.pad(x, torch_pads)
            torch_pads = 0
        output = F.avg_pool3d(x, kernel_size=kernel_size, padding=torch_pads, stride=stride, ceil_mode=ceil_mode)
        return output
    else:
        raise ValueError(f'Operation {op.name} is invalid, {ndim}-d input is not supported.')

    return output


def AdaptiveAvgPool2d_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    input_value, output_size = values
    output = F.adaptive_avg_pool2d(input_value, output_size)
    return output


def ArgMax_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    [input_value] = values
    dim = op.attributes.get('axis', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    output = torch.argmax(input_value, dim=dim, keepdim=keepdim)
    return output


def Transpose_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Transpose the input tensor similar to numpy.transpose. For example, when
    perm=(1, 0, 2), given an input tensor of shape (1, 2, 3), the output shape
    will be (2, 1, 3).

    Attributes
        perm : list of ints
            A list of integers. By default, reverse the dimensions,
            otherwise permute the axes according to the values given.

    Inputs
        data (differentiable) : T
            An input tensor.

    Outputs
        transposed (differentiable) : T
            Transposed output.

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    perm = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='perm', compulsive=True)
    [data] = values
    output = data.permute(perm)
    return output


def Concat_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Concatenate a list of tensors into a single tensor. All input tensors
    must have the same shape, except for the dimension size of the axis to
    concatenate on.

    Attributes
        axis : int (required)
            Which axis to concat on.
            A negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(inputs)..

    Inputs (1 - ∞)
        inputs (variadic, differentiable) : T
            List of tensors for concatenation

    Outputs
        concat_result (differentiable) : T
            Concatenated tensor

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
        ctx (TorchBackendContext, optional): [description]. Defaults to None.

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1)
    axis = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axis', compulsive=True)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    # zero-dimensional tensor cannot be concatenated
    # must extend 1 dimension for concat.
    concat_view = []
    for value in values:
        if value.ndim == 0:
            value = value.unsqueeze(0)
        concat_view.append(value)

    return torch.cat(concat_view, axis=axis)


def Constant_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """A constant tensor. Exactly one of the two attributes, either value or
    sparse_value, must be specified.

    Version
    This version of the operator has been available since version 11 of the default ONNX operator set.

    Attributes
        sparse_value : sparse_tensor
            The value for the elements of the output tensor in sparse format.

        value : tensor
            The value for the elements of the output tensor.
    Inputs

    Outputs
        output : T
            Output tensor containing the same value of the provided tensor.

    Args:
        op (Operation): [description]
        input_values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=0, max_num_of_input=0)
    return op.attributes['value']


def Tile_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Constructs a tensor by tiling a given tensor. This is the same as
    function tile in Numpy, but no broadcast.

    For example A = [[1, 2], [3, 4]], B = [1, 2], tile(A, B) = [[1, 2, 1, 2], [3, 4, 3, 4]]

    Version
        This version of the operator has been available since version 6 of the default ONNX operator set.

    Inputs
        input : T
            Input tensor of any shape.

        repeats : T1
            1D int64 tensor of the same length as input's dimension number,
            includes numbers of repeated copies along input's dimensions.

    Outputs
        output : T
            Output tensor of the same dimension and type as tensor input.
            output_dim[i] = input_dim[i] * repeats[i]

    Args:
        op (Operation): [description]
        input_values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input, repeats = values
    # the repeats parameter is a 1D tensor in onnx,
    # the tiles parameter is a scalar in caffe

    # caffe op attributes
    axis = op.attributes.get('axis', None)
    tiles = op.attributes.get('tiles', None)

    if axis is not None:
        repeats = [1 for _ in range(input.ndim)]
        repeats[axis] = tiles
    else:
        repeats = convert_any_to_python_primary_type(values[-1])
        if not isinstance(repeats, list):
            repeats = [repeats]
    assert input.ndim == len(repeats)
    output = input.repeat(tuple(repeats))
    return output


def Squeeze_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Remove single-dimensional entries from the shape of a tensor. Takes an
    input axes with a list of axes to squeeze. If axes is not provided, all the
    single dimensions will be removed from the shape. If an axis is selected
    with shape entry not equal to one, an error is raised.

    Inputs (1 - 2)
        data (differentiable) : T
        Tensors with at least max(dims) dimensions.

        axes (optional, non-differentiable) : tensor(int64)
        List of integers indicating the dimensions to squeeze.
        Negative value means counting dimensions from the back. Accepted range is [-r, r-1] where r = rank(data).

    Outputs
        squeezed (differentiable) : T
        Reshaped tensor with same data as input.

    Args:
        op (Operation): [description]
        input_values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    # we acquire axes in different ways according to opset
    # only opset=11 or opset=13 supported
    if op.opset.onnx_opset_version() >= 13:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        squeezing_tensor = values[0]
        axes = [axis for axis in range(squeezing_tensor.ndim) if squeezing_tensor.shape[axis] == 1]

        if len(values) > 1:
            axes = values[1]
            axes = axes.tolist()
    else:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
        [squeezing_tensor], axes = (
            values,
            GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axes', compulsive=False, default=None),
        )

    # common part
    if axes is None:
        axes = []
        shape = squeezing_tensor.shape
        for dim, s in enumerate(shape):
            if s == 1:
                axes.append(dim)
    if isinstance(axes, list):
        for squeezing_dim in sorted(axes, reverse=True):
            squeezing_tensor = torch.squeeze(squeezing_tensor, squeezing_dim)
    elif isinstance(axes, int):
        squeezing_tensor = torch.squeeze(squeezing_tensor, axes)
    else:
        raise TypeError(
            f'Parameter axes of operation {op.name} misunderstood, '
            f'expect int value of list of int, while {type(axes)} was given.'
        )
    return squeezing_tensor


def Unsqueeze_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Insert single-dimensional entries to the shape of an input tensor
    (data).

    Takes one required argument axes - which contains a list of dimension indices and
        this operator will insert a dimension of value 1 into the corresponding
        index of the output tensor (expanded).

    For example: Given an input tensor (data) of shape [3, 4, 5],
        then Unsqueeze(data, axes=[0, 4]) outputs a tensor (expanded)
        containing same data as data but with shape [1, 3, 4, 5, 1].

    The attribute axes should not contain any duplicate entries.
    It is an error if it contains duplicates.

    The rank of the output tensor (output_rank) is the rank of the input tensor (data)
        plus the number of values in axes.

    Each value in axes should be within the (inclusive) range [-output_rank , output_rank - 1].
    The order of values in axes does not matter and can come in any order.

    Attributes
        axes : list of ints (required)
            List of integers indicating the dimensions to be inserted.
            Negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(expanded).

    Inputs
        data : T
            Original tensor

    Outputs
        expanded : T
            Reshaped tensor with same data as input.

    Args:
        op (Operation): [description]
        input_values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    if op.opset.onnx_opset_version() >= 13:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
        unsqueezing_tensor, axes = values
        axes = axes.tolist()
    else:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
        [unsqueezing_tensor] = values
        axes = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axes', compulsive=True)

    if isinstance(axes, list):
        for squeezing_dim in sorted(axes):
            unsqueezing_tensor = torch.unsqueeze(unsqueezing_tensor, squeezing_dim)
    elif isinstance(axes, int):
        unsqueezing_tensor = torch.unsqueeze(unsqueezing_tensor, axes)
    else:
        raise TypeError(
            f'Parameter axes of operation {op.name} misunderstood, '
            f'expect int value of list of int, while {type(axes)} was given.'
        )
    return unsqueezing_tensor


def Gather_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Given data tensor of rank r >= 1, and indices tensor of rank q,
    gather entries of the axis dimension of data (by default outer-most one as axis=0) indexed by indices,
    and concatenates them in an output tensor of rank q + (r - 1).

    axis = 0 :

    Let k = indices[i_{0}, ..., i_{q-1}]
        Then output[i_{0}, ..., i_{q-1}, j_{0}, ..., j_{r-2}] = input[k , j_{0}, ..., j_{r-2}]

        data = [
            [1.0, 1.2],
            [2.3, 3.4],
            [4.5, 5.7],
        ]
        indices = [
            [0, 1],
            [1, 2],
        ]
        output = [
            [
                [1.0, 1.2],
                [2.3, 3.4],
            ],
            [
                [2.3, 3.4],
                [4.5, 5.7],
            ],
        ]

    axis = 1 :

    Let k = indices[i_{0}, ..., i_{q-1}]
        Then output[j_{0}, i_{0}, ..., i_{q-1}, j_{1}, ..., j_{r-2}] = input[j_{0}, k, j_{1}, ..., j_{r-2}]

        data = [
            [1.0, 1.2, 1.9],
            [2.3, 3.4, 3.9],
            [4.5, 5.7, 5.9],
        ]
        indices = [
            [0, 2],
        ]
        axis = 1,
        output = [
                [[1.0, 1.9]],
                [[2.3, 3.9]],
                [[4.5, 5.9]],
        ]

    Version
        This version of the operator has been available since version 13 of the default ONNX operator set.

        Other versions of this operator: 1, 11

    Attributes
        axis : int (default is 0)
            Which axis to gather on. Negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(data).

    Inputs
        data (differentiable) : T
            Tensor of rank r >= 1.

        indices (non-differentiable) : Tind
            Tensor of int32/int64 indices, of any rank q. All index values are expected to be
            within bounds [-s, s-1] along axis of size s.

            It is an error if any of the index values are out of bounds.

    Outputs
        output (differentiable) : T
            Tensor of rank q + (r - 1).
    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_data, indices = values

    indices = indices.long()
    axis = op.attributes.get('axis', 0)
    if op.type == 'Gather':
        array_idx = [indices if axis == i else slice(dim) for i, dim in enumerate(input_data.shape)]
        output = input_data[array_idx]
    elif op.type == 'GatherElements':
        output = torch.gather(input_data, axis, indices)
    else:
        logger.warning('Not Gather op, return input as output')
        output = values
    return output


def GatherND_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    # y[i_1, ..., i_b, j_1, ..., j_n, k_1, ..., k_m] =
    #        x[i_1, ...,i_b, *idx[i_1, ..., i_b, j_1, ...,j_n, :], k_1,...,k_m]
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_data, indices = values

    batch_dims = op.attributes.get('batch_dims', 0)
    data_rank = len(input_data.shape)
    assert indices.shape[-1] <= data_rank

    num_i = batch_dims
    # num_j = len(indices.shape) - num_i - 1
    num_k = len(input_data.shape) - num_i - indices.shape[-1]
    num_idx = indices.shape[-1]

    shape_i = indices.shape[:num_i]
    shape_j = indices.shape[num_i:-1]
    shape_k = input_data.shape[num_i + num_idx :]
    shape_idx = input_data.shape[num_i : num_i + num_idx]

    # indices reshape
    reshaped_indices = indices.reshape(*shape_i, -1, num_idx)  # shape [i_1, ..., i_b, J, 1]
    # indices tensordot, expand the last dim in indices
    strides = torch.tensor(
        [reduce(operator.mul, shape_idx[i + 1 :], 1) for i in range(num_idx)],
        device=input_data.device,
        dtype=torch.float,
    )
    merged_indices = torch.tensordot(reshaped_indices.float(), strides, 1)  # shape [i_1, ..., i_b, J]

    # indices expand
    expanded_indices = (
        merged_indices.reshape(*merged_indices.shape, *([1] * num_k)).expand(*merged_indices.shape, *shape_k).long()
    )

    # reshape input
    reshaped_input = input_data.reshape(*shape_i, -1, *shape_k)
    output = reshaped_input.gather(batch_dims, expanded_indices)

    # reshaped output
    reshaped_output = output.reshape(*shape_i, *shape_j, *shape_k)
    return reshaped_output


def Gelu_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [input_value] = values
    return F.gelu(input_value)


def Greater_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_a, input_b = values
    if input_a.dim() >= input_b.dim() or input_a.shape > input_b.shape:
        output = torch.gt(input_a, input_b)
    else:
        output = torch.lt(input_b, input_a)
    return output


def GreaterOrEqual_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_a, input_b = values
    if input_a.dim() >= input_b.dim() or input_a.shape > input_b.shape:
        output = torch.ge(input_a, input_b)
    else:
        output = torch.le(input_b, input_a)
    return output


def Less_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_a, input_b = values
    if input_a.dim() >= input_b.dim() or input_a.shape > input_b.shape:
        output = torch.lt(input_a, input_b)
    else:
        output = torch.gt(input_b, input_a)
    return output


def LessOrEqual_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_a, input_b = values
    if input_a.dim() >= input_b.dim() or input_a.shape > input_b.shape:
        output = torch.le(input_a, input_b)
    else:
        output = torch.ge(input_b, input_a)
    return output


def Cast_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    [input_value] = values
    new_data_type = DataType.to_torch(op.attributes['to'])
    output = input_value.to(dtype=new_data_type)
    return output


def ConstantOfShape_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Generate a tensor with given value and shape.

    Attributes
    value : tensor
    (Optional) The value of the output elements.Should be a one-element tensor.
        If not specified, it defaults to a tensor of value 0 and datatype float32

    Inputs
        input : T1
            1D tensor. The shape of the expected output tensor.
            If empty tensor is given, the output would be a scalar. All values must be >= 0.

    Outputs
        output : T2
        Output tensor of shape specified by 'input'.If attribute 'value' is specified,
            the value and datatype of the output tensor is taken from 'value'. If attribute 'value' is not specified,
            the value in the output defaults to 0, and the datatype defaults to float32.

    Args:
        op (Operation): [description]
        input_values (List[torch.Tensor]): [description]

    Returns:
        torch.Tensor: [description]
    """
    value = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='value', compulsive=False, default=0.0)
    [shape], fill_value = values, convert_any_to_python_primary_type(value)
    output = torch.Tensor().new_full(size=shape.tolist(), fill_value=fill_value)
    if isinstance(fill_value, int):
        output = output.long()
    elif isinstance(fill_value, float):
        output = output.float()
    else:
        raise TypeError(f'Can not parse value type{type(value)}.')
    return output.to(ctx.executing_device)


def UnaryEltwise_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    [input_value] = values
    if op.type == 'Exp':
        output = torch.exp(input_value)
    elif op.type == 'Sigmoid':
        output = torch.sigmoid(input_value)
    elif op.type == 'Relu':
        output = F.relu(input_value)
    else:
        logger.warning('Not UnaryEltwise op, return input as output')
        output = input_value
    return output


def NonZero_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    [input_value] = values
    output = torch.nonzero(input_value, as_tuple=True)
    output = torch.stack(output)
    return output


def Clip_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Clip with torch.clamp.

    Parsed graphs already store min and max as inputs. The passive parameter
    pass puts those inputs on the same scale as the data input, and the
    executor fake-quants them before this call. A graph that still carries
    min and max as attributes clamps those attributes directly.
    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    if len(values) == 1:
        values.append(op.attributes.get('min', float('-inf')))
        values.append(op.attributes.get('max', float('+inf')))
    return torch.clamp(*values)


def Slice_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Produces a slice of the input tensor along multiple axes. Similar to
    numpy: https://docs.scipy.org/doc/numpy/reference/arrays.indexing.html
    Slices uses starts, ends, axes and steps inputs to specify the start and
    end dimension and step for each axis in the list of axes,

    it uses this information to slice the input data tensor.
    If a negative value is passed for any of the start or end indices,
        it represents number of elements before the end of that dimension.

    If the value passed to start or end is larger than the n (the number of elements in this dimension),
        it represents n. For slicing to the end of a dimension with unknown size,
        it is recommended to pass in INT_MAX when sclicing forward and 'INT_MIN' when slicing backward.

    If a negative value is passed for step, it represents slicing backward.
    However step value cannot be 0. If axes are omitted, they are set to [0, ..., ndim-1].

    If steps are omitted, they are set to [1, ..., 1] of length len(starts)

    Example 1: data = [ [1, 2, 3, 4], [5, 6, 7, 8], ] axes = [0, 1] starts = [1, 0] ends = [2, 3] steps = [1, 2] result = [ [5, 7], ]
    Example 2: data = [ [1, 2, 3, 4], [5, 6, 7, 8], ] starts = [0, 1] ends = [-1, 1000] result = [ [2, 3, 4], ]

    Inputs (3 - 5)
        data : T
            Tensor of data to extract slices from.

        starts : Tind
            1-D tensor of starting indices of corresponding axis in `axes`

        ends : Tind
            1-D tensor of ending indices (exclusive) of corresponding axis in `axes`

        axes (optional) : Tind
            1-D tensor of axes that `starts` and `ends` apply to.
            Negative value means counting dimensions from the back. Accepted range is [-r, r-1] where r = rank(data).

        steps (optional) : Tind
            1-D tensor of slice step of corresponding axis in `axes`.
            Negative value means slicing backward. 'steps' cannot be 0. Defaults to 1.

    Outputs
        output : T
            Sliced data tensor.

    Args:
        op ([type]): [description]
        input_value ([type]): [description]
        device ([type], optional): [description]. Defaults to None.

    Returns:
        [type]: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=5)
    data, starts, ends = values[:3]
    axes = values[3] if len(values) > 3 else torch.tensor([idx for idx, _ in enumerate(starts.tolist())])
    steps = values[4] if len(values) > 4 else torch.ones_like(starts)
    if axes is not None:
        axes = axes.tolist()
    starts, ends, steps = starts.tolist(), ends.tolist(), steps.tolist()

    slices, flip_dims = {}, []
    for start, end, axis, step in zip(starts, ends, axes, steps):
        if step < 0:
            flip_dims.append(axis)
            start, end, step = -start - 1, -end - 1, -step
        slices[axis] = slice(int(start), int(end), int(step))

    pos_axes_slices = list(slices.get(a, slice(None, None)) for a in range(max(axes) + 1))
    neg_axes_slices = list(slices.get(a, slice(None, None)) for a in range(min(axes), 0))
    if neg_axes_slices:
        neg_axes_slices = [Ellipsis] + neg_axes_slices

    if flip_dims:
        data = torch.flip(data, dims=flip_dims)
    if pos_axes_slices:
        data = data[tuple(pos_axes_slices)]
    if neg_axes_slices:
        data = data[tuple(neg_axes_slices)]
    return data


def Interp_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    input_data = values[0]
    mode = op.attributes.get('mode', 'nearest')
    # onnx resize 'linear' model include N-linear interpolate for N-D tensor
    linear_mode_map = {1: 'linear', 2: 'bilinear', 3: 'trilinear'}

    # Caffe Interp preprocess
    # caffe resize by shrink_factor/zoom_factor
    input_shape = input_data.shape
    align_corners = False if not op.attributes.get('align_corners') else True
    zoom_factor = op.attributes.get('zoom_factor', 1)
    shrink_factor = op.attributes.get('shrink_factor', 1)
    pad_beg = op.attributes.get('pad_beg', 0)
    pad_end = op.attributes.get('pad_end', 0)

    height_in_eff = input_shape[-2] + pad_beg + pad_end
    width_in_eff = input_shape[-1] + pad_beg + pad_end
    height_out = height_in_eff
    width_out = width_in_eff
    if zoom_factor != 1:
        height_out = height_in_eff + (height_in_eff - 1) * (zoom_factor - 1)
        width_out = width_in_eff + (width_in_eff - 1) * (zoom_factor - 1)
    if shrink_factor != 1:
        height_out = (height_in_eff - 1) // shrink_factor + 1
        width_out = (width_in_eff - 1) // shrink_factor + 1
    if bool(op.attributes.get('height', None)):
        height_out = op.attributes.get('height')
        width_out = op.attributes.get('width')
    # PPL3 use second input define the shape
    if len(values) == 2:
        height_out, width_out = values[1].shape[-2:]

    sizes = list(input_shape[:2]) + [height_out, width_out]
    # the sizes in onnx is 4-D while in pytorch is 2-D
    # check the dim.0 & dim.1 is equal, then remain dim.2 and dim.3
    scales = None
    assert sizes[:2] == list(input_data.shape[:2])
    sizes = sizes[2:]
    mode = linear_mode_map[len(sizes)] if mode == 'linear' else mode

    output = F.interpolate(input_data, sizes, scales, mode, align_corners)
    return output


def Resize_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    value = values[0]
    # Not used roi
    # roi  = input_value[1] if len(input_value) > 1 else None
    # PATCH 20240131
    # IF RESIZE HAS ONLY 2 INPUT, THEN MARK SECOND INPUT AS SCALES
    if len(values) == 3:
        scale_factor = values[-1].cpu()
    elif len(values) == 4:
        if values[2] is not None:
            scale_factor = values[2].cpu()
    else:
        raise Exception("Resize Operator is Excepted to have at least 3 inputs.")
    size = values[-1].cpu().tolist() if (len(values) == 4 and values[-1] != None) else None

    mode = op.attributes.get('mode', 'nearest')
    if mode == 'cubic':
        mode = 'bicubic'
    # onnx resize 'linear' model include N-linear interpolate for N-D tensor
    linear_mode_map = {1: 'linear', 2: 'bilinear', 3: 'trilinear'}

    # If 'size' is specified, then set scales to empty data (zero shape) in this operator's input list.
    if size is None or len(size) == 0:
        size = None
        if scale_factor.numel() == 1:
            scale_factor = scale_factor.item()
        else:
            scale_factor = scale_factor.tolist()
            if len(scale_factor) == 2:
                # 大家相安无事，和平共处
                pass
            elif len(scale_factor) == 4 or len(scale_factor) == 3:
                if scale_factor[:2] != [1, 1]:
                    raise NotImplementedError(
                        'Can not resize your image with current op, '
                        'cause 4-dimension or 3-dimension resize is not implemented with pytorch.'
                    )
                scale_factor = scale_factor[2:]
            else:
                raise NotImplementedError(
                    'Can not resize your image with current op, '
                    f'cause {len(scale_factor)}-dimension resize is not implemented with pytorch.'
                )
    else:
        # the sizes in onnx is 4-D while in pytorch is 2-D
        # check the dim.0 & dim.1 is equal, then remain dim.2 and dim.3
        scale_factor = None
        assert size[:2] == list(value.shape[:2])
        size = size[2:]
        mode = linear_mode_map[len(size)] if mode == 'linear' else mode

        if mode == 'cubic':
            logger.warning('Only support bicubic now')
            assert len(size[2:]) == 2
            mode = 'bicubic'

    # PATCH 2022.04.22
    # ONNX DO NOT HAVE BILINEAR MODE, FOR 4D INPUT, WE OVERRIDE MODE TO BILINEAR
    if len(value.shape) == 4 and mode == 'linear':
        mode = 'bilinear'

    trans_mode = op.attributes.get('coordinate_transformation_mode', 'half_pixel')
    if trans_mode == 'align_corners':
        output = F.interpolate(value, size, scale_factor, mode, align_corners=True)
    else:
        output = F.interpolate(value, size, scale_factor, mode)
    return output


def ReverseSequence_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    Using Gather to implement ReverseSequence
    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_data, sequence_lens = values

    batch_axis = op.attributes.get('batch_axis', 1)
    time_axis = op.attributes.get('time_axis', 0)

    # 获取输入张量的形状
    input_shape = list(input_data.size())
    seq_len = input_shape[time_axis]

    # 调整张量的维度顺序，使得 batch_axis 是第一个维度，time_axis 是第二个维度
    # 例如，对于输入形状 (a, b, c, d)，若 batch_axis=1，time_axis=0，则调整为 (b, a, c, d)
    perm = list(range(len(input_shape)))
    perm[0], perm[batch_axis] = perm[batch_axis], perm[0]
    perm[1], perm[time_axis] = perm[time_axis], perm[1]
    input_permuted = input_data.permute(perm).contiguous()

    # 生成时间步张量
    t = torch.arange(seq_len).to(input_permuted.device)
    t = t.view(1, seq_len)  # 形状为 (1, seq_len)

    # 扩展 sequence_lens 为 (batch_size, 1)
    seq_lens = sequence_lens.view(-1, 1)

    # 生成反转索引
    reverse_index = seq_lens - 1 - t  # 形状为 (batch_size, seq_len)

    # 生成最终的索引
    range_t = torch.arange(seq_len).view(1, -1).to(input_permuted.device)
    indices = torch.where(range_t < seq_lens, reverse_index, range_t)

    # 调整 indices 的形状以匹配 input_permuted 的形状
    indices_expanded = indices.view(-1, seq_len, *([1] * (len(input_shape) - 2)))
    indices_expanded = indices_expanded.expand(-1, -1, *input_permuted.shape[2:])

    # 使用 torch.gather 收集元素
    output_permuted = torch.gather(input_permuted, dim=1, index=indices_expanded.long())

    # 调整输出张量的维度顺序回原始顺序
    inv_perm = list(range(len(input_shape)))
    inv_perm[0], inv_perm[perm[0]] = perm[0], inv_perm[0]
    inv_perm[1], inv_perm[perm[1]] = perm[1], inv_perm[1]
    output = output_permuted.permute(inv_perm)

    return output


def _NMS_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Filter out boxes that have high intersection-over-union (IOU) overlap
    with previously selected boxes. Bounding boxes with score less than
    score_threshold are removed. Bounding box format is indicated by attribute
    center_point_box.

    Note that this algorithm is agnostic to where the origin is in the coordinate system and
    more generally is invariant to orthogonal transformations and translations of the coordinate system;

    thus translating or reflections of the coordinate system result in the same boxes being selected by the algorithm.
    The selected_indices output is a set of integers indexing into the input collection of
        bounding boxes representing the selected boxes.
    The bounding box coordinates corresponding to the selected indices
        can then be obtained using the Gather or GatherND operation.

    Attributes
        center_point_box : int (default is 0)
        Integer indicate the format of the box data.
        The default is 0. 0 - the box data is supplied as [y1, x1, y2, x2] where (y1, x1) and (y2, x2)
            are the coordinates of any diagonal pair of box corners and the coordinates can be provided as normalized
            (i.e., lying in the interval [0, 1]) or absolute.
            Mostly used for TF models. 1 - the box data is supplied as
                [x_center, y_center, width, height]. Mostly used for Pytorch models.

    Inputs (2 - 5)
        boxes : tensor(float)
        An input tensor with shape [num_batches, spatial_dimension, 4].
        The single box data format is indicated by center_point_box.

        scores : tensor(float)
        An input tensor with shape [num_batches, num_classes, spatial_dimension]

        max_output_boxes_per_class (optional) : tensor(int64)
        Integer representing the maximum number of boxes to be selected per batch per class.
        It is a scalar. Default to 0, which means no output.

        iou_threshold (optional) : tensor(float)
        Float representing the threshold for deciding whether boxes overlap too much with respect to IOU.
            It is scalar. Value range [0, 1]. Default to 0.

        score_threshold (optional) : tensor(float)
        Float representing the threshold for deciding when to remove boxes based on score. It is a scalar.

    Outputs
        selected_indices : tensor(int64)
        selected indices from the boxes tensor. [num_selected_indices, 3],
            the selected index format is [batch_index, class_index, box_index].

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
    """
    import mmcv.ops

    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    boxes, scores = values[:2]
    max_output_boxes_per_class = values[2].item() if len(values) > 2 else 0
    iou_threshold = values[3].item() if len(values) > 3 else 0
    score_threshold = values[4].item() if len(values) > 4 else 0
    center_point_box = op.attributes.get('center_point_box', 0)

    batch, num_classes = boxes.shape[0], scores.shape[1]
    output = []
    for i in range(batch):
        sub_boxes = boxes[i]
        sub_scores = scores[i]
        if center_point_box:
            sub_boxes = torch.stack(
                (
                    sub_boxes[:, 0] - sub_boxes[:, 2] / 2,
                    sub_boxes[:, 1] - sub_boxes[:, 3] / 2,
                    sub_boxes[:, 0] + sub_boxes[:, 2] / 2,
                    sub_boxes[:, 1] + sub_boxes[:, 3] / 2,
                ),
                dim=1,
            )
        for j in range(num_classes):
            # If Given retinanet has 39w2k boxes, GPU run out of memory, move to cpu
            # sub_boxes.cpu(), sub_scores[j].cpu(), sub_scores[j][keep].cpu()
            # output.append(keep.to(device)) move back to gpu

            # In mmcv.ops.nms, boxes should given in the order of (x_min, y_min, x_max, y_max)
            """# Strange speed, Revert back to original implementation.

            # May lead to error if boxes are not in the order given above

            sorted_boxes = torch.tensor([[min(item[0], item[2]), min(item[1], item[3]), max(item[0], item[2]),
                                          max(item[1], item[3])] for item in sub_boxes], device=device)
            keep = mmcv.ops.nms(sorted_boxes, sub_scores[j].contiguous(), iou_threshold)[1]
            """
            keep = mmcv.ops.nms(sub_boxes, sub_scores[j].contiguous(), iou_threshold)[1]
            # keep = nms(sub_boxes, sub_scores[j], iou_threshold)[1]
            keep = keep[sub_scores[j][keep] > score_threshold]  # TODO: check GT or GE
            keep = keep[:max_output_boxes_per_class]
            keep = torch.stack((torch.full_like(keep, i), torch.full_like(keep, j), keep), dim=1)
            output.append(keep)
    output = torch.cat(output)
    return output.to('cpu')


def ReduceMax_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                dim = [i for i in range(input_value.dim())]
                output = torch.amax(input_value, dim=dim, keepdim=keepdim)
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.amax(input_value, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if len(input_value) == 0:
        output = input_value
    else:
        if dim is None:
            dim = [i for i in range(input_value.dim())]
        output = torch.amax(input_value, dim=dim, keepdim=keepdim)
    return output


def ReduceMean_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.mean(input_value)
                if keepdim:
                    output = output.reshape([1] * input_value.dim())
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.mean(input_value, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if len(input_value) == 0:
        output = input_value
    else:
        if dim is None:
            #  The default is to reduce over all the dimensions of the input tensor
            output = torch.mean(input_value)
            if keepdim:
                output = output.reshape([1] * input_value.dim())
        else:
            output = torch.mean(input_value, dim=dim, keepdim=keepdim)
    return output


def ReduceMin_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                dim = [i for i in range(input_value.dim())]
                output = torch.amin(input_value, dim=dim, keepdim=keepdim)
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.amin(input_value, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if len(input_value) == 0:
        output = input_value
    else:
        if dim is None:
            dim = [i for i in range(input_value.dim())]
        output = torch.amin(input_value, dim=dim, keepdim=keepdim)
    return output


def ReduceProd_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.prod(input_value)
                if keepdim:
                    output = output.reshape([1] * input_value.dim())
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]

            assert len(dim) == 1, f'Only support int dim, while your len of dim is {len(dim)}'
            output = torch.prod(input_value, dim=dim[0], keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if dim is None:
        #  The default is to reduce over all the dimensions of the input tensor
        output = torch.prod(input_value)
        if keepdim:
            output = output.reshape([1] * input_value.dim())
    else:
        assert len(dim) == 1, f'Only support int dim, while your len of dim is {len(dim)}'
        output = torch.prod(input_value, dim=dim[0], keepdim=keepdim)
    return output


def ReduceSum_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 13:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.sum(input_value)
                if keepdim:
                    output = output.reshape([1] * input_value.dim())
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.sum(input_value, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if dim is None:
        #  The default is to reduce over all the dimensions of the input tensor
        output = torch.sum(input_value)
        if keepdim:
            output = output.reshape([1] * input_value.dim())
    else:
        output = torch.sum(input_value, dim=dim, keepdim=keepdim)
    return output


def ReduceSumSquare_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.sum(torch.square(input_value))
                if keepdim:
                    output = output.reshape([1] * input_value.dim())
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.sum(torch.square(input_value), dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if dim is None:
        #  The default is to reduce over all the dimensions of the input tensor
        output = torch.sum(torch.square(input_value))
        if keepdim:
            output = output.reshape([1] * input_value.dim())
    else:
        output = torch.sum(torch.square(input_value), dim=dim, keepdim=keepdim)
    return output


def ReduceLogSum_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.log(torch.sum(input_value))
                if keepdim:
                    output = output.reshape([1] * input_value.dim())
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.log(torch.sum(input_value, dim=dim, keepdim=keepdim))
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if dim is None:
        #  The default is to reduce over all the dimensions of the input tensor
        output = torch.log(torch.sum(input_value))
        if keepdim:
            output = output.reshape([1] * input_value.dim())
    else:
        output = torch.log(torch.sum(input_value, dim=dim, keepdim=keepdim))
    return output


def ReduceLogSumExp_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.logsumexp(input_value, keepdim=keepdim)
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.logsumexp(input_value, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    if dim is None:
        #  The default is to reduce over all the dimensions of the input tensor
        output = torch.logsumexp(input_value, keepdim=keepdim)
    else:
        output = torch.logsumexp(input_value, dim=dim, keepdim=keepdim)
    return output


def ReduceL1_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.linalg.vector_norm(input_value, ord=1, keepdim=keepdim)
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.linalg.vector_norm(input_value, ord=1, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    output = torch.linalg.vector_norm(input_value, ord=1, dim=dim, keepdim=keepdim)
    return output


def ReduceL2_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 18:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        input_value, dim = values[0], None
        if len(values) > 1:
            dim = values[1]
        keepdim, noop_with_empty_axes = (
            bool(op.attributes.get('keepdims', 1)),
            op.attributes.get('noop_with_empty_axes', 0),
        )

        if dim is None:
            if noop_with_empty_axes:
                return input_value
            else:
                output = torch.linalg.vector_norm(input_value, ord=2, keepdim=keepdim)
                return output
        else:
            dim = dim.tolist()
            if isinstance(dim, int):
                dim = [dim]
            output = torch.linalg.vector_norm(input_value, ord=2, dim=dim, keepdim=keepdim)
            return output

    [input_value] = values
    dim = op.attributes.get('axes', None)
    keepdim = bool(op.attributes.get('keepdims', 1))
    output = torch.linalg.vector_norm(input_value, ord=2, dim=dim, keepdim=keepdim)
    return output


def Shape_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Takes a tensor as input and outputs an 1D int64 tensor containing the
    shape of the input tensor.

    Version
        This version of the operator has been available since version 1 of the default ONNX operator set.

    Inputs
        data : T
        An input tensor.

    Outputs
        shape : T1
        Shape of the input tensor

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
        ctx (TorchBackendContext, optional): [description]. Defaults to None.

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [value] = values
    shape_tensor = torch.Tensor([k for k in value.shape]).long()
    return shape_tensor


def TopK_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Retrieve the top-K largest or smallest elements along a specified axis.
    Given an input tensor of shape [a_1, a_2, ..., a_n, r] and integer argument
    k, return two outputs: -Value tensor of shape [a_1, a_2, ..., a_{axis-1},
    k, a_{axis+1}, ... a_n] which contains the values of the top k elements.

    along the specified axis - Index tensor of shape [a_1, a_2, ...,
    a_{axis-1}, k, a_{axis+1}, ... a_n] which contains the indices of the top k
    elements (original indices from the input tensor).

    If "largest" is 1 (the default value) then the k largest elements are returned.
    If "sorted" is 1 (the default value) then the resulting k elements will be sorted.
    If "sorted" is 0, order of returned 'Values' and 'Indices' are undefined.

    Given two equivalent values, this operator uses the indices along the axis as a tiebreaker.
    That is, the element with the lower index will appear first.

    Attributes
        axis : int (default is -1)
            Dimension on which to do the sort. Negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(input).

        largest : int (default is 1)
            Whether to return the top-K largest or smallest elements.

        sorted : int (default is 1)
            Whether to return the elements in sorted order.

    Inputs (opset 10+)
        X (differentiable) : T
            Tensor of shape [a_1, a_2, ..., a_n, r]

        K (non-differentiable) : tensor(int64)
            A 1-D tensor containing a single positive value corresponding to the number of top elements to retrieve

    Opset 1-9 encode K as the required integer attribute ``k`` and have only X as input.

    Outputs
        Values (differentiable) : T
            Tensor of shape [a_1, a_2, ..., a_{axis-1}, k, a_{axis+1}, ... a_n]
            containing top K values from the input tensor

        Indices (non-differentiable) : I
            Tensor of shape [a_1, a_2, ..., a_{axis-1}, k, a_{axis+1}, ... a_n]
            containing the corresponding input tensor indices for the top K values.

    Args:
        op (Operation): TopK operation.
        values (List[torch.Tensor]): Input tensor(s).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Top-K values and indices.
    """
    version = op.opset.onnx_opset_version()
    if version < 1 or version > 23:
        raise ValueError(f'TopK {op.name} does not support ONNX opset {version}')

    expected_inputs = 1 if version < 10 else 2
    ASSERT_NUM_OF_INPUT(
        op=op,
        values=values,
        min_num_of_input=expected_inputs,
        max_num_of_input=expected_inputs,
    )
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    def read_integer_attribute(name: str, default=None, required: bool = False) -> int:
        value = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute=name, compulsive=required, default=default)
        if isinstance(value, bool):
            raise ValueError(f'TopK {op.name} attribute {name} must be an integer, got {value!r}')
        try:
            return operator.index(value)
        except TypeError as error:
            raise ValueError(f'TopK {op.name} attribute {name} must be an integer, got {value!r}') from error

    axis = read_integer_attribute('axis', default=-1)
    if version < 11:
        if any(name in op.attributes for name in ('largest', 'sorted')):
            raise ValueError(f'TopK {op.name} attributes largest and sorted require ONNX opset 11 or newer')
        largest, sorted_output = 1, 1
    else:
        largest = read_integer_attribute('largest', default=1)
        sorted_output = read_integer_attribute('sorted', default=1)
        if largest not in (0, 1):
            raise ValueError(f'TopK {op.name} attribute largest must be 0 or 1, got {largest}')
        if sorted_output not in (0, 1):
            raise ValueError(f'TopK {op.name} attribute sorted must be 0 or 1, got {sorted_output}')

    x = values[0]
    if x.ndim == 0:
        raise ValueError(f'TopK {op.name} requires an input tensor with rank >= 1')
    if axis < -x.ndim or axis >= x.ndim:
        raise ValueError(f'TopK {op.name} axis {axis} is out of range for rank {x.ndim}')

    if version < 10:
        k = read_integer_attribute('k', required=True)
    else:
        k_tensor = values[1]
        if k_tensor.dtype != torch.int64:
            raise ValueError(f'TopK {op.name} K must have dtype int64, got {k_tensor.dtype}')
        if tuple(k_tensor.shape) != (1,):
            raise ValueError(f'TopK {op.name} K must have shape [1], got {list(k_tensor.shape)}')
        k = int(k_tensor.item())

    axis_size = int(x.size(axis))
    if k <= 0 or k > axis_size:
        raise ValueError(f'TopK k={k} is out of range (0, axis_size={axis_size}]')
    sorted_values, sorted_indices = torch.sort(x, dim=axis, descending=bool(largest), stable=True)
    return (
        sorted_values.narrow(axis, 0, k).contiguous(),
        sorted_indices.narrow(axis, 0, k).to(dtype=torch.int64).contiguous(),
    )


def Expand_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """Broadcast the input tensor following the given shape and the broadcast
    rule.

    The broadcast rule is similar to numpy.array(input) * numpy.ones(shape):
        Dimensions are right alignment;
        Two corresponding dimension must have the same value, or one of them is equal to 1.

    Also, this operator is similar to numpy.broadcast_to(input, shape),
    but the major difference is numpy.broadcast_to() does not allow shape to be smaller than input.size().
    It is possible that the output.shape is not equal to shape,
    when some dimensions in shape is equal to 1, or the shape.ndim < input.shape.ndim.

    Inputs
        input (differentiable) : T
        Input tensor

        shape (non-differentiable) : tensor(int64)
        A 1-D tensor indicates the shape you want to expand to, following the broadcast rule

    Outputs
        output (differentiable) : T
        Output tensor

    Args:
        op ([type]): [description]
        input_value ([type]): [description]
        device ([type], optional): [description]. Defaults to None.

    Returns:
        [type]: [description]
    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    tensor, shape = values
    # TODO torch.ones 将会引起设备间同步
    output = tensor * torch.ones(convert_any_to_python_primary_type(shape), dtype=tensor.dtype, device=tensor.device)
    return output


def Equal_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_a, input_b = values
    output = torch.eq(input_a, input_b)
    return output


def Flatten_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    [input_value] = values
    dim = op.attributes.get('axis', 1)
    shape = list(input_value.shape)
    new_shape = [1, -1] if dim == 0 else [reduce(operator.mul, shape[:dim], 1), -1]
    output = input_value.reshape(new_shape)
    return output


def Range_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """
    Generate a tensor containing a sequence of numbers that
        begin at start and extends by increments of delta up to limit (exclusive).

    The number of elements in the output of range is computed as below-

    number_of_elements = max( ceil( (limit - start) / delta ) , 0 )

    The pseudocode determining the contents of the output is shown below-

    for(int i=0; i<number_of_elements; ++i)

    {

        output[i] = start + (i * delta);

    }

    Example 1 Inputs: start = 3, limit = 9, delta = 3 Output: [3, 6]

    Example 2 Inputs: start = 10, limit = 4, delta = -2 Output: [10, 8, 6]

    Inputs
        start : T
            Scalar. First entry for the range of output values.

        limit : T
            Scalar. Exclusive upper limit for the range of output values.

        delta : T
            Scalar. Value to step by.

    Outputs
        output : T
            A 1-D tensor with same type as the inputs containing generated range of values.
    """
    start, limit, delta = values
    start = start.item()
    limit = limit.item()
    delta = delta.item()
    output = torch.arange(start, limit, delta, device=ctx.executing_device)
    return output


def Where_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    condition, x, y = values
    # ONNX Where selects X where condition is nonzero. PyTorch requires a bool.
    if condition.dtype != torch.bool:
        condition = condition.to(dtype=torch.bool)
    output = torch.where(condition, x, y)
    return output


def ScatterElements_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """
    ScatterElements takes three inputs data, updates,
    and indices of the same rank r >= 1 and an optional attribute axis that identifies an axis of data
    (by default, the outer-most axis, that is axis 0).

    The output of the operation is produced by creating a copy of the input data,
    and then updating its value to values specified by updates at specific index positions specified by indices.
    Its output shape is the same as the shape of data.

    For each entry in updates,
    the target index in data is obtained by combining the corresponding entry in indices with the index of the entry itself:
        the index-value for dimension = axis is obtained from the value of the corresponding entry in indices and the index-value
    for dimension != axis is obtained from the index of the entry itself.

    reduction allows specification of an optional reduction operation,
        which is applied to all values in updates tensor into output at the specified indices.
    In cases where reduction is set to "none", indices should not have duplicate entries: that is,
        if idx1 != idx2, then indices[idx1] != indices[idx2].

    For instance, in a 2-D tensor case, the update corresponding to the [i][j] entry is performed as below:

    output[indices[i][j]][j] = updates[i][j] if axis = 0,
    output[i][indices[i][j]] = updates[i][j] if axis = 1,
    When reduction is set to "add", the update corresponding to the [i][j] entry is performed as below:

    output[indices[i][j]][j] += updates[i][j] if axis = 0,
    output[i][indices[i][j]] += updates[i][j] if axis = 1,
    When reduction is set to "mul", the update corresponding to the [i][j] entry is performed as below:

    output[indices[i][j]][j] *= updates[i][j] if axis = 0,
    output[i][indices[i][j]] *= updates[i][j] if axis = 1,
    This operator is the inverse of GatherElements. It is similar to Torch's Scatter operation.

    Attributes
        axis : int (default is 0)
            Which axis to scatter on. Negative value means counting dimensions from the back.
                Accepted range is [-r, r-1] where r = rank(data).
            reduction : string (default is none)
            Type of reduction to apply: none (default), add, mul.

            'none': no reduction applied.
            'add': reduction using the addition operation.
            'mul': reduction using the multiplication operation.

    Inputs
        data (differentiable) : T
            Tensor of rank r >= 1.

        indices (non-differentiable) : Tind
            Tensor of int32/int64 indices, of r >= 1 (same rank as input).
            All index values are expected to be within bounds [-s, s-1] along axis of size s.
            It is an error if any of the index values are out of bounds.

        updates (differentiable) : T
            Tensor of rank r >=1 (same rank and shape as indices)

    Outputs
        output (differentiable) : T
            Tensor of rank r >= 1 (same rank as input).
    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    value, indices, updates = values

    dim = op.attributes.get('axis', 0)
    # Negative indices
    indices[indices < 0] += value.shape[dim]
    output = value.scatter(dim, indices, updates)
    return output


def ScatterND_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """OPSET 11: ScatterND takes three inputs data tensor of rank r >= 1,
    indices tensor of rank q >= 1,

        and updates tensor of rank q + r - indices.shape[-1] - 1.

    The output of the operation is produced by creating a copy of the input data,
    and then updating its value to values specified by updates at specific index positions specified by indices.
    Its output shape is the same as the shape of data. Note that indices should not have duplicate entries.
    That is, two or more updates for the same index-location is not supported.

    indices is an integer tensor. Let k denote indices.shape[-1], the last dimension in the shape of indices.
    indices is treated as a (q-1)-dimensional tensor of k-tuples, where each k-tuple is a partial-index into data.
    Hence, k can be a value at most the rank of data. When k equals rank(data),
    each update entry specifies an update to a single element of the tensor.
    When k is less than rank(data) each update entry specifies an update to a slice of the tensor.

    updates is treated as a (q-1)-dimensional tensor of replacement-slice-values.
    Thus, the first (q-1) dimensions of updates.shape must match the first (q-1) dimensions of indices.shape.
    The remaining dimensions of updates correspond to the dimensions of the replacement-slice-values.
    Each replacement-slice-value is a (r-k) dimensional tensor, corresponding to the trailing (r-k) dimensions of data.
    Thus, the shape of updates must equal indices.shape[0:q-1] ++ data.shape[k:r-1],
    where ++ denotes the concatenation of shapes.

    Inputs

        data : T
            Tensor of rank r >= 1.

        indices : tensor(int64)
            Tensor of rank q >= 1.

        updates : T
            Tensor of rank q + r - indices_shape[-1] - 1.

    Outputs

        output : T
            Tensor of rank r >= 1.

    Args:
        op ([type]): [description]
        values ([type]): [description]

    Returns:
        [type]: [description]
    """
    # device = kwargs['ctx'].executing_device
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    value, indices, updates = values
    reduction = op.attributes.get('reduction', 'none')  # currently not used

    output = value.clone()
    ind_dim = indices.dim()
    # last dimension is a partial-index into data
    indices = indices.reshape((-1, indices.shape[-1])).T.tolist()
    # update.shape = indices.shape[0:ind_dim-1] ++ data.shape[indices.shape[-1]:data.dim()-1]
    updates = updates.reshape((-1, *updates.shape[ind_dim - 1 :]))
    indices = tuple(indices)  # use x[tuple(seq)] instead of x[seq] for torch v2.9.0 compatibility
    if reduction == 'none':
        output[indices] = updates
    elif reduction == 'add':
        output[indices] += updates
    elif reduction == 'mul':
        output[indices] *= updates
    elif reduction == 'max':
        output[indices] = torch.max(output[indices], updates)
    elif reduction == 'min':
        output[indices] = torch.min(output[indices], updates)

    return output


def Split_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    if op.opset.onnx_opset_version() >= 13:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=2)
        values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
        value = values[0]
        axis = op.attributes.get('axis', 0)
        split = value.shape[axis] // len(op.outputs)
        if len(values) > 1:
            split = values[1]
            split = split.tolist()
    else:
        ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
        axis = op.attributes.get('axis', 0)
        split = op.attributes.get('split', 0)
        [value] = values
        if 'split' not in op.attributes:
            split = value.shape[axis] // len(op.outputs)
    outputs = torch.split(value, split, axis)
    return outputs


def Gemm_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    A, B = values[:2]
    C = values[2] if len(values) > 2 else 0
    alpha = op.attributes.get('alpha', 1.0)
    beta = op.attributes.get('beta', 1.0)
    transA = op.attributes.get('transA', 0)
    transB = op.attributes.get('transB', 0)
    A = A.transpose(0, 1) if transA else A
    B = B.transpose(0, 1) if transB else B

    output = alpha * torch.matmul(A, B) + beta * C
    return output


def MatMul_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    Matrix product that behaves like numpy.matmul:
        https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.matmul.html

    Version
        This version of the operator has been available since version 13 of the default ONNX operator set.

        Other versions of this operator: 1, 9

    Inputs
        A (differentiable) : T
            N-dimensional matrix A

        B (differentiable) : T
            N-dimensional matrix B

    Outputs
        Y (differentiable) : T
            Matrix multiply results from A * B
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    output = torch.matmul(values[0], values[1])
    return output


def Softmax_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """The operator computes the normalized exponential values for the given
    input:

    Softmax(input, axis) = Exp(input) / ReduceSum(Exp(input), axis=axis, keepdims=1)

    The "axis" attribute indicates the dimension along which Softmax will be performed.
    The output tensor has the same shape and contains the Softmax values of the corresponding input.

    Attributes
        axis : int (default is -1)
            Describes the dimension Softmax will be performed on.
            Negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(input).

    Inputs
        input (differentiable) : T
        The input tensor of rank >= axis.

    Outputs
        output (differentiable) : T
        The output values with the same shape as the input tensor.

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
        ctx (TorchBackendContext, optional): [description]. Defaults to None.

    Returns:
        torch.Tensor: [description]
    """
    default_axis = -1 if op.opset.onnx_opset_version() >= 13 else 1
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [input] = values
    axis = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axis', default=default_axis)
    output = F.softmax(input, axis)
    return output


def PRelu_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data, weight = values
    output = F.prelu(input_data, weight.squeeze())
    return output


def LeakyRelu_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    [input_data] = values
    alpha = op.attributes.get('alpha', 0.01)
    output = F.leaky_relu(input_data, alpha)
    return output


# esp-dl's quantized LayerNorm kernel (Scheme B) is shared by P4, S3, and C.
# Rounding comes from each platform's quant config: P4 is half-even, S3 and C
# are half-up. Both int8 and int16 accumulate sums in int64.
# ``op.platform`` selects ESP-DL emulation; ``config.num_of_bits`` selects the
# 8-bit or 16-bit kernel (and matches ``InsertQuantTypePattern`` at export).
def _norm_dominant_config(config):
    parent = getattr(config, 'dominated_by', None)
    if parent is not None and parent is not config:
        return parent
    return config


def _layernorm_configs(op: Operation, has_bias: bool) -> Optional[list]:
    """X, scale, optional bias, and Y, each followed to its dominant config."""
    in_cfg = list(getattr(op, 'input_quant_config', ()) or ())
    out_cfg = list(getattr(op, 'output_quant_config', ()) or ())
    if len(in_cfg) < 2 or len(out_cfg) < 1 or (has_bias and len(in_cfg) < 3):
        return None
    picked = [in_cfg[0], in_cfg[1], out_cfg[0]] if not has_bias else [in_cfg[0], in_cfg[1], in_cfg[2], out_cfg[0]]
    return [_norm_dominant_config(config) for config in picked]


def _layernorm_quantization(op: Operation, has_bias: bool) -> Optional[Tuple[List[float], list, int]]:
    """Symmetric int8 or int16 scales for the Scheme-B esp-dl LayerNorm kernel.

    Returns (scales, configs, bits). Both int8 and int16 accumulate sums in
    int64 and run the Scheme-B two-stage integer affine pipeline. None keeps
    the float reference before calibration.
    """
    use_emulator = getattr(op, 'platform', None) in ESPDL_QUANT_PLATFORMS or os.environ.get(
        'ESPDL_LAYERNORM_DEVICE_EMULATE', '0'
    ) in ('1', 'true', 'True')
    configs = _layernorm_configs(op, has_bias) if use_emulator else None
    if not configs:
        return None
    for bits in (8, 16):
        scales = [_extract_sym_scale(config, bits) for config in configs]
        if all(scale is not None for scale in scales):
            return scales, configs, bits
    if all(_extract_sym_scale(config, int(getattr(config, 'num_of_bits', 0))) is not None for config in configs):
        bit_widths = [int(getattr(config, 'num_of_bits', 0)) for config in configs]
        raise ValueError(
            f'Layernorm {op.name} on esp-dl requires all tensors to share one bit width (8 or 16), got {bit_widths}.'
        )
    return None


def _u64_to_fp32(val: torch.Tensor) -> torch.Tensor:
    """Convert non-negative int64 sums to fp32 via hi/lo uint32 split, matching esp-dl kernels."""
    lo = (val & 0xFFFFFFFF).to(torch.float32)
    hi = ((val >> 32) & 0xFFFFFFFF).to(torch.float32)
    two32 = torch.tensor(4294967296.0, dtype=torch.float32, device=val.device)
    return hi * two32 + lo


def _int64_shift_and_round(value: torch.Tensor, shift: torch.Tensor, rounding: RoundingPolicy) -> torch.Tensor:
    """Right-shift signed int64 tensor by shift in [0, 31] with platform rounding."""
    shift_safe = shift.clamp(min=1)
    half = torch.ones_like(shift_safe) << (shift_safe - 1)
    if rounding == RoundingPolicy.ROUND_HALF_EVEN:
        q = value >> shift_safe
        mask = (half << 1) - 1
        rem = value & mask
        shifted = q + ((rem + (q & 1)) > half).to(torch.int64)
    elif rounding == RoundingPolicy.ROUND_HALF_UP:
        shifted = (value + half) >> shift_safe
    else:
        raise ValueError(f'Unsupported ESP-DL integer shift rounding policy: {rounding}')
    return torch.where(shift == 0, value, shifted)


def _decompose_norm_gain(gain: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose positive fp32 gain into 15-bit mantissa m_row in [16384, 32767] and unbiased exp e_gain."""
    bits_u32 = gain.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    e_gain = ((bits_u32 >> 23) & 0xFF) - 126
    m_row = ((((bits_u32 >> 8) & 0x7FFF) | 0x8000) + 1) >> 1
    overflow = m_row == 32768
    m_row = torch.where(overflow, torch.full_like(m_row, 16384), m_row)
    e_gain = torch.where(overflow, e_gain + 1, e_gain)
    return m_row, e_gain


def _pow2_f32(exponent: int, device) -> torch.Tensor:
    """Compute 2**exponent as float32 matching esp-dl dl::pow2_f32 (0.0 for <-149, FLT_MAX for >127)."""
    if exponent > 127:
        val = torch.finfo(torch.float32).max
    elif exponent < -149:
        val = 0.0
    else:
        val = math.ldexp(1.0, exponent)
    return torch.tensor(val, dtype=torch.float32, device=device)


def _norm_to_codes(value: torch.Tensor, scale: torch.Tensor, config) -> torch.Tensor:
    codes = ppq_tensor_round(value / scale, config.rounding)
    return codes.clamp(int(config.quant_min), int(config.quant_max)).to(torch.int64)


def _layernorm_torch(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    """ONNX LayerNorm, for the float path and for backward."""
    return F.layer_norm(x, weight.shape, weight, bias, eps)


def _layernorm_integer(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    scales: Sequence[float],
    configs: Sequence,
    bits: int,
) -> torch.Tensor:
    """Scheme-B device fixed-point emulator matching esp-dl dl_layernorm_c.cpp and P4 / S3 PIE kernels.

    Bit-exact with ``dl_layernorm_c.cpp`` and P4/S3 PIE assembly kernels.
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    device = x.device
    n = int(orig_shape[-1])
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    inv_n = one / torch.tensor(float(n), dtype=torch.float32, device=device)
    eps_t = torch.tensor(float(eps), dtype=torch.float32, device=device)
    has_bias = bias is not None
    if not has_bias:
        x_scale, w_scale, y_scale = scales
        b_scale = 0.0
        x_cfg, w_cfg, y_cfg = configs
        b_cfg = None
    else:
        x_scale, w_scale, b_scale, y_scale = scales
        x_cfg, w_cfg, b_cfg, y_cfg = configs

    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    w_scale_t = torch.tensor(w_scale, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)
    x_2d = x.float().reshape(-1, n)
    x_codes = _norm_to_codes(x_2d, x_scale_t, x_cfg)
    w_codes = _norm_to_codes(weight.float().reshape(n), w_scale_t, w_cfg)
    if has_bias:
        b_scale_t = torch.tensor(b_scale, dtype=torch.float32, device=device)
        b_codes = _norm_to_codes(bias.float().reshape(n), b_scale_t, b_cfg)
    else:
        b_codes = None

    sum_val = x_codes.sum(dim=-1, dtype=torch.int64)
    sumsq = (x_codes * x_codes).sum(dim=-1, dtype=torch.int64)
    mean_q = sum_val.to(torch.float32) * inv_n
    var_num = (n * sumsq - sum_val * sum_val).clamp(min=0)
    var_num_f = _u64_to_fp32(var_num)

    e_x = int(round(math.log2(x_scale)))
    e_w = int(round(math.log2(w_scale)))
    e_y = int(round(math.log2(y_scale)))
    e_b = int(round(math.log2(b_scale))) if has_bias else 0

    scale_x_f = _pow2_f32(e_x, device)
    inv_n2_is2 = (inv_n * inv_n) * (scale_x_f * scale_x_f)
    var_eps = var_num_f * inv_n2_is2 + eps_t
    g_std = scale_x_f / torch.sqrt(var_eps)

    m_row, e_std = _decompose_norm_gain(g_std)

    k_bits_plus1 = 9 if bits == 8 else 17
    s_total_base = 15 - (e_w - e_y)
    e_b_minus_y = (e_b - e_y) if has_bias else -1024
    s2_max = max(8, min(20, 14 + (e_y - e_b))) if has_bias else 14

    s1_min = (4 - e_std).clamp(0, k_bits_plus1)
    s_total = s_total_base - e_std
    s1_pos = torch.maximum(s1_min, s_total - s2_max).clamp(0, 31)
    s2_pos = (s_total - s1_pos).clamp(0, 31)
    s1_pos = (s_total - s2_pos).clamp(0, 31)
    neg_total = s_total < 0
    s1 = torch.where(neg_total, torch.zeros_like(s1_pos), s1_pos)
    s2 = torch.where(neg_total, s_total.clamp(min=-31), s2_pos)

    c_mean = ppq_tensor_round(-mean_q * m_row.to(torch.float32), y_cfg.rounding).to(torch.int64)

    p = x_codes * m_row.unsqueeze(-1) + c_mean.unsqueeze(-1)
    u = _int64_shift_and_round(p, s1.unsqueeze(-1), y_cfg.rounding).clamp(-32768, 32767)
    acc = u * w_codes.unsqueeze(0)
    s2_col = s2.unsqueeze(-1)
    acc = torch.where(s2_col < 0, acc << (-s2_col).clamp(min=0), acc)

    if has_bias:
        delta_b = s2_col.clamp(min=0) + e_b_minus_y
        pos_shift = delta_b.clamp(min=0, max=47)
        b_pos = b_codes.unsqueeze(0) << pos_shift
        neg_shift = (-delta_b).clamp(min=0)
        b_neg = torch.where(
            neg_shift >= 16,
            torch.zeros_like(b_pos),
            _int64_shift_and_round(b_codes.unsqueeze(0), neg_shift.clamp(max=15), y_cfg.rounding),
        )
        b_term = torch.where(delta_b >= 0, b_pos, b_neg)
        acc = acc + b_term

    y_codes = _int64_shift_and_round(acc, s2_col.clamp(min=0), y_cfg.rounding).clamp(
        int(y_cfg.quant_min), int(y_cfg.quant_max)
    )
    return (y_codes.to(torch.float32) * y_scale_t).reshape(orig_shape).to(dtype=orig_dtype)


def LayerNorm_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """
    This is layer normalization defined in ONNX as function.
    The overall computation can be split into two stages.
    The first stage is standardization, which makes the normalized elements have zero mean and unit variances.
    The computation required by standardization can be described by the following equations.
    Mean = ReduceMean<axes=normalized_axes>(X) D = Sub(X, Mean) DD = Mul(Diff, Diff)
    Var = ReduceMean<axes=normalized_axes>(DD) VarEps = Add(Var, epsilon)
    StdDev = Sqrt(VarEps) InvStdDev = Reciprocal(StdDev)
    Normalized = Mul(D, InvStdDev) where normalized_axes is [axis, ..., rank of X - 1].

    The variables Var and StdDev stand for variance and standard deviation, respectively.
    The second output is Mean and the last one is InvStdDev. Depending on stash_type attribute,
    the actual computation must happen in different floating-point precision.

    For example, if stash_type is 1, this operator casts all input variables to 32-bit float, perform the computation,
    and finally cast Normalized back to the original type of X.

    The second stage then scales and shifts the outcome of the first stage using
        NormalizedScaled = Mul(Normalized, Scale)
        Y = Add(NormalizedScaled, B)
    The second stage doesn't depends on stash_type. All equations are in this syntax.

    The same variable (i.e., input, output, and attribute) uses the same name in the equations above and this operator's definition.
    Let d[i] indicate the i-th dimension of X. If X's shape is [d[0], ..., d[axis-1], d[axis], ..., d[rank-1]],
    the shape of Mean and InvStdDev is [d[0], ..., d[axis-1], 1, ..., 1]. Y and X have the same shape.

    Version
    This version of the operator has been available since version 17 of the default ONNX operator set.

    Attributes
        axis : int (default is -1)
            The first normalization dimension. If rank(X) is r, axis' allowed range is [-r, r].
            Negative value means counting dimensions from the back.

        epsilon : float (default is 1e-05)
            The epsilon value to use to avoid division by zero.

        stash_type : int (default is 1)
            Type of Mean and InvStdDev.
            This also specifies stage one's computation precision.

    Inputs (2 - 3)
        X : T
            Tensor to be normalized.

        Scale : T
            Scale tensor.

        B (optional) : T
            Bias tensor.

    Outputs (1 - 3)
        Y : T
            Normalized tensor.

        Mean (optional) : U
            Saved mean used during training to speed up gradient computation

        InvStdDev (optional) : U
            Saved inverse standard deviation used during training to speed up gradient computation.

    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    x, weight = values[0], values[1]
    bias = values[2] if len(values) == 3 else None
    eps = op.attributes.get('epsilon', 1e-5)
    axis = op.attributes.get('axis', -1)
    if axis != -1 and axis != x.ndim - 1:
        raise ValueError('Unsupported Layernorm axis. We will implement it soon.')

    quant = _layernorm_quantization(op, bias is not None)
    if quant is None:
        return _layernorm_torch(x, weight, bias, eps)
    # esp-dl's kernel normalizes the last dimension only, and applies scale and
    # bias elementwise along that dimension. A leading 1 still has a different
    # shape, so numel() is not the constraint.
    expected = (x.shape[-1],)
    if tuple(weight.shape) != expected or (bias is not None and tuple(bias.shape) != expected):
        raise ValueError(
            f'Layernorm {op.name} on esp-dl only normalizes the last dimension; '
            f'scale and bias must have shape {expected}.'
        )
    scales, configs, bits = quant
    with torch.no_grad():
        emulated = _layernorm_integer(x, weight, bias, eps, scales, configs, bits)
    needs_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (x, weight, bias)
    )
    if not needs_grad:
        return emulated
    reference = _layernorm_torch(x, weight, bias, eps)
    # Backward follows F.layer_norm. The forward value stays on the integer kernel.
    return ste_keep_emulated_forward(emulated, reference)


def _rmsnorm_quantization(op: Operation) -> Optional[Tuple[int, float, Optional[float], float, list]]:
    """Symmetric int8 or int16 scales for the esp-dl RMSNormalization kernel.

    Returns (bits, x_scale, w_scale, y_scale, [x_cfg, w_cfg, y_cfg]).
    ``w_scale`` is None when scale is explicitly kept in FP32 (legacy f32w kernel).
    Returns None before calibration to keep the float reference.
    """
    use_emulator = getattr(op, 'platform', None) in ESPDL_QUANT_PLATFORMS or os.environ.get(
        'ESPDL_RMSNORM_DEVICE_EMULATE', '0'
    ) in ('1', 'true', 'True')
    if not use_emulator:
        return None
    in_cfg = list(getattr(op, 'input_quant_config', ()) or ())
    out_cfg = list(getattr(op, 'output_quant_config', ()) or ())
    if len(in_cfg) < 2 or len(out_cfg) < 1:
        return None
    x_cfg = _norm_dominant_config(in_cfg[0])
    w_cfg = _norm_dominant_config(in_cfg[1])
    y_cfg = _norm_dominant_config(out_cfg[0])
    w_is_fp32 = (
        getattr(w_cfg, 'state', None) == QuantizationStates.FP32
        or getattr(w_cfg, 'visibility', None) == QuantizationVisibility.INTERNAL
    )
    active_cfgs = [x_cfg, y_cfg] if w_is_fp32 else [x_cfg, w_cfg, y_cfg]

    for bits in (8, 16):
        scales = [_extract_sym_scale(cfg, bits) for cfg in active_cfgs]
        if all(s is not None for s in scales):
            if w_is_fp32:
                return bits, scales[0], None, scales[1], [x_cfg, w_cfg, y_cfg]
            return bits, scales[0], scales[1], scales[2], [x_cfg, w_cfg, y_cfg]

    if all(_extract_sym_scale(cfg, int(getattr(cfg, 'num_of_bits', 0))) is not None for cfg in active_cfgs):
        bit_widths = [int(getattr(cfg, 'num_of_bits', 0)) for cfg in active_cfgs]
        raise ValueError(
            f'RMSNormalization {op.name} on esp-dl requires all quantized tensors to share one bit width '
            f'(8 or 16), got {bit_widths}.'
        )
    return None


def _rmsnorm_torch(x: torch.Tensor, scale: torch.Tensor, eps: float, axis: int, stash_type: int) -> torch.Tensor:
    """ONNX RMSNormalization reference, for the float path and for backward."""
    orig_dtype = x.dtype
    compute_dtype = torch.float32 if stash_type == 1 else orig_dtype
    x_compute = x.to(compute_dtype) if orig_dtype != compute_dtype else x
    scale_compute = scale.to(compute_dtype) if scale.dtype != compute_dtype else scale

    x_squared = x_compute.pow(2)
    normalized_axes = list(range(axis, x.ndim))
    x_squared_mean = x_squared.mean(dim=normalized_axes, keepdim=True)
    rms = torch.sqrt(x_squared_mean + eps)
    output = (x_compute / rms) * scale_compute
    if output.dtype != orig_dtype:
        output = output.to(orig_dtype)
    return output


def _rmsnorm_integer(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    axis: int,
    quant: Tuple[int, float, Optional[float], float, list],
) -> torch.Tensor:
    """Device fixed-point emulator matching esp-dl dl_rmsnorm_c.cpp and P4 / S3 PIE kernels.

    Bit-exact with ``dl_rmsnorm_c.cpp`` and P4/S3 PIE assembly kernels.
    """
    bits, x_scale, w_scale, y_scale, configs = quant
    x_cfg, w_cfg, y_cfg = configs
    orig_shape = x.shape
    orig_dtype = x.dtype
    device = x.device

    outer_num = math.prod(orig_shape[:axis]) if axis > 0 else 1
    inner_dim = math.prod(orig_shape[axis:])

    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)
    x_2d = x.float().reshape(outer_num, inner_dim)
    x_codes = _norm_to_codes(x_2d, x_scale_t, x_cfg)

    sumsq = (x_codes * x_codes).sum(dim=-1, dtype=torch.int64)
    sumsq_f = _u64_to_fp32(sumsq)

    e_x = int(round(math.log2(x_scale)))
    e_y = int(round(math.log2(y_scale)))
    one = torch.tensor(1.0, dtype=torch.float32, device=device)
    inv_n = one / torch.tensor(float(inner_dim), dtype=torch.float32, device=device)
    scale_x_f = _pow2_f32(e_x, device)
    inv_n_is2 = inv_n * (scale_x_f * scale_x_f)
    eps_t = torch.tensor(float(eps), dtype=torch.float32, device=device)
    ms_eps = sumsq_f * inv_n_is2 + eps_t
    rms = torch.sqrt(ms_eps)

    if w_scale is None:
        # Legacy FP32 scale kernel (rmsnorm_*_f32w)
        scale_factor = _pow2_f32(e_x - e_y, device)
        rms_gain = (scale_factor / rms).unsqueeze(-1)
        w_flat = scale.float().reshape(1, inner_dim)
        prod = (x_codes.to(torch.float32) * rms_gain) * w_flat
        # Match esp-dl dl::tool::round_and_saturate: 0 * inf = NaN (eps=0 all-zero row) maps to 0.
        prod = torch.where(torch.isnan(prod), torch.zeros_like(prod), prod)
        y_codes = ppq_tensor_round(prod, y_cfg.rounding).clamp(int(y_cfg.quant_min), int(y_cfg.quant_max))
        return (y_codes * y_scale_t).reshape(orig_shape).to(dtype=orig_dtype)

    w_scale_t = torch.tensor(w_scale, dtype=torch.float32, device=device)
    w_codes = _norm_to_codes(scale.float().reshape(inner_dim), w_scale_t, w_cfg)

    g_rms = scale_x_f / rms
    m_row, e_rms = _decompose_norm_gain(g_rms)

    k_bits_plus1 = 9 if bits == 8 else 17
    e_w = int(round(math.log2(w_scale)))
    s_total_base = 15 - (e_w - e_y)
    s1_min = (4 - e_rms).clamp(0, k_bits_plus1)
    s_total = s_total_base - e_rms
    s1_pos = torch.maximum(s1_min, s_total - 14).clamp(0, 31)
    s2_pos = (s_total - s1_pos).clamp(0, 31)
    s1_pos = (s_total - s2_pos).clamp(0, 31)
    neg_total = s_total < 0
    s1 = torch.where(neg_total, torch.zeros_like(s1_pos), s1_pos)
    s2 = torch.where(neg_total, s_total.clamp(min=-31), s2_pos)

    p = x_codes * m_row.unsqueeze(-1)
    u = _int64_shift_and_round(p, s1.unsqueeze(-1), y_cfg.rounding).clamp(-32768, 32767)
    acc = u * w_codes.unsqueeze(0)
    s2_col = s2.unsqueeze(-1)
    acc = torch.where(s2_col < 0, acc << (-s2_col).clamp(min=0), acc)
    y_codes = _int64_shift_and_round(acc, s2_col.clamp(min=0), y_cfg.rounding).clamp(
        int(y_cfg.quant_min), int(y_cfg.quant_max)
    )
    return (y_codes.to(torch.float32) * y_scale_t).reshape(orig_shape).to(dtype=orig_dtype)


def RMSNormalization_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    This is RMS normalization defined in ONNX as function as described in the paper https://arxiv.org/pdf/1910.07467.
    The overall computation can be split into two stages. The root mean squared norm is taken over the last D dimensions,
    where D is the dimension of normalized_shape. For example, if normalized_shape is (3, 5) (a 2-dimensional shape),
    the rms norm is computed over the last 2 dimensions of the input.

    The computation required by standardization can be described by the following equations.
    XSquared = Mul(X, X)
    XSquaredMean = ReduceMean<axes=normalized_axes>(XSquared)
    MeanSquareEpsilon = Add(XSquaredMean, epsilon)
    RMS = Sqrt(MeanSquareEpsilon)
    Normalized = Div(X, RMS)
    where normalized_axes is [axis, ..., rank of X - 1].

    The second stage then scales the outcome of the first stage using:
    Y = Mul(Normalized, Scale)

    Version
    This version of the operator has been available since version 23 of the default ONNX operator set.

    Attributes
        axis : int (default is -1)
            The first normalization dimension. If rank(X) is r, axis' allowed range is [-r, r).
            Negative value means counting dimensions from the back.

        epsilon : float (default is 1e-05)
            The epsilon value to use to avoid division by zero.

        stash_type : int (default is 1)
            The floating-point precision used in stage one of the computation.

    Inputs (2)
        X : T
            Tensor to be normalized.

        scale : V
            Scale tensor.

    Outputs
        Y : V
            Normalized tensor.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    x, scale = values[0], values[1]

    eps = op.attributes.get('epsilon', 1e-5)
    axis = op.attributes.get('axis', -1)
    stash_type = op.attributes.get('stash_type', 1)

    normalized_shape = scale.shape

    if axis < 0:
        axis = x.ndim + axis
    if axis != x.ndim - len(normalized_shape):
        raise ValueError(
            f'RMSNormalization expects axis={axis} but scale shape {normalized_shape} '
            f'implies axis={x.ndim - len(normalized_shape)}'
        )

    quant = _rmsnorm_quantization(op)
    if quant is None:
        return _rmsnorm_torch(x, scale, eps, axis, stash_type)

    if tuple(scale.shape) != tuple(x.shape[axis:]):
        raise ValueError(
            f'RMSNormalization {op.name} on esp-dl requires scale shape {tuple(x.shape[axis:])}, '
            f'got {tuple(scale.shape)}.'
        )
    with torch.no_grad():
        emulated = _rmsnorm_integer(x, scale, eps, axis, quant)
    needs_grad = torch.is_grad_enabled() and any(tensor is not None and tensor.requires_grad for tensor in (x, scale))
    if not needs_grad:
        return emulated
    reference = _rmsnorm_torch(x, scale, eps, axis, stash_type)
    return ste_keep_emulated_forward(emulated, reference)


def skipLayerNormPlugin_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """
    User should check this: http://nvidia.zhidx.com/content-6-1543-1.html
    and this: https://github.com/microsoft/onnxruntime/blob/rel-1.13.1/docs/ContribOperators.md

    Skip Layernorm Plugin is one of Onnx Contrib Operators.
    It is supported by TensorRT, Openvino and Onnxruntime.

    com.microsoft.SkipLayerNormalization
        Skip and Layer Normalization Fusion

    Version
        This version of the operator has been available since version 1 of the 'com.microsoft' operator set.

    Attributes
        epsilon : float
            The epsilon value to use to avoid division by zero.

    Inputs (3 - 5)
        input : T
            3D input tensor with shape (batch_size, sequence_length, hidden_size)

        skip : T
            3D skip tensor with shape (batch_size, sequence_length, hidden_size)

        gamma : T
            1D input tensor with shape (hidden_size)

        beta (optional) : T
            1D skip tensor with shape (hidden_size)

        bias (optional) : T
            1D bias tensor with shape (hidden_size)

    Outputs (1 - 3)
        output : T
            3D output tensor with shape (batch_size, sequence_length, hidden_size)

        mean (optional) : U
            Saved mean used during training to speed up gradient computation

        inv_std_var (optional) : U
            Saved inverse standard variance used during training to speed up gradient computation.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=4)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    x, skip, gamma = values[0], values[1], values[2]
    print(x.shape, skip.shape)
    if len(values) >= 4:
        bias = values[3]
    else:
        bias = None

    eps = op.attributes.get('epsilon', 1e-5)
    axis = op.attributes.get('axis', -1)

    if axis != -1 and axis != x.ndim - 1:
        raise ValueError('Unsupported Layernorm axis. We will implement it soon.')

    normalized_shape = gamma.shape
    output = F.layer_norm(x + skip, normalized_shape, gamma, bias, eps)
    return output


def Pad_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    """
    Given a tensor containing the data to be padded (data),
        a tensor containing the number of start and end pad values for axis (pads),
        (optionally) a mode, and (optionally) constant_value, a padded tensor (output) is generated.

    The three supported modes are (similar to corresponding modes supported by numpy.pad):

        constant(default) - pads with a given constant value as specified by constant_value
            (which defaults to 0, empty string, or False)

        reflect - pads with the reflection of the vector mirrored on the first and last values of the vector along each axis

        edge - pads with the edge values of array

    Version
        This version of the operator has been available since version 18 of the default ONNX operator set.

        Other versions of this operator: 1, 2, 11, 13

    Attributes
        mode : string (default is constant)
        Supported modes: `constant`(default), `reflect`, `edge`

    Inputs (2 - 4)
        data (differentiable) : T
            Input tensor.

        pads (non-differentiable) : tensor(int64)
            Tensor of integers indicating the number of padding elements to add or remove
            (if negative) at the beginning and end of each axis. For 2D input tensor, it is the number of pixels.
            `pads` should be a 1D tensor of shape [2 * num_axes] where `num_axes` refers to the number of elements
            in the `axes` input or the input rank if `axes` are not provided explicitly.

            `pads` format should be: [x1_begin, x2_begin, ..., x1_end, x2_end,...],
            where xi_begin is the number of pad values added at the beginning of
            axis `axes[i]` and xi_end, the number of pad values added at the end of axis `axes[i]`.

        constant_value (optional, non-differentiable) : T
            (Optional) A scalar value to be used if the mode chosen is `constant` (by default it is 0, empty string or False).

        axes (optional, non-differentiable) : Tind
            1-D tensor of axes that `pads` apply to. Negative value means counting dimensions from the back.
            Accepted range is [-r, r-1] where r = rank(data). Behavior is undefined if an axis is repeated.
            If not provided, all axes are assumed (`[0, 1, ..., input_rank-1]`).

    Outputs
        output (differentiable) : T
            Tensor after padding.

    """
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    mode = op.attributes.get('mode', 'constant')
    value, pads = values[0], values[1]
    if len(values) > 3:
        raise ValueError('Unsupported pad version, except at most 2 input variable.')

    pads = pads.tolist()
    pads = convert_onnx_pads_to_torch(pads)

    if mode == 'constant':
        # default value is 0
        if len(values) == 3 and values[-1] is None:
            constant_value = 0
        else:
            constant_value = values[-1].item() if len(values) == 3 else 0
        output = F.pad(value, pads, mode, constant_value)
    elif mode == 'reflect':
        output = value
        if len(pads) > 2:
            pads = pads[:-2]
        if len(pads) > 6:
            pads = pads[:-2]

        output = F.pad(value, pads, mode)
    elif mode == 'edge':
        if len(pads) > 2:
            pads = pads[:-2]
        if len(pads) > 6:
            pads = pads[:-2]
        output = F.pad(value, pads, 'replicate')
    else:
        raise TypeError(f'Unsupported mode {mode} in Pad op')
    return output


def Sqrt_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    output = torch.sqrt(input_data)
    return output


def Log_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    output = torch.log(input_data)
    return output


def Mod_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    fmod = op.attributes.get('fmod', 0)
    if values[0].dtype in {torch.float, torch.float16, torch.float32, torch.float64}:
        assert fmod, 'fmod must equals to 1 when operands are floats'
    if fmod:
        output = torch.fmod(values[0], values[1])
    else:
        output = torch.remainder(values[0], values[1])
    return output


def Softplus_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    input_data = values[0]
    output = torch.log(torch.exp(input_data) + 1)
    return output


def Floor_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    output = torch.floor(input_data)
    return output


def RoiAlign_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    from torchvision.ops import roi_align as torch_roi_align

    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    value = values[0]
    rois = values[1]
    rois = rois.to(value.device)

    # TODO: batch_indices and mode may be used in the future
    # batch_indices = input_value[2]
    # Attention: for op.attributes.mode=max, mmcv is different from onnx
    # mode = op.attributes.get('mode', 'avg')
    output_height = op.attributes.get('output_height', 1)
    output_width = op.attributes.get('output_width', 1)
    sampling_ratio = op.attributes.get('sampling_ratio', 0)
    spatial_scale = op.attributes.get('spatial_scale', 1.0)

    if isinstance(rois, torch.Tensor):
        if rois.shape[1] == 5:
            boxes = rois
        elif rois.shape[1] == 4:
            boxes = [rois]
        else:
            raise ValueError(f'Unsupported rois shape {rois.shape}')
    else:
        raise TypeError('Unsupported rois type')

    output_size = (output_height, output_width)
    output = torch_roi_align(value, boxes, output_size, spatial_scale, sampling_ratio)
    return output


def MMCVRoiAlign_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    from mmcv.ops import roi_align as mmcv_roi_align

    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)

    data, rois = values
    rois = FORCE_CONVERT_DEVICE(rois, device=data.device)

    mode = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='mode', default='avg')
    aligned = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='aligned', default=True)
    output_height = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='output_height', default=1)
    output_width = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='output_width', default=1)
    sampling_ratio = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='sampling_ratio', default=0)
    spatial_scale = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='spatial_scale', default=1.0)

    output_size = (output_height, output_width)
    if rois.shape[0] == 0:
        # TODO ??? WHY here got a 14
        output = torch.empty([0, data.shape[1], 14, 14])
    else:
        output = mmcv_roi_align(data, rois, output_size, spatial_scale, sampling_ratio, mode, aligned)
    return output


def SpaceToDepth_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # SubpixelDown in caffe
    input_data = values[0]
    downsample = op.attributes.get('blocksize', 1)

    # F.pixel_unshuffle needs torch >= 1.8.0
    # TODO: Only aligned with pytorch, Caffe has yet to be aligned
    output = F.pixel_unshuffle(input_data, downsample)
    return output


def DepthToSpace_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # SubpixelUp in caffe
    input_data = values[0]
    blocksize = op.attributes.get('blocksize', 1)
    mode = op.attributes.get('mode', 'DCR')
    if mode == 'DCR':
        b, c, h, w = list(input_data.shape)
        tmp = torch.reshape(input_data, [b, blocksize, blocksize, c // (blocksize**2), h, w])
        tmp = torch.permute(tmp, [0, 3, 4, 1, 5, 2])
        output = torch.reshape(tmp, [b, c // (blocksize**2), h * blocksize, w * blocksize])
    else:  # mode == 'CRD'
        # pytorch pixel_shuffle only supports CRD mode
        output = F.pixel_shuffle(input_data, blocksize)
    return output


def Scale_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # if just one bottom is given, scale is a learned parameter
    assert len(values) >= 2
    input_data = values[0]
    scale = values[1]

    bias_term = op.attributes.get('bias_term', False)
    axis = op.attributes.get('axis', 1)
    # num_axes is ignored unless just one bottom is given
    # num_axes is determined by the number of axes by the second bottom
    # num_axes = scale.dim()

    scale_shape = list(scale.shape)
    # get scale shape [1, c, 1, 1]
    for i in range(axis):
        scale_shape.insert(0, 1)
    for i in range(input_data.dim() - scale.dim() - axis):
        scale_shape.append(1)

    scale = scale.reshape(scale_shape)
    scale = scale.expand_as(input_data)

    if bias_term:
        bias = values[2]
        bias = bias.reshape(scale_shape).expand_as(input_data)
        output = input_data * scale + bias
    else:
        output = input_data * scale

    return output


def Tanh_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    output = torch.tanh(input_data)
    return output


def Tan_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    output = torch.tan(input_data)
    return output


def Pow_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    input_data = values[0]
    power = op.attributes.get('power', 1)
    scale = op.attributes.get('scale', 1)
    shift = op.attributes.get('shift', 0)

    if len(values) == 2:  # In onnx op, power is the second input
        power = values[1]
        scale, shift = 1.0, 0.0

    output = torch.pow(input_data * scale + shift, power)
    return output


def ChannelShuffle_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    group = op.attributes.get('group', 1)
    assert input_data.shape[1] % group == 0

    n, c, h, w = input_data.shape
    input_data = input_data.view(n, group, c // group, h, w)
    input_data = input_data.permute(0, 2, 1, 3, 4)
    output = input_data.contiguous().view(n, c, h, w)
    return output


def InstanceNormalization_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    num_features = op.attributes.get('num_features', 1)
    eps = op.attributes.get('eps', 1e-5)
    affine = op.attributes.get('affine', False)

    # TODO:
    # For len(input_value)==5 not support yet, inputs = [data weight bais mean and var].

    if len(values) == 3:  # caffe op and onnx op
        input_data, weight, bias = values
        running_mean, running_var = None, None

    elif len(values) == 1:
        input_data = values[0]
        running_mean, running_var, weight, bias = None, None, None, None
    else:
        raise ValueError(f'The number of input data in InstanceNom is {len(values)}')

    if affine:  # caffe op check
        assert num_features == input_data.shape[1]

    output = F.instance_norm(input_data, running_mean, running_var, weight, bias, eps=eps)
    return output


def Parameter_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    input_data = values[0]
    m = op.attributes.get('m', -1)
    n = op.attributes.get('n', -1)

    # TODO
    # other parameters of parameter op are not added yet
    output = input_data.reshape(m, n)
    return output


def CaffeArgMax_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs):
    assert len(values) == 1
    input_data = values[0]
    dim = op.attributes.get('axis', None)
    output = input_data.topk(op.attributes.get('top_k', 1), dim=dim)
    return output  # only return maxval now

    # TODO
    '''
    # There are some gaps between ppl-argmax and standard argmax
    # If out_max_val is true, produce pairs (argmax, maxval)
    output = (output[1], output[0])
    if op.attributes.get('out_max_val', False):
        _update_output(op, output, 1)
    else:
        _update_output(op, output[0], 1)
    '''


def GridSampler_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    Given an input and a flow-field grid, computes the output using input values and pixel locations from grid.
    Currently, only spatial (4-D) inputs are supported.
    For input with shape (N, C, H, W) and grid with shape (N, H_out, W_out, 2),
    the output will have shape (N, C, H_out, W_out).
    For each output location output[N, C, H_out, W_out],
    the size-2 vector grid[N, H_out, W_out] specifies input pixel locations x and y,
    which are used to interpolate the output value output[N, C, H_out, W_out].

    The GridSample operator is often used in doing grid generator and sampler in the Spatial Transformer Networks.
    See also in torch.nn.functional.grid_sample.

    Attributes
        align_corners : int (default is 0)
            If align_corners=1, the extrema (-1 and 1) are considered as referring to the center points of the input's corner pixels.
            If align_corners=0, they are instead considered as referring to the corner points of the input's corner pixels,
            making the sampling more resolution agnostic.

        mode : string (default is bilinear)
            Three interpolation modes: bilinear (default), nearest and bicubic.

        padding_mode : string (default is zeros)
            Support padding modes for outside grid values: `zeros`(default), `border`, `reflection`.
            zeros: use 0 for out-of-bound grid locations, border: use border values for out-of-bound grid locations,
            reflection: use values at locations reflected by the border for out-of-bound grid locations.
            If index 0 represents the margin pixel, the reflected value at index -1 will be the same as the value at index 1.
            For location far away from the border, it will keep being reflected until becoming in bound.
            If pixel location x = -3.5 reflects by border -1 and becomes x' = 1.5, then reflects by border 1 and becomes x'' = 0.5.

    Inputs
        X (differentiable) : T1
            4-D tensor of shape (N, C, H, W), where N is the batch size, C is the numbers of channels,
            H and W are the height and width of the input data.

        grid (non-differentiable) : T1
            Input offset, 4-D tensor of shape (N, H_out, W_out, 2),
            where H_out and W_out are the height and width of grid and output,
            Grid specifies the sampling pixel locations normalized by the input spatial dimensions. Therefore,
            it should have most values in the range of [-1, 1].
            If grid has values outside the range of [-1, 1],
            the corresponding outputs will be handled as defined by padding_mode.

    Outputs
        Y (differentiable) : T2
            4-D tensor of shape (N, C, H_out, W_out).
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=2)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # domain is mmcv
    value, grid = values
    output = F.grid_sample(value, grid, align_corners=False)
    return output


def Not_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [value] = values
    return ~value


def HardSigmoid_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    HardSigmoid takes one input data (Tensor) and produces one output data (Tensor) where the HardSigmoid function,
    y = max(0, min(1, alpha * x + beta)), is applied to the tensor elementwise.

    Attributes
        alpha : float (default is 0.2)
            Value of alpha.

        beta : float (default is 0.5)
            Value of beta.

    Inputs
        X (differentiable) : T
            Input tensor

    Outputs
        Y (differentiable) : T
            Output tensor
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    alpha = GET_ATTRIBUTE_FROM_OPERATION(op, 'alpha', default=0.2)
    beta = GET_ATTRIBUTE_FROM_OPERATION(op, 'beta', default=0.5)
    [value] = values
    value = alpha * value + beta
    return torch.clip(value, 0, 1)


def HardSwish_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    HardSwish takes one input data (Tensor) and produces one output data (Tensor) where the HardSwish function,
        y = x * max(0, min(1, alpha * x + beta)) = x * HardSigmoid<alpha, beta>(x),
        where alpha = 1/6 and beta = 0.5, is applied to the tensor elementwise.

    Inputs
        X (differentiable) : T
            Input tensor

    Outputs
        Y (differentiable) : T
        Output tensor
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [value] = values
    return F.hardswish(value)


def GRU_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Computes an one-layer GRU. This operator is usually supported via some
    custom implementation such as CuDNN.
    只支持 pytorch 导出来的 GRU 啊亲; 必须要 6 个输入 Variable
    Notations:
        X - input tensor
        z - update gate
        r - reset gate
        h - hidden gate
        t - time step (t-1 means previous time step)
        W[zrh] - W parameter weight matrix for update, reset, and hidden gates
        R[zrh] - R recurrence weight matrix for update, reset, and hidden gates
        Wb[zrh] - W bias vectors for update, reset, and hidden gates
        Rb[zrh] - R bias vectors for update, reset, and hidden gates
        WB[zrh] - W parameter weight matrix for backward update, reset, and hidden gates
        RB[zrh] - R recurrence weight matrix for backward update, reset, and hidden gates
        WBb[zrh] - W bias vectors for backward update, reset, and hidden gates
        RBb[zrh] - R bias vectors for backward update, reset, and hidden gates
        H - Hidden state
        num_directions - 2 if direction == bidirectional else 1
    Activation functions:
        Relu(x)                - max(0, x)
        Tanh(x)                - (1 - e^{-2x})/(1 + e^{-2x})
        Sigmoid(x)             - 1/(1 + e^{-x})
    (NOTE: Below are optional)
        Affine(x)              - alpha*x + beta
        LeakyRelu(x)           - x if x >= 0 else alpha * x
        ThresholdedRelu(x)     - x if x >= alpha else 0
        ScaledTanh(x)          - alpha*Tanh(beta*x)
        HardSigmoid(x)         - min(max(alpha*x + beta, 0), 1)
        Elu(x)                 - x if x >= 0 else alpha*(e^x - 1)
        Softsign(x)            - x/(1 + |x|)
        Softplus(x)            - log(1 + e^x)
    Equations (Default: f=Sigmoid, g=Tanh):
        - zt = f(Xt*(Wz^T) + Ht-1*(Rz^T) + Wbz + Rbz)
        - rt = f(Xt*(Wr^T) + Ht-1*(Rr^T) + Wbr + Rbr)
        - ht = g(Xt*(Wh^T) + (rt (.) Ht-1)*(Rh^T) + Rbh + Wbh) # default, when linear_before_reset = 0
        - ht = g(Xt*(Wh^T) + (rt (.) (Ht-1*(Rh^T) + Rbh)) + Wbh) # when linear_before_reset != 0
        - Ht = (1 - zt) (.) ht + zt (.) Ht-1
    This operator has optional inputs/outputs. See the doc for more details about the representation of optional arguments.
    An empty string may be used in the place of an actual argument's name to indicate a missing argument.
    Trailing optional arguments (those not followed by an argument that is present) may also be simply omitted.
    Version
    This version of the operator has been available since version 14 of the default ONNX operator set.
    Other versions of this operator: 1, 3, 7
    Attributes
        activation_alpha : list of floats
            Optional scaling values used by some activation functions.
            The values are consumed in the order of activation functions,
            for example (f, g, h) in LSTM.
            Default values are the same as of corresponding ONNX operators.For example with LeakyRelu,
            the default alpha is 0.01.
        activation_beta : list of floats
            Optional scaling values used by some activation functions.
            The values are consumed in the order of activation functions,
            for example (f, g, h) in LSTM.
            Default values are the same as of corresponding ONNX operators.
        activations : list of strings
            A list of 2 (or 4 if bidirectional) activation functions for update, reset, and hidden gates.
            The activation functions must be one of the activation functions specified above.
            Optional: See the equations for default if not specified.
        clip : float
            Cell clip threshold.
            Clipping bounds the elements of a tensor in the range of [-threshold, +threshold]
            and is applied to the input of activations. No clip if not specified.
        direction : string (default is forward)
            Specify if the RNN is forward, reverse, or bidirectional.
            Must be one of forward (default), reverse, or bidirectional.
        hidden_size : int
            Number of neurons in the hidden layer
        layout : int (default is 0)
            The shape format of inputs X, initial_h and outputs Y, Y_h.
            If 0, the following shapes are expected:
                X.shape = [seq_length, batch_size, input_size],
                Y.shape = [seq_length, num_directions, batch_size, hidden_size],
                initial_h.shape = Y_h.shape = [num_directions, batch_size, hidden_size].
            If 1, the following shapes are expected:
                X.shape = [batch_size, seq_length, input_size],
                Y.shape = [batch_size, seq_length, num_directions, hidden_size],
                initial_h.shape = Y_h.shape = [batch_size, num_directions, hidden_size].
        linear_before_reset : int (default is 0)
            When computing the output of the hidden gate,
            apply the linear transformation before multiplying by the output of the reset gate.
    Inputs (3 - 6)
        X (differentiable) : T
            The input sequences packed (and potentially padded) into one 3-D tensor with the shape of
            `[seq_length, batch_size, input_size]`.
        W (differentiable) : T
            The weight tensor for the gates.
            Concatenation of `W[zrh]` and `WB[zrh]` (if bidirectional) along dimension 0.
            This tensor has shape `[num_directions, 3*hidden_size, input_size]`.
        R (differentiable) : T
            The recurrence weight tensor.
            Concatenation of `R[zrh]` and `RB[zrh]` (if bidirectional) along dimension 0.
            This tensor has shape `[num_directions, 3*hidden_size, hidden_size]`.
        B (optional, differentiable) : T
            The bias tensor for the gates.
            Concatenation of `[Wb[zrh], Rb[zrh]]` and `[WBb[zrh], RBb[zrh]]` (if bidirectional) along dimension 0.
            This tensor has shape `[num_directions, 6*hidden_size]`. Optional: If not specified - assumed to be 0
        sequence_lens (optional, non-differentiable) : T1
            Optional tensor specifying lengths of the sequences in a batch.
            If not specified - assumed all sequences in the batch to have length `seq_length`.
            It has shape `[batch_size]`.
        initial_h (optional, non-differentiable) : T
            Optional initial value of the hidden.
            If not specified - assumed to be 0.
            It has shape `[num_directions, batch_size, hidden_size]`.
    Outputs (0 - 2)
        Y (optional, differentiable) : T
            A tensor that concats all the intermediate output values of the hidden.
            It has shape `[seq_length, num_directions, batch_size, hidden_size]`.
        Y_h (optional, differentiable) : T
            The last output value of the hidden.
            It has shape `[num_directions, batch_size, hidden_size]`.
    Type Constraints
        T : tensor(float16), tensor(float), tensor(double)
    Constrain input and output types to float tensors.
        T1 : tensor(int32)
    Constrain seq_lens to integer tensor.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=6)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # first 3 are mandatory input
    x, w, r = values[:3]
    b = GET_VALUE_FROM_INPUTS(values, 3)
    seq_len = GET_VALUE_FROM_INPUTS(values, 4)
    initial_h = GET_VALUE_FROM_INPUTS(values, 5)

    # sequence length will be dropped without warrning.
    # if seq_len is not None: raise NotImplementedError('PPQ do not support LSTM with explicite length.')

    # check attributes
    activation_alpha = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activation_alpha', default=None)
    activation_beta = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activation_beta', default=None)
    activations = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activations', default=None)
    clip = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='clip', default=None)
    direction = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='direction', default='forward')
    hidden_size = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='hidden_size', compulsive=True)
    layout = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='layout', default=0)
    linear_before_reset = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='linear_before_reset', default=0)
    if linear_before_reset == 0:
        # torch.GRU only support linear_before_reset != 0
        raise NotImplementedError('PPQ do not support GRU with linear_before_reset == 1.')
    if activation_alpha is not None:
        raise NotImplementedError('PPQ do not support GRU with cutimized activation.')
    if activation_beta is not None:
        raise NotImplementedError('PPQ do not support GRU with cutimized activation.')
    if activations is not None:
        raise NotImplementedError('PPQ do not support GRU with cutimized activation.')

    # flag
    bidirectional = direction == 'bidirectional'
    has_bias = b is not None
    batch_first = layout == 1
    batch_size = x.shape[0] if batch_first else x.shape[1]

    # create flatten weights:
    if GRU_FLATTEN_WEIGHT_ATTRIB not in op.attributes:
        forward_w = torch.cat(
            [
                w[0][hidden_size * 1 : hidden_size * 2],
                w[0][hidden_size * 0 : hidden_size * 1],
                w[0][hidden_size * 2 : hidden_size * 3],
            ],
            dim=0,
        ).contiguous()
        forward_r = torch.cat(
            [
                r[0][hidden_size * 1 : hidden_size * 2],
                r[0][hidden_size * 0 : hidden_size * 1],
                r[0][hidden_size * 2 : hidden_size * 3],
            ],
            dim=0,
        ).contiguous()
        if has_bias:
            forward_bias_1 = torch.cat(
                [
                    b[0, hidden_size * 1 : hidden_size * 2],
                    b[0, hidden_size * 0 : hidden_size * 1],
                    b[0, hidden_size * 2 : hidden_size * 3],
                ]
            ).contiguous()
            forward_bias_2 = torch.cat(
                [
                    b[0, hidden_size * 4 : hidden_size * 5],
                    b[0, hidden_size * 3 : hidden_size * 4],
                    b[0, hidden_size * 5 : hidden_size * 6],
                ]
            ).contiguous()
        if bidirectional == True:
            reverse_w = torch.cat(
                [
                    w[1][hidden_size * 1 : hidden_size * 2],
                    w[1][hidden_size * 0 : hidden_size * 1],
                    w[1][hidden_size * 2 : hidden_size * 3],
                ],
                dim=0,
            ).contiguous()
            reverse_r = torch.cat(
                [
                    r[1][hidden_size * 1 : hidden_size * 2],
                    r[1][hidden_size * 0 : hidden_size * 1],
                    r[1][hidden_size * 2 : hidden_size * 3],
                ],
                dim=0,
            ).contiguous()
            if has_bias:
                reverse_bias_1 = torch.cat(
                    [
                        b[1, hidden_size * 1 : hidden_size * 2],
                        b[1, hidden_size * 0 : hidden_size * 1],
                        b[1, hidden_size * 2 : hidden_size * 3],
                    ]
                ).contiguous()
                reverse_bias_2 = torch.cat(
                    [
                        b[1, hidden_size * 4 : hidden_size * 5],
                        b[1, hidden_size * 3 : hidden_size * 4],
                        b[1, hidden_size * 5 : hidden_size * 6],
                    ]
                ).contiguous()

        flatten_weight = [forward_w, forward_r]
        if has_bias:
            flatten_weight = [forward_w, forward_r, forward_bias_1, forward_bias_2]
        if bidirectional:
            flatten_weight = [forward_w, forward_r, reverse_w, reverse_r]
        if bidirectional and has_bias:
            flatten_weight = [
                forward_w,
                forward_r,
                forward_bias_1,
                forward_bias_2,
                reverse_w,
                reverse_r,
                reverse_bias_1,
                reverse_bias_2,
            ]
        op.set_extension_attrib(GRU_FLATTEN_WEIGHT_ATTRIB, flatten_weight)

    s = 2 if bidirectional else 1
    # if initial_h is None:
    #     initial_h = torch.zeros(size=[s, x.shape[1], x.shape[2]], device=x.device, dtype=torch.float32)

    if initial_h is None:
        h0 = torch.zeros(s, batch_size, hidden_size, device=x.device, dtype=x.dtype)
    else:
        # 保证 3-D：[1, batch, hidden]
        if initial_h.dim() == 2:
            h0 = initial_h.unsqueeze(0)  # [batch, hidden] -> [1, batch, hidden]
        elif initial_h.dim() == 1:
            h0 = initial_h.view(1, 1, -1).expand(1, batch_size, -1)
        else:
            h0 = initial_h

    result = _VF.gru(
        x,  # x
        h0,  # initial hidden state
        op._detail[GRU_FLATTEN_WEIGHT_ATTRIB],  # flatten weights
        has_bias,  # has bias
        1,  # num of layer
        0.0,  # dropout
        False,  # training flag
        bidirectional,  # bidirectional
        False,
    )  # batch first

    hidden_vector, last_state = result
    return hidden_vector.unsqueeze(1), last_state


def LSTM_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Computes an one-layer LSTM. This operator is usually supported via some
    custom implementation such as CuDNN.

    只支持 pytorch 导出来的 LSTM 啊亲; 必须要 7 个输入 Variable

    Computes an one-layer LSTM. This operator is usually supported via some custom implementation such as CuDNN.

    Notations:

    X - input tensor

    i - input gate

    o - output gate

    f - forget gate

    c - cell gate

    t - time step (t-1 means previous time step)

    W[iofc] - W parameter weight matrix for input, output, forget, and cell gates

    R[iofc] - R recurrence weight matrix for input, output, forget, and cell gates

    Wb[iofc] - W bias vectors for input, output, forget, and cell gates

    Rb[iofc] - R bias vectors for input, output, forget, and cell gates

    P[iof] - P peephole weight vector for input, output, and forget gates

    WB[iofc] - W parameter weight matrix for backward input, output, forget, and cell gates

    RB[iofc] - R recurrence weight matrix for backward input, output, forget, and cell gates

    WBb[iofc] - W bias vectors for backward input, output, forget, and cell gates

    RBb[iofc] - R bias vectors for backward input, output, forget, and cell gates

    PB[iof] - P peephole weight vector for backward input, output, and forget gates

    H - Hidden state

    num_directions - 2 if direction == bidirectional else 1

    Activation functions:

    Relu(x)                - max(0, x)

    Tanh(x)                - (1 - e^{-2x})/(1 + e^{-2x})

    Sigmoid(x)             - 1/(1 + e^{-x})

    (NOTE: Below are optional)

    Affine(x)              - alpha*x + beta

    LeakyRelu(x)           - x if x >= 0 else alpha * x

    ThresholdedRelu(x)     - x if x >= alpha else 0

    ScaledTanh(x)          - alpha*Tanh(beta*x)

    HardSigmoid(x)         - min(max(alpha*x + beta, 0), 1)

    Elu(x)                 - x if x >= 0 else alpha*(e^x - 1)

    Softsign(x)            - x/(1 + |x|)

    Softplus(x)            - log(1 + e^x)
    Equations (Default: f=Sigmoid, g=Tanh, h=Tanh):

    - it = f(Xt*(Wi^T) + Ht-1*(Ri^T) + Pi (.) Ct-1 + Wbi + Rbi)

    - ft = f(Xt*(Wf^T) + Ht-1*(Rf^T) + Pf (.) Ct-1 + Wbf + Rbf)

    - ct = g(Xt*(Wc^T) + Ht-1*(Rc^T) + Wbc + Rbc)

    - Ct = ft (.) Ct-1 + it (.) ct

    - ot = f(Xt*(Wo^T) + Ht-1*(Ro^T) + Po (.) Ct + Wbo + Rbo)

    - Ht = ot (.) h(Ct)
    This operator has optional inputs/outputs.
    See the doc for more details about the representation of optional arguments.
    An empty string may be used in the place of an actual argument's name to indicate a missing argument.
    Trailing optional arguments (those not followed by an argument that is present) may also be simply omitted.

    Version
    This version of the operator has been available since version 7 of the default ONNX operator set.

    Attributes
        activation_alpha : list of floats
            Optional scaling values used by some activation functions.
            The values are consumed in the order of activation functions,
                for example (f, g, h) in LSTM.

            Default values are the same as of corresponding ONNX operators.For example with LeakyRelu, the default alpha is 0.01.

        activation_beta : list of floats
            Optional scaling values used by some activation functions.
            The values are consumed in the order of activation functions,
            for example (f, g, h) in LSTM.

            Default values are the same as of corresponding ONNX operators.

        activations : list of strings
            A list of 3 (or 6 if bidirectional) activation functions for input,
            output, forget, cell, and hidden.

            The activation functions must be one of the activation functions specified above.
            Optional: See the equations for default if not specified.

        clip : float
            Cell clip threshold. Clipping bounds the elements of a tensor in the range of
            [-threshold, +threshold] and is applied to the input of activations.
            No clip if not specified.

        direction : string (default is forward)
            Specify if the RNN is forward, reverse, or bidirectional.
            Must be one of forward (default), reverse, or bidirectional.

        hidden_size : int
            Number of neurons in the hidden layer

        input_forget : int (default is 0)
            Couple the input and forget gates if 1.

    Inputs (3 - 8)
        X : T
            The input sequences packed (and potentially padded) into one 3-D tensor
                with the shape of `[seq_length, batch_size, input_size]`.

        W : T
            The weight tensor for the gates. Concatenation of `W[iofc]` and `WB[iofc]`
            (if bidirectional) along dimension 0. The tensor has shape `[num_directions, 4*hidden_size, input_size]`.

        R : T
            The recurrence weight tensor. Concatenation of `R[iofc]` and `RB[iofc]` (if bidirectional) along dimension 0.
            This tensor has shape `[num_directions, 4*hidden_size, hidden_size]`.

        B (optional) : T
            The bias tensor for input gate. Concatenation of `[Wb[iofc], Rb[iofc]]`,
            and `[WBb[iofc], RBb[iofc]]` (if bidirectional) along dimension 0.

            This tensor has shape `[num_directions, 8*hidden_size]`.
            Optional: If not specified - assumed to be 0.

        sequence_lens (optional) : T1
            Optional tensor specifying lengths of the sequences in a batch.
            If not specified - assumed all sequences in the batch to have length `seq_length`.
            It has shape `[batch_size]`.

        initial_h (optional) : T
            Optional initial value of the hidden.
            If not specified - assumed to be 0.
            It has shape `[num_directions, batch_size, hidden_size]`.

        initial_c (optional) : T
            Optional initial value of the cell.
            If not specified - assumed to be 0.
            It has shape `[num_directions, batch_size, hidden_size]`.

        P (optional) : T
            The weight tensor for peepholes.
            Concatenation of `P[iof]` and `PB[iof]` (if bidirectional) along dimension 0.
            It has shape `[num_directions, 3*hidde_size]`. Optional: If not specified - assumed to be 0.

    Outputs (0 - 3)
        Y (optional) : T
            A tensor that concats all the intermediate output values of the hidden.
            It has shape `[seq_length, num_directions, batch_size, hidden_size]`.

        Y_h (optional) : T
            The last output value of the hidden.
            It has shape `[num_directions, batch_size, hidden_size]`.

        Y_c (optional) : T
            The last output value of the cell.
            It has shape `[num_directions, batch_size, hidden_size]`.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=8)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    # first 3 are mandatory input
    x, w, r = values[:3]
    b = GET_VALUE_FROM_INPUTS(values, 3)
    seq_len = GET_VALUE_FROM_INPUTS(values, 4)
    initial_h = GET_VALUE_FROM_INPUTS(values, 5)
    initial_c = GET_VALUE_FROM_INPUTS(values, 6)
    p = GET_VALUE_FROM_INPUTS(values, 7)
    if p is not None:
        raise NotImplementedError('PPQ do not support LSTM with peepholes.')

    # sequence length will be dropped without warrning.
    # if seq_len is not None: raise NotImplementedError('PPQ do not support LSTM with explicite length.')

    # check attributes
    activation_alpha = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activation_alpha', default=None)
    activation_beta = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activation_beta', default=None)
    activations = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='activations', default=None)
    clip = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='clip', default=None)
    direction = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='direction', default='forward')
    hidden_size = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='hidden_size', compulsive=True)
    input_forget = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='input_forget', default=0)
    layout = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='layout', default=0)
    if layout != 0:
        raise NotImplementedError('PPQ do not support LSTM with layout != 1.')
    if activation_alpha is not None:
        raise NotImplementedError('PPQ do not support LSTM with cutimized activation.')
    if activation_beta is not None:
        raise NotImplementedError('PPQ do not support LSTM with cutimized activation.')
    if activations is not None:
        raise NotImplementedError('PPQ do not support LSTM with cutimized activation.')

    # flag
    bidirectional = direction == 'bidirectional'
    has_bias = b is not None

    if direction == 'reverse':
        raise NotImplementedError('GRU do not support reverse mode now.')

    # create flatten weights:
    if LSTM_FLATTEN_WEIGHT_ATTRIB not in op.attributes:
        forward_w = torch.cat(
            [
                w[0][hidden_size * 0 : hidden_size * 1],
                w[0][hidden_size * 2 : hidden_size * 3],
                w[0][hidden_size * 3 : hidden_size * 4],
                w[0][hidden_size * 1 : hidden_size * 2],
            ],
            dim=0,
        ).contiguous()
        forward_r = torch.cat(
            [
                r[0][hidden_size * 0 : hidden_size * 1],
                r[0][hidden_size * 2 : hidden_size * 3],
                r[0][hidden_size * 3 : hidden_size * 4],
                r[0][hidden_size * 1 : hidden_size * 2],
            ],
            dim=0,
        ).contiguous()
        if has_bias:
            forward_bias_1 = torch.cat(
                [
                    b[0, hidden_size * 0 : hidden_size * 1],
                    b[0, hidden_size * 2 : hidden_size * 3],
                    b[0, hidden_size * 3 : hidden_size * 4],
                    b[0, hidden_size * 1 : hidden_size * 2],
                ]
            ).contiguous()
            forward_bias_2 = torch.cat(
                [
                    b[0, hidden_size * 4 : hidden_size * 5],
                    b[0, hidden_size * 6 : hidden_size * 7],
                    b[0, hidden_size * 7 : hidden_size * 8],
                    b[0, hidden_size * 5 : hidden_size * 6],
                ]
            ).contiguous()
        if bidirectional == True:
            reverse_w = torch.cat(
                [
                    w[1][hidden_size * 0 : hidden_size * 1],
                    w[1][hidden_size * 2 : hidden_size * 3],
                    w[1][hidden_size * 3 : hidden_size * 4],
                    w[1][hidden_size * 1 : hidden_size * 2],
                ],
                dim=0,
            ).contiguous()
            reverse_r = torch.cat(
                [
                    r[1][hidden_size * 0 : hidden_size * 1],
                    r[1][hidden_size * 2 : hidden_size * 3],
                    r[1][hidden_size * 3 : hidden_size * 4],
                    r[1][hidden_size * 1 : hidden_size * 2],
                ],
                dim=0,
            ).contiguous()
            if has_bias:
                reverse_bias_1 = torch.cat(
                    [
                        b[1, hidden_size * 0 : hidden_size * 1],
                        b[1, hidden_size * 2 : hidden_size * 3],
                        b[1, hidden_size * 3 : hidden_size * 4],
                        b[1, hidden_size * 1 : hidden_size * 2],
                    ]
                ).contiguous()
                reverse_bias_2 = torch.cat(
                    [
                        b[1, hidden_size * 4 : hidden_size * 5],
                        b[1, hidden_size * 6 : hidden_size * 7],
                        b[1, hidden_size * 7 : hidden_size * 8],
                        b[1, hidden_size * 5 : hidden_size * 6],
                    ]
                ).contiguous()

        flatten_weight = [forward_w, forward_r]
        if has_bias:
            flatten_weight = [forward_w, forward_r, forward_bias_1, forward_bias_2]
        if bidirectional:
            flatten_weight = [forward_w, forward_r, reverse_w, reverse_r]
        if bidirectional and has_bias:
            flatten_weight = [
                forward_w,
                forward_r,
                forward_bias_1,
                forward_bias_2,
                reverse_w,
                reverse_r,
                reverse_bias_1,
                reverse_bias_2,
            ]
        op.set_extension_attrib(LSTM_FLATTEN_WEIGHT_ATTRIB, flatten_weight)
    # end if

    s = 2 if bidirectional else 1
    if initial_h is None:
        initial_h = torch.zeros(size=[s, x.shape[1], hidden_size], device=x.device, dtype=torch.float32)

    if initial_c is None:
        initial_c = torch.zeros(size=[s, x.shape[1], hidden_size], device=x.device, dtype=torch.float32)

    result = _VF.lstm(
        x.contiguous(),  # x
        (initial_h.contiguous(), initial_c.contiguous()),  # initial hidden state
        op._detail[LSTM_FLATTEN_WEIGHT_ATTRIB],  # flatten weights
        has_bias,  # has bias
        1,  # num of layer
        0.0,  # dropout
        False,  # training flag
        bidirectional,  # bidirectional
        False,
    )  # batch first

    hs, h, c = result
    if bidirectional:
        hs = hs.reshape((hs.shape[0], hs.shape[1], 2, hs.shape[-1] // 2))
        hs = hs.permute((0, 2, 1, 3))
    else:
        hs = hs.reshape((hs.shape[0], hs.shape[1], 1, hs.shape[-1]))
        hs = hs.permute((0, 2, 1, 3))
    return hs, h, c


def Neg_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """
    Neg takes one input data (Tensor) and produces one output data (Tensor)
    where each element flipped sign, y = -x, is applied to the tensor elementwise.

    Inputs
        X (differentiable) : T
        Input tensor

    Outputs
        Y (differentiable) : T
        Output tensor

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return -x


def Sigmoid_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    Sigmoid takes one input data (Tensor) and produces one output data (Tensor) where the sigmoid function,
        y = 1 / (1 + exp(-x)), is applied to the tensor elementwise.


    Inputs
        X (differentiable) : T
        Input tensor

    Outputs
        Y (differentiable) : T
        Output tensor

    Args:
        op (Operation): [description]
        values (List[torch.Tensor]): [description]
        ctx (TorchBackendContext, optional): [description]. Defaults to None.

    Returns:
        torch.Tensor: [description]
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    return torch.sigmoid(values[0])


def PPQDeviceSwitch_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    [value] = values
    return value.to(ctx.executing_device)


def InsertZeros_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Insert zeros between spatial dimensions of input tensor.

    This operation inserts zeros between spatial dimensions of the input tensor.
    For input tensor with shape [N, C, *spatial_dims], output shape will be
    [N, C, *new_spatial_dims] where new_spatial_dims[i] = spatial_dims[i] + (stride[i] - 1) * (spatial_dims[i] - 1) + output_padding[i].

    Attributes:
        stride: int or list of int, stride for spatial dimensions.
        output_padding: int or list of int, output padding for spatial dimensions (default 0).
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    x = values[0]
    if x is None:
        raise ValueError(f'InsertZeros_forward: input tensor is None for op {op.name}')

    # Get stride attribute
    stride = op.attributes.get('stride', 1)
    # Get output_padding attribute (default 0)
    output_padding = op.attributes.get('output_padding', 0)

    # Determine number of spatial dimensions
    num_spatial_dims = x.dim() - 2  # exclude batch and channel dimensions

    # Normalize stride to list
    if isinstance(stride, int):
        stride_list = [stride] * num_spatial_dims
    elif isinstance(stride, list):
        if len(stride) != num_spatial_dims:
            raise ValueError(
                f'Stride list length ({len(stride)}) does not match number of spatial dimensions ({num_spatial_dims})'
            )
        stride_list = stride
    else:
        raise ValueError(f'Invalid stride attribute: {stride}')

    # Normalize output_padding to list
    if isinstance(output_padding, int):
        output_padding_list = [output_padding] * num_spatial_dims
    elif isinstance(output_padding, list):
        if len(output_padding) != num_spatial_dims:
            raise ValueError(
                f'Output padding list length ({len(output_padding)}) does not match '
                f'number of spatial dimensions ({num_spatial_dims})'
            )
        output_padding_list = output_padding
    else:
        raise ValueError(f'Invalid output_padding attribute: {output_padding}')

    # Get input shape
    batch, channels = x.shape[0], x.shape[1]
    spatial_dims = x.shape[2:]

    # Calculate output dimensions: (dim - 1) * stride + 1 + output_padding
    new_spatial_dims = []
    for dim, s, op_val in zip(spatial_dims, stride_list, output_padding_list):
        new_dim = dim + (s - 1) * (dim - 1) + op_val
        new_spatial_dims.append(new_dim)

    # Create output tensor
    output_shape = [batch, channels] + new_spatial_dims
    output = torch.zeros(output_shape, dtype=x.dtype, device=x.device)

    # Place input values at strided positions, but not in the output_padding region
    # For each spatial dimension, indices are: 0, stride, 2*stride, ... up to (dim-1)*stride
    # But we need to ensure indices don't go into the output_padding region
    # Equivalent to: indices = torch.arange(0, dim * stride, stride) for each dimension

    # Generate indices for each dimension
    dim_indices = []
    for i, (dim, s, op_val) in enumerate(zip(spatial_dims, stride_list, output_padding_list)):
        # Generate indices: 0, s, 2s, ..., (dim-1)*s
        indices = torch.arange(0, dim * s, s, device=x.device)
        # Ensure indices don't go into output_padding region
        # new_dim = dim + (s-1)*(dim-1) + op_val
        # max_idx = new_dim - op_val = dim + (s-1)*(dim-1)
        max_idx = new_spatial_dims[i] - op_val
        indices = indices[indices < max_idx]
        dim_indices.append(indices)

    # Create meshgrid for all spatial dimensions
    if num_spatial_dims == 1:
        # 1D case
        idx_h = dim_indices[0]
        for i in range(batch):
            for c in range(channels):
                output[i, c, idx_h] = x[i, c, : len(idx_h)]
    elif num_spatial_dims == 2:
        # 2D case
        idx_h, idx_w = dim_indices
        h_grid, w_grid = torch.meshgrid(idx_h, idx_w, indexing='ij')
        for i in range(batch):
            for c in range(channels):
                output[i, c, h_grid, w_grid] = x[i, c, : h_grid.shape[0], : w_grid.shape[1]]
    elif num_spatial_dims == 3:
        # 3D case
        idx_d, idx_h, idx_w = dim_indices
        d_grid, h_grid, w_grid = torch.meshgrid(idx_d, idx_h, idx_w, indexing='ij')
        for i in range(batch):
            for c in range(channels):
                output[i, c, d_grid, h_grid, w_grid] = x[i, c, : d_grid.shape[0], : h_grid.shape[1], : w_grid.shape[2]]
    else:
        raise ValueError(f'Unsupported number of spatial dimensions: {num_spatial_dims}')

    return output


def Identity_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    return values[0]


def Onehot_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Produces a one-hot tensor based on inputs. The locations represented by
    the index values in the 'indices' input tensor will have 'on_value' and the
    other locations will have 'off_value' in the output tensor,

    where 'on_value' and 'off_value' are specified as part of required input argument 'values',
    which is a two-element tensor of format [off_value, on_value].

    The rank of the output tensor will be one greater than the rank of the input tensor.
    The additional dimension is for one-hot representation. The additional dimension will be inserted at the position specified by 'axis'.
    If 'axis' is not specified then then additional dimension will be inserted as the innermost dimension,
    i.e. axis=-1. The size of the additional dimension is specified by required scalar input 'depth'.

    The type of the output tensor is the same as the type of the 'values' input. Any entries in the 'indices'
    input tensor with values outside the range [-depth, depth-1] will result in one-hot representation
    with all 'off_value' values in the output tensor.

    when axis = 0:
    output[input[i, j, k], i, j, k] = 1 for all i, j, k and 0 otherwise.

    when axis = -1:
    output[i, j, k, input[i, j, k]] = 1 for all i, j, k and 0 otherwise.
    Version
    This version of the operator has been available since version 11 of the default ONNX operator set.

    Attributes
    axis : int (default is -1)
    (Optional) Axis along which one-hot representation in added. Default: axis=-1. axis=-1 means that
        the additional dimension will be inserted as the innermost/last dimension in the output tensor.
    Negative value means counting dimensions from the back. Accepted range is [-r-1, r] where r = rank(indices).

    Inputs
    indices (non-differentiable) : T1
        Input tensor containing indices. Any entries in the 'indices' input tensor with values outside the range [-depth, depth-1]
            will result in one-hot representation with all 'off_value' values in the output tensor.In case 'indices' is of non-integer type,
            the values will be casted to int64 before use.

    depth (non-differentiable) : T2
        Scalar specifying the number of classes in one-hot tensor.
        This is also the size of the one-hot dimension (specified by 'axis' attribute) added on in the output tensor.
            The values in the 'indices' input tensor are expected to be in the range [-depth, depth-1].
            In case 'depth' is of non-integer type, it will be casted to int64 before use.

    values (non-differentiable) : T3
        Rank 1 tensor containing exactly two elements,
        in the format [off_value, on_value], where 'on_value' is the value used for filling locations specified in 'indices' input tensor,
        and 'off_value' is the value used for filling locations other than those specified in 'indices' input tensor.

    Outputs
    output (non-differentiable) : T3
        Tensor of rank one greater than input tensor 'indices', i.e. rank(output) = rank(indices) + 1.
        The data type for the elements of the output tensor is the same as the type of input 'values' is used.
    """
    # implementation from https://github.com/ToriML/onnx2pytorch/blob/master/onnx2pytorch/operations/onehot.py
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=3, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    axis = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axis', default=-1)
    indices, depth, values = values

    off_value, on_value = values
    out = F.one_hot(indices.to(int), depth.to(int).item())
    out = out * (on_value - off_value) + off_value

    rank = len(indices.shape)
    if axis < 0:
        axis += rank + 1
    if not rank == axis:  # permute only if dim not last dimension
        order = list(range(len(indices.shape)))
        order.insert(axis, -1)
        out = out.permute(order)
    return out


def Reciprocal_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    Reciprocal takes one input data (Tensor) and produces one output data (Tensor) where the reciprocal is,
        y = 1/x, is applied to the tensor elementwise.

    Version
        This version of the operator has been available since version 13 of the default ONNX operator set.

    Inputs
        X (differentiable) : T Input tensor
    Outputs
        Y (differentiable) : T Output tensor

    Constrain input and output types to float tensors.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return 1 / x


def LogSoftmax_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)

    x = Softmax_forward(op=op, values=values, ctx=ctx, kwargs=kwargs)
    x = Log_forward(op=op, values=[x], ctx=ctx, kwargs=kwargs)
    return x


def Sin_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Calculates the sine of the given input tensor, element-wise.

    Inputs
        input (differentiable) : T
            Input tensor

    Outputs
        output (differentiable) : T
            The sine of the input tensor computed element-wise

    Type Constraints
    T : tensor(float16), tensor(float), tensor(double)
    Constrain input and output types to float tensors.

    Args:
        op (Operation): _description_
        values (List[torch.Tensor]): _description_
        ctx (TorchBackendContext, optional): _description_. Defaults to None.

    Returns:
        torch.Tensor: _description_
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return torch.sin(x)


def Cos_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """Calculates the cosine of the given input tensor, element-wise.

    Inputs
        input (differentiable) : T
            Input tensor

    Outputs
        output (differentiable) : T
            The cosine of the input tensor computed element-wise

    Type Constraints
    T : tensor(float16), tensor(float), tensor(double)
    Constrain input and output types to float tensors.

    Args:
        op (Operation): _description_
        values (List[torch.Tensor]): _description_
        ctx (TorchBackendContext, optional): _description_. Defaults to None.

    Returns:
        torch.Tensor: _description_
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return torch.cos(x)


def Sum_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """
    Element-wise sum of each of the input tensors (with Numpy-style broadcasting support).
    All inputs and outputs must have the same data type.
    This operator supports multidirectional (i.e., Numpy-style) broadcasting;
    for more details please check the doc.

    Version
    This version of the operator has been available since version 13 of the default ONNX operator set.

    Other versions of this operator: 1, 6, 8

    Inputs (1 - ∞)
        data_0 (variadic, differentiable) : T
            List of tensors for sum.
    Outputs
        sum (differentiable) : Tq
            Output tensor.

    Type Constraints
        T : tensor(float16), tensor(float), tensor(double), tensor(bfloat16)
    Constrain input and output types to float tensors.

    Args:
        op (Operation): _description_
        values (List[torch.Tensor]): _description_
        ctx (TorchBackendContext, optional): _description_. Defaults to None.

    Returns:
        torch.Tensor: _description_
    """
    if op.platform != TargetPlatform.SOI:
        target_device = ctx.executing_device
    else:
        target_device = 'cpu'

    output = torch.zeros_like(values[0]).to(target_device)
    for value in values:
        output += value.to(target_device)
    return output


def Elu_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """
    Elu takes one input data (Tensor) and produces one output data (Tensor)
    where the function f(x) = alpha * (exp(x) - 1.) for x < 0, f(x) = x for x >= 0.,
    is applied to the tensor elementwise.

    Version
    This version of the operator has been available since version 6 of the default ONNX operator set.

    Other versions of this operator: 1

    Attributes
        alpha : float (default is 1.0)
            Coefficient of ELU.

    Inputs
        X (differentiable) : T
            1D input tensor

    Outputs
        Y (differentiable) : T
            1D output tensor

    Type Constraints
    T : tensor(float16), tensor(float), tensor(double)
    Constrain input and output types to float tensors.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    alpha = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='alpha', default=1.0)
    return F.elu(x, alpha=alpha)


def Erf_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    """
    Elu takes one input data (Tensor) and produces one output data (Tensor)
    where the function f(x) = alpha * (exp(x) - 1.) for x < 0, f(x) = x for x >= 0.,
    is applied to the tensor elementwise.

    Version
    This version of the operator has been available since version 6 of the default ONNX operator set.

    Other versions of this operator: 1

    Attributes
        alpha : float (default is 1.0)
            Coefficient of ELU.

    Inputs
        X (differentiable) : T
            1D input tensor

    Outputs
        Y (differentiable) : T
            1D output tensor

    Type Constraints
    T : tensor(float16), tensor(float), tensor(double)
    Constrain input and output types to float tensors.
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    return torch.erf(x)  # may require a higher version pytorch


def PPQBiasFusedMatMul_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """
    PPQ Special Edition of MatMul
        Matrix product that behaves like numpy.matmul:
        https://docs.scipy.org/doc/numpy-1.13.0/reference/generated/numpy.matmul.html

    Version
        This version of the operator has been available since version 13 of the default ONNX operator set.

        Other versions of this operator: 1, 9

    Inputs
        A (differentiable) : T
            N-dimensional matrix A

        B (differentiable) : T
            N-dimensional matrix B

        C (Optional) (differentiable) : T
            Bias Tensor Of MatMul

    Outputs
        Y (differentiable) : T
            Matrix multiply results from A * B

    Args:
        op (Operation): _description_
        values (List[torch.Tensor]): _description_
        ctx (TorchBackendContext, optional): _description_. Defaults to None.

    Returns:
        torch.Tensor: _description_
    """
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=2, max_num_of_input=3)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    output = torch.matmul(values[0], values[1])
    if len(values) == 3:
        output += values[-1]
    return output


def Swish_forward(op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [input_value] = values
    return F.silu(input_value)


DEFAULT_INVERSE_SIGMOID_EPS = 1e-5


def inverse_sigmoid_reference(x: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32 reference for ``InverseSigmoid``: clip to ``[0, 1]``, then ``log(max(x, eps) / max(1 - x, eps))``."""
    if x.dtype != torch.float32:
        raise TypeError(f'InverseSigmoid reference requires float32 input, got {x.dtype}')
    eps32 = float(torch.as_tensor(float(eps), dtype=torch.float32).item())
    xc = x.clamp(min=0.0, max=1.0)
    num = xc.clamp(min=eps32)
    denom = (1.0 - xc).clamp(min=eps32)
    return torch.log(num / denom)


def InverseSigmoid_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    """Inverse sigmoid after clip to ``[0, 1]``."""
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    [x] = values
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f'InverseSigmoid {op.name}: unsupported execution dtype {x.dtype}')
    orig_dtype = x.dtype
    eps = float(
        torch.as_tensor(float(op.attributes.get('eps', DEFAULT_INVERSE_SIGMOID_EPS)), dtype=torch.float32).item()
    )
    if not 0.0 < eps < 1.0:
        raise ValueError(f'InverseSigmoid {op.name}: eps={eps} out of range (0, 1)')
    return inverse_sigmoid_reference(x.float().contiguous(), eps).to(dtype=orig_dtype)


def _lpnorm_quantization(op: Operation) -> Optional[Tuple[int, float, float, list]]:
    """Symmetric int8 or int16 scales for the esp-dl LpNormalization kernel.

    Returns (bits, x_scale, y_scale, [x_cfg, y_cfg]), or None before calibration.
    """
    use_emulator = getattr(op, 'platform', None) in ESPDL_QUANT_PLATFORMS or os.environ.get(
        'ESPDL_LPNORM_DEVICE_EMULATE', '0'
    ) in ('1', 'true', 'True')
    if not use_emulator:
        return None
    in_cfg = list(getattr(op, 'input_quant_config', ()) or ())
    out_cfg = list(getattr(op, 'output_quant_config', ()) or ())
    if len(in_cfg) < 1 or len(out_cfg) < 1:
        return None
    x_cfg = _norm_dominant_config(in_cfg[0])
    y_cfg = _norm_dominant_config(out_cfg[0])
    configs = [x_cfg, y_cfg]
    for bits in (8, 16):
        scales = [_extract_sym_scale(cfg, bits) for cfg in configs]
        if all(s is not None for s in scales):
            return bits, scales[0], scales[1], configs
    if all(_extract_sym_scale(cfg, int(getattr(cfg, 'num_of_bits', 0))) is not None for cfg in configs):
        bit_widths = [int(getattr(cfg, 'num_of_bits', 0)) for cfg in configs]
        raise ValueError(
            f'LpNormalization {op.name} on esp-dl requires input and output to share one bit width '
            f'(8 or 16), got {bit_widths}.'
        )
    return None


def _decompose_lpnorm_scale(g: torch.Tensor, min_shift: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose positive fp32 gain g into 15-bit m in [16384, 32767] and shift in [min_shift, 31]."""
    bits_u32 = g.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    abs_bits = bits_u32 & 0x7FFFFFFF
    invalid = ((bits_u32 & 0x80000000) != 0) | (abs_bits == 0) | (abs_bits > 0x7F800000)
    is_inf = abs_bits == 0x7F800000

    exp_ieee = (bits_u32 >> 23) & 0xFF
    m_row = ((((bits_u32 >> 8) & 0x7FFF) | 0x8000) + 1) >> 1
    overflow = m_row == 32768
    m_row = torch.where(overflow, torch.full_like(m_row, 16384), m_row)
    exp_ieee = torch.where(overflow, exp_ieee + 1, exp_ieee)

    shift = 141 - exp_ieee
    too_small = shift < min_shift
    m_row = torch.where(too_small, torch.full_like(m_row, 32767), m_row)
    shift = torch.where(too_small, torch.full_like(shift, min_shift), shift)
    shift = shift.clamp(max=31)

    m_row = torch.where(is_inf, torch.full_like(m_row, 32767), m_row)
    shift = torch.where(is_inf, torch.full_like(shift, min_shift), shift)
    m_row = torch.where(invalid, torch.zeros_like(m_row), m_row)
    shift = torch.where(invalid, torch.full_like(shift, min_shift), shift)
    return m_row, shift


def _lpnorm_integer(
    x: torch.Tensor,
    p: int,
    pos_axis: int,
    quant: Tuple[int, float, float, list],
    min_shift: int,
    tile_shared_shift: bool = False,
) -> torch.Tensor:
    """Device fixed-point emulator matching esp-dl dl_lpnorm_c.cpp / P4 / S3 kernels."""
    bits, x_scale, y_scale, configs = quant
    x_cfg, y_cfg = configs
    orig_shape = x.shape
    orig_dtype = x.dtype
    device = x.device

    outer_num = math.prod(orig_shape[:pos_axis]) if pos_axis > 0 else 1
    reduce_len = orig_shape[pos_axis]
    inner_stride = math.prod(orig_shape[pos_axis + 1 :]) if pos_axis + 1 < x.ndim else 1

    x_scale_t = torch.tensor(x_scale, dtype=torch.float32, device=device)
    y_scale_t = torch.tensor(y_scale, dtype=torch.float32, device=device)
    x_3d = x.float().reshape(outer_num, reduce_len, inner_stride)
    x_codes = _norm_to_codes(x_3d, x_scale_t, x_cfg)

    if p == 1:
        acc = x_codes.abs().sum(dim=1, dtype=torch.int64)
    else:
        acc = (x_codes * x_codes).sum(dim=1, dtype=torch.int64)

    acc_f = _u64_to_fp32(acc)
    nz = acc > 0
    norm = acc_f if p == 1 else torch.sqrt(acc_f)

    e_y = int(round(math.log2(y_scale)))
    out_scale_t = _pow2_f32(-e_y, device)
    safe_norm = torch.where(nz, norm, torch.ones_like(norm))
    g = torch.where(nz, out_scale_t / safe_norm, torch.zeros_like(norm))

    m_c, s_c = _decompose_lpnorm_scale(g, min_shift)
    m_c = torch.where(nz, m_c, torch.zeros_like(m_c))
    s_c = torch.where(nz, s_c, torch.full_like(s_c, 31))

    if inner_stride == 1 or not tile_shared_shift:
        # Per-channel shift path: InnerReduce on all targets, and InnerKeep on ESP32-P4/S31
        # (ESP.SRCMB.*.Q.QACC) and generic C (dl_lpnorm_c.cpp).
        s_eff = torch.where(nz, s_c, torch.full_like(s_c, min_shift))
        prod = x_codes * m_c.unsqueeze(1)
        y_codes = _int64_shift_and_round(prod, s_eff.unsqueeze(1), y_cfg.rounding).clamp(
            int(y_cfg.quant_min), int(y_cfg.quant_max)
        )
        return (y_codes.to(torch.float32) * y_scale_t).reshape(orig_shape).to(dtype=orig_dtype)

    # ESP32-S3 (TIE728) InnerKeep path: lacks per-lane Q.QACC shift -> 16B-lane tile shift alignment
    # (s8 -> 16 lanes, s16 -> 8 lanes).
    tile_w = 16 if bits == 8 else 8
    pad = (-inner_stride) % tile_w
    if pad > 0:
        m_pad = F.pad(m_c, (0, pad), value=0)
        s_pad = F.pad(s_c, (0, pad), value=31)
    else:
        m_pad = m_c
        s_pad = s_c

    num_tiles = (inner_stride + pad) // tile_w
    m_tiles = m_pad.reshape(outer_num, num_tiles, tile_w)
    s_tiles = s_pad.reshape(outer_num, num_tiles, tile_w)

    s_tile = s_tiles.amin(dim=-1, keepdim=True).clamp(min=min_shift)
    ds = s_tiles - s_tile
    # TIE728 aligns m_tile using scalar round-half-up.
    ds_clamped = ds.clamp(min=1, max=15)
    m_aligned = (m_tiles + (torch.ones_like(ds_clamped) << (ds_clamped - 1))) >> ds_clamped
    m_tiles = torch.where(
        (m_tiles > 0) & (ds >= 16),
        torch.zeros_like(m_tiles),
        torch.where((m_tiles > 0) & (ds > 0), m_aligned, m_tiles),
    )

    m_final = m_tiles.reshape(outer_num, num_tiles * tile_w)[:, :inner_stride]
    s_final = s_tile.expand(outer_num, num_tiles, tile_w).reshape(outer_num, num_tiles * tile_w)[:, :inner_stride]

    prod = x_codes * m_final.unsqueeze(1)
    y_codes = _int64_shift_and_round(prod, s_final.unsqueeze(1), y_cfg.rounding).clamp(
        int(y_cfg.quant_min), int(y_cfg.quant_max)
    )
    return (y_codes.to(torch.float32) * y_scale_t).reshape(orig_shape).to(dtype=orig_dtype)


def _lpnorm_export_perm(op: Operation, ndim: int, ctx: Optional[TorchBackendContext]) -> Optional[List[int]]:
    """Return the physical layout perm ESP-DL export applies to ``op``'s input."""
    if not op.inputs:
        return None
    from esp_ppq.parser.espdl.layout_patterns import infer_graph_export_perms, infer_var_export_perm

    in_var = op.inputs[0]
    if ctx is not None and getattr(ctx, 'graph', None) is not None:
        if getattr(ctx, 'export_perms', None) is None:
            ctx.export_perms = infer_graph_export_perms(ctx.graph)
        perm = ctx.export_perms.get(in_var.name)
    else:
        perm = infer_var_export_perm(in_var, fallback_ndim=ndim)

    if perm is None or len(perm) != ndim or sorted(perm) != list(range(ndim)):
        return None
    return perm


def LpNormalization_forward(
    op: Operation, values: List[torch.Tensor], ctx: TorchBackendContext = None, **kwargs
) -> torch.Tensor:
    ASSERT_NUM_OF_INPUT(op=op, values=values, min_num_of_input=1, max_num_of_input=1)
    values = VALUE_TO_EXECUTING_DEVICE(op=op, ctx=ctx, values=values)
    [x] = values
    axis = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='axis', default=-1)
    p = GET_ATTRIBUTE_FROM_OPERATION(op=op, attribute='p', default=2)

    quant = _lpnorm_quantization(op)
    if quant is None or x.ndim == 0 or p not in (1, 2):
        return F.normalize(x, p=p, dim=axis)

    pos_axis = axis + x.ndim if axis < 0 else axis
    if pos_axis < 0 or pos_axis >= x.ndim:
        raise ValueError(f'LpNormalization {op.name}: axis={axis} out of range for rank {x.ndim}.')

    bits = quant[0]
    is_s3 = getattr(op, 'platform', None) in ESPDL_S3_PLATFORMS
    min_shift = 8 if (is_s3 and bits == 8) else 0
    perm = _lpnorm_export_perm(op, x.ndim, ctx) if is_s3 else None
    with torch.no_grad():
        if perm is not None and perm != list(range(x.ndim)):
            from esp_ppq.parser.espdl.espdl_graph_utils import get_inverse_transpose

            x_dev = x.permute(perm)
            dev_axis = perm.index(pos_axis)
            emulated = (
                _lpnorm_integer(x_dev, int(p), dev_axis, quant, min_shift=min_shift, tile_shared_shift=is_s3)
                .permute(get_inverse_transpose(perm))
                .contiguous()
            )
        else:
            emulated = _lpnorm_integer(x, int(p), pos_axis, quant, min_shift=min_shift, tile_shared_shift=is_s3)
    if not (torch.is_grad_enabled() and x.requires_grad):
        return emulated
    reference = F.normalize(x, p=p, dim=axis)
    return ste_keep_emulated_forward(emulated, reference)


DEFAULT_BACKEND_TABLE = {
    'Abs': Abs_forward,
    'AdaptiveAvgPool2d': AdaptiveAvgPool2d_forward,
    'And': And_forward,
    'Add': Add_forward,
    'ArgMax': ArgMax_forward,
    'Attention': Attention_forward,
    'AveragePool': AveragePool_forward,
    'BatchNormalization': BatchNormalization_forward,
    'Cast': Cast_forward,
    'Clip': Clip_forward,
    'Concat': Concat_forward,
    'Constant': Constant_forward,
    'ConstantOfShape': ConstantOfShape_forward,
    'Conv': Conv_forward,
    'ConvTranspose': ConvTranspose_forward,
    'Cos': Cos_forward,
    'Div': Eltwise_forward,
    'Equal': Equal_forward,
    'Exp': UnaryEltwise_forward,
    'Expand': Expand_forward,
    'Flatten': Flatten_forward,
    'Gather': Gather_forward,
    'GatherElements': Gather_forward,
    'GatherND': GatherND_forward,
    'Gelu': Gelu_forward,
    'Gemm': Gemm_forward,
    'grid_sampler': GridSampler_forward,
    'GlobalAveragePool': AveragePool_forward,
    'GlobalMaxPool': MaxPool2d_forward,
    'Greater': Greater_forward,
    'GreaterOrEqual': GreaterOrEqual_forward,
    'LayerNorm': LayerNorm_forward,  # mmdepoly op
    'LayerNormalization': LayerNorm_forward,
    'LeakyRelu': LeakyRelu_forward,
    'Less': Less_forward,
    'LessOrEqual': LessOrEqual_forward,
    'LogSoftmax': LogSoftmax_forward,
    'LpNormalization': LpNormalization_forward,
    'MatMul': MatMul_forward,
    'Max': Eltwise_forward,
    'MaxPool': MaxPool2d_forward,
    'Min': Eltwise_forward,
    'Mod': Mod_forward,
    'Mul': Mul_forward,
    'MultiHeadAttention': MultiHeadAttention_forward,
    'NonMaxSuppression': _NMS_forward,
    'NonZero': NonZero_forward,
    'Not': Not_forward,
    'Or': Or_forward,
    'Pad': Pad_forward,
    'PPQBiasFusedMatMul': PPQBiasFusedMatMul_forward,
    'PRelu': PRelu_forward,
    'Range': Range_forward,
    'ReduceL1': ReduceL1_forward,
    'ReduceL2': ReduceL2_forward,
    'ReduceMax': ReduceMax_forward,
    'ReduceMean': ReduceMean_forward,
    'ReduceMin': ReduceMin_forward,
    'ReduceProd': ReduceProd_forward,
    'ReduceSum': ReduceSum_forward,
    'ReduceSumSquare': ReduceSumSquare_forward,
    'ReduceLogSum': ReduceLogSum_forward,
    'ReduceLogSumExp': ReduceLogSumExp_forward,
    'Relu': UnaryEltwise_forward,
    'Reshape': Reshape_forward,
    'Resize': Resize_forward,
    'ReverseSequence': ReverseSequence_forward,
    'RotaryEmbedding': RotaryEmbedding_forward,
    'ScatterElements': ScatterElements_forward,
    'ScatterND': ScatterND_forward,
    'Shape': Shape_forward,
    'Sigmoid': UnaryEltwise_forward,
    'Sin': Sin_forward,
    'Slice': Slice_forward,
    'skipLayerNormPlugin': skipLayerNormPlugin_forward,
    'Softmax': Softmax_forward,
    'Softplus': Softplus_forward,
    'Split': Split_forward,
    'Squeeze': Squeeze_forward,
    'Sub': Eltwise_forward,
    'Tile': Tile_forward,
    'TopK': TopK_forward,
    'Transpose': Transpose_forward,
    'Unsqueeze': Unsqueeze_forward,
    'Where': Where_forward,
    'Xor': Xor_forward,
    'Sqrt': Sqrt_forward,
    'Log': Log_forward,
    'Floor': Floor_forward,
    'RoiAlign': RoiAlign_forward,
    'MMCVRoiAlign': MMCVRoiAlign_forward,
    'SpaceToDepth': SpaceToDepth_forward,
    'DepthToSpace': DepthToSpace_forward,
    'Scale': Scale_forward,  # caffe op
    'Tanh': Tanh_forward,
    'Tan': Tan_forward,
    'Pow': Pow_forward,
    'ChannelShuffle': ChannelShuffle_forward,  # caffe op
    'InstanceNormalization': InstanceNormalization_forward,
    'Parameter': Parameter_forward,  # caffe op
    'Interp': Interp_forward,  # caffe op
    'CaffeArgMax': CaffeArgMax_forward,  # caffe op
    'HardSigmoid': HardSigmoid_forward,
    'HardSwish': HardSwish_forward,
    'Neg': Neg_forward,
    'GRU': GRU_forward,
    'PPQDeviceSwitch': PPQDeviceSwitch_forward,
    'InsertZeros': InsertZeros_forward,
    'Identity': Identity_forward,
    'OneHot': Onehot_forward,
    'Reciprocal': Reciprocal_forward,
    'RMSNormalization': RMSNormalization_forward,
    'LSTM': LSTM_forward,
    'Sum': Sum_forward,
    'Elu': Elu_forward,
    'Erf': Erf_forward,
    'Swish': Swish_forward,
    'InverseSigmoid': InverseSigmoid_forward,
}
