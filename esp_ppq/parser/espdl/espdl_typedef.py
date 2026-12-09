import hashlib
from typing import List, Tuple, Union

import torch

from esp_ppq.core import OperationQuantizationConfig, SingletonMeta

ACTIVATION_OP_SET = {
    "Relu",
    "PRelu",
    "Sigmoid",
    "Tanh",
    "HardSwish",
    "HardSigmoid",
    "Elu",
    "Erf",
    "Gelu",
    "Clip",
    "Cast",
    "LeakyRelu",
    "Softplus",
    "Identity",
    "Swish",
    # Rewritten activation node used for bit-exact INT16 LUT deployment.
    # See esp_ppq.quantization.optim.EspdlLUTFusionPass.
    "LUT",
}

MATH_OP_SET = {
    "Abs",
    "Exp",
    "Log",
    "Sqrt",
    "Cos",
    "Sin",
    "Tan",
    "Not",
    "Floor",
    "Round",
    "Ceil",
    "Neg",
}

QUANT_OP_SET = {
    "RequantizeLinear",
    "QuantizeLinear",
    "DequantizeLinear",
    "QuantizeFloating",
    "DequantizeFloating",
}
PASSIVE_LAYOUT_OP_SET = ACTIVATION_OP_SET | QUANT_OP_SET | MATH_OP_SET
CONV_LAYOUT_OP_SET = {
    "Conv",
    "GlobalAveragePool",
    "AveragePool",
    "MaxPool",
    "ConvTranspose",
    "GlobalMaxPool",
    "DepthToSpace",
    "SpaceToDepth",
    "InsertZeros",
}
ADD_LIKE_OP_SET = {
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Max",
    "Min",
    "And",
    "Or",
    "Xor",
    "Equal",
    "Greater",
    "Less",
    "GreaterOrEqual",
    "LessOrEqual",
    "Pow",
    "Mod",
}
OTHER_OP_SET = {
    "MatMul",
    "Gemm",
    "Flatten",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Transpose",
    "Pad",
    "Concat",
    "Constant",
    "Gather",
    "GatherElements",
    "GatherND",
    "Shape",
    "ConstantOfShape",
    "ReverseSequence",
    "Expand",
    "LayerNorm",
    "LayerNormalization",
    "RMSNormalization",
    "RotaryEmbedding",
    "ScatterElements",
    "ScatterND",
    "TopK",
    "Where",
    "GRU",
    "LSTM",
    "Sum",
    "Attention",
    "InverseSigmoid",
}

SOFTMAX_LIKE_OP_SET = {"Softmax", "LogSoftmax", "Split"}
# Ops that normalize/operate along a single `axis` attribute, transformed like softmax.
LP_NORM_OP_SET = {"LpNormalization"}
REDUCE_OP_SET = {
    "ReduceL1",
    "ReduceL2",
    "ReduceMin",
    "ReduceMax",
    "ReduceProd",
    "ReduceSum",
    "ReduceMean",
    "ReduceSumSquare",
    "ReduceLogSum",
    "ReduceLogSumExp",
}
AXIS_TRANSFORM_OP_SET = SOFTMAX_LIKE_OP_SET | LP_NORM_OP_SET | REDUCE_OP_SET
# QUANT_EXCLUDE_OP_SET refers to operators that do not participate
# in the operations of quantize, dequantize, or requantize.
QUANT_EXCLUDE_OP_SET = {"Shape"}


class EspQuantType:
    F32 = "F32"
    S16 = "S16"
    S8 = "S8"
    W8A16 = "W8A16"


class LayoutAnnotation:
    NCHW = "NCHW"
    NHWC = "NHWC"
    HWCN = "HWCN"
    N16HWC16 = "(N/16)HWC16"
    N8HWC8 = "(N/8)HWC8"
    N16HWC16_UNALIGNED = "(N/16)HWC16_UNALIGNED"
    N8HWC8_UNALIGNED = "(N/8)HWC8_UNALIGNED"
    NCW = "NCW"
    NWC = "NWC"
    WCN = "WCN"
    N16WC16 = "(N/16)WC16"
    N8WC8 = "(N/8)WC8"
    N16WC16_UNALIGNED = "(N/16)WC16_UNALIGNED"
    N8WC8_UNALIGNED = "(N/8)WC8_UNALIGNED"
    UNKNOWN = "UNK"


class ExporterPatternInfo(metaclass=SingletonMeta):
    var_exponents = {}
    var_layout = {}
    var_permute = {}
    var_config = {}
    luts = {}
    lut_fingerprints = {}

    def reset(self):
        self.var_exponents = {}
        self.var_layout = {}
        self.var_permute = {}
        self.var_config = {}
        self.luts = {}
        self.lut_fingerprints = {}

    def get_var_exponents(self, var_name: str, default: List[int] = None) -> Union[int, List[int]]:
        return self.var_exponents.get(var_name, default)

    def get_var_layout(self, var_name: str, default: LayoutAnnotation = None) -> LayoutAnnotation:
        return self.var_layout.get(var_name, default)

    def get_var_permute(self, var_name: str, default: List[int] = None) -> List[int]:
        return self.var_permute.get(var_name, default)

    def get_var_config(self, var_name: str, default: OperationQuantizationConfig = None) -> OperationQuantizationConfig:
        return self.var_config.get(var_name, default)

    def get_lut(self, lut_name: str, default: torch.Tensor = None) -> torch.Tensor:
        return self.luts.get(lut_name, default)

    def add_var_exponents(self, var_name: str, exponent: Union[int, List[int]]):
        if isinstance(exponent, int):
            exponent = [exponent]
        self.var_exponents[var_name] = exponent

    def add_var_layout(self, var_name: str, layout: LayoutAnnotation):
        self.var_layout[var_name] = layout

    def add_var_permute(self, var_name: str, perm: List[int]):
        self.var_permute[var_name] = perm

    def add_var_config(self, var_name: str, config: OperationQuantizationConfig):
        self.var_config[var_name] = config

    @staticmethod
    def _normalize_exponent(exponent: Union[int, List[int], None]) -> Tuple[int, ...]:
        if exponent is None:
            return ()
        if isinstance(exponent, (list, tuple)):
            return tuple(int(value) for value in exponent)
        return (int(exponent),)

    def _get_lut_fingerprint(self, lut: torch.Tensor, exponent: Union[int, List[int], None]) -> str:
        lut_cpu = lut.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(str(lut_cpu.dtype).encode("utf-8"))
        digest.update(str(tuple(lut_cpu.shape)).encode("utf-8"))
        digest.update(str(self._normalize_exponent(exponent)).encode("utf-8"))
        digest.update(lut_cpu.numpy().tobytes())
        return digest.hexdigest()

    def add_lut(self, lut_name: str, lut: torch.Tensor, exponent: Union[int, List[int]]) -> str:
        exponent = self._normalize_exponent(exponent)
        fingerprint = self._get_lut_fingerprint(lut, exponent)

        for existing_name in self.lut_fingerprints.get(fingerprint, []):
            existing_exponent = self._normalize_exponent(self.get_var_exponents(existing_name))
            if existing_exponent == exponent and torch.equal(self.luts[existing_name].cpu(), lut.detach().cpu()):
                return existing_name

        self.luts[lut_name] = lut
        self.var_exponents[lut_name] = list(exponent)
        self.lut_fingerprints.setdefault(fingerprint, []).append(lut_name)
        return lut_name

    def print(self):
        print(self.var_exponents)
        print(self.var_layout)
        print(self.var_permute)
        print(self.var_config)
