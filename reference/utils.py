import torch
from torch.testing._internal.common_quantized import _bfloat16_to_float4_e2m1fn_x2

BLOCK = 16
F4_MAX = 6.0

def quantize_nvfp4(x_bf16):
    R, K = x_bf16.shape
    xf = x_bf16.float().reshape(R, K // BLOCK, BLOCK)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / F4_MAX).clamp(min=1e-30)
    scale_e4m3 = scale.squeeze(-1).to(torch.float8_e4m3fn)
    scale_eff = scale_e4m3.float().unsqueeze(-1).clamp(min=1e-30)
    data = (xf / scale_eff).reshape(R, K)
    data_fp4 = _bfloat16_to_float4_e2m1fn_x2(data.to(torch.bfloat16))
    return data_fp4, scale_e4m3

def cublas_scaled_mm(g):
    return torch._scaled_mm(
        g["a_fp4"],
        g["b_fp4_cublas"],
        g["sfa_blk_fp8"],
        g["sfb_blk_fp8"],
        out_dtype=torch.bfloat16,
    )
