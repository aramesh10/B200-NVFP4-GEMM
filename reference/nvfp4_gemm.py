from pathlib import Path

import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent

M = N = K = 4096
BLOCK = 16
F4_MAX = 6.0
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

def quantize_nvfp4(x_bf16):
    rows, k = x_bf16.shape
    xf = x_bf16.float().reshape(rows, k // BLOCK, BLOCK)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / F4_MAX).clamp(min=1e-30)
    scale_e4m3 = scale.squeeze(-1).to(torch.float8_e4m3fn)
    scale_eff = scale_e4m3.float().unsqueeze(-1).clamp(min=1e-30)
    normalized = (xf / scale_eff).reshape(rows, k)

    levels = E2M1_LEVELS.to(x_bf16.device)
    idx = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(-1)
    code = (idx | (normalized < 0).long() << 3).to(torch.uint8)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)

    groups = k // BLOCK
    row_tiles, col_tiles = -(-rows // 128), -(-groups // 4)
    padded = scale_e4m3.new_zeros(row_tiles * 128, col_tiles * 4)
    padded[:rows, :groups] = scale_e4m3
    tiles = padded.view(row_tiles, 128, col_tiles, 4).permute(0, 2, 1, 3)
    blocked = tiles.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()
    return packed.contiguous(), blocked

if __name__ == "__main__":

    ext = load(
        name="reference_nvfp4",
        sources=[str(HERE / "nvfp4_gemm.cu")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_100a,code=sm_100a",
            "--expt-relaxed-constexpr",
            "-std=c++17",
            f"-I{HERE}",
        ],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcuda"],
    )

    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.5

    a, sfa = quantize_nvfp4(a)
    b, sfb = quantize_nvfp4(b)

    c = ext.nvfp4_gemm(a, b, sfa, sfb)

    a_fp4 = a.view(torch.float4_e2m1fn_x2)
    b_fp4 = b.view(torch.float4_e2m1fn_x2)
    c_ref = torch._scaled_mm(a_fp4, b_fp4.t(), sfa, sfb, out_dtype=torch.bfloat16)
    correct = torch.equal(c, c_ref)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    ext.nvfp4_gemm(a, b, sfa, sfb)
    end.record()
    end.synchronize()

    print(f"M={M} N={N} K={K}  correct={correct}  {start.elapsed_time(end):.3f} ms")
