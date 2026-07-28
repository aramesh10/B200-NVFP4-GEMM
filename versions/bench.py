import argparse
import itertools
import os
import time
from pathlib import Path

import torch
from torch.nn.functional import ScalingType, SwizzleType
from torch.testing._internal.common_quantized import (
    _bfloat16_to_float4_e2m1fn_x2,
    to_blocked,
)
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
HERE_PATH = Path(HERE)
BLOCK = 16
F4_MAX = 6.0
DEV = "cuda"

# NVIDIA CUTLASS GEMM performance measurement guideline: 10,000 warmup /
# 4,000 profiling iterations for large Blackwell problems.
WARMUP_ITERS = 10000
PROFILE_ITERS = 4000
CLOCK_STABILIZATION_SECONDS = 3.0
MAX_BUFFER_COPIES = 64
PEAK_GBPS = 8000.0
VERSIONS = ("cublas", "v1", "v2", "v3", "v4", "v5", "v6")

os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0a"

def build_ext(verbose=False, lineinfo=False):
    cuda_flags = [
        "-O3",
        "-gencode=arch=compute_100a,code=sm_100a",
        "--expt-relaxed-constexpr",
        "-std=c++17",
        f"-I{HERE}",
    ]
    if lineinfo:
        cuda_flags.append("-lineinfo")
    return load(
        name="nvfp4_bench_lineinfo" if lineinfo else "nvfp4_bench",
        sources=[os.path.join(HERE, "bench.cu")],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=["-O3"],
        extra_ldflags=["-lcuda"],
        verbose=verbose,
    )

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

def make_inputs(M, N, K, seed=0):
    torch.manual_seed(seed)
    # uniform [-1, 1], per NVIDIA's GEMM performance measurement guideline
    a_hp = torch.empty(M, K, device=DEV, dtype=torch.bfloat16).uniform_(-1, 1)
    b_hp = torch.empty(N, K, device=DEV, dtype=torch.bfloat16).uniform_(-1, 1)
    a_fp4, sfa = quantize_nvfp4(a_hp)
    b_fp4, sfb = quantize_nvfp4(b_hp)
    sfa_blk_fp8 = to_blocked(sfa).contiguous()
    sfb_blk_fp8 = to_blocked(sfb).contiguous()
    return {
        "a_fp4": a_fp4,
        "b_fp4": b_fp4,
        "b_fp4_cublas": b_fp4.t(),
        "sfa": sfa,
        "sfb": sfb,
        "a_u8": a_fp4.view(torch.uint8).contiguous(),
        "b_u8": b_fp4.view(torch.uint8).contiguous(),
        "sfa_blk": sfa_blk_fp8.view(torch.uint8),
        "sfb_blk": sfb_blk_fp8.view(torch.uint8),
        "sfa_blk_fp8": sfa_blk_fp8,
        "sfb_blk_fp8": sfb_blk_fp8,
    }


def l2_cache_bytes():
    return torch.cuda.get_device_properties(0).L2_cache_size


def buffer_footprint(g):
    return (g["a_u8"].numel() + g["b_u8"].numel()
            + g["sfa_blk"].numel() + g["sfb_blk"].numel())


def make_rotating_buffers(M, N, K, seed, max_copies=MAX_BUFFER_COPIES):
    # NVIDIA's GEMM performance measurement guideline: rotate through enough
    # duplicate input buffers that their total footprint is >= 2x the L2
    # cache capacity, so repeated iterations can't artificially cache-hit on
    # the same data.
    g0 = make_inputs(M, N, K, seed)
    n_copies = max(1, min(max_copies, -(-2 * l2_cache_bytes() // buffer_footprint(g0))))
    return [g0] + [make_inputs(M, N, K, seed + i) for i in range(1, n_copies)]


def rotator(buffers, kernel_fn):
    cycle = itertools.cycle(buffers)
    return lambda: kernel_fn(next(cycle))

def ref_scaled_mm(g):
    sfa_sw = to_blocked(g["sfa"]).view(torch.float8_e4m3fn)
    sfb_sw = to_blocked(g["sfb"]).view(torch.float8_e4m3fn)
    one = torch.ones(1, device=DEV, dtype=torch.float32)
    return torch._scaled_mm_v2(
        g["a_fp4"],
        g["b_fp4"].t(),
        [sfa_sw, one],
        [ScalingType.BlockWise1x16, ScalingType.TensorWise],
        [SwizzleType.SWIZZLE_32_4_4],
        [sfb_sw, one],
        [ScalingType.BlockWise1x16, ScalingType.TensorWise],
        [SwizzleType.SWIZZLE_32_4_4],
        None,
        torch.bfloat16,
    )

def cublas_scaled_mm(g):
    return torch._scaled_mm(
        g["a_fp4"],
        g["b_fp4_cublas"],
        g["sfa_blk_fp8"],
        g["sfb_blk_fp8"],
        out_dtype=torch.bfloat16,
    )

def make_kernel_fn(ext, version, M, N, K):
    """Returns a function of a single input buffer `g` -- callable both on a
    fixed g (for the one-time correctness check) and through `rotator` across
    many rotating buffers (for the timed loop)."""
    if version == "cublas":
        return lambda g: cublas_scaled_mm(g)
    if version == "v1":
        return lambda g: ext.v1(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    if version == "v2":
        return lambda g: ext.v2(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    if version == "v3":
        return lambda g: ext.v3(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    if version == "v4":
        return lambda g: ext.v4(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    if version == "v5":
        return lambda g: ext.v5(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    if version == "v6":
        return lambda g: ext.v6(g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"], M, N, K)
    raise ValueError(f"unknown version: {version}")

def bytes_moved(M, N, K):
    return (
        M * (K // 2)
      + N * (K // 2)
      + M * (K // 16)
      + N * (K // 16)
      + M * N * 2
    )

def format_result(version, err, ms, M, N, K):
    flops = 2.0 * M * N * K
    gbps = bytes_moved(M, N, K) / (ms * 1e-3) / 1e9
    tflops = flops / (ms * 1e-3) / 1e12
    bw_pct = 100.0 * gbps / PEAK_GBPS
    return (
        f"{version:>6} : err={err:8.4f}  {ms * 1e3:8.1f} us  "
        f"{tflops:7.1f} TFLOP/s  {gbps:7.0f} GB/s ({bw_pct:4.1f}%)"
    )

def benchmark_version(ext, version, buffers, ref, M, N, K, warmup_iters, profile_iters):
    kernel_fn = make_kernel_fn(ext, version, M, N, K)

    # correctness check on the first buffer, before any timing
    out = kernel_fn(buffers[0])
    torch.cuda.synchronize()
    err = (out.float() - ref.float()).abs().max().item()

    # timed loop rotates through all buffers so repeated iterations can't
    # artificially cache-hit on the same data (see make_rotating_buffers)
    fn = rotator(buffers, kernel_fn)

    torch.cuda.synchronize()
    # run at least `warmup_iters` iterations AND at least
    # CLOCK_STABILIZATION_SECONDS of wall-clock time, so clocks reach their
    # sustained frequency before profiling regardless of how fast a single
    # iteration is (NVIDIA CUTLASS GEMM performance measurement guideline)
    t0 = time.time()
    n = 0
    while n < warmup_iters or (time.time() - t0) < CLOCK_STABILIZATION_SECONDS:
        fn()
        n += 1
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(profile_iters):
        fn()
    end.record()
    end.synchronize()

    ms = start.elapsed_time(end) / profile_iters
    print(format_result(version, err, ms, M, N, K), flush=True)

def run_size(ext, size, versions, warmup_iters, profile_iters, max_buffer_copies):
    M = N = K = size
    print(f"\n=== M=N=K={size} ===", flush=True)
    buffers = make_rotating_buffers(M, N, K, seed=0, max_copies=max_buffer_copies)
    ref = ref_scaled_mm(buffers[0])
    torch.cuda.synchronize()

    for idx, version in enumerate(versions):
        benchmark_version(ext, version, buffers, ref, M, N, K, warmup_iters, profile_iters)
        if idx + 1 < len(versions):
            torch.cuda.synchronize()
            time.sleep(5)

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", choices=VERSIONS, nargs="+", default=None, help="versions to run, in order")
    ap.add_argument("--sizes", type=int, nargs="+", choices=(1024, 2048, 4096, 8192, 16384), default=[4096, 8192])
    ap.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    ap.add_argument("--profile", type=int, default=PROFILE_ITERS)
    ap.add_argument("--max-buffer-copies", type=int, default=MAX_BUFFER_COPIES,
                     help="cap on rotating input-buffer copies used to "
                          "defeat false L2 hits across profile iterations")
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--lineinfo", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    versions = tuple(args.versions) if args.versions else VERSIONS

    print("device:", torch.cuda.get_device_name(0))
    print(
        f"L2={torch.cuda.get_device_properties(0).L2_cache_size / 1e6:.1f} MB  "
        f"warmup={args.warmup}  profile={args.profile}"
    )
    print("building extension ...")
    ext = build_ext(verbose=args.verbose_build, lineinfo=args.lineinfo)
    print("build OK")

    for size in args.sizes:
        run_size(ext, size, versions, args.warmup, args.profile, args.max_buffer_copies)

if __name__ == "__main__":
    main()
