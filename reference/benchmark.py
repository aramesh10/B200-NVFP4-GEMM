import argparse
import gc
import itertools
import json
import os
from pathlib import Path
import statistics
import time

import torch
from torch.testing._internal.common_quantized import to_blocked
from torch.utils.cpp_extension import load

from utils import cublas_scaled_mm, quantize_nvfp4

HERE = Path(__file__).resolve().parent

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0a")

CATEGORIES = (
    "Square (M=N=K)",
    "Rectangle (N=K)",
    "Rectangle (M=K)",
    "Rectangle (M=N)",
    "Rectangle (small M)",
    "Rectangle (small N)",
    "Rectangle (small K)",
)

def build_ext(verbose=False):
    return load(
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
        verbose=verbose,
    )

def shape_suites():
    powers = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    bases = [1024, 2048, 4096]
    rectangles = [1024, 2048, 4096, 8192, 14336, 16384]
    small_mn = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    small_k = [32, 64, 128, 256, 512]
    return {
        "Square (M=N=K)"      : [(x, x, x) for x in powers],
        "Rectangle (N=K)"     : [(m, nk, nk) for nk in bases for m in rectangles],
        "Rectangle (M=K)"     : [(mk, n, mk) for mk in bases for n in rectangles],
        "Rectangle (M=N)"     : [(mn, mn, k) for mn in bases for k in rectangles],
        "Rectangle (small M)" : [(m, 2048, 2048) for m in small_mn],
        "Rectangle (small N)" : [(2048, n, 2048) for n in small_mn],
        "Rectangle (small K)" : [(2048, 2048, k) for k in small_k],
    }

def make_inputs(m, n, logical_k, seed):
    physical_k = logical_k
    torch.manual_seed(seed)
    # uniform [-1, 1], per NVIDIA's GEMM performance measurement guideline
    a_hp = torch.empty(m, physical_k, device="cuda", dtype=torch.bfloat16).uniform_(-1, 1)
    b_hp = torch.empty(n, physical_k, device="cuda", dtype=torch.bfloat16).uniform_(-1, 1)

    a_fp4, sfa = quantize_nvfp4(a_hp)
    b_fp4, sfb = quantize_nvfp4(b_hp)
    sfa_blk = to_blocked(sfa).contiguous()
    sfb_blk = to_blocked(sfb).contiguous()
    return {
        "a_fp4": a_fp4,
        "b_fp4_cublas": b_fp4.t(),
        "a_u8": a_fp4.view(torch.uint8).contiguous(),
        "b_u8": b_fp4.view(torch.uint8).contiguous(),
        "sfa_blk": sfa_blk.view(torch.uint8),
        "sfb_blk": sfb_blk.view(torch.uint8),
        "sfa_blk_fp8": sfa_blk,
        "sfb_blk_fp8": sfb_blk,
        "sfa": sfa,
        "sfb": sfb,
        "physical_k": physical_k,
    }

def dequantize_nvfp4(packed, scales, k):
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6,
         0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    data = packed.reshape(-1, k // 2)
    result = torch.empty((data.shape[0], k), device=packed.device)
    result[:, 0::2] = values[(data & 15).long()]
    result[:, 1::2] = values[(data >> 4).long()]
    return result * scales.float().repeat_interleave(16, dim=1)

def independent_reference(g):
    k = g["physical_k"]
    a = dequantize_nvfp4(g["a_u8"], g["sfa"], k)
    b = dequantize_nvfp4(g["b_u8"], g["sfb"], k)
    return (a @ b.t()).to(torch.bfloat16)

def l2_cache_bytes():
    return torch.cuda.get_device_properties(0).L2_cache_size

def buffer_footprint(g):
    return (g["a_u8"].numel() + g["b_u8"].numel()
            + g["sfa_blk"].numel() + g["sfb_blk"].numel())

def make_rotating_buffers(m, n, logical_k, seed, max_copies):
    g0 = make_inputs(m, n, logical_k, seed)
    n_copies = max(1, min(max_copies, -(-2 * l2_cache_bytes() // buffer_footprint(g0))))
    return [g0] + [make_inputs(m, n, logical_k, seed + i)
                   for i in range(1, n_copies)]

def rotator(buffers, kernel_fn):
    cycle = itertools.cycle(buffers)
    return lambda: kernel_fn(next(cycle))

CLOCK_STABILIZATION_SECONDS = 3.0


def timing(fn, warmup, profile, reps):
    torch.cuda.synchronize()
    # run at least `warmup` iterations AND at least CLOCK_STABILIZATION_SECONDS
    # of wall-clock time, so clocks reach their sustained frequency before
    # profiling regardless of how fast a single iteration is -- a fixed
    # iteration count alone can't guarantee this for small/fast shapes
    # (NVIDIA CUTLASS GEMM performance measurement guideline)
    t0 = time.time()
    n = 0
    while n < warmup or (time.time() - t0) < CLOCK_STABILIZATION_SECONDS:
        fn()
        n += 1
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(profile):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / profile)
    return statistics.median(samples), samples

CORRECTNESS_CHECK_INPUTS = 5

def check_correctness(unified_kernel, cublas_kernel, m, n, logical_k, base_seed):
    """Run `n_inputs` independently-seeded inputs through cuBLAS (or the
    dequantize+matmul fallback) and the unified kernel, before any timing,
    and return (n_passed, n_checked, cublas_supported)."""
    n_passed = 0
    cublas_supported = True
    for i in range(CORRECTNESS_CHECK_INPUTS):
        g = make_inputs(m, n, logical_k, base_seed + i)
        try:
            reference = cublas_kernel(g)
        except RuntimeError:
            cublas_supported = False
            reference = independent_reference(g)
        output = unified_kernel(g)
        torch.cuda.synchronize()
        if torch.equal(output, reference):
            n_passed += 1
        del g, reference, output
    return n_passed, CORRECTNESS_CHECK_INPUTS, cublas_supported

def run_shape(ext, m, n, logical_k, args):
    unified_kernel = lambda g: ext.nvfp4_gemm(
        g["a_u8"], g["b_u8"], g["sfa_blk"], g["sfb_blk"]
    )
    cublas_kernel = lambda g: cublas_scaled_mm(g)

    n_passed, n_checked, cublas_supported = check_correctness(
        unified_kernel, cublas_kernel, m, n, logical_k, args.seed + m + n + logical_k
    )
    if n_passed != n_checked:
        raise RuntimeError(
            f"correctness failure for {(m, n, logical_k)}: "
            f"{n_passed}/{n_checked} inputs matched"
        )

    buffers = make_rotating_buffers(
        m, n, logical_k, args.seed + m + n + logical_k, args.max_buffer_copies
    )
    unified = rotator(buffers, unified_kernel)
    cublas = rotator(buffers, cublas_kernel)

    cublas_us = None
    if cublas_supported:
        cublas_us, _ = timing(cublas, args.warmup, args.profile, args.reps)
    unified_us, samples = timing(unified, args.warmup, args.profile, args.reps)

    del buffers
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "m": m,
        "n": n,
        "k": logical_k,
        "unified_us": unified_us,
        "samples_us": samples,
        "cublas_us": cublas_us,
        "speedup_vs_cublas": cublas_us / unified_us if cublas_us else None,
        "correct": f"{n_passed}/{n_checked}",
    }

def parse_args():
    parser = argparse.ArgumentParser(
        description="Test and tune the unified 1-SM/2-SM NVFP4 kernel"
    )
    parser.add_argument("--categories", nargs="+", choices=CATEGORIES,
                        default=list(CATEGORIES))
    parser.add_argument("--warmup", type=int, default=10000)
    parser.add_argument("--profile", type=int, default=4000)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-buffer-copies", type=int, default=64,
                        help="cap on rotating input-buffer copies used to "
                             "defeat false L2 hits across profile iterations")
    parser.add_argument("--output", type=Path,
                        help="optional JSON result path")
    parser.add_argument("--verbose-build", action="store_true")
    return parser.parse_args()

def format_speedup(speedup):
    if speedup is None:
        return "n/a"
    if speedup > 0.98:
        color = "\033[1;32m"
    elif speedup < 0.90:
        color = "\033[1;31m"
    else:
        color = "\033[1;33m"
    return f"{color}{speedup:.3f}x\033[0m"

def main():
    args = parse_args()
    print("device:", torch.cuda.get_device_name(0), flush=True)
    print("building unified extension ...", flush=True)
    ext = build_ext(args.verbose_build)
    print("build OK", flush=True)

    suites = shape_suites()
    cache = {}
    categorized = {}
    for category in args.categories:
        print(f"\n== {category} ==", flush=True)
        rows = []
        for shape in suites[category]:
            if shape not in cache:
                cache[shape] = run_shape(ext, *shape, args)
            result = cache[shape]
            rows.append(result)
            cublas_text = (f"{result['cublas_us']:9.3f} us"
                            if result["cublas_us"] is not None else "      n/a")
            print(
                f"M={result['m']:5d} N={result['n']:5d} K={result['k']:5d} "
                f"correct={result['correct']:>3s}  "
                f"{result['unified_us']:9.3f} us  "
                f"cuBLAS={cublas_text}  "
                f"speedup={format_speedup(result['speedup_vs_cublas'])}",
                flush=True,
            )
        categorized[category] = rows

    if args.output is not None:
        args.output.write_text(json.dumps(categorized, indent=2))
        print(f"\nresults written to {args.output}", flush=True)

if __name__ == "__main__":
    main()
