# NVFP4 GEMM on Blackwell (B200)

NVFP4 GEMM kernels for NVIDIA Blackwell (SM100a / B200). An explanation for each kernel and the reference production kernel is given in the blog [NVFP4 GEMM on Blackwell](https://aramesh10.github.io/nvfp4-gemm/nvfp4-gemm.html)

## Layout

- **`versions/`** - each kernel version, motivated by adding an optimization to the previous as explained in the blog.
- **`reference/`** — a single, unified production kernel combining everything from the versions chain, with tuned dispatch heuristics. `benchmark.py` runs correctness and performance.

## Running

```
python versions/bench.py
python reference/benchmark.py
```

Requires a Blackwell GPU (SM100a), CUDA 13.x, and PyTorch.
Extensions are JIT-compiled on first run via `torch.utils.cpp_extension.load`.
