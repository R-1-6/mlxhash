Custom Metal Kernel Placeholder
==============================

Goal
- Implement SHA-256 compression (single-block, later multi-block) as a Metal compute kernel and expose it to Python as a drop-in replacement for the MLX Python kernel.

Approach Options
- MLX Custom Op: Implement a custom MLX op (C++/Metal) to call from Python. Best integration with MLX scheduling and memory.
- Standalone Metal + Python: Use Metal bindings (e.g., via PyObjC/ctypes) and manage buffers manually. Less elegant; more control.

Suggested MLX Custom Op Sketch
1) Write a Metal kernel that takes:
   - `device uint32_t* words16` (N x 16 words), `device uint32_t* out8` (N x 8 words)
   - Per-thread index maps to a candidate (row)
   - Performs the 64 rounds using constant K and writes H0..H7.
2) Wrap in MLX custom op:
   - C++ glue to register an op `sha256_words_kernel(words16) -> out8`
   - Build via MLX extension mechanism and load at runtime.
3) Python fallback:
   - In `sha256_mlx.py`, try to import the custom op and use it if present; otherwise, use the Python/MLX version.

Files to create (future work)
- `src/mlxhashcat/custom_ops/sha256_kernel.metal` – the compute shader
- `src/mlxhashcat/custom_ops/build/` – build scripts for the extension (CMake or setup)

Threadgroup Tuning
- Choose threadgroup sizes matching Apple GPU SIMD groups (e.g., 32/64 threads per group) and measure occupancy for large batches.

Validation
- Reuse `mlxhashcat.bench --verify` and cross-check a handful of vectors. Add randomized tests comparing MLX Python vs. Metal outputs.

