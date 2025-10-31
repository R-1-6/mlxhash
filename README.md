MLX Hash Cracker Prototype (Apple Silicon)

This repo contains a minimal scaffold for experimenting with Apple Silicon–optimized hash cracking using MLX. It includes:

- A vectorized, batched SHA-256 implementation in MLX (single 512-bit block) for benchmarking.
- A simple CLI benchmark to measure hashes/second on your machine.
- Placeholders and guidance for where a custom Metal kernel would slot in for peak performance.

Status: prototype for fast hashes (SHA-256 single-block). It is not a Hashcat replacement.

Requirements
- Python 3.9+
- MLX installed: `pip install mlx`
- macOS on Apple Silicon (MLX/Metal backend)

Quick Start
1) Verify MLX is available:
   - `python -c "import mlx, mlx.core as mx; print(mx.default_device())"`
2) Run a quick correctness check and small benchmark:
   - `PYTHONPATH=src python -m mlxhashcat.bench --verify --algo sha256 --backend mlx --num 50000 --batch 16384 --msglen 8`

Metal Backend (faster path)
- Build the Metal kernel + host runner:
  - `make -C metal`
- Run the Metal benchmark:
  - `PYTHONPATH=src python -m mlxhashcat.bench --algo sha256 --backend metal --num 2000000 --batch 1048576 --msglen 8 --inner 4`
- Notes:
  - `--inner` repeats the compression in-kernel to amortize dispatch overhead.
  - On-GPU candidate generation is available via the default Metal path (shows `metal+mask`).

Match mode (Metal mask)
- Find a specific SHA-256 target using on-GPU candidate generation:
  - Direct: `./metal/build/metalbench --num 20000000 --batch 1048576 --msglen 8 --target-hex <64-hex-digest>`
  - Via Python: `PYTHONPATH=src python -m mlxhashcat.bench --backend metal --algo sha256 --num 20000000 --batch 1048576 --msglen 8 --target <hex>`
  - Prints `matches=<count> first_index=<global_index>` when found.

What the benchmark does
- Generates fixed-length random ASCII candidates (default length 8).
- Packs each candidate into a single SHA-256 block (messages <= 55 bytes).
- Computes SHA-256 for the batch on the Apple GPU through MLX and reports throughput.

Notes
- This prototype only handles single-block SHA-256 (messages up to 55 bytes). Extending to multi-block is straightforward but omitted here for clarity.
- MLX uses lazy execution; the benchmark includes a warm-up run and explicit `mx.eval(...)` to measure actual compute time.
- For real cracking, integrate candidate generators (masks/rules) and early-reject strategies; this scaffold focuses on the compute path.

Performance Path (roadmap)
- Move hot loop fully to Metal (done for single-block) and add:
  - On-GPU candidate generation (mask-based) to eliminate host copies.
  - Early-reject via partial rounds before full write-out.
  - Threadgroup tuning + inner loops to increase occupancy.
  - Per-salt precomputation for salted hashes.

Custom Metal Kernel (next step)
- See `src/mlxhashcat/custom_ops/README.md` for how to add a custom Metal compute kernel and wire it as a drop-in replacement op for the hot loop.

License
- For research and educational use. Only use against hashes you are authorized to test.
