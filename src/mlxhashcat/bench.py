from __future__ import annotations

import argparse
import sys

from .sha256_mlx import (
    has_mlx,
    verify_sha256,
    benchmark_sha256,
)

try:
    import mlx.core as mx  # type: ignore
except Exception:  # pragma: no cover
    mx = None  # type: ignore


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Hashing benchmark (SHA-256 single-block) with MLX or Metal")
    p.add_argument("--algo", default="sha256", choices=["sha256"], help="Algorithm to benchmark")
    p.add_argument("--backend", default="mlx", choices=["mlx", "metal"], help="Compute backend")
    p.add_argument("--num", type=int, default=100_000, help="Total number of candidates")
    p.add_argument("--batch", type=int, default=65_536, help="Batch size per kernel call")
    p.add_argument("--msglen", type=int, default=8, help="Fixed candidate length (1..55)")
    p.add_argument("--verify", action="store_true", help="Run basic correctness checks before benchmarking")
    p.add_argument("--no-warmup", action="store_true", help="Disable warmup before timing (MLX only)")
    p.add_argument("--inner", type=int, default=1, help="Inner loops per dispatch (Metal only)")
    p.add_argument("--target", type=str, default=None, help="Target hex digest for match mode (Metal mask)")
    p.add_argument("--metal-bin", type=str, default=None, help="Path to metalbench binary (overrides auto-detect)")
    p.add_argument("--iters", type=int, default=0, help="Candidates per thread in stride mode (Metal only)")
    p.add_argument("--show-device", action="store_true", help="Print the current MLX default device")
    args = p.parse_args(argv)

    if not has_mlx():
        print("ERROR: MLX is not installed. Install with `pip install mlx`.", file=sys.stderr)
        return 2

    if args.verify and args.backend == "mlx":
        ok, msg = verify_sha256()
        if ok:
            print("verify: OK")
        else:
            print(f"verify: FAIL - {msg}", file=sys.stderr)
            return 1

    if args.backend == "mlx" and args.show_device and mx is not None:
        try:
            print(f"device={mx.default_device()}")
        except Exception:
            print("device=<unknown>")

    if args.algo != "sha256":
        print("Only sha256 is supported in this prototype.", file=sys.stderr)
        return 2
    if args.backend == "mlx":
        hps, elapsed = benchmark_sha256(
            num=args.num,
            batch=args.batch,
            msglen=args.msglen,
            warmup=not args.no_warmup,
        )
        print(f"algo=sha256 (mlx) num={args.num} batch={args.batch} msglen={args.msglen} time={elapsed:.3f}s speed={hps:,.0f} H/s")
        return 0
    else:
        from .metal_backend import run_metal_bench
        from .metal_backend import run_metal_bench
        extra = []
        if args.target:
            extra.extend(["--target-hex", args.target])
        if args.iters and args.iters > 0:
            extra.extend(["--iters", str(args.iters)])
        hps, elapsed, dev = run_metal_bench(
            num=args.num,
            batch=args.batch,
            msglen=args.msglen,
            inner=max(1, args.inner),
            binary=args.metal_bin,
            extra_args=extra,
        )
        if args.show_device:
            print(f"device={dev}")
        cand_hps = hps / max(1, args.inner)
        print(
            f"algo=sha256 (metal) num={args.num} batch={args.batch} msglen={args.msglen} "
            f"inner={args.inner} iters={args.iters} time={elapsed:.3f}s speed={hps:,.0f} H/s (cand={cand_hps:,.0f} H/s)"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
