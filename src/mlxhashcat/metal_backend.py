from __future__ import annotations

import os
import subprocess
from typing import Tuple


def metalbench_path(explicit: str | None = None) -> str:
    # 1) Explicit override via arg/env
    if explicit:
        return explicit
    env = os.environ.get("MLXHASHCAT_METAL_BENCH")
    if env:
        return env
    # 2) Compute from repo layout: src/mlxhashcat -> <root>
    here = os.path.dirname(os.path.abspath(__file__))  # .../mlxhashcat/src/mlxhashcat
    root = os.path.dirname(os.path.dirname(here))      # .../mlxhashcat
    exe = os.path.join(root, "metal", "build", "metalbench")
    if os.path.exists(exe):
        return exe
    # 3) Fallback: try relative to CWD
    alt = os.path.abspath(os.path.join(os.getcwd(), "..", "metal", "build", "metalbench"))
    return alt


def run_metal_bench(num: int, batch: int, msglen: int, inner: int = 1, binary: str | None = None, extra_args: list[str] | None = None) -> Tuple[float, float, str]:
    exe = metalbench_path(binary)
    if not os.path.exists(exe):
        raise FileNotFoundError(
            f"Metal bench binary not found at {exe}. Build it with: make -C metal or set MLXHASHCAT_METAL_BENCH to the binary path"
        )
    cmd = [exe, "--num", str(num), "--batch", str(batch), "--msglen", str(msglen), "--inner", str(inner)]
    if extra_args:
        cmd.extend(extra_args)
    out = subprocess.check_output(cmd, text=True)
    device_line = ""
    time_s = None
    speed = None
    for line in out.splitlines():
        if line.startswith("device="):
            device_line = line.split("=", 1)[1]
        if " speed=" in line and " time=" in line:
            parts = line.strip().split()
            for p in parts:
                if p.startswith("time="):
                    t = p.split("=", 1)[1]
                    if t.endswith("s"):
                        t = t[:-1]
                    time_s = float(t)
                if p.startswith("speed="):
                    s = p.split("=", 1)[1]
                    if s.endswith("H/s"):
                        s = s[:-3]
                    s = s.replace(",", "")
                    speed = float(s)
    if time_s is None or speed is None:
        raise RuntimeError(f"Failed to parse metalbench output:\n{out}")
    return speed, time_s, device_line
