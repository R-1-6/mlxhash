from __future__ import annotations

import time
from typing import Tuple

import numpy as np

try:
    import mlx.core as mx
except Exception:  # pragma: no cover - optional import
    mx = None  # type: ignore


def has_mlx() -> bool:
    return mx is not None


# SHA-256 constants (32-bit)
_K = np.array(
    [
        0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
        0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
        0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
        0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
        0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
        0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
        0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
        0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
    ],
    dtype=np.uint32,
)

_H_INIT = np.array(
    [
        0x6A09E667,
        0xBB67AE85,
        0x3C6EF372,
        0xA54FF53A,
        0x510E527F,
        0x9B05688C,
        0x1F83D9AB,
        0x5BE0CD19,
    ],
    dtype=np.uint32,
)


def pack_fixedlen_single_block_words(msg_bytes_2d: np.ndarray, msg_len: int) -> np.ndarray:
    """Pack fixed-length messages into SHA-256 single-block words (big-endian 32-bit).

    Args:
        msg_bytes_2d: numpy array of shape (N, msg_len), dtype=uint8.
        msg_len: fixed message length in bytes (must be <= 55).

    Returns:
        words: numpy array of shape (N, 16), dtype=uint32 (host native order),
               representing the 512-bit block as 16 big-endian 32-bit words.
    """
    assert msg_bytes_2d.dtype == np.uint8
    assert msg_bytes_2d.ndim == 2 and msg_bytes_2d.shape[1] == msg_len
    if msg_len > 55:
        raise ValueError("This packer supports single-block messages up to 55 bytes.")

    n = msg_bytes_2d.shape[0]
    blocks = np.zeros((n, 64), dtype=np.uint8)
    # Copy message
    blocks[:, :msg_len] = msg_bytes_2d
    # Append 0x80
    blocks[:, msg_len] = 0x80
    # Append length (big-endian 64-bit) into last 8 bytes
    bitlen = np.uint64(msg_len * 8)
    for i in range(8):
        blocks[:, -1 - i] = (bitlen >> np.uint64(8 * i)) & np.uint64(0xFF)

    # Convert to big-endian words without relying on dtype endianness
    b = blocks.reshape(n, 16, 4).astype(np.uint32)
    words = (b[:, :, 0] << 24) | (b[:, :, 1] << 16) | (b[:, :, 2] << 8) | b[:, :, 3]
    return words.astype(np.uint32)


def _rot_r(x: "mx.array", n: int) -> "mx.array":
    mask = mx.array(0xFFFFFFFF, dtype=mx.uint32)
    return (((x >> n) | (x << (32 - n))) & mask)


def _ch(x: "mx.array", y: "mx.array", z: "mx.array") -> "mx.array":
    return (x & y) ^ (~x & z)


def _maj(x: "mx.array", y: "mx.array", z: "mx.array") -> "mx.array":
    return (x & y) ^ (x & z) ^ (y & z)


def _Sigma0(x: "mx.array") -> "mx.array":
    return _rot_r(x, 2) ^ _rot_r(x, 13) ^ _rot_r(x, 22)


def _Sigma1(x: "mx.array") -> "mx.array":
    return _rot_r(x, 6) ^ _rot_r(x, 11) ^ _rot_r(x, 25)


def _sigma0(x: "mx.array") -> "mx.array":
    return _rot_r(x, 7) ^ _rot_r(x, 18) ^ (x >> 3)


def _sigma1(x: "mx.array") -> "mx.array":
    return _rot_r(x, 17) ^ _rot_r(x, 19) ^ (x >> 10)


def sha256_words_batch_mlx(words16: np.ndarray) -> "mx.array":
    """Compute SHA-256 for a batch of single-block messages.

    Args:
        words16: numpy array (N,16), dtype=uint32, each row is 16 big-endian words of a 512-bit block.

    Returns:
        mlx array of shape (N, 8), dtype=uint32 with the final hash state H0..H7 per message.
    """
    if not has_mlx():
        raise RuntimeError("MLX is not available. Install with `pip install mlx`. ")

    assert words16.ndim == 2 and words16.shape[1] == 16 and words16.dtype == np.uint32
    n = words16.shape[0]

    # Upload to device
    W = mx.array(words16, dtype=mx.uint32)  # (N, 16)

    # Build full message schedule W[0..63]
    Ws = [None] * 64
    for t in range(16):
        Ws[t] = W[:, t]
    for t in range(16, 64):
        s1 = _sigma1(Ws[t - 2])
        s0 = _sigma0(Ws[t - 15])
        Ws[t] = (s1 + Ws[t - 7] + s0 + Ws[t - 16]).astype(mx.uint32)

    # Initial hash value per message, broadcast to (N,)
    a, b, c, d, e, f, g, h = [mx.full((n,), np.uint32(v), dtype=mx.uint32) for v in _H_INIT]

    K = mx.array(_K, dtype=mx.uint32)

    for t in range(64):
        T1 = (h + _Sigma1(e) + _ch(e, f, g) + K[t] + Ws[t]).astype(mx.uint32)
        T2 = (_Sigma0(a) + _maj(a, b, c)).astype(mx.uint32)

        h = g
        g = f
        f = e
        e = (d + T1).astype(mx.uint32)
        d = c
        c = b
        b = a
        a = (T1 + T2).astype(mx.uint32)

    H_out = mx.stack([
        (mx.full((n,), np.uint32(_H_INIT[i]), dtype=mx.uint32) + v).astype(mx.uint32)
        for i, v in enumerate([a, b, c, d, e, f, g, h])
    ], axis=1)  # (N, 8)

    return H_out


def sha256_hex_from_words(words16: np.ndarray) -> np.ndarray:
    """Reference conversion from mlx uint32 state to hex strings for validation.

    Args:
        words16: (N,16) uint32 block words

    Returns:
        np.ndarray of shape (N,) with hex strings.
    """
    H = sha256_words_batch_mlx(words16)
    # Materialize to host
    mx.eval(H)

    # Robust conversion helper across MLX versions
    def _to_numpy(arr):
        for attr in ("numpy", "to_numpy", "as_numpy"):
            fn = getattr(arr, attr, None)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    pass
        try:
            return np.array(arr)
        except Exception:
            pass
        raise TypeError("Unable to convert MLX array to NumPy; please update MLX or conversion helper.")

    H_host = _to_numpy(H).astype(np.uint32)  # (N, 8)
    out = []
    for row in H_host:
        out.append("".join(f"{int(w):08x}" for w in row))
    return np.array(out)


def verify_sha256() -> Tuple[bool, str]:
    """Run a small correctness check using known test vectors.

    Returns:
        (ok, message)
    """
    if not has_mlx():
        return False, "MLX not available"

    tests = [
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        (b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
    ]

    # Only keep single-block tests (<= 55 bytes). The third is multi-block; skip for now.
    tests_single = [t for t in tests if len(t[0]) <= 55]

    for m, exp in tests_single:
        msg = np.frombuffer(m, dtype=np.uint8)[None, :]
        words = pack_fixedlen_single_block_words(msg, len(m))
        got = sha256_hex_from_words(words)[0]
        if got != exp:
            return False, f"Mismatch for {m!r}: got {got}, expected {exp}"
    return True, "OK"


def benchmark_sha256(num: int, batch: int, msglen: int, warmup: bool = True) -> Tuple[float, float]:
    """Benchmark batched SHA-256 throughput using MLX.

    Args:
        num: total number of candidates to hash (fixed-length).
        batch: batch size per MLX invocation.
        msglen: message length (1..55 bytes). Must be <= 55 for single-block.
        warmup: whether to run a small warmup to trigger compilation.

    Returns:
        (hashes_per_second, seconds_elapsed)
    """
    if not has_mlx():
        raise RuntimeError("MLX is not available. Install with `pip install mlx`.")
    if msglen <= 0 or msglen > 55:
        raise ValueError("msglen must be in 1..55 for single-block SHA-256.")
    if batch <= 0 or num <= 0:
        raise ValueError("num and batch must be positive")

    rng = np.random.default_rng(0)
    alphabet = np.frombuffer(("abcdefghijklmnopqrstuvwxyz0123456789").encode("ascii"), dtype=np.uint8)

    def make_block(nrows: int) -> np.ndarray:
        idx = rng.integers(0, len(alphabet), size=(nrows, msglen), dtype=np.int32)
        msg_bytes = alphabet[idx].astype(np.uint8)
        return pack_fixedlen_single_block_words(msg_bytes, msglen)

    # Warmup
    if warmup:
        w = make_block(min(batch, max(1, batch // 4)))
        H = sha256_words_batch_mlx(w)
        mx.eval(H)

    # Timed
    remaining = num
    t0 = time.perf_counter()
    while remaining > 0:
        nnow = min(batch, remaining)
        w = make_block(nnow)
        H = sha256_words_batch_mlx(w)
        # Force execution
        mx.eval(H)
        remaining -= nnow
    t1 = time.perf_counter()

    elapsed = max(1e-9, t1 - t0)
    hps = num / elapsed
    return float(hps), float(elapsed)
