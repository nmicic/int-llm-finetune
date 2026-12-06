#!/usr/bin/env python3
"""Record the Python environment and the integer GEMM facts the integer core relies on.

Checks: versions; imports of safetensors, tokenizers, numpy; torch._int_mm on CUDA (shape
constraints, int32 result, exactness against an int64 CPU product including -128); int64
torch.matmul on CUDA; timings of int8 _int_mm, int64, float64 and float32 matmul at one shape.
Prints JSON. Usage: env_check.py [--m 512 --k 2048 --n 5632 --repeat 20]
"""
import argparse
import json
import platform
import sys
import time


def timed(torch, fn, repeat):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m", type=int, default=512)
    p.add_argument("--k", type=int, default=2048)
    p.add_argument("--n", type=int, default=5632)
    p.add_argument("--repeat", type=int, default=20)
    a = p.parse_args()
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = torch.version.cuda
    out["device"] = torch.cuda.get_device_name()
    for mod in ("transformers", "safetensors", "tokenizers", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"import failed: {e!r}"
    dev = "cuda"
    g = torch.Generator(device="cpu").manual_seed(1)

    def rand8(r, c):
        x = torch.randint(-128, 128, (r, c), generator=g, dtype=torch.int8)
        x[0, 0] = -128
        return x

    # exactness at the target shape and with all -128 (worst-case accumulation)
    checks = {}
    for label, (m, k, n) in {"target": (a.m, a.k, a.n), "small": (32, 64, 32)}.items():
        A, B = rand8(m, k), rand8(k, n)
        try:
            C = torch._int_mm(A.to(dev), B.to(dev))
            ref = A.long() @ B.long()
            checks[label] = dict(shape=[m, k, n], dtype=str(C.dtype), equal=bool(torch.equal(C.cpu().long(), ref)),
                                 max_abs=int(ref.abs().max()))
        except Exception as e:  # noqa: BLE001
            checks[label] = dict(shape=[m, k, n], error=repr(e)[:300])
    m, k, n = 32, a.k, 32
    A = torch.full((m, k), -128, dtype=torch.int8)
    B = torch.full((k, n), -128, dtype=torch.int8)
    C = torch._int_mm(A.to(dev), B.to(dev))
    checks["all_minus128"] = dict(shape=[m, k, n], value=int(C[0, 0]), expected=128 * 128 * k,
                                  equal=bool((C.cpu().long() == 128 * 128 * k).all()))
    # overflow behaviour: k large enough that 128*128*k > 2^31
    kbig = 131072 + 256
    A = torch.full((32, kbig), -128, dtype=torch.int8)
    B = torch.full((kbig, 32), -128, dtype=torch.int8)
    try:
        C = torch._int_mm(A.to(dev), B.to(dev))
        checks["overflow_k"] = dict(k=kbig, exact=128 * 128 * kbig, got=int(C[0, 0]), note="exact vs got: cuBLAS int32 accumulation result past 2^31")
    except Exception as e:  # noqa: BLE001
        checks["overflow_k"] = dict(k=kbig, error=repr(e)[:300])
    # transposed / non-contiguous second operand (weights stored [n,k] as in nn.Linear)
    A, W = rand8(64, 128), rand8(96, 128)
    try:
        C = torch._int_mm(A.to(dev), W.to(dev).t())
        checks["b_transposed_view"] = dict(equal=bool(torch.equal(C.cpu().long(), A.long() @ W.long().t())))
    except Exception as e:  # noqa: BLE001
        checks["b_transposed_view"] = dict(error=repr(e)[:300])
    out["int_mm_checks"] = checks

    # shape constraints
    shapes = {}
    for (mm, kk, nn) in [(1, 64, 64), (8, 64, 64), (16, 64, 64), (17, 64, 64), (32, 64, 64), (33, 64, 64),
                         (32, 8, 32), (32, 16, 32), (32, 24, 32), (32, 32, 32), (32, 40, 32), (32, 64, 8),
                         (32, 64, 4), (32, 64, 2), (32, 64, 1), (32, 64, 33)]:
        try:
            torch._int_mm(rand8(mm, kk).to(dev), rand8(kk, nn).to(dev))
            shapes[f"{mm}x{kk}x{nn}"] = "ok"
        except Exception as e:  # noqa: BLE001
            shapes[f"{mm}x{kk}x{nn}"] = str(e).split("\n")[0][:200]
    out["int_mm_shapes"] = shapes

    # int64 matmul on CUDA
    try:
        A, B = rand8(64, 128).long(), rand8(128, 96).long()
        C = torch.matmul(A.to(dev), B.to(dev))
        out["int64_matmul_cuda"] = dict(ok=True, equal=bool(torch.equal(C.cpu(), A @ B)))
    except Exception as e:  # noqa: BLE001
        out["int64_matmul_cuda"] = dict(ok=False, error=str(e).split("\n")[0][:300])

    # timings
    m, k, n = a.m, a.k, a.n
    A8, B8 = rand8(m, k).to(dev), rand8(k, n).to(dev)
    tm = {}
    tm["int_mm_int8_ms"] = 1e3 * timed(torch, lambda: torch._int_mm(A8, B8), a.repeat)
    B8t = rand8(n, k).to(dev)
    tm["int_mm_int8_bT_view_ms"] = 1e3 * timed(torch, lambda: torch._int_mm(A8, B8t.t()), a.repeat)
    A64, B64 = A8.double(), B8.double()
    tm["float64_ms"] = 1e3 * timed(torch, lambda: A64 @ B64, max(3, a.repeat // 4))
    A32, B32 = A8.float(), B8.float()
    torch.backends.cuda.matmul.allow_tf32 = False
    tm["float32_ms"] = 1e3 * timed(torch, lambda: A32 @ B32, a.repeat)
    try:
        Al, Bl = A8.long(), B8.long()
        tm["int64_ms"] = 1e3 * timed(torch, lambda: Al @ Bl, 3)
    except Exception as e:  # noqa: BLE001
        tm["int64_ms"] = f"error: {str(e).splitlines()[0][:200]}"
    tm["shape"] = [m, k, n]
    out["timings"] = tm
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
