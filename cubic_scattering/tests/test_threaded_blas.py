"""Dot products and norms of long vectors, with several BLAS threads.

The OpenBLAS in the Linux arm64 wheel of NumPy 2.4.2 returned wrong values, without an error, for a real dot
product over a vector with a stride (the real part of a complex array, so also the norm of a complex array) on a
Graviton processor, when more than one thread shared it: beyond 10,000 values. NumPy 2.4.6 does not. The
workers of the suite have one thread each, which hides it, so the check runs in a process of its own.
"""

import os
import subprocess
import sys

CHECK = """
import numpy as np
from scipy.linalg import blas

rng = np.random.default_rng(0)
wrong = []
for n in (5_000, 10_001, 28_350, 100_001, 1_000_003):
    z = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    x = z.real.copy()
    xx, zz = float(np.sum(x * x)), float(np.sum(x * x) + np.sum(z.imag.copy() ** 2))
    got = {
        "dot": (x.dot(x), xx),
        "dot, stride 2": (z.real.dot(z.real), xx),
        "vdot": (np.vdot(z, z).real, zz),
        "norm": (np.linalg.norm(z) ** 2, zz),
        "norm, single precision": (float(np.linalg.norm(z.astype(np.complex64))) ** 2, zz),
        "scipy ddot, stride 2": (blas.ddot(np.repeat(x, 2), np.repeat(x, 2), n=n, incx=2, incy=2), xx),
        "scipy dznrm2": (blas.dznrm2(z) ** 2, zz),
    }
    for name, (a, b) in got.items():
        tol = 1e-4 if "single" in name else 1e-10
        if not abs(a - b) <= tol * b:
            wrong.append(f"{name}, {n} values: {a} for {b}")
print("\\n".join(wrong))
"""


def test_threaded_dot_products_and_norms_are_right() -> None:
    threads = {v: "4" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    p = subprocess.run(
        [sys.executable, "-c", CHECK], env=os.environ | threads, capture_output=True, text=True, check=False
    )
    assert p.returncode == 0, p.stderr
    assert not p.stdout.strip(), f"wrong results from the BLAS of NumPy or SciPy:\n{p.stdout}"
