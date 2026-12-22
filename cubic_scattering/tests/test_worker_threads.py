"""A parallel test worker computes with one thread (the conftest.py of the repository root)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg


@pytest.mark.skipif("PYTEST_XDIST_WORKER" not in os.environ, reason="only parallel workers are limited")
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts the threads in /proc")
def test_a_solve_in_a_parallel_worker_starts_no_threads() -> None:
    """The variables alone do not show it: set after NumPy is loaded they are there, and ignored.

    OpenBLAS starts its threads when it is loaded and again, after a fork has stopped them, at the next large
    product, so they are counted by name rather than by the change over the solve.
    """
    a = np.random.default_rng(0).random((400, 400)) + 0j
    scipy.linalg.solve(a, a[:, :5])
    a.real @ a.real
    native = len(list(Path("/proc/self/task").iterdir())) - len(sys._current_frames())
    assert native == 0, f"{native} threads that are not Python's: the one-thread limit came too late"
