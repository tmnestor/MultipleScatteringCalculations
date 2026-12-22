"""One BLAS / OpenMP thread for each parallel test worker, set before anything loads NumPy.

With pytest-xdist, N workers with a thread per CPU each would oversubscribe the CPUs: on 6 cores, 6 processes
solving a dense system of 260 unknowns ran some 300 times slower than with one thread each (Linux, OpenBLAS,
measured 2026-12-22).

It has to be here, in the repository root.  OpenBLAS and OpenMP read these variables once, when they are loaded, and
NumPy loads them; pytest imports the package (and so NumPy) before it runs cubic_scattering/tests/conftest.py, and
this file before that.  A test that measures threading sets its own thread count in a subprocess.
"""

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

if os.environ.get("PYTEST_XDIST_WORKER"):  # a parallel worker, not the controller or a serial run
    os.environ.update(dict.fromkeys(THREAD_VARS, "1"))
