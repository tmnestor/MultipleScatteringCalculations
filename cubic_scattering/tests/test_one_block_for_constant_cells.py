"""Constant cells ask for the one block they use, and get what the larger blocks held."""

import numpy as np
import pytest

from cubic_scattering import MaterialContrast, ReferenceMedium
from cubic_scattering.graded_voxel import fft
from cubic_scattering.graded_voxel.basis import source_expansion, source_expansions
from cubic_scattering.graded_voxel.distant_sweep import DistantBlockSweep
from cubic_scattering.graded_voxel.sampled_sweep import SampledBlockSweep

REF = ReferenceMedium(alpha=5000.0, beta=3000.0, rho=2500.0)
CONTRAST = MaterialContrast(Dlambda=2.0e9, Dmu=1.0e9, Drho=100.0)
X = np.array([1.0, 0.0, 0.0])
N, RADIUS = 4, 10.0
H = RADIUS / N
OMEGA = 0.3 * REF.beta / H


def _solve(p: int = 0, r: int = 0, **options):
    return fft.solve_graded_sphere_fft(
        OMEGA, RADIUS, REF, CONTRAST, N, lambda q: 1.0 - 0.5 * float(q @ q) / RADIUS**2, X, X, "P", p=p, r=r,
        gmres_tol=1e-12, **options,
    )  # fmt: skip


def _close(a, b, tol: float = 1e-11) -> bool:
    return bool(np.abs(a - b).max() < tol * np.abs(b).max())


@pytest.mark.parametrize("ks_h", [0.3, 0.7])  # the stored moments, and the quadrature beyond them
@pytest.mark.parametrize("backend", ["fortran", "python"])
def test_the_small_blocks_are_the_corner_of_the_large(ks_h: float, backend: str, monkeypatch) -> None:
    from cubic_scattering.graded_voxel import blocks

    if backend == "python":
        monkeypatch.setattr(blocks, "point_kernel_backend", lambda: "python")
    omega = ks_h * REF.beta / H
    large = fft.canonical_blocks(3, H, omega, REF, 10, 4)
    for n_source, n_test in ((1, 1), (10, 1)):
        small = fft.canonical_blocks(3, H, omega, REF, n_source, n_test)
        assert small.keys() == large.keys()
        for key, block in small.items():
            assert block.shape == (n_test, n_source, 9, 9)
            assert _close(block, large[key][:n_test, :n_source], 1e-12), key


def test_the_solve_asks_for_the_blocks_it_uses(monkeypatch) -> None:
    asked = []
    real = fft.canonical_blocks

    def spy(*args, **kwargs):
        asked.append(args[4:6])
        return real(*args, **kwargs)

    monkeypatch.setattr(fft, "canonical_blocks", spy)
    for p, r in ((0, 0), (0, 1), (1, 1)):
        _solve(p, r)
    assert asked == [(1, 1), (10, 1), (10, 4)]


@pytest.mark.parametrize("p, r", [(0, 0), (0, 1)])
def test_the_solution_is_that_of_the_large_blocks(p: int, r: int) -> None:
    """``blocks``, the path that takes every offset, given the blocks of ten sources and four functions."""
    large = fft.offset_blocks(N, H, OMEGA, REF, 10, 4)
    assert _close(_solve(p, r).psi, _solve(p, r, blocks=large).psi, 1e-10)


@pytest.mark.parametrize("kind", [DistantBlockSweep, SampledBlockSweep])
def test_a_sweep_of_either_size_serves_constant_cells(kind) -> None:
    want = _solve().psi
    for size in ((1, 1), (10, 4)):
        assert _close(_solve(sweep=kind(N, H, REF, OMEGA, *size)).psi, want, 1e-9), size


@pytest.mark.parametrize("n_contrast, n_field, n_source", [(4, 4, 10), (10, 4, 20), (10, 10, 35)])
def test_the_expansion_of_all_cells_at_once(n_contrast: int, n_field: int, n_source: int) -> None:
    rng = np.random.default_rng(5)
    deltas = rng.normal(size=(3, n_contrast, 9, 9)) + 1j * rng.normal(size=(3, n_contrast, 9, 9))
    for nc, na in ((n_source, n_field), (n_source, 1), (1, 1)):
        want = np.array([source_expansion(d, n_field)[:nc, :na] for d in deltas])
        assert np.allclose(source_expansions(deltas, n_field, nc, na), want, rtol=0, atol=1e-13)
