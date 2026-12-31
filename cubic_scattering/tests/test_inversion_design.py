"""The solve-free derivative of scripts/measure_inversion_design.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from measure_interface_inversion import grid_of  # noqa: E402
from measure_inversion_design import N_FIELD, N_SOURCE, incident, pairing, wavenumbers  # noqa: E402

from cubic_scattering.interface_gradient import LinearisedScattering, _operators  # noqa: E402
from cubic_scattering.interface_solver import reference_waves  # noqa: E402

OMEGA, GRID = 5.0, grid_of(2, 2)


def test_the_incident_field_has_its_own_value_and_slope_in_a_cell():
    """In cells small against the wavelength the first coefficient is the field at the centre and the others are h
    times its derivatives, on both sides of the interface and beyond the critical angle."""
    waves = [wavenumbers(OMEGA)[i] for i in (0, 5, 50)]
    got = incident(GRID, OMEGA, waves)
    for g, (kx, ky, wave) in zip(got, waves, strict=True):
        want = np.zeros_like(g)
        for in_a, k, d in reference_waves(kx, ky, OMEGA, GRID.above, GRID.below, wave):
            cells = np.flatnonzero(GRID.in_above == in_a)
            phase = np.exp(1j * GRID.centres[cells] @ k)
            slopes = np.concatenate([[1.0], 1j * k * GRID.h])
            want[cells] += phase[:, None, None] * slopes[None, :, None] * d[None, None, :]
        np.testing.assert_allclose(g[:, 0], want[:, 0], atol=1e-2 * np.abs(want).max())
        np.testing.assert_allclose(g[:, 1:], want[:, 1:], atol=1e-2 * np.abs(want[:, 1:]).max())


def test_the_pairing_of_all_waves_at_once_is_that_of_the_gradient():
    rng = np.random.default_rng(5)
    n = len(GRID.idx)
    sent = rng.normal(size=(n, N_SOURCE, 9)) + 1j * rng.normal(size=(n, N_SOURCE, 9))
    fields = rng.normal(size=(3, n, N_FIELD, 9)) + 1j * rng.normal(size=(3, n, N_FIELD, 9))
    one = LinearisedScattering.__new__(LinearisedScattering)
    one.op = SimpleNamespace(n_field=N_FIELD, n_source=N_SOURCE, na=N_FIELD)
    one.model, one._units = np.zeros((n, 4, 3)), _operators(OMEGA)
    want = np.array([one.pair(sent, f) for f in fields])
    np.testing.assert_allclose(pairing(sent, fields, OMEGA), want, rtol=1e-12)
