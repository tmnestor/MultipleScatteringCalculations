"""The derivative of the scattered field with respect to a body near an interface.

The quick tests use a coupling drawn at random: the algebra of the derivative holds for any coupling, and the set-up of
the real one takes minutes.  The receivers' map and the media are the real ones.  The slow test uses the real coupling.
"""

import numpy as np
import pytest

from cubic_scattering import interface_receivers as rec
from cubic_scattering import interface_solver as iso
from cubic_scattering import interface_spectral as isp
from cubic_scattering.effective_contrasts import ReferenceMedium
from cubic_scattering.graded_voxel.basis import gram_test
from cubic_scattering.graded_voxel.solver import field_sizes
from cubic_scattering.interface_gradient import LinearisedScattering, jacobian, receiver_rows

A = ReferenceMedium(5.0, 3.0, 2.5)
B = ReferenceMedium(6.5, 3.6, 2.8)
H = 0.05
OMEGA = A.beta / (6 * H)
#: two layers on each side, with gaps
CELLS = np.array([[-3, 0, 0], [-3, 1, 0], [-4, 0, 1], [2, 0, 0], [2, 1, 1], [3, 1, 0]])
POINTS = np.array([[-0.6, 0.1, 0.3], [0.7, -0.4, 0.2]])
WAVE = (0.3 * OMEGA / A.alpha, -0.1 * OMEGA / A.alpha, "P")


def made_up(p: int, r: int, size: float = 1.0) -> iso.LateralOperator:
    """An operator whose blocks are random but depend, as the real ones, on the two layers and the lateral offset.

    Their size is that of real ones: a cell volume over a modulus from stress to strain, with a length of a wavelength
    over 2 pi for each displacement or force in place of a strain or stress."""
    rng = np.random.default_rng(11)
    op = object.__new__(iso.LateralOperator)
    op.grid, op.p, op.r, op.omega = iso.InterfaceGrid(CELLS, H, A, B), p, r, OMEGA
    op.na, op.n_field, _, op.n_source = field_sizes(p, r)
    op.layers = sorted(set(CELLS[:, 0].tolist()))
    op.pos = CELLS[:, 1:] - CELLS[:, 1:].min(axis=0)
    op.shape = (3, 3)
    op.by_layer = {z: np.flatnonzero(CELLS[:, 0] == z) for z in op.layers}
    op.m9 = gram_test(H, op.n_field)[: op.na, : op.na]
    op.kernels, op.self_blocks = {}, {}
    rows, cols = op.na * 9, op.n_source * 9
    length = np.array([A.beta / OMEGA] * 3 + [1.0] * 6)
    scale, scale_in = np.tile(length, op.na), np.tile(length, op.n_source)
    for pair in [(a, b) for a in op.layers for b in op.layers]:
        k = rng.normal(size=(rows, cols, 3, 3)) + 1j * rng.normal(size=(rows, cols, 3, 3))
        k *= size * H**3 / A.mu * scale[:, None, None, None] * scale_in[None, :, None, None]
        op.kernels[pair] = np.fft.fft2(k, axes=(2, 3)).reshape(rows, cols, -1)
        if pair[0] == pair[1]:
            block = k[:, :, 0, 0].reshape(op.na, 9, op.n_source, 9)
            op.self_blocks[pair[0]] = block.transpose(0, 2, 1, 3)
    return op


def model_of(r: int, seed: int = 2) -> np.ndarray:
    """Changes of up to about a tenth of the media; one cell has none."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(-1, 1, size=(len(CELLS), 1 if r == 0 else 4, 3)) * np.array([2.0, 1.5, 0.1])
    m[:, 1:] *= 0.3
    m[4] = 0
    return m


def made_up_rows(op: iso.LateralOperator) -> np.ndarray:
    """A map to the receivers drawn at random, for the algebra that holds with any; the real one takes seconds."""
    rng = np.random.default_rng(13)
    shape = (len(POINTS), 3, len(CELLS), op.n_source, 9)
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def lin(op, model, points=POINTS, rows=None) -> LinearisedScattering:
    return LinearisedScattering(op, model, *WAVE, points, tol=1e-13, rows=rows)


@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 1), (2, 2)])
def test_the_stored_product_and_its_transpose(p, r):
    op = made_up(p, r)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(6, op.n_source * 9)) + 1j * rng.normal(size=(6, op.n_source * 9))
    y = rng.normal(size=(6, op.na * 9)) + 1j * rng.normal(size=(6, op.na * 9))
    one = (y * op._convolve(x).reshape(6, -1)).sum()
    two = (x * op._convolve_transposed(y).reshape(6, -1)).sum()
    assert abs(one - two) < 1e-12 * abs(one)


@pytest.mark.parametrize("n_source", [1, 10, 20])
def test_the_receivers_map_and_its_transpose(n_source):
    """Receivers on both sides, near and far, sources on both sides: every route of the field."""
    grid = iso.InterfaceGrid(CELLS, H, A, B)
    rng = np.random.default_rng(4)
    cells = np.array([0, 2, 3, 5])
    s = rng.normal(size=(4, n_source, 9)) + 1j * rng.normal(size=(4, n_source, 9))
    points = np.vstack([POINTS, [[-0.05, 0.1, 0.0], [1.6, 0.9, -0.7]]])
    w = rng.normal(size=(4, 9)) + 1j * rng.normal(size=(4, 9))
    field = rec.radiated_field(rec.CellSources(grid, OMEGA, cells, n_source, s), points)
    w /= np.linalg.norm(field, axis=1)[:, None]  # the receivers' fields differ by orders of magnitude
    back = rec.radiated_field_transposed(grid, OMEGA, cells, n_source, points, w)
    assert abs((back * s).sum() - (w * field).sum()) < 1e-11 * np.abs(w * field).sum()


@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 0), (1, 1)])
def test_the_derivative_is_that_of_the_data(p, r):
    """Against central differences whose error falls as the square of the step."""
    op, m, dm = made_up(p, r), model_of(r), model_of(r, seed=5)
    dm[4] = dm[3]  # also a cell that has no contrast in the model
    want = lin(op, m).jvp(dm)
    errors = []
    for step in (0.2, 0.1):
        up, down = lin(op, m + step * dm).data, lin(op, m - step * dm).data
        errors.append(np.linalg.norm((up - down) / (2 * step) - want) / np.linalg.norm(want))
    assert errors[1] < 1e-2
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)


@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 0), (1, 1)])
def test_the_adjoint_solve_gives_the_same_derivative(p, r):
    here = lin(made_up(p, r), model_of(r))
    rng = np.random.default_rng(6)
    w = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    dm = model_of(r, seed=7)
    one, two = (w * here.jvp(dm)).sum(), (here.vjp(w) * dm).sum()
    assert abs(one - two) < 1e-10 * abs(one)


def test_the_derivative_needs_multiple_scattering():
    """The made-up coupling is strong enough to matter: without it the derivative is another."""
    m, dm = model_of(1), model_of(1, seed=7)
    with_it, without = lin(made_up(1, 1), m).jvp(dm), lin(made_up(1, 1, size=0.0), m).jvp(dm)
    assert np.linalg.norm(with_it - without) > 0.05 * np.linalg.norm(with_it)


def test_the_gradient_of_the_misfit():
    op, truth, one = made_up(1, 1), model_of(1), POINTS[:1]
    observed = lin(op, truth, one).data
    m = truth + 0.3 * model_of(1, seed=8)
    here, dm = lin(op, m, one), model_of(1, seed=9)
    value, gradient = here.misfit(observed)
    step = 1e-3
    up, down = (lin(op, m + s * dm, one).misfit(observed)[0] for s in (step, -step))
    assert (gradient * dm).sum() == pytest.approx((up - down) / (2 * step), rel=1e-5)
    assert value > 0


def test_the_gauss_newton_hessian():
    """Symmetric, not negative, and the whole curvature of the misfit where the residual vanishes."""
    op, truth, step, one = made_up(1, 1), model_of(1), 1e-3, POINTS[:1]
    dm, other = model_of(1, seed=9), model_of(1, seed=10)
    at_truth = lin(op, truth, one)
    observed = at_truth.data
    assert at_truth.misfit(observed)[0] == 0.0
    h_dm, h_other = at_truth.gauss_newton(dm), at_truth.gauss_newton(other)
    assert (h_dm * other).sum() == pytest.approx((h_other * dm).sum(), rel=1e-9)
    assert (h_dm * dm).sum() > 0
    up, down = (lin(op, truth + s * dm, one).misfit(observed)[0] for s in (step, -step))
    assert (h_dm * dm).sum() == pytest.approx((up + down) / step**2, rel=1e-4)


@pytest.mark.parametrize(("p", "r"), [(0, 0), (1, 1)])
def test_the_full_hessian_is_the_derivative_of_the_gradient(p, r):
    """Against central differences of the gradient, whose error falls as the square of the step; symmetric; and
    another than that of Gauss-Newton, unless the data are fitted."""
    op, m, dm = made_up(p, r), model_of(r), model_of(r, seed=5)
    dm[4] = dm[3]  # also a cell that has no contrast in the model
    rows = made_up_rows(op)
    here = lin(op, m, rows=rows)
    observed = lin(op, model_of(r, seed=9), rows=rows).data
    times = here.hessian(observed)
    want = times(dm)
    errors = []
    for step in (0.2, 0.1):
        up, down = (lin(op, m + s * dm, rows=rows).misfit(observed)[1] for s in (step, -step))
        errors.append(np.linalg.norm((up - down) / (2 * step) - want) / np.linalg.norm(want))
    assert errors[1] < 1e-2
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)
    other = model_of(r, seed=8)
    assert (other * want).sum() == pytest.approx((dm * times(other)).sum(), rel=1e-9)
    assert np.linalg.norm(here.gauss_newton(dm) - want) > 1e-2 * np.linalg.norm(want)
    np.testing.assert_allclose(here.hessian(here.data)(dm), here.gauss_newton(dm), rtol=1e-8)


def test_the_full_hessian_without_a_body():
    op, dm = made_up(1, 1), model_of(1)
    nothing = np.zeros_like(dm)
    rows = made_up_rows(op)
    observed = lin(op, model_of(1, seed=9), rows=rows).data
    got = lin(op, nothing, rows=rows).hessian(observed)(dm)
    up, down = (lin(op, s * dm, rows=rows).misfit(observed)[1] for s in (1e-2, -1e-2))
    np.testing.assert_allclose((up - down) / 2e-2, got, atol=1e-4 * np.abs(got).max())


def test_the_whole_jacobian_of_two_waves():
    """Each wave's rows are its own derivative, and the stored map to the receivers changes nothing."""
    op, m, one = made_up(1, 0), model_of(0), POINTS[:1]
    rows = receiver_rows(op, one)
    other = (-WAVE[0], 0.0, "SV")
    waves = [LinearisedScattering(op, m, *w, one, tol=1e-13, rows=rows) for w in (WAVE, other)]
    np.testing.assert_allclose(waves[0].data, lin(op, m, one).data, rtol=1e-9)
    before = waves[0].products
    jac, dm = jacobian(waves, workers=2), model_of(0, seed=7)
    assert waves[0].products > before
    assert jac.shape == (2, 1, 3, 6, 1, 3)
    for j, wave in zip(jac, waves, strict=True):
        np.testing.assert_allclose(np.tensordot(j, dm, axes=3), wave.jvp(dm), rtol=1e-9)
    with pytest.raises(ValueError, match="receiver_rows"):
        jacobian([lin(op, m, one)])
    with pytest.raises(ValueError, match="share"):
        jacobian([waves[0], LinearisedScattering(op, 2 * m, *WAVE, one, rows=rows)])
    with pytest.raises(ValueError, match="rows must have shape"):
        LinearisedScattering(op, m, *WAVE, POINTS, rows=rows)


def test_a_model_of_the_wrong_shape_is_refused():
    op = made_up(1, 1)
    with pytest.raises(ValueError, match=r"shape \(6, 4, 3\)"):
        lin(op, np.zeros((6, 1, 3)))
    here = lin(op, np.zeros((6, 4, 3)))
    assert not here.data.any()
    with pytest.raises(ValueError, match="model's shape"):
        here.jvp(np.zeros((6, 1, 3)))
    with pytest.raises(ValueError, match="data's shape"):
        here.vjp(np.zeros((2, 9)))


@pytest.mark.slow
def test_the_matrix_free_operator_gives_the_same_derivative():
    """The real coupling, matrix-free, with a march on one side: the two routes of the derivative agree."""
    pytest.importorskip("finufft")
    cells = np.array([(z, x, y) for z in (-4, -3, -2, -1, 0) for x in (0, 1) for y in (0, 1)])
    grid = iso.InterfaceGrid(cells, H, A, B)
    c = iso.InterfaceCouplings(
        grid, window=isp.Window(0.25), radius=8.0, depth_radius=4.0, split=True, matrix_free=True, workers=8
    )
    op = iso.MatrixFreeOperator(c, OMEGA, p=1, r=1, eps=1e-11)
    rng = np.random.default_rng(12)
    m, dm = (rng.uniform(-1, 1, size=(len(cells), 4, 3)) * [2.0, 1.5, 0.1] * 0.4 for _ in range(2))
    points = np.array([[-0.7, 0.1, 0.3], [0.5, -0.4, 0.2]])
    here = LinearisedScattering(op, m, *WAVE, points, tol=1e-11)
    w = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    one, two = (w * here.jvp(dm)).sum(), (here.vjp(w) * dm).sum()
    assert abs(one - two) < 1e-8 * abs(one)


def test_single_precision_kernels_give_the_same_products_and_data():
    op, half = made_up(1, 1), made_up(1, 1)
    half.kernels = {k: v.astype(np.complex64) for k, v in op.kernels.items()}
    rng = np.random.default_rng(5)
    for name, size in (("_convolve", op.n_source * 9), ("_convolve_transposed", op.na * 9)):
        x = rng.normal(size=(len(CELLS), size)) + 1j * rng.normal(size=(len(CELLS), size))
        full = getattr(op, name)(x)
        error = np.abs(getattr(half, name)(x) - full).max() / np.abs(full).max()
        assert 0 < error < 1e-6
    data = [LinearisedScattering(o, model_of(1), *WAVE, POINTS, tol=1e-6).data for o in (op, half)]
    np.testing.assert_allclose(data[1], data[0], atol=3e-6 * np.abs(data[0]).max())
