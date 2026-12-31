"""The derivative of the data with respect to a body near a welded interface, in three dimensions.

THE MODEL.  In each cell the changes of lambda, mu and rho are polynomials, sum_a m[n, a, l] Q_a(xi), with
Q_a = 1 or {1, xi_z, xi_x, xi_y} (r = 0 or 1) and l = 0, 1, 2 for lambda, mu, rho.  The contrast operator is
linear in m, so that its derivative is exact.

THE DATA.  With E the operator from a cell's field to its source, linear in m, K the coupling and W the map
from the sources to the receivers (``interface_receivers.radiated_field``), the scattered displacement d is

    (M - K E) psi = b,        d = W E psi.

THE DERIVATIVE.  For a change dm, with dE the change of E,

    dd = W [dE psi + E (M - K E)^-1 K dE psi]                              (``jvp``: one solve per dm)

    g . dd = lam . dE psi,    lam = W^T g + K^T y,    (M - K E)^T y = E^T W^T g    (``vjp``: one for ALL of m)

Both are exact for the discrete equations, multiple scattering included: nothing is linearised but the
change of the model.  Every transpose is without a conjugate; the only conjugate in a misfit's gradient is
that of the residual.

The adjoint field y needs no new physics.  The transposed coupling is the coupling with test and source
functions exchanged, by reciprocity (``MatrixFreeOperator._convolve_transposed``), and W^T g is the field
that point sources g at the receivers send into the body.  The 2 1/2-dimensional counterpart is
``sweep_gradient``.

THE FULL HESSIAN of a misfit has a second part, the residual times the second derivative of the data, which
Gauss-Newton leaves out.  With g the weights and lam their adjoint field, it takes a change dm to

    lam . dE_unit dpsi + dlam . dE_unit psi,
    dpsi = (M - K E)^-1 K dE psi,    dlam = K^T (M - K E)^-T dE^T lam

for a unit change of every parameter.  It is symmetric but need not be positive (``hessian``: two solves for
each dm, as for Gauss-Newton, after one for lam).

One object serves one incident wave and one frequency; misfits and gradients of several add up.

THE WHOLE JACOBIAN.  The adjoint field of a receiver does not depend on the incident wave.  With few
receivers and a small body, one transposed solve for each receiver and component gives the derivative of
every datum of every wave (``jacobian``), and a Gauss-Newton step is then a dense least-squares problem.
The map from the sources to the receivers depends on neither the wave nor the model, and is stored once
(``receiver_rows``).
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import numpy as np
from numpy.typing import NDArray

from .graded_voxel.basis import source_expansions
from .graded_voxel.site import contrast_operator
from .interface_receivers import CellSources, radiated_field, radiated_field_transposed
from .interface_solver import (
    InterfaceGrid,
    LateralOperator,
    MatrixFreeOperator,
    reference_moments,
    solve_system,
)

PARAMETERS = ("lambda", "mu", "rho")


def _operators(omega: float) -> NDArray:
    """The contrast operators of a unit change of lambda, mu and rho, (3, 9, 9)."""
    return np.array([contrast_operator(a, b, c, omega) for a, b, c in np.eye(3).tolist()])


def _receiver_row(
    datum: tuple[int, int], grid: InterfaceGrid, omega: float, n_source: int, points: NDArray
) -> NDArray:
    m, component = datum
    weights = np.zeros((1, 9), dtype=complex)
    weights[0, component] = 1.0
    return radiated_field_transposed(
        grid, omega, np.arange(len(grid.idx)), n_source, points[m : m + 1], weights
    )


def receiver_rows(
    op: LateralOperator | MatrixFreeOperator,
    points: NDArray,
    components: tuple[int, ...] = (0, 1, 2),
    workers: int = 1,
) -> NDArray:
    """The map from the cells' sources to the data as an array, (M, components, N, n_source, 9).

    Each row is the field that a point source at one receiver sends into the body.  For
    ``LinearisedScattering`` and ``jacobian``; worth its memory when many waves or models share the
    receivers."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    data = [(m, c) for m in range(len(points)) for c in components]
    row = partial(_receiver_row, grid=op.grid, omega=op.omega, n_source=op.n_source, points=points)
    if workers == 1:
        rows = [row(d) for d in data]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(row, data))
    return np.array(rows).reshape(len(points), len(components), len(op.grid.idx), op.n_source, 9)


class LinearisedScattering:
    """The data of one incident wave for one model, and their derivative with respect to the model.

    Args:
        op: The coupling at one frequency, for the degrees p of the field and r of the contrast; either kind.
        model: Shape (N, 1 or 4, 3): the coefficients of the changes of (lambda, mu, rho) on 1, xi_z, xi_x, xi_y
            in each cell, against the medium of the cell's own side.  Units: GPa and g/cm^3 with km/s.
        kx, ky, wave: The incident plane wave, as ``solve_interface``.
        points: The receivers (z, x, y), km, (M, 3); as ``scattered_field``, clear of every cell of the grid, for the
            derivative with respect to a cell needs its field also where the model has no contrast.
        components: Which of the nine components of the field are data; by default the displacement.
        tol: Relative tolerance of the solves, forward and adjoint.
        rows: Optional, ``receiver_rows`` of the same operator, points and components, used in place of the sums
            over wavenumbers.

    Attributes:
        data: The scattered field at the receivers, (M, len(components)).
        psi: The field in the cells, (N, na, 9).
        products: Products with the coupling so far, transposed ones included.
    """

    def __init__(
        self,
        op: LateralOperator | MatrixFreeOperator,
        model: NDArray,
        kx: float,
        ky: float,
        wave: str,
        points: NDArray,
        components: tuple[int, ...] = (0, 1, 2),
        tol: float = 1e-10,
        rows: NDArray | None = None,
    ) -> None:
        self.op, self.points, self.components, self.tol = op, np.atleast_2d(points), list(components), tol
        self.model = np.asarray(model, dtype=float)
        n = len(op.grid.idx)
        wanted = (1,) if op.r == 0 else (4,)
        if self.model.ndim != 3 or self.model.shape[::2] != (n, 3) or self.model.shape[1] not in wanted:
            raise ValueError(
                f"LinearisedScattering: with r = {op.r} the model must have shape ({n}, {wanted[0]}, 3), "
                f"a row of (lambda, mu, rho) for each function of a cell; got {self.model.shape}."
            )
        if op.r == 2:
            raise ValueError(
                "LinearisedScattering: r = 2 is not implemented; use an operator with r = 0 or 1."
            )
        shape = (len(self.points), len(self.components), n, op.n_source, 9)
        if rows is not None and rows.shape != shape:
            raise ValueError(f"LinearisedScattering: rows must have shape {shape}; got {rows.shape}.")
        self.rows = rows
        self._units = _operators(op.omega)
        self._e = self._expansions(self.model)
        self._delta = self._contrast(self.model)
        rhs = reference_moments(op.grid, op.omega, kx, ky, wave, op.n_field)[:, : op.na]
        self.psi, self.products = solve_system(op, self._delta, rhs, tol)
        self.data = self._received(np.einsum("ncbij,nbj->nci", self._e, self.psi))

    # -- the linear maps the derivative is made of ---------------------------------------------------------

    def _contrast(self, model: NDArray) -> NDArray:
        """The contrast coefficients (N, 4, 9, 9) of ``cell_contrasts``; linear in the model."""
        delta = np.zeros((len(model), 4, 9, 9), dtype=complex)
        delta[:, : model.shape[1]] = np.einsum("nal,lij->naij", model, self._units)
        return delta

    def _expansions(self, model: NDArray) -> NDArray:
        return source_expansions(self._contrast(model), self.op.n_field, self.op.n_source, self.op.na)

    def _received(self, sources: NDArray) -> NDArray:
        if self.rows is not None:
            return np.tensordot(self.rows, sources, axes=3)
        grid, omega = self.op.grid, self.op.omega
        src = CellSources(grid, omega, np.arange(len(grid.idx)), self.op.n_source, sources)
        return radiated_field(src, self.points)[:, self.components]

    def _sent_back(self, weights: NDArray) -> NDArray:
        if self.rows is not None:
            return np.tensordot(weights, self.rows, axes=2)
        full = np.zeros((len(self.points), 9), dtype=complex)
        full[:, self.components] = weights
        cells = np.arange(len(self.op.grid.idx))
        return radiated_field_transposed(
            self.op.grid, self.op.omega, cells, self.op.n_source, self.points, full
        )

    # -- the derivative ------------------------------------------------------------------------------------

    def jvp(self, change: NDArray) -> NDArray:
        """The first-order change of ``data`` for a change of the model, (N, 1 or 4, 3) to
        (M, components)."""
        change = np.asarray(change, dtype=float)
        if change.shape != self.model.shape:
            raise ValueError(
                f"jvp: the change must have the model's shape {self.model.shape}; got {change.shape}."
            )
        source = np.einsum("ncbij,nbj->nci", self._expansions(change), self.psi)
        rhs = self.op._convolve(source.reshape(len(source), -1))
        dpsi, count = solve_system(self.op, self._delta, rhs, self.tol)
        self.products += count + 1
        return self._received(source + np.einsum("ncbij,nbj->nci", self._e, dpsi))

    def vjp(self, weights: NDArray) -> NDArray:
        """sum over the data of weights times their derivative, for every parameter at once: (M, components)
        to the model's shape, complex.  No conjugate is taken."""
        weights = np.asarray(weights, dtype=complex)
        if weights.shape != self.data.shape:
            raise ValueError(
                f"vjp: the weights must have the data's shape {self.data.shape}; got {weights.shape}."
            )
        sent = self._sent_back(weights)
        lam, count = self._adjoint(sent)
        self.products += count
        return self.pair(lam, self.psi)

    def _adjoint(self, sent: NDArray) -> tuple[NDArray, int]:
        """The adjoint field on the source monomials, from the field that the receivers send back; and the
        products it took."""
        rhs = np.einsum("ncbij,nci->nbj", self._e, sent)
        if not rhs.any():  # without contrast the field sent back is the whole adjoint field
            return sent, 0
        y, count = solve_system(self.op, self._delta, rhs, self.tol, transposed=True)
        return sent + self.op._convolve_transposed(y.reshape(len(y), -1)), count + 1

    def pair(self, lam: NDArray, psi: NDArray) -> NDArray:
        """lam . dE psi for a unit change of every parameter, the model's shape: lam (N, n_source, 9) an
        adjoint field on the source monomials, psi (N, na, 9) a field in the cells."""
        out = np.empty(self.model.shape, dtype=complex)
        for a in range(self.model.shape[1]):
            unit = np.zeros((1, 4, 9, 9), dtype=complex)
            unit[0, a] = np.eye(9)
            table = source_expansions(unit, self.op.n_field, self.op.n_source, self.op.na)[0, :, :, 0, 0]
            both = np.einsum("nci,cb,nbj->nij", lam, table, psi, optimize=True)
            out[:, a] = np.einsum("nij,lij->nl", both, self._units)
        return out

    def misfit(self, observed: NDArray) -> tuple[float, NDArray]:
        """1/2 sum |data - observed|^2 and its gradient with respect to the model."""
        residual = self.data - np.asarray(observed)
        return 0.5 * float(np.sum(np.abs(residual) ** 2)), self.vjp(residual.conj()).real

    def gauss_newton(self, change: NDArray) -> NDArray:
        """The Gauss-Newton Hessian of ``misfit`` times a change of the model: a ``jvp`` and a ``vjp``."""
        return self.vjp(self.jvp(change).conj()).real

    def hessian(self, observed: NDArray) -> Callable[[NDArray], NDArray]:
        """The full Hessian of ``misfit`` as a function that multiplies a change of the model by it.

        One transposed solve now, and one forward and one transposed solve for each product."""
        lam, count = self._adjoint(self._sent_back((self.data - np.asarray(observed)).conj()))
        self.products += count

        def product(change: NDArray) -> NDArray:
            e = self._expansions(np.asarray(change, dtype=float))
            source = np.einsum("ncbij,nbj->nci", e, self.psi)
            dpsi, n = solve_system(
                self.op, self._delta, self.op._convolve(source.reshape(len(source), -1)), self.tol
            )
            self.products += n + 1
            ddata = self._received(source + np.einsum("ncbij,nbj->nci", self._e, dpsi))
            # both transposed solves in one: that of Gauss-Newton and that of the change of lam
            sent = self._sent_back(ddata.conj())
            rhs = np.einsum("ncbij,nci->nbj", self._e, sent) + np.einsum("ncbij,nci->nbj", e, lam)
            if rhs.any():
                y, n = solve_system(self.op, self._delta, rhs, self.tol, transposed=True)
                self.products += n + 1
                sent = sent + self.op._convolve_transposed(y.reshape(len(y), -1))
            return (self.pair(sent, self.psi) + self.pair(lam, dpsi)).real

        return product


def jacobian(waves: Sequence[LinearisedScattering], workers: int = 1) -> NDArray:
    """The derivative of every datum of several waves with respect to every parameter, complex, of shape
    (waves, M, components, N, 1 or 4, 3).

    The waves must share the operator, the model and ``rows``.  It takes one transposed solve for each
    receiver and component, however many the waves, ``workers`` of them at a time in threads that share the
    operator (give each one BLAS thread).  The products are counted with those of the first wave."""
    first = waves[0]
    if first.rows is None:
        raise ValueError(
            "jacobian: give the waves the stored map to the receivers, rows=receiver_rows(...)."
        )
    for other in waves[1:]:
        if (
            other.op is not first.op
            or other.rows is not first.rows
            or not np.array_equal(other.model, first.model)
        ):
            raise ValueError("jacobian: the waves must share the operator, the model and rows.")
    m, c = first.data.shape
    out = np.empty((len(waves), m, c, *first.model.shape), dtype=complex)

    def one(datum: tuple[int, int]) -> int:
        assert first.rows is not None  # checked above
        lam, count = first._adjoint(first.rows[datum])
        for w, wave in enumerate(waves):
            out[(w, *datum)] = first.pair(lam, wave.psi)
        return count

    with ThreadPoolExecutor(workers) as pool:
        first.products += sum(pool.map(one, np.ndindex(m, c)))
    return out
