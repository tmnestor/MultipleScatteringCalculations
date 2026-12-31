"""The derivative of the data with respect to a body near a welded interface, in three dimensions.

THE MODEL.  In each cell the changes of lambda, mu and rho are polynomials, sum_a m[n, a, l] Q_a(xi), with Q_a = 1 or
{1, xi_z, xi_x, xi_y} (r = 0 or 1) and l = 0, 1, 2 for lambda, mu, rho.  The contrast operator is linear in m, so that
its derivative is exact.

THE DATA.  With E the operator from a cell's field to its source, linear in m, K the coupling and W the map from the
sources to the receivers (``interface_receivers.radiated_field``), the scattered displacement d is

    (M - K E) psi = b,        d = W E psi.

THE DERIVATIVE.  For a change dm, with dE the change of E,

    dd = W [dE psi + E (M - K E)^-1 K dE psi]                                    one more solve per dm (``jvp``),

    g . dd = lam . dE psi,    lam = W^T g + K^T y,    (M - K E)^T y = E^T W^T g   one more solve for ALL of m (``vjp``).

Both are exact for the discrete equations, multiple scattering included: nothing is linearised but the change of the
model.  Every transpose is without a conjugate; the only conjugate in a misfit's gradient is that of the residual.

The adjoint field y needs no new physics.  The transposed coupling is the coupling with test and source functions
exchanged, by reciprocity (``MatrixFreeOperator._convolve_transposed``), and W^T g is the field that point sources g at
the receivers send into the body.  The 2 1/2-dimensional counterpart is ``sweep_gradient``.

One object serves one incident wave and one frequency; misfits and gradients of several add up.
"""

import numpy as np
from numpy.typing import NDArray

from .graded_voxel.basis import source_expansions
from .graded_voxel.site import contrast_operator
from .interface_receivers import CellSources, radiated_field, radiated_field_transposed
from .interface_solver import LateralOperator, MatrixFreeOperator, reference_moments, solve_system

PARAMETERS = ("lambda", "mu", "rho")


def _operators(omega: float) -> NDArray:
    """The contrast operators of a unit change of lambda, mu and rho, (3, 9, 9)."""
    return np.array([contrast_operator(a, b, c, omega) for a, b, c in np.eye(3).tolist()])


class LinearisedScattering:
    """The data of one incident wave for one model, and their derivative with respect to the model.

    Args:
        op: The coupling at one frequency, for the degrees p of the field and r of the contrast; either kind.
        model: Shape (N, 1 or 4, 3): the coefficients of the changes of (lambda, mu, rho) on 1, xi_z, xi_x, xi_y in each
            cell, against the medium of the cell's own side.  Units: GPa and g/cm^3 with km/s.
        kx, ky, wave: The incident plane wave, as ``solve_interface``.
        points: The receivers (z, x, y), km, (M, 3); as ``scattered_field``, clear of every cell of the grid, for the
            derivative with respect to a cell needs its field also where the model has no contrast.
        components: Which of the nine components of the field are data; by default the displacement.
        tol: Relative tolerance of the solves, forward and adjoint.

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
    ) -> None:
        self.op, self.points, self.components, self.tol = op, np.atleast_2d(points), list(components), tol
        self.model = np.asarray(model, dtype=float)
        n = len(op.grid.idx)
        wanted = (1,) if op.r == 0 else (4,)
        if self.model.ndim != 3 or self.model.shape[::2] != (n, 3) or self.model.shape[1] not in wanted:
            raise ValueError(
                f"LinearisedScattering: with r = {op.r} the model must have shape ({n}, {wanted[0]}, 3), a row of (lambda, "
                f"mu, rho) for each function of a cell; got {self.model.shape}."
            )
        if op.r == 2:
            raise ValueError(
                "LinearisedScattering: r = 2 is not implemented; use an operator with r = 0 or 1."
            )
        self._units = _operators(op.omega)
        self._e = self._expansions(self.model)
        self._delta = self._contrast(self.model)
        rhs = reference_moments(op.grid, op.omega, kx, ky, wave, op.n_field)[:, : op.na]
        self.psi, self.products = solve_system(op, self._delta, rhs, tol)
        self.data = self._received(np.einsum("ncbij,nbj->nci", self._e, self.psi))

    # -- the linear maps the derivative is made of ----------------------------------------------------------

    def _contrast(self, model: NDArray) -> NDArray:
        """The contrast coefficients (N, 4, 9, 9) of ``cell_contrasts``; linear in the model."""
        delta = np.zeros((len(model), 4, 9, 9), dtype=complex)
        delta[:, : model.shape[1]] = np.einsum("nal,lij->naij", model, self._units)
        return delta

    def _expansions(self, model: NDArray) -> NDArray:
        return source_expansions(self._contrast(model), self.op.n_field, self.op.n_source, self.op.na)

    def _received(self, sources: NDArray) -> NDArray:
        grid, omega = self.op.grid, self.op.omega
        src = CellSources(grid, omega, np.arange(len(grid.idx)), self.op.n_source, sources)
        return radiated_field(src, self.points)[:, self.components]

    def _sent_back(self, weights: NDArray) -> NDArray:
        full = np.zeros((len(self.points), 9), dtype=complex)
        full[:, self.components] = weights
        cells = np.arange(len(self.op.grid.idx))
        return radiated_field_transposed(
            self.op.grid, self.op.omega, cells, self.op.n_source, self.points, full
        )

    # -- the derivative -------------------------------------------------------------------------------------

    def jvp(self, change: NDArray) -> NDArray:
        """The first-order change of ``data`` for a change of the model, (N, 1 or 4, 3) to (M, components)."""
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
        """sum over the data of weights times their derivative, for every parameter at once: (M, components) to the
        model's shape, complex.  No conjugate is taken."""
        weights = np.asarray(weights, dtype=complex)
        if weights.shape != self.data.shape:
            raise ValueError(
                f"vjp: the weights must have the data's shape {self.data.shape}; got {weights.shape}."
            )
        sent = self._sent_back(weights)
        rhs = np.einsum("ncbij,nci->nbj", self._e, sent)
        lam = sent
        if rhs.any():  # without contrast the field sent back is the whole adjoint field
            y, count = solve_system(self.op, self._delta, rhs, self.tol, transposed=True)
            lam = sent + self.op._convolve_transposed(y.reshape(len(y), -1))
            self.products += count + 1
        return self.pair(lam, self.psi)

    def pair(self, lam: NDArray, psi: NDArray) -> NDArray:
        """lam . dE psi for a unit change of every parameter, the model's shape: lam (N, n_source, 9) an adjoint field on the
        source monomials, psi (N, na, 9) a field in the cells."""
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
