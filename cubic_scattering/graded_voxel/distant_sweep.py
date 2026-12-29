"""The coupling blocks of all cells of a grid that do not touch, over a sweep of frequencies.

``blocks.distant_block_series`` serves one offset: the power series in the wavenumber about r = 0 while k_S r
is small, and the series with the phase between the cells' centres taken out beyond. This module does the same
for every canonical offset of a grid at once, with two savings.

ONCE FOR THE GRID.  Every entry of both series is a combination of the integrals of only 35 functions, the
derivatives d^a f_t, |a| <= 4, of the radial functions f_t(r) = (r - r0)^t / r (r0 = 0 in the plain series, the
distance of the centres in the other). Those integrals are stored, not the 162 entries of the two 9 x 9
families that ``far_series_coefficients`` and ``far_phase_coefficients`` hold. The weight of the s-form is a
product over the axes, so each integral is taken one axis after another. The number of terms and the Gauss
order are those that the highest frequency of the sweep needs.

AT EACH FREQUENCY.  A weighted sum over t of the stored integrals, then one product with the tables that build
the 9 x 9 blocks from the derivatives (``blocks.family_tables``). No kernel is evaluated.
"""

import itertools
import math
from collections.abc import Callable  # noqa: TC003
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ..effective_contrasts import ReferenceMedium
from .basis import SOURCE_EXPONENTS, field_in_monomials, source_exponents
from .blocks import (
    PHASE_SERIES_FROM,
    _axis_parts,
    _gauss01,
    family_tables,
    gauss_order,
    phase_ladder_terms,
    phase_series_terms,
)
from .derivatives import derivative_terms

Offset = tuple[int, int, int]

#: the multi-indices of the 35 derivatives, by order
DERIVATIVES = tuple(
    sorted((a for a in itertools.product(range(5), repeat=3) if sum(a) <= 4), key=lambda a: (sum(a), a))
)


def plain_series_terms(ks_r: float, tol: float) -> int:
    """The number of terms of the series about r = 0 at k_S r, r the largest separation of the cells' points:
    the stopping rule of ``blocks.far_block_series``."""
    t = 5
    while ks_r ** (t - 2) / math.factorial(t - 2) >= tol:
        t += 1
    return t


def _radial_ladder(r: NDArray, r0: float, n_terms: int) -> NDArray:
    """(r^-1 d/dr)^q [(r - r0)^t / r] for q = 0 .. 4 and t < n_terms, shape (5, n_terms, N).

    For r0 = 0 the function is the single power r^m, m = t - 1, and the ladder m (m - 2) .. (m - 2q + 2) r^(m - 2q).
    It is formed so, and not from phase_ladder_terms, because its zeros must be exact: the derivatives of the
    constant (t = 1) are divided by k_S^2, and their rounding would stand out at low frequency.
    """
    if r0 == 0.0:
        plain = np.zeros((5, n_terms, len(r)))
        for t in range(n_terms):
            factor = 1.0
            for q in range(5):
                if factor:
                    plain[q, t] = factor * r ** float(t - 1 - 2 * q)
                factor *= t - 1 - 2 * q
        return plain
    s_powers = np.ones((n_terms, len(r)))
    np.cumprod(np.broadcast_to(r - r0, (n_terms - 1, len(r))), axis=0, out=s_powers[1:])
    r_powers = np.cumprod(np.broadcast_to(1.0 / r, (9, len(r))), axis=0)  # r^-1 .. r^-9
    out = np.zeros((5, n_terms, len(r)))
    work = np.empty(len(r))
    for t in range(n_terms):
        for q, terms in enumerate(phase_ladder_terms(t)):
            for a, b, c in terms:
                np.multiply(s_powers[a], r_powers[-b - 1], out=work)
                work *= c
                out[q, t] += work
    return out


def _axis_weights(exponents: list[tuple[int, int]], n_q: int) -> tuple[NDArray, NDArray]:
    """The nodes sigma on [-2, 2] of the two Gauss pieces, and the weight of each (test, source) exponent pair."""
    t, wt = _gauss01(n_q)
    lower, upper = [], []
    for et, es in exponents:
        lo, hi = (cast("Callable[[NDArray], NDArray]", p[3]) for p in _axis_parts(et, es, 0, 1.0)[:2])
        lower.append(2.0 * wt * lo(-2.0 + 2.0 * t))
        upper.append(2.0 * wt * hi(2.0 * t))
    return np.concatenate([-2.0 + 2.0 * t, 2.0 * t]), np.concatenate([lower, upper], axis=1)


def derivative_integrals(
    offset: Offset, n_terms: int, r0: float, n_q: int, n_source: int = 10, n_test: int = 4
) -> NDArray:
    """The integrals over two unit cells of d^a [(r - r0)^t / r], shape (n_terms, 35, n_test * n_source).

    The s-form of ``blocks._sform`` with n_q Gauss points per axis on each piece, on the test and source
    monomials.
    """
    src, tst = source_exponents(n_source), SOURCE_EXPONENTS[:n_test]
    pairs = sorted({(a[i], c[i]) for a in tst for c in src for i in range(3)})
    index = {p: k for k, p in enumerate(pairs)}
    sigma, weights = _axis_weights(pairs, n_q)
    axes = [2.0 * o + sigma for o in offset]
    x, y, z = (g.ravel() for g in np.meshgrid(*axes, indexing="ij"))
    ladder = _radial_ladder(np.sqrt(x * x + y * y + z * z), r0, n_terms)
    powers = [np.cumprod(np.stack([np.ones_like(v), v, v, v, v]), axis=0) for v in (x, y, z)]
    n_s, n_e = len(sigma), len(pairs)
    e = np.array([[[index[a[i], c[i]] for c in src] for a in tst] for i in range(3)]).reshape(3, -1)
    out = np.empty((n_terms, len(DERIVATIVES), n_test * n_source))
    values, work = np.empty((n_terms, len(x))), np.empty((n_terms, len(x)))  # reused: they are large
    for k, a in enumerate(DERIVATIVES):
        values[:] = 0.0
        for coef, (e0, e1, e2), q in derivative_terms(a):
            np.multiply(ladder[q], coef * powers[0][e0] * powers[1][e1] * powers[2][e2], out=work)
            values += work
        v = values.reshape(-1, n_s) @ weights.T  # [(t, x, y), e2]
        v = weights @ v.reshape(n_terms, n_s, n_s, n_e)  # [t, x, e1, e2]
        v = weights @ v.reshape(n_terms, n_s, n_e * n_e)  # [t, e0, (e1, e2)]
        out[:, k] = v.reshape(n_terms, n_e, n_e, n_e)[:, e[0], e[1], e[2]]
    return out


class BlockSweep(Protocol):
    """What ``fft.canonical_blocks`` needs of an object that supplies a grid's blocks over a sweep."""

    n_sub: int
    h: float
    ref: ReferenceMedium
    n_source: int
    n_test: int
    #: whether ``blocks`` returns the touching blocks as well
    holds_touching: bool

    def check(self, n_sub: int, h: float, ref: ReferenceMedium, n_source: int, n_test: int) -> None: ...

    def blocks(self, omega: float) -> dict[Offset, NDArray]: ...


def check_made_for(
    sweep: BlockSweep, n_sub: int, h: float, ref: ReferenceMedium, n_source: int, n_test: int
) -> None:
    """Raise a ValueError unless ``sweep`` was made for that grid, medium and cell."""
    old = sweep.ref
    mine = (sweep.n_sub, sweep.h, old.alpha, old.beta, old.rho, sweep.n_source, sweep.n_test)
    asked = (n_sub, h, ref.alpha, ref.beta, ref.rho, n_source, n_test)
    if mine[0] != asked[0] or mine[5:] != asked[5:] or not np.allclose(mine[1:5], asked[1:5], rtol=1e-13):
        name = type(sweep).__name__
        raise ValueError(
            f"{name}: made for (n_sub, h, alpha, beta, rho, n_source, n_test) = {mine}, asked for {asked}. "
            f"Fix: build {name}(n_sub, h, ref, omega_max, n_source, n_test) for this grid."
        )


class DistantBlockSweep:
    """Every canonical block of cells that do not touch, at any frequency up to ``omega_max``.

    Args:
        n_sub: Cells along the grid's side; the offsets are those of ``blocks.coupling_blocks_far_lattice``.
        h: The cells' half-side.
        ref: The background medium.
        omega_max: The highest angular frequency of the sweep, which sets the terms and the Gauss order.
        n_source: Source monomials (10 or 35).
        n_test: Field functions (4 or 10).
        tol: The truncation tolerance of the series.
        workers: Threads for the coefficients; each holds up to about 0.2 GB while it works.
        budget_bytes: The most memory the stored integrals may take, checked before any is computed. They take
            about ten times the blocks of one frequency, whatever the size of the grid: at k_S h = 0.5, 0.3 GB
            for 14 cells across and 6.3 GB for 40 at degree one, 2.7 GB for 14 and 12.5 GB for 24 at degree two.

    Raises:
        ValueError: when the grid has no cells that do not touch, omega_max is not positive, or the integrals
            would not fit in ``budget_bytes``.
    """

    #: the touching blocks are not held: ``fft.canonical_blocks`` takes them from their own table
    holds_touching = False

    def __init__(
        self,
        n_sub: int,
        h: float,
        ref: ReferenceMedium,
        omega_max: float,
        n_source: int = 10,
        n_test: int = 4,
        tol: float = 1e-14,
        workers: int = 1,
        budget_bytes: float = 4e9,
    ) -> None:
        if n_sub < 3 or not omega_max > 0.0:
            raise ValueError(
                f"DistantBlockSweep: n_sub = {n_sub} and omega_max = {omega_max}; it needs n_sub >= 3 (smaller "
                f"grids hold only touching cells) and omega_max > 0. Fix: pass the sweep's highest angular "
                f"frequency, e.g. omega_max=2 * pi * 50, or use canonical_blocks without a sweep."
            )
        self.n_sub, self.h, self.ref, self.omega_max = n_sub, h, ref, omega_max
        self.n_source, self.n_test, self.tol = n_source, n_test, tol
        reach: dict[Offset, float] = {
            (o[0], o[1], o[2]): 2.0 * math.sqrt(sum(c * c for c in o)) + 2.0 * math.sqrt(3.0)
            for o in itertools.product(range(n_sub), repeat=3)
            if o[0] >= o[1] >= o[2] and o[0] >= 2
        }
        # in order of distance, so that at any frequency the plain series serves a leading run of offsets
        self.offsets: list[Offset] = sorted(reach, key=lambda o: (reach[o], o))
        self.reach = np.array([reach[o] for o in self.offsets])
        self.r0 = 2.0 * np.linalg.norm(np.array(self.offsets, dtype=float), axis=1)
        ks_h = omega_max / ref.beta * h
        top = ks_h * self.reach
        #: the first offset that needs the phase taken out at the highest frequency
        self.first_phase = int(np.searchsorted(top, PHASE_SERIES_FROM))
        n_plain = plain_series_terms(min(float(top[-1]), PHASE_SERIES_FROM), tol)
        n_phase = phase_series_terms(ks_h, tol)
        n_ac = n_test * n_source
        n_o, n_d = len(self.offsets), len(DERIVATIVES)
        needed = 8 * n_d * n_ac * (n_o * n_plain + (n_o - self.first_phase) * n_phase)
        if needed > budget_bytes:
            raise ValueError(
                f"DistantBlockSweep: the integrals of {n_o} offsets take {needed / 1e9:.1f} GB, over budget_bytes = "
                f"{budget_bytes / 1e9:.1f} GB. Fix: solve without a sweep object (sweep=None), which forms the blocks "
                f"by quadrature at each frequency and stores nothing, or pass a larger budget, e.g. "
                f"budget_bytes={1.1 * needed:.1e}, if the memory is there."
            )
        self.plain = np.zeros((n_o, n_plain, n_d, n_ac))
        self.phase = np.zeros((n_o - self.first_phase, n_phase, n_d, n_ac))

        def fill(i: int) -> None:
            o = self.offsets[i]
            n_q = gauss_order(o, ks_h)
            n_t = plain_series_terms(min(float(top[i]), PHASE_SERIES_FROM), tol)
            self.plain[i, :n_t] = derivative_integrals(o, n_t, 0.0, n_q, n_source, n_test)
            if i >= self.first_phase:
                self.phase[i - self.first_phase] = derivative_integrals(
                    o, n_phase, float(self.r0[i]), n_q, n_source, n_test
                )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill, range(n_o)))
        ta, tb = family_tables()
        self._orders = np.array([sum(a) for a in DERIVATIVES], dtype=float)
        self._tables = np.zeros((2, n_d, 81))
        for f, table in enumerate((ta, tb)):
            for idx, coef in table.items():
                row = DERIVATIVES.index((idx.count(0), idx.count(1), idx.count(2)))
                self._tables[f, row] += coef.reshape(81)

    @property
    def nbytes(self) -> int:
        """The memory the stored integrals take."""
        return self.plain.nbytes + self.phase.nbytes

    def check(self, n_sub: int, h: float, ref: ReferenceMedium, n_source: int, n_test: int) -> None:
        """Raise a ValueError unless this sweep was made for that grid, medium and cell."""
        check_made_for(self, n_sub, h, ref, n_source, n_test)

    def _weights(self, omega: float, first: int, last: int, phase: bool) -> NDArray:
        """The weights of the two families, (offset, 4, term): Re A, Re B, Im A, Im B."""
        k_s, k_p = omega / self.ref.beta * self.h, omega / self.ref.alpha * self.h
        if phase:
            n_t = phase_series_terms(k_s, self.tol)
            r0 = self.r0[first:last, None]
        else:
            n_t = plain_series_terms(k_s * float(self.reach[last - 1]), self.tol)
            n_t = min(n_t, self.plain.shape[1])
            r0 = np.zeros((1, 1))
        t = np.arange(n_t)
        unit = 1j**t / np.array([float(math.factorial(i)) for i in t])
        shear = np.exp(1j * k_s * r0) * unit * k_s**t
        both = np.exp(1j * k_p * r0) * unit * k_p**t
        w = np.stack([shear, (shear - both) / k_s**2], axis=1) * self.h**5 / (4.0 * np.pi * self.ref.mu)
        if not phase:  # the two t = 0 terms are equal: their difference is zero, not a rounding error
            w[:, 1, 0] = 0.0
        w = np.concatenate([w.real, w.imag], axis=1)
        return np.broadcast_to(w, (last - first, 4, n_t))

    def blocks(self, omega: float) -> dict[Offset, NDArray]:
        """The blocks at one frequency, as ``blocks.coupling_blocks_far_lattice`` returns them.

        Raises:
            ValueError: when omega is not in (0, omega_max].
        """
        if not 0.0 < omega <= self.omega_max * (1.0 + 1e-12):
            raise ValueError(
                f"DistantBlockSweep.blocks: omega = {omega} is outside (0, {self.omega_max}], the sweep its "
                f"coefficients were made for. Fix: build it with a larger omega_max, e.g. omega_max={omega}."
            )
        n_o = len(self.offsets)
        split = int(np.searchsorted(omega / self.ref.beta * self.h * self.reach, PHASE_SERIES_FROM))
        split = max(split, self.first_phase)
        out: dict[Offset, NDArray] = {}
        # an entry with |a| derivatives scales as h^(5 - |a|) in the first family; the second always carries the
        # two of d_i d_j and is divided by (k_S h)^2, so it scales as h^(7 - |a|)
        scale = self.h ** (np.array([[0.0], [2.0]]) - self._orders)
        to_block = (self._tables * scale[:, :, None]).reshape(-1, 81)  # (70, 81)
        used = np.flatnonzero(np.abs(to_block).max(axis=1))
        to_block = to_block[used].T
        n_d, n_ac = len(DERIVATIVES), self.n_test * self.n_source
        for first, last, phase in ((0, split, False), (split, n_o, True)):
            if first == last:
                continue
            w = self._weights(omega, first, last, phase)
            store = (
                self.phase[first - self.first_phase : last - self.first_phase]
                if phase
                else self.plain[:last]
            )
            sums = w @ store[:, : w.shape[-1]].reshape(last - first, w.shape[-1], n_d * n_ac)
            sums = sums.reshape(last - first, 2, 2 * n_d, n_ac)[:, :, used]
            parts = to_block @ sums  # (offset, re/im, 81, test and source)
            full = np.empty((last - first, n_ac, 81), dtype=complex)
            full.real, full.imag = parts[:, 0].swapaxes(1, 2), parts[:, 1].swapaxes(1, 2)
            full = full.reshape(-1, self.n_test, self.n_source, 9, 9)
            if self.n_test != 4:
                full = np.einsum("am,om...->oa...", field_in_monomials(self.n_test), full)
            out.update(zip(self.offsets[first:last], full, strict=True))
        return dict(sorted(out.items()))
