"""The coupling blocks of all cells of a grid that do not touch, over a sweep of frequencies.

The power series in the wavenumber with the phase between the cells' centres taken out
(``blocks.far_block_phase_series``), for every canonical offset of a grid at once, with two savings.

ONCE FOR THE GRID.  Every entry of a block is a combination of the integrals over the two cells of the derivatives
d^a psi_t, |a| <= 4, of the radial functions psi_t(r) = (r - r0)^t / r, r0 the distance of the centres. There are 35
such derivatives, and since (r psi_t)'' = t (t - 1) r psi_(t-2),

    Laplacian psi_t = t (t - 1) psi_(t-2),

which summed over the series is the Helmholtz equation of the spherical wave. So a derivative with d_2^2 in it
follows from the others: the 25 with at most one d_2 are stored (``STORED``), and the other ten are put together
at each frequency from sums of the same integrals with other weights (``_reduced``). The weight of the s-form
is a product over the axes, so each integral is taken one axis after another. The number of terms and the Gauss
order are those that the highest frequency of the sweep needs; neither depends on the distance.

AT EACH FREQUENCY.  Weighted sums over t of the stored integrals, then one product with the tables that build the
9 x 9 blocks from the derivatives (``blocks.family_tables``). No kernel is evaluated.
"""

import math
from collections import defaultdict
from collections.abc import Callable  # noqa: TC003
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from ..effective_contrasts import ReferenceMedium
from .basis import SOURCE_EXPONENTS, field_in_monomials, source_exponents
from .blocks import (
    _axis_parts,
    _far_component_order,
    _gauss01,
    family_tables,
    gauss_order,
    phase_ladder_terms,
    phase_series_terms,
    phase_series_weights,
)
from .derivatives import derivative_terms

Offset = tuple[int, int, int]

Index = tuple[int, int, int]

#: the 25 stored derivatives, by order: those with at most one d_2
STORED: tuple[Index, ...] = tuple(
    sorted(
        ((a, b, c) for a in range(5) for b in range(5) for c in range(2) if a + b + c <= 4),
        key=lambda a: (sum(a), a),
    )
)
#: offsets summed together at a frequency, which bounds the working memory
CHUNK = 256


def _reduced(a: Index) -> dict[tuple[Index, int], float]:
    """d^a f in the stored derivatives of f and of its Laplacians: {(index, m): coefficient of d^index of the
    m-th Laplacian of f}, by d_2^2 = Laplacian - d_0^2 - d_1^2."""
    if a[2] < 2:
        return {(a, 0): 1.0}
    lower = (a[0], a[1], a[2] - 2)
    out: dict[tuple[Index, int], float] = defaultdict(float)
    for (index, m), c in _reduced(lower).items():
        out[index, m + 1] += c
    for other in ((lower[0] + 2, lower[1], lower[2]), (lower[0], lower[1] + 2, lower[2])):
        for key, c in _reduced(other).items():
            out[key] -= c
    return {k: c for k, c in out.items() if c}


@cache
def _block_table() -> tuple[tuple[tuple[int, int], ...], NDArray]:
    """The derivatives a block needs, as (field, stored index), and the (81, len) table that makes it from them.

    The fields are 0: g_S, 1: its Laplacian, 2: B = (g_S - g_P) / k_S^2, 3: Laplacian of B, 4: that of 3.
    """
    entries: dict[tuple[int, int], NDArray] = defaultdict(lambda: np.zeros(81))
    for first, table in zip((0, 2), family_tables(), strict=True):
        for idx, coef in table.items():
            for (index, m), c in _reduced((idx.count(0), idx.count(1), idx.count(2))).items():
                entries[first + m, STORED.index(index)] += c * coef.reshape(81)
    keys = tuple(sorted(k for k, v in entries.items() if np.any(v)))
    return keys, np.stack([entries[k] for k in keys], axis=1)


def _radial_ladder(r: NDArray, r0: float, n_terms: int) -> NDArray:
    """(r^-1 d/dr)^q [(r - r0)^t / r] for q = 0 .. 4 and t < n_terms, shape (5, n_terms, N)."""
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
    """The integrals over two unit cells of d^a [(r - r0)^t / r], shape (n_terms, 25, n_test * n_source), a over
    ``STORED``.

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
    out = np.empty((n_terms, len(STORED), n_test * n_source))
    values, work = np.empty((n_terms, len(x))), np.empty((n_terms, len(x)))  # reused: they are large
    for k, a in enumerate(STORED):
        values[:] = 0.0
        for coef, (e0, e1, e2), q in derivative_terms(a):
            np.multiply(ladder[q], coef * powers[0][e0] * powers[1][e1] * powers[2][e2], out=work)
            values += work
        v = values.reshape(-1, n_s) @ weights.T  # [(t, x, y), e2]
        v = weights @ v.reshape(n_terms, n_s, n_s, n_e)  # [t, x, e1, e2]
        v = weights @ v.reshape(n_terms, n_s, n_e * n_e)  # [t, e0, (e1, e2)]
        out[:, k] = v.reshape(n_terms, n_e, n_e, n_e)[:, e[0], e[1], e[2]]
    return out


def store_shape(
    n_sub: int, ks_h: float, n_source: int = 10, n_test: int = 4, tol: float = 1e-14
) -> tuple[int, int, int, int]:
    """The shape of the real numbers a ``DistantBlockSweep`` stores for a sweep that ends at k_S h = ks_h: offsets,
    terms, derivatives, pairs of a test and a source monomial."""
    offsets = n_sub * (n_sub + 1) * (n_sub + 2) // 6 - 4  # less the four that touch
    return offsets, phase_series_terms(ks_h, tol), len(STORED), n_test * n_source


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
    about four times the blocks of one frequency, whatever the size of the grid: at k_S h = 0.5, 0.1 GB
                for 14 cells across and 2.3 GB for 40 at degree one, 1.0 GB for 14 and 4.5 GB for 24 at degree two.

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
        self.offsets: list[Offset] = [
            (a, b, c) for a in range(2, n_sub) for b in range(a + 1) for c in range(b + 1)
        ]
        self.r0 = 2.0 * np.linalg.norm(np.array(self.offsets, dtype=float), axis=1)
        ks_h = omega_max / ref.beta * h
        shape = store_shape(n_sub, ks_h, n_source, n_test, tol)
        needed = 8 * math.prod(shape)
        if needed > budget_bytes:
            raise ValueError(
                f"DistantBlockSweep: the integrals of {shape[0]} offsets take {needed / 1e9:.1f} GB, over budget_bytes = "
                f"{budget_bytes / 1e9:.1f} GB. Fix: solve without a sweep object (sweep=None), which forms the blocks "
                f"by quadrature at each frequency and stores nothing, or pass a larger budget, e.g. "
                f"budget_bytes={1.1 * needed:.1e}, if the memory is there."
            )
        self.integrals = np.empty(shape)  # [offset, term, derivative, (test, source)]

        def fill(i: int) -> None:
            o = self.offsets[i]
            self.integrals[i] = derivative_integrals(
                o, shape[1], float(self.r0[i]), gauss_order(o, ks_h), n_source, n_test
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fill, range(len(self.offsets))))

    @property
    def nbytes(self) -> int:
        """The memory the stored integrals take."""
        return self.integrals.nbytes

    def check(self, n_sub: int, h: float, ref: ReferenceMedium, n_source: int, n_test: int) -> None:
        """Raise a ValueError unless this sweep was made for that grid, medium and cell."""
        check_made_for(self, n_sub, h, ref, n_source, n_test)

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
        ks_h, kp_h = omega / self.ref.beta * self.h, omega / self.ref.alpha * self.h
        n_t = min(phase_series_terms(ks_h, self.tol), self.integrals.shape[1])
        g_s, g_p, b = phase_series_weights(ks_h, kp_h, self.r0, n_t)
        slow = (kp_h / ks_h) ** 2
        # the weights of g_S and its Laplacian, of B and of its first two (Laplacian g_k = -k^2 g_k)
        fields = np.stack(
            [g_s, -(ks_h**2) * g_s, b, slow * g_p - g_s, ks_h**2 * g_s - slow * kp_h**2 * g_p], axis=1
        )
        weights = np.stack([fields.real, fields.imag], axis=1)  # (offset, re/im, field, term)
        keys, table = _block_table()
        field, index = (np.array(k) for k in zip(*keys, strict=True))
        n_ac = self.n_test * self.n_source
        # an entry scales as h^5, and as 1/h for each strain or moment index
        scale = self.h**5 / (4.0 * np.pi * self.ref.mu) * self.h ** (-_far_component_order())
        table = table * scale[:, None]
        out: dict[Offset, NDArray] = {}
        for first in range(0, len(self.offsets), CHUNK):
            part = slice(first, min(first + CHUNK, len(self.offsets)))
            n_o = part.stop - part.start
            stored = self.integrals[part, :n_t].reshape(n_o, n_t, len(STORED) * n_ac)
            sums = weights[part].reshape(n_o, 10, n_t) @ stored
            sums = sums.reshape(n_o, 2, 5, len(STORED), n_ac)[:, :, field, index]
            parts = table @ sums  # (offset, re/im, 81, test and source)
            full = np.empty((n_o, n_ac, 81), dtype=complex)
            full.real, full.imag = parts[:, 0].swapaxes(1, 2), parts[:, 1].swapaxes(1, 2)
            full = full.reshape(-1, self.n_test, self.n_source, 9, 9)
            if self.n_test != 4:
                full = np.einsum("am,om...->oa...", field_in_monomials(self.n_test), full)
            out.update(zip(self.offsets[part], full, strict=True))
        return out
