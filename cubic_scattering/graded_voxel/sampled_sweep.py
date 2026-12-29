"""Every coupling block of a grid over a sweep of frequencies, interpolated between a few sampled ones.

A block is a smooth function of the frequency: an integral of exp(i k r) over separations r up to the largest,
r_max, with weights that do not oscillate. On (0, k_max) its Chebyshev coefficients fall as the Bessel functions
J_n(k_max r_max / 2), faster than any power once n passes k_max r_max / 2. So the blocks are computed at the
Chebyshev points of the sweep, as many as bring that Bessel function below a tolerance, by
``fft.canonical_blocks`` as for any single frequency, and at every other frequency interpolated between them by
the barycentric formula, a weighted sum of the stored blocks.

Against ``distant_sweep.DistantBlockSweep``, which sums a power series over stored integrals: this forms the
blocks of a long sweep in less time and takes in the touching blocks too, but it stores ten times as many numbers at
14 cells across, and more on larger grids, since the number of samples grows with the distance and the terms of the
series do not. In whole solves the two cost the same to a few per cent, the solve being most of the work
(scripts/measure_sampled_solves.py), so the series is the one to use unless the grid is small.
"""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import jv

from ..effective_contrasts import ReferenceMedium
from .distant_sweep import Offset, check_made_for
from .fft import canonical_blocks


def sample_points(ks_r: float, tol: float) -> int:
    """The number of Chebyshev points for a sweep whose largest k_S r is ks_r: the first n past ks_r / 2 at
    which |J_n(ks_r / 2)| < tol."""
    x = ks_r / 2.0
    n = math.ceil(x) + 1
    while abs(jv(n, x)) > tol:
        n += 1
    return n


def store_shape(
    n_sub: int, ks_h: float, n_source: int = 10, n_test: int = 4, tol: float = 1e-14
) -> tuple[int, int, int, int, int, int]:
    """The shape of the complex numbers a ``SampledBlockSweep`` stores for a sweep that ends at k_S h = ks_h:
    samples, offsets, test functions, source monomials and the 9 x 9 entries."""
    # the largest separation of two points of the grid's cube, from corner to corner
    count = sample_points(ks_h * 2.0 * math.sqrt(3.0) * n_sub, tol)
    return count, n_sub * (n_sub + 1) * (n_sub + 2) // 6, n_test, n_source, 9, 9


class SampledBlockSweep:
    """Every canonical block of a grid, touching ones included, at any frequency up to ``omega_max``.

    Args:
        n_sub: Cells along the grid's side; the offsets are those of ``fft.canonical_blocks``.
        h: The cells' half-side.
        ref: The background medium.
        omega_max: The highest angular frequency of the sweep.
        n_source: Source monomials (10 or 35).
        n_test: Field functions (4 or 10).
        tol: The size at which the Chebyshev coefficients of exp(i k r) are dropped.
        budget_bytes: The most memory the stored blocks may take, checked before any is computed.

    Raises:
        ValueError: when omega_max is not positive, or the blocks would not fit in ``budget_bytes``.
    """

    #: ``blocks`` returns the touching blocks as well
    holds_touching = True

    def __init__(
        self,
        n_sub: int,
        h: float,
        ref: ReferenceMedium,
        omega_max: float,
        n_source: int = 10,
        n_test: int = 4,
        tol: float = 1e-14,
        budget_bytes: float = 4e9,
    ) -> None:
        if n_sub < 1 or not omega_max > 0.0:
            raise ValueError(
                f"SampledBlockSweep: n_sub = {n_sub} and omega_max = {omega_max}; it needs n_sub >= 1 and "
                f"omega_max > 0. Fix: pass the sweep's highest angular frequency, e.g. omega_max=2 * pi * 50."
            )
        self.n_sub, self.h, self.ref, self.omega_max = n_sub, h, ref, omega_max
        self.n_source, self.n_test = n_source, n_test
        count, *shape = store_shape(n_sub, omega_max / ref.beta * h, n_source, n_test, tol)
        self.shape = tuple(shape)
        needed = 16 * count * math.prod(shape)
        if needed > budget_bytes:
            raise ValueError(
                f"SampledBlockSweep: {count} samples of {shape[0]} blocks take {needed / 1e9:.1f} GB, over "
                f"budget_bytes = {budget_bytes / 1e9:.1f} GB. Fix: use distant_sweep.DistantBlockSweep, which stores "
                f"a tenth as much or less, or pass a larger budget, e.g. budget_bytes={1.1 * needed:.1e}, if the memory "
                f"is there."
            )
        theta = np.pi * (2.0 * np.arange(count) + 1.0) / (2.0 * count)
        self.nodes = 0.5 * omega_max * (1.0 + np.cos(theta))
        self._weights = np.sin(theta) * (-1.0) ** np.arange(count)
        self.values = np.empty((count, 2 * math.prod(self.shape)))  # real and imaginary parts interleaved
        for row, omega in zip(self.values, self.nodes, strict=True):
            at_node = canonical_blocks(n_sub, h, float(omega), ref, n_source, n_test)
            self.offsets: list[Offset] = list(at_node)
            row[:] = np.stack(list(at_node.values())).ravel().view(float)

    @property
    def nbytes(self) -> int:
        """The memory the stored blocks take."""
        return self.values.nbytes

    def check(self, n_sub: int, h: float, ref: ReferenceMedium, n_source: int, n_test: int) -> None:
        """Raise a ValueError unless this sweep was made for that grid, medium and cell."""
        check_made_for(self, n_sub, h, ref, n_source, n_test)

    def _interpolation(self, omega: float) -> NDArray:
        """The weight of each sample at omega; a sample's own frequency takes that sample alone."""
        gap = omega - self.nodes
        at = np.flatnonzero(gap == 0.0)
        if len(at):
            return np.eye(len(self.nodes))[at[0]]
        c = self._weights / gap
        return c / c.sum()

    def blocks(self, omega: float) -> dict[Offset, NDArray]:
        """The blocks at one frequency, as ``fft.canonical_blocks`` returns them.

        Raises:
            ValueError: when omega is not in (0, omega_max].
        """
        if not 0.0 < omega <= self.omega_max * (1.0 + 1e-12):
            raise ValueError(
                f"SampledBlockSweep.blocks: omega = {omega} is outside (0, {self.omega_max}], the sweep that was "
                f"sampled. Fix: build it with a larger omega_max, e.g. omega_max={omega}."
            )
        full = (self._interpolation(omega) @ self.values).view(complex).reshape(self.shape)
        return dict(zip(self.offsets, full, strict=True))
