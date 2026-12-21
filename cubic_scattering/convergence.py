"""Observed orders of convergence, computed from a sequence of errors.

A scheme of order p has an error e(n) = C n^(-p) on a grid of refinement n (cells across, planes in a
layer), up to terms that fall faster. Two estimates of p are used in the papers, and both are here:

* the apparent order between two grids, ``ln(e_1 / e_2) / ln(n_2 / n_1)``, which uses no other grid and so
  shows where a sequence is not yet asymptotic;
* the least-squares slope of ``ln e`` against ``ln n`` over a stated set of grids, with its standard error.

The functions take the errors as they are stored and return plain floats, so that a script can write the
result to a record beside itself. They refuse a sequence that cannot have an order (an error that is zero or
negative, a refinement that repeats) and say which entry is at fault.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LeastSquaresOrder:
    """The least-squares fit ``ln e = intercept - order * ln n``.

    Attributes:
        order: The fitted order p.
        standard_error: The standard error of p from the fit, or None for a fit through two points, which
            has no residual to estimate it from.
        intercept: The fitted ``ln C``.
        n: The refinements fitted.
    """

    order: float
    standard_error: float | None
    intercept: float
    n: tuple[float, ...]


def _checked(n: list[float], error: list[float], name: str) -> tuple[np.ndarray, np.ndarray]:
    """The refinements and errors as arrays, after checking that an order can be taken from them."""
    grid, err = np.asarray(n, dtype=float), np.asarray(error, dtype=float)
    if grid.ndim != 1 or grid.shape != err.shape:
        raise ValueError(f"{name}: {grid.size} refinements but {err.size} errors; one error per refinement")
    if grid.size < 2:
        raise ValueError(f"{name}: an order needs at least two grids, got {grid.size}")
    if not np.all(np.isfinite(grid)) or not np.all(grid > 0):
        raise ValueError(f"{name}: every refinement must be positive and finite, got {grid.tolist()}")
    if not np.all(np.isfinite(err)) or not np.all(err > 0):
        bad = [
            (g, e)
            for g, e in zip(grid.tolist(), err.tolist(), strict=True)
            if not (np.isfinite(e) and e > 0)
        ]
        raise ValueError(f"{name}: every error must be positive and finite; at fault (n, error): {bad}")
    if len(set(grid.tolist())) != grid.size:
        raise ValueError(f"{name}: a refinement is repeated in {grid.tolist()}")
    return grid, err


def apparent_order(n_1: float, error_1: float, n_2: float, error_2: float) -> float:
    """The apparent order between two grids.

    Args:
        n_1: Refinement of the first grid.
        error_1: Error on the first grid.
        n_2: Refinement of the second grid.
        error_2: Error on the second grid.

    Returns:
        ``ln(error_1 / error_2) / ln(n_2 / n_1)``.
    """
    grid, err = _checked([n_1, n_2], [error_1, error_2], "apparent order")
    return float(np.log(err[0] / err[1]) / np.log(grid[1] / grid[0]))


def successive_orders(n: list[float], error: list[float]) -> list[float]:
    """The apparent order between each grid and the next, in the order the grids are given.

    Args:
        n: Refinements.
        error: The error on each.

    Returns:
        One order for each neighbouring pair, ``len(n) - 1`` of them.
    """
    grid, err = _checked(n, error, "successive orders")
    return [apparent_order(grid[i], err[i], grid[i + 1], err[i + 1]) for i in range(grid.size - 1)]


def least_squares_order(n: list[float], error: list[float]) -> LeastSquaresOrder:
    """The least-squares slope of ``ln e`` against ``ln n``, with its standard error.

    Args:
        n: Refinements to fit (all of them: select the asymptotic grids before calling).
        error: The error on each.

    Returns:
        The fit. Its standard error is ``sqrt(RSS / (m - 2) / S_xx)`` for m grids, the usual one of a
        straight-line regression, and None for m = 2.
    """
    grid, err = _checked(n, error, "least-squares order")
    x, y = np.log(grid), np.log(err)
    x_mean, y_mean = x.mean(), y.mean()
    s_xx = float(np.sum((x - x_mean) ** 2))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / s_xx)
    intercept = float(y_mean - slope * x_mean)
    standard_error = None
    if grid.size > 2:
        rss = float(np.sum((y - intercept - slope * x) ** 2))
        standard_error = float(np.sqrt(rss / (grid.size - 2) / s_xx))
    return LeastSquaresOrder(-slope, standard_error, intercept, tuple(grid.tolist()))
