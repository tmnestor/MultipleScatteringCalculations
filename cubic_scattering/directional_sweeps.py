#!/usr/bin/env python3
"""Direction-pure partial-wave sweeps for the Cartesian G0 matvec.

Coupling WITHIN a depth plane is summed on the k_x pole by a running
accumulation along x; coupling BETWEEN depth planes is summed on the k_z pole in
the lateral wavenumber domain. Every sweep marches along an axis of nonzero
separation, so the same-depth sum that diverges in the conventional k_z-pole
construction is never the one evaluated.

The state is the 9-component (u_z, u_x, u_y, e_zz, e_xx, e_yy, 2e_xy, 2e_zy,
2e_zx) vector throughout. There is no representation conversion at any sweep
boundary.

Coordinates: z = axis 0 (down), x = axis 1 (right), y = axis 2 (out).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .effective_contrasts import ReferenceMedium
from .sweep_kernels import LateralSplit, lateral_split_9x9, vertical_kernel_9x9


@dataclass(frozen=True)
class SweepGrid:
    """Lattice and quadrature for a 2.5-D sweep at one k_y.

    Attributes:
        n_z: Number of depth planes.
        n_x: Number of sites along x per plane. Must be >= 2.
        pitch: Voxel pitch, km.
        ky: The 2.5-D lateral parameter, 1/km.
        kz_nodes: k_z quadrature nodes, shape (n_kz,).
        kz_weights: k_z quadrature weights INCLUDING the 1/(2 pi), shape (n_kz,).
        kx_nodes: k_x quadrature nodes for the inter-plane sweep, shape (n_kx,).
        kx_weights: k_x quadrature weights INCLUDING the 1/(2 pi), shape (n_kx,).
    """

    n_z: int
    n_x: int
    pitch: float
    ky: float
    kz_nodes: NDArray
    kz_weights: NDArray
    kx_nodes: NDArray
    kx_weights: NDArray


def make_sweep_grid(
    n_z: int,
    n_x: int,
    pitch: float,
    ky: float,
    *,
    kz_max: float | None = None,
    n_kz: int = 2048,
    kx_max: float | None = None,
    n_kx: int = 2048,
) -> SweepGrid:
    """Build the lattice and both quadratures.

    The k_z integrand decays as e^{-|kz| pitch} at the nearest-neighbour
    separation, so the default cutoff is 30/pitch -- about thirteen e-foldings.
    The k_x integrand for the inter-plane sweep decays as e^{-|kx| |dz|} with
    |dz| >= pitch, so the same cutoff serves.

    Always confirm by refinement: an undersized k-grid is this project's most
    expensive recurring numerical error.

    The k_x quadrature is a plain wide grid, NOT an FFT grid, and that is
    deliberate. An FFT along x would sample k_x only on the Nyquist window
    +-pi/pitch -- where the integrand is still ~4% of its peak at |dz| = pitch,
    so the tail is not negligible -- and would periodize the real-space kernel
    at the domain width, which is precisely the horizontal periodicity the real
    Earth does not have. A direct quadrature has neither defect. An aliased-FFT
    accelerator can be added later and gated against this; correctness first.

    Args:
        n_z: Number of depth planes (>= 1).
        n_x: Sites along x (>= 2).
        pitch: Voxel pitch in km (> 0).
        ky: The 2.5-D lateral wavenumber, 1/km.
        kz_max: k_z quadrature cutoff. Defaults to 30/pitch.
        n_kz: Number of k_z nodes.
        kx_max: k_x quadrature cutoff. Defaults to 30/pitch.
        n_kx: Number of k_x nodes.

    Returns:
        A SweepGrid.

    Raises:
        ValueError: on a lattice too small to sweep, or a non-positive pitch.
    """
    if n_x < 2:
        msg = (
            f"n_x must be >= 2 for a lateral sweep, got {n_x}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, make_sweep_grid(n_x=...)\n"
            "  Valid: n_x=2 or more, e.g. n_x=32\n"
            "  Fix:   a single-site row has no lateral coupling at all -- drop the\n"
            "         lateral sweep for that model rather than running it on one site."
        )
        raise ValueError(msg) from None
    if n_z < 1:
        msg = (
            f"n_z must be >= 1, got {n_z}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, make_sweep_grid(n_z=...)\n"
            "  Valid: n_z=1 or more, e.g. n_z=4\n"
            "  Fix:   pass the number of depth planes in the model."
        )
        raise ValueError(msg) from None
    if pitch <= 0.0:
        msg = (
            f"pitch must be > 0, got {pitch!r}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, make_sweep_grid(pitch=...)\n"
            "  Valid: a positive voxel pitch in km, e.g. pitch=0.25\n"
            "  Fix:   use the cube side length d = 2a, not the half-width a."
        )
        raise ValueError(msg) from None

    def _trapezoid(cutoff: float, count: int) -> tuple[NDArray, NDArray]:
        nodes = np.linspace(-cutoff, cutoff, count)
        dk = nodes[1] - nodes[0]
        weights = np.full(count, dk / (2.0 * np.pi))
        weights[0] *= 0.5
        weights[-1] *= 0.5
        return nodes, weights

    kz_cut = 30.0 / pitch if kz_max is None else float(kz_max)
    kx_cut = 30.0 / pitch if kx_max is None else float(kx_max)
    kz_nodes, kz_weights = _trapezoid(kz_cut, n_kz)
    kx_nodes, kx_weights = _trapezoid(kx_cut, n_kx)

    return SweepGrid(
        n_z=n_z,
        n_x=n_x,
        pitch=float(pitch),
        ky=float(ky),
        kz_nodes=kz_nodes,
        kz_weights=kz_weights,
        kx_nodes=kx_nodes,
        kx_weights=kx_weights,
    )


def _check_split(grid: SweepGrid, split: LateralSplit, name: str) -> None:
    """Reject a split built for a different grid than the one it will sweep."""
    if abs(split.pitch - grid.pitch) > 1e-12 * max(1.0, grid.pitch):
        msg = (
            f"{name} was built for pitch={split.pitch!r} but the grid has "
            f"pitch={grid.pitch!r}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, sweep_x\n"
            "  Valid: the split and the grid must share one pitch, e.g. both 0.25\n"
            "  Fix:   build the split with lateral_split_9x9(..., grid.pitch, ...)."
        )
        raise ValueError(msg) from None
    if split.amp_p.shape[2] != grid.kz_nodes.size:
        msg = (
            f"{name} has {split.amp_p.shape[2]} k_z nodes, the grid has "
            f"{grid.kz_nodes.size}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, sweep_x\n"
            "  Valid: identical node counts, e.g. both 2048\n"
            "  Fix:   build the split with lateral_split_9x9(grid.ky, grid.kz_nodes, ...)."
        )
        raise ValueError(msg) from None


def _check_state(sources: NDArray, grid: SweepGrid, where: str) -> None:
    """Reject a state array that is not (n_z, n_x, 9)."""
    expect = (grid.n_z, grid.n_x, 9)
    if sources.shape != expect:
        msg = (
            f"sources has shape {sources.shape}, expected {expect}.\n"
            f"  Where: cubic_scattering/directional_sweeps.py, {where}(sources=...)\n"
            "  Valid: a complex array of shape (n_z, n_x, 9)\n"
            "  Fix:   reshape the solver state before the matvec; the trailing axis is\n"
            "         the 9-component (u, e_Voigt) state, not 3 or 6."
        )
        raise ValueError(msg) from None


def sweep_x(
    sources: NDArray,
    grid: SweepGrid,
    split_right: LateralSplit,
    split_left: LateralSplit,
) -> NDArray:
    """Accumulate intra-plane lateral coupling by two running sweeps.

    Reads the accumulator BEFORE adding the local source, so the minimum
    separation is one pitch and the self-term is never formed. Unrolled, the
    right pass gives out[i] = sum_{j<i} Phi^{i-j} s[j].

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, 9).
        grid: The lattice and k_z quadrature.
        split_right: Amplitude/phase split for +x, direction='right'.
        split_left: Amplitude/phase split for -x, direction='left'.

    Returns:
        The accumulated field, shape (n_z, n_x, 9).

    Raises:
        ValueError: on a grid/split mismatch, two splits of the same direction,
            or a wrong source shape.
    """
    _check_split(grid, split_right, "split_right")
    _check_split(grid, split_left, "split_left")
    if split_right.direction != "right" or split_left.direction != "left":
        msg = (
            f"split directions are ({split_right.direction!r}, {split_left.direction!r}), "
            "expected ('right', 'left').\n"
            "  Where: cubic_scattering/directional_sweeps.py, sweep_x\n"
            "  Valid: lateral_split_9x9(..., direction='right') and '...left'\n"
            "  Fix:   passing the same split twice silently symmetrises the field."
        )
        raise ValueError(msg) from None
    _check_state(sources, grid, "sweep_x")

    out = np.zeros((grid.n_z, grid.n_x, 9), dtype=complex)
    w = grid.kz_weights
    n_kz = grid.kz_nodes.size

    passes = (
        (split_right, range(grid.n_x)),
        (split_left, reversed(range(grid.n_x))),
    )
    for split, order in passes:
        acc_p = np.zeros((grid.n_z, n_kz, 9), dtype=complex)
        acc_s = np.zeros_like(acc_p)
        for i in order:
            out[:, i, :] += np.einsum("k,abk,zkb->za", w, split.amp_p, acc_p)
            out[:, i, :] += np.einsum("k,abk,zkb->za", w, split.amp_s, acc_s)
            acc_p = (acc_p + sources[:, i, None, :]) * split.phase_p[None, :, None]
            acc_s = (acc_s + sources[:, i, None, :]) * split.phase_s[None, :, None]

    return out


@dataclass(frozen=True)
class LayeredBackground:
    """A stratified background for the vertical sweep.

    Attributes:
        model: A ``LayerModel`` whose layer boundaries include one interface per
            depth plane. Layers between consecutive planes are one pitch thick.
        plane_ifaces: Interface index of each depth plane, in order, length n_z.
            Planes must lie in layer INTERIORS (a pseudo-interface with no
            material contrast counts as interior); ``corrected_layered_9x9``
            enforces that, because the correction operator K is built from the
            local vertical S slowness and is two-valued on a material jump.
    """

    model: object
    plane_ifaces: tuple[int, ...]


def build_vertical_stack_layered(grid: SweepGrid, background: LayeredBackground, omega: complex) -> NDArray:
    """Plane-to-plane kernels for a STRATIFIED background.

    This is the production vertical operator. It is the thesis Chapter 5
    stratified propagator ``Q^d = (I - S_int E)^-1 S_int`` (Eq. PstratDef),
    reached through the already-validated route: the Riccati layered Green's
    function, plus the three wrapper corrections D1/D2/D3.

    ``build_vertical_stack`` is the whole-space special case, retained as the
    homogeneous-limit arbiter: with a uniform model and the plane pair taken
    deep enough that the free surface is attenuated, the two agree to ~1e-15.

    Args:
        grid: The lattice and both quadratures.
        background: The stratified model and the plane-to-interface map.
        omega: Angular frequency (rad/s).

    Returns:
        Array of shape (n_z, n_z, 9, 9, n_kx); the diagonal is zero.

    Raises:
        ValueError: if the plane map does not have one entry per depth plane.
    """
    if len(background.plane_ifaces) != grid.n_z:
        msg = (
            f"plane_ifaces has {len(background.plane_ifaces)} entries but the grid has "
            f"n_z={grid.n_z} depth planes.\n"
            "  Where: cubic_scattering/directional_sweeps.py, build_vertical_stack_layered\n"
            "  Valid: one interface index per plane, e.g. plane_ifaces=(1, 2, 3, 4)\n"
            "  Fix:   build the LayerModel with one layer per inter-plane gap, each of\n"
            "         thickness grid.pitch, and list the interface at each plane."
        )
        raise ValueError(msg) from None

    from .layered_correction import corrected_layered_9x9
    from .sweep_kernels import same_depth_kernel_9x9

    n_kx = grid.kx_nodes.size
    ky_arr = np.full(n_kx, grid.ky)
    out = np.zeros((grid.n_z, grid.n_z, 9, 9, n_kx), dtype=complex)

    s_p = background.model.complex_slowness_p()  # type: ignore[attr-defined]
    s_s = background.model.complex_slowness_s()  # type: ignore[attr-defined]
    rho = background.model.rho  # type: ignore[attr-defined]

    for lz in range(grid.n_z):
        for mz in range(grid.n_z):
            g9 = corrected_layered_9x9(
                background.model,
                omega,
                grid.kx_nodes,
                ky_arr,
                source_iface=background.plane_ifaces[mz],
                receiver_iface=background.plane_ifaces[lz],
            )
            block = np.moveaxis(g9, 0, -1)
            if lz == mz:
                # SAME PLANE: keep only the layer REVERBERATION. The direct
                # whole-space term is the lateral sweep's job and is summed there
                # by k_x residue, exactly; here it would be the divergent piece.
                # Subtracting it leaves a kernel that decays like e^{-kappa 2H}
                # and integrates without trouble.
                lay = background.plane_ifaces[lz]
                j = max(int(lay), 1)
                ref_local = ReferenceMedium(1.0 / s_p[j], 1.0 / s_s[j], rho[j])
                block = block - same_depth_kernel_9x9(grid.kx_nodes, grid.ky, omega, ref_local)
            out[lz, mz] = block
    return out


def build_vertical_stack(grid: SweepGrid, ref: ReferenceMedium[complex], omega: complex) -> NDArray:
    """Whole-space plane-to-plane kernels -- the HOMOGENEOUS-LIMIT case.

    For a stratified background use ``build_vertical_stack_layered``. This
    function is retained because it is an independent construction (k_z residue
    of the whole-space Green's tensor, gated against the closed-form Kupradze
    propagator) and therefore arbitrates the stratified one in the limit.

    Args:
        grid: The lattice and both quadratures.
        ref: Background medium.
        omega: Complex angular frequency.

    Returns:
        Array of shape (n_z, n_z, 9, 9, n_kx). The diagonal [lz, lz] is left
        zero: same-plane coupling belongs to sweep_x, and the kernel is not even
        defined at dz = 0.
    """
    n_kx = grid.kx_nodes.size
    out = np.zeros((grid.n_z, grid.n_z, 9, 9, n_kx), dtype=complex)
    for lz in range(grid.n_z):
        for mz in range(grid.n_z):
            if lz == mz:
                continue
            out[lz, mz] = vertical_kernel_9x9(grid.kx_nodes, grid.ky, (lz - mz) * grid.pitch, omega, ref)
    return out


def sweep_z(sources: NDArray, grid: SweepGrid, vertical: NDArray) -> NDArray:
    """Accumulate inter-plane coupling through the lateral wavenumber domain.

    For every ordered pair of DISTINCT planes, sums

        out[lz, i] = sum_{mz != lz} sum_j K_{lz,mz}((i - j) pitch) s[mz, j]

    with K the inverse k_x transform of the plane-to-plane kernel. The sum over
    j is carried in the k_x domain, so the cost is O(n_z^2 n_kx + n_z n_x n_kx)
    rather than O(n_z^2 n_x^2), while remaining an exact quadrature of the
    continuum integral -- there is no transform of finite period anywhere, hence
    no lateral periodicity.

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, 9).
        grid: The lattice and both quadratures.
        vertical: Kernels from build_vertical_stack, (n_z, n_z, 9, 9, n_kx).

    Returns:
        The accumulated field, shape (n_z, n_x, 9).

    Raises:
        ValueError: on a wrong source shape or a grid/kernel mismatch.
    """
    _check_state(sources, grid, "sweep_z")
    n_kx = grid.kx_nodes.size
    if vertical.shape != (grid.n_z, grid.n_z, 9, 9, n_kx):
        msg = (
            f"vertical has shape {vertical.shape}, expected "
            f"{(grid.n_z, grid.n_z, 9, 9, n_kx)}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, sweep_z(vertical=...)\n"
            "  Valid: the array returned by build_vertical_stack(grid, ref, omega)\n"
            "  Fix:   rebuild the stack from the SAME grid you are sweeping."
        )
        raise ValueError(msg) from None

    # Forward phase e^{-i kx x_j} and its conjugate for the readout.
    x = np.arange(grid.n_x) * grid.pitch
    phase = np.exp(-1j * np.outer(grid.kx_nodes, x))  # (n_kx, n_x)

    # Source spectra, one per plane: (n_z, n_kx, 9)
    spec = np.einsum("kj,zjb->zkb", phase, sources)

    # The diagonal is INCLUDED. For a whole-space background it is zero and this
    # is a no-op. For a stratified one it carries the same-plane layer
    # REVERBERATION, which is physical and which nothing else supplies: the
    # lateral sweep carries only the direct whole-space term, and T0 is the
    # single-site T-matrix of the WHOLE SPACE, so its self-term does not include
    # the wave that leaves a voxel, reflects off a layer boundary and returns to
    # that same voxel. That path is real and belongs here.
    acc = np.zeros((grid.n_z, n_kx, 9), dtype=complex)
    for lz in range(grid.n_z):
        for mz in range(grid.n_z):
            acc[lz] += np.einsum("abk,kb->ka", vertical[lz, mz], spec[mz])

    return np.einsum("k,kj,zka->zja", grid.kx_weights, np.conj(phase), acc)


@dataclass(frozen=True)
class G0Cache:
    """Everything G0 needs that does not change across Krylov iterations.

    Attributes:
        grid: The lattice and both quadratures.
        split_right: Lateral amplitude/phase split, +x.
        split_left: Lateral amplitude/phase split, -x.
        vertical: Plane-to-plane kernels, shape (n_z, n_z, 9, 9, n_kx).
    """

    grid: SweepGrid
    split_right: LateralSplit
    split_left: LateralSplit
    vertical: NDArray


def build_g0_cache(
    grid: SweepGrid,
    ref: ReferenceMedium[complex],
    omega: complex,
    *,
    background: LayeredBackground | None = None,
) -> G0Cache:
    """Build every direction's kernels once, outside the Krylov loop.

    Args:
        grid: The lattice and both quadratures.
        ref: Background medium for the LATERAL sweep.
        omega: Complex angular frequency.
        background: Stratified background for the vertical sweep. When omitted,
            the vertical sweep uses the whole-space kernel built from ``ref``.

    Returns:
        A G0Cache.

    Note:
        With a ``background``, the layering reaches BOTH sweeps. The vertical
        sweep carries the full stratified propagator between planes; the lateral
        sweep carries the direct whole-space term by k_x residue, and the layer
        reverberation that it cannot carry -- including the path that returns to
        the source voxel itself -- is supplied by the DIAGONAL of the vertical
        stack. See build_vertical_stack_layered.
    """
    vertical = (
        build_vertical_stack(grid, ref, omega)
        if background is None
        else build_vertical_stack_layered(grid, background, omega)
    )
    return G0Cache(
        grid=grid,
        split_right=lateral_split_9x9(grid.ky, grid.kz_nodes, grid.pitch, omega, ref, direction="right"),
        split_left=lateral_split_9x9(grid.ky, grid.kz_nodes, grid.pitch, omega, ref, direction="left"),
        vertical=vertical,
    )


def apply_g0(sources: NDArray, cache: G0Cache) -> NDArray:
    """Apply the full G0: intra-plane lateral plus inter-plane vertical.

    A pure forward summation -- no inversion, no embedding, no reverberation.
    Every order of multiple scattering is built by the Krylov iterations, not by
    the propagator.

    The two sweeps partition the off-diagonal pairs exactly: sweep_x reaches
    same-plane pairs only, sweep_z different-plane pairs only, and neither
    reaches the site itself (its self-term is closed inside T0).

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, 9).
        cache: Precomputed kernels from build_g0_cache.

    Returns:
        The field at every site, shape (n_z, n_x, 9), excluding the self-term.
    """
    return sweep_x(sources, cache.grid, cache.split_right, cache.split_left) + sweep_z(
        sources, cache.grid, cache.vertical
    )


def sweep_y(sources: NDArray, grid: SweepGrid, cache: G0Cache) -> NDArray:
    """In-out (k_y) sweep. Stage 2 -- not implemented in stage 1.

    Raises:
        NotImplementedError: always, naming the stage. Silently omitting the
            in-out coupling would discard every out-of-plane path while still
            returning a plausible field, which is far worse than failing.
    """
    msg = (
        "sweep_y is stage 2 of the directional-sweep design and is not implemented.\n"
        "  Where: cubic_scattering/directional_sweeps.py, sweep_y\n"
        "  Valid: stage 1 is 2.5-D -- heterogeneity in (z, x), y invariant, with k_y\n"
        "         held fixed on the SweepGrid and integrated over afterwards.\n"
        "  Fix:   for a y-invariant model, solve once per k_y with\n"
        "         solve_sweep_foldy_lax and integrate. For a model that VARIES in y,\n"
        "         the in-out sweep is three-dimensional: sweep_y_3d, with sweep_x_3d\n"
        "         for the left-right pairs (the in-plane sweeps of the thesis's\n"
        "         Algorithm 5.2), or the real-space tables of build_g0_cache_3d and\n"
        "         apply_g0_3d, below. Do NOT simply drop this term: omitting it\n"
        "         silently discards all out-of-plane coupling."
    )
    raise NotImplementedError(msg) from None


# =============================================================================
#  The in-plane sweeps in three dimensions (the thesis's Algorithm 5.2)
#
#  Same-depth coupling as two running sweeps, as in stage 1, but with a 2-D
#  transverse rule. The LEFT-RIGHT sweep runs along x over every pair with
#  dx != 0, the transverse wavenumber k_y carried by a transform over the
#  column; the IN-OUT sweep runs along y over the pairs with dx = 0, by the
#  exchange x <-> y (PI9) of the same machinery. Together they reach every
#  distinct pair of a plane exactly once and never the self-site.
#
#  THE MEMORY. Stage 2 measured the accumulator of a sweep that holds every
#  transverse node at once: (n_z, n_x, n_k, 9), 68 GB at 16^3
#  (scripts/measure_sweep3d_cost.py). The quadrature is a SUM over nodes, so
#  the sweep is run chunk by chunk of nodes and the chunks' fields added: the
#  result is the same to round-off, and the memory is (lines, chunk, 9) per
#  accumulator. The cost is not reduced -- every node still meets every column
#  -- and the real-space table (same_depth_table) remains the cheaper route for
#  the whole-space same-depth coupling; the sweeps are the thesis's algorithm,
#  gated against that table (scripts/gate_in_plane_sweeps_3d.py).
#
#  omega must be COMPLEX: the post-residue kernel's 1/k_x branch points lie on
#  the circles |k_perp| = kP, kS inside the transverse domain.
# =============================================================================

#: The state permutation of the exchange x <-> y (the thesis's Pi_9): u_x <-> u_y,
#: e_xx <-> e_yy and 2e_zy <-> 2e_zx, with 2e_xy its own image. No signs: the
#: exchange is a reflection of the axes, under which an isotropic medium is
#: invariant. Its own inverse.
PI9 = np.array([0, 2, 1, 3, 5, 4, 6, 8, 7])


@dataclass(frozen=True)
class TransverseNodes:
    """The 2-D transverse rule of a 3-D lateral sweep, as flattened node pairs.

    Attributes:
        kt: In-plane transverse wavenumber of each node (k_y for the left-right
            sweep, k_x for the in-out sweep), 1/km, shape (n_nodes,).
        kz: Vertical wavenumber of each node, 1/km, shape (n_nodes,).
        weights: Quadrature weights INCLUDING the 1/(2 pi)^2, shape (n_nodes,).
    """

    kt: NDArray
    kz: NDArray
    weights: NDArray


def make_transverse_nodes(kr_max: float, n_axis: int) -> TransverseNodes:
    """Midpoint tensor rule in (k_t, k_z), radially masked to |k| <= kr_max.

    The mask keeps the radial economy of a polar rule while every node stays a
    tensor-product node (scripts/measure_sweep3d_cost.py, METHOD NOTE). The
    converged rule measured there is kr_max * pitch = 30 with spacing 0.156/km
    (3.2e-7); kr_max * pitch = 20 with 1024 nodes per axis gives 1.3e-6.

    Args:
        kr_max: Radial cutoff, 1/km (> 0).
        n_axis: Nodes per axis across [-kr_max, kr_max] (>= 2).

    Returns:
        The masked rule.

    Raises:
        ValueError: on a non-positive cutoff or too few nodes.
    """
    if kr_max <= 0.0 or n_axis < 2:
        msg = (
            f"need kr_max > 0 and n_axis >= 2, got kr_max={kr_max!r}, n_axis={n_axis!r}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, make_transverse_nodes\n"
            "  Valid: e.g. kr_max=30/pitch, n_axis=1536 (the converged rule)\n"
            "  Fix:   refine cutoff and spacing together; both bind (measure_sweep3d_cost.py)."
        )
        raise ValueError(msg) from None
    edge = np.linspace(-kr_max, kr_max, n_axis + 1)
    k = 0.5 * (edge[:-1] + edge[1:])
    dk = float(edge[1] - edge[0])
    kt, kz = np.meshgrid(k, k, indexing="ij")
    keep = kt**2 + kz**2 <= kr_max**2
    kt, kz = kt[keep], kz[keep]
    return TransverseNodes(kt=kt, kz=kz, weights=np.full(kt.size, dk * dk / (2 * np.pi) ** 2))


def _sweep_lines(
    sources: NDArray,
    pitch: float,
    omega: complex,
    ref: ReferenceMedium,
    nodes: TransverseNodes,
    chunk: int,
) -> NDArray:
    """Right and left sweeps along axis 1 of (n_lines, n_along, n_trans, 9), one medium.

    Pairs on a line with different positions along it couple at every
    transverse offset; the transverse axis is transformed onto the nodes'
    k_t before the sweep and synthesised after it. The accumulator is read
    BEFORE the local source is added, so the self-site is never formed.
    """
    n_lines, n_along, n_trans, _ = sources.shape
    out = np.zeros(sources.shape, dtype=complex)
    pos = np.arange(n_trans) * pitch
    for start in range(0, nodes.kt.size, chunk):
        kt = nodes.kt[start : start + chunk]
        kz = nodes.kz[start : start + chunk]
        w = nodes.weights[start : start + chunk]
        forward = np.exp(-1j * np.outer(kt, pos))  # (c, n_trans): onto the nodes
        synth = np.exp(1j * np.outer(pos, kt)) * w  # (n_trans, c): back, weighted
        for direction, order in (("right", range(n_along)), ("left", range(n_along - 1, -1, -1))):
            split = lateral_split_9x9(kt, kz, pitch, omega, ref, direction=direction)
            acc_p = np.zeros((n_lines, kt.size, 9), dtype=complex)
            acc_s = np.zeros_like(acc_p)
            for i in order:
                read = np.einsum("abc,lcb->lca", split.amp_p, acc_p)
                read += np.einsum("abc,lcb->lca", split.amp_s, acc_s)
                out[:, i] += np.einsum("ec,lca->lea", synth, read)
                spec = np.einsum("ce,leb->lcb", forward, sources[:, i])
                acc_p = (acc_p + spec) * split.phase_p[None, :, None]
                acc_s = (acc_s + spec) * split.phase_s[None, :, None]
    return out


def _check_sweep3d(sources: NDArray, refs: Sequence[ReferenceMedium], chunk: int, where: str) -> None:
    if sources.ndim != 4 or sources.shape[3] != 9:
        msg = (
            f"sources has shape {sources.shape}, expected (n_z, n_x, n_y, 9).\n"
            f"  Where: cubic_scattering/directional_sweeps.py, {where}(sources=...)\n"
            "  Valid: a complex array of shape (n_z, n_x, n_y, 9)\n"
            "  Fix:   the trailing axis is the 9-component (u, e_Voigt) state."
        )
        raise ValueError(msg) from None
    if len(refs) != sources.shape[0]:
        msg = (
            f"{len(refs)} plane media for {sources.shape[0]} planes.\n"
            f"  Where: cubic_scattering/directional_sweeps.py, {where}(refs=...)\n"
            "  Valid: one ReferenceMedium per depth plane, e.g. [ref] * n_z\n"
            "  Fix:   each plane sweeps in its own medium's whole space; pass the\n"
            "         medium of every plane (plane_reference_medium for a LayerModel)."
        )
        raise ValueError(msg) from None
    if chunk < 1:
        msg = (
            f"chunk must be >= 1, got {chunk!r}.\n"
            f"  Where: cubic_scattering/directional_sweeps.py, {where}(chunk=...)\n"
            "  Valid: the number of transverse nodes per pass, e.g. chunk=4096\n"
            "  Fix:   memory per accumulator is lines x chunk x 9 complex numbers."
        )
        raise ValueError(msg) from None


def _by_medium(refs: Sequence[ReferenceMedium]) -> list[tuple[ReferenceMedium, list[int]]]:
    """The planes grouped by medium, so that each kernel is built once per chunk."""
    groups: list[tuple[ReferenceMedium, list[int]]] = []
    for z, ref in enumerate(refs):
        for known, members in groups:
            if known == ref:
                members.append(z)
                break
        else:
            groups.append((ref, [z]))
    return groups


def sweep_x_3d(
    sources: NDArray,
    pitch: float,
    omega: complex,
    refs: Sequence[ReferenceMedium],
    nodes: TransverseNodes,
    *,
    chunk: int,
) -> NDArray:
    """Left-right sweeps within each plane: every same-depth pair with dx != 0.

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, n_y, 9).
        pitch: Voxel pitch, km.
        omega: Complex angular frequency, rad/s.
        refs: The medium of each plane, length n_z.
        nodes: The (k_y, k_z) transverse rule.
        chunk: Transverse nodes per pass.

    Returns:
        The field at every site, shape (n_z, n_x, n_y, 9).

    Raises:
        ValueError: on a wrong source shape, a media list of the wrong length,
            or a non-positive chunk.
    """
    _check_sweep3d(sources, refs, chunk, "sweep_x_3d")
    out = np.zeros(sources.shape, dtype=complex)
    for ref, planes in _by_medium(refs):
        out[planes] = _sweep_lines(sources[planes], pitch, omega, ref, nodes, chunk)
    return out


def sweep_y_3d(
    sources: NDArray,
    pitch: float,
    omega: complex,
    refs: Sequence[ReferenceMedium],
    nodes: TransverseNodes,
    *,
    chunk: int,
) -> NDArray:
    """In-out sweeps along each column: the same-depth pairs with dx = 0, dy != 0.

    The left-right machinery under the exchange x <-> y: the state is permuted
    by PI9, each column (fixed z and x) becomes a line along the swept axis
    with a single transverse site, and the field is permuted back. The rule's
    k_t is then k_x.

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, n_y, 9).
        pitch: Voxel pitch, km.
        omega: Complex angular frequency, rad/s.
        refs: The medium of each plane, length n_z.
        nodes: The (k_x, k_z) transverse rule.
        chunk: Transverse nodes per pass.

    Returns:
        The field at every site, shape (n_z, n_x, n_y, 9).

    Raises:
        ValueError: as sweep_x_3d.
    """
    _check_sweep3d(sources, refs, chunk, "sweep_y_3d")
    n_z, n_x, n_y, _ = sources.shape
    swapped = sources[..., PI9]
    out = np.zeros(sources.shape, dtype=complex)
    for ref, planes in _by_medium(refs):
        lines = swapped[planes].reshape(len(planes) * n_x, n_y, 1, 9)
        field = _sweep_lines(lines, pitch, omega, ref, nodes, chunk)
        out[planes] = field.reshape(len(planes), n_x, n_y, 9)[..., PI9]
    return out


def in_plane_sweeps_3d(
    sources: NDArray,
    pitch: float,
    omega: complex,
    refs: Sequence[ReferenceMedium],
    nodes: TransverseNodes,
    *,
    chunk: int,
) -> NDArray:
    """All same-depth whole-space coupling by the two sweeps of Algorithm 5.2.

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, n_y, 9).
        pitch: Voxel pitch, km.
        omega: Complex angular frequency, rad/s.
        refs: The medium of each plane, length n_z.
        nodes: The transverse rule, used for both sweeps.
        chunk: Transverse nodes per pass.

    Returns:
        The field at every site, shape (n_z, n_x, n_y, 9).
    """
    return sweep_x_3d(sources, pitch, omega, refs, nodes, chunk=chunk) + sweep_y_3d(
        sources, pitch, omega, refs, nodes, chunk=chunk
    )


@dataclass(frozen=True)
class InPlaneSweeps:
    """The in-plane sweeps standing in for the same-depth table of apply_g0_3d.

    Attributes:
        omega: Complex angular frequency, rad/s; the cache's.
        refs: The medium of each plane, length n_z: the media the cache's
            same-depth tables were built from (plane_reference_medium for a
            LayerModel, else the reference medium for every plane).
        nodes: The transverse rule.
        chunk: Transverse nodes per pass.
    """

    omega: complex
    refs: tuple[ReferenceMedium, ...]
    nodes: TransverseNodes
    chunk: int


# =============================================================================
#  Three-dimensional operator
#
#  NOT a third sweep. The stage-2 design originally called for an in-out k_y
#  sweep completing six direction-pure passes; that was measured and set aside.
#  A sweep carries a running accumulator indexed by its transverse quadrature
#  nodes, which in 3-D is (n_z, n_x, n_k, 9): 68 GB on a 16^3 lattice at the
#  converged rule if every node is held at once, and 615 GB for the inter-plane
#  stack (scripts/measure_sweep3d_cost.py). The same operators tabulated in real
#  space are 1.2 MB and 149 MB. (The in-plane sweeps were later built with the
#  nodes taken chunk by chunk, which bounds their memory: sweep_x_3d and
#  sweep_y_3d, above. The tables remain this operator's route.)
#
#  So in 3-D the coupling is split by DEPTH SEPARATION rather than by
#  direction: the whole-space part comes from the closed-form propagator at
#  every separation, and only the layer reverberation is ever transformed from
#  (k_x, k_y). See cubic_scattering/pair_propagators.py.
# =============================================================================


@dataclass(frozen=True)
class SweepGrid3D:
    """Lattice for the three-dimensional operator.

    No quadrature fields: the transverse rule belongs to the table build, not to
    the lattice, because only the reverberation is transformed and it is
    transformed once.

    Attributes:
        n_z: Number of depth planes (>= 1).
        n_x: Sites along x (>= 2).
        n_y: Sites along y (>= 2).
        pitch: Voxel pitch, km.
    """

    n_z: int
    n_x: int
    n_y: int
    pitch: float


@dataclass(frozen=True)
class G0Cache3D:
    """Everything the 3-D G0 needs that does not change across Krylov iterations.

    Attributes:
        grid: The lattice.
        same_depth: Whole-space propagator per same-depth separation, PER PLANE,
            shape (n_z, 2 n_x - 1, 2 n_y - 1, 9, 9), with the zero separation NaN.
            Plane lz's table is the whole-space kernel of plane lz's OWN medium --
            the one ``layered`` subtracts from its diagonal -- so that planes in
            different materials each get back exactly what was removed.
        layered: Plane-to-plane propagator per separation, shape
            (n_z, n_z, 2 n_x - 1, 2 n_y - 1, 9, 9). Off-diagonal blocks carry the
            full propagator; diagonal blocks carry the reverberation only, and
            DO include the zero separation.
    """

    grid: SweepGrid3D
    same_depth: NDArray
    layered: NDArray


def build_g0_cache_3d(
    grid: SweepGrid3D,
    ref: ReferenceMedium[complex],
    omega: complex,
    *,
    model: object | None = None,
    plane_ifaces: tuple[int, ...] | None = None,
    transverse: object | None = None,
) -> G0Cache3D:
    """Build both real-space tables once, outside the Krylov loop.

    THE SAME-DEPTH TABLE IS PER PLANE. The layered table's diagonal is the full
    layered kernel minus the whole-space kernel of each plane's OWN medium, so the
    closed form added back must be that same medium's. With a model, ``ref`` does
    not enter the operator at all -- each plane's medium comes from the model --
    and planes on both sides of a material contrast are each correct. (A single
    table from ``ref`` was right only when every plane shared ref's medium; across
    a contrast it was off by W(ref) - W(local), of the order of the contrast.)

    Args:
        grid: The lattice.
        ref: Background medium for the whole-space case. Ignored with ``model``,
            where each plane's medium is ``plane_reference_medium(model, iface)``.
        omega: Complex angular frequency, rad/s.
        model: A ``LayerModel`` for the stratified background. Omit for the
            whole-space case, where the layered tables reduce to the closed form
            and the diagonal is zero.
        plane_ifaces: Interface index of each depth plane, length n_z. Required
            with ``model``.
        transverse: ``pair_propagators.TransverseRule`` for the reverberation
            transform. Required with ``model``.

    Returns:
        A G0Cache3D.
    """
    from .pair_propagators import layered_stack_table, plane_reference_medium, same_depth_table

    media: list[ReferenceMedium[complex]]
    if model is None or plane_ifaces is None:
        media = [ref] * grid.n_z
    else:
        media = [plane_reference_medium(model, iface) for iface in plane_ifaces]
    tables: dict[tuple, NDArray] = {}
    per_plane = []
    for m in media:
        key = (complex(m.alpha), complex(m.beta), complex(m.rho))
        if key not in tables:
            tables[key] = same_depth_table(grid.n_x, grid.n_y, grid.pitch, omega, m)
        per_plane.append(tables[key])

    return G0Cache3D(
        grid=grid,
        same_depth=np.stack(per_plane),
        layered=layered_stack_table(
            grid.n_z,
            grid.n_x,
            grid.n_y,
            grid.pitch,
            omega,
            ref,
            model=model,
            plane_ifaces=plane_ifaces,
            transverse=transverse,  # type: ignore[arg-type]
        ),
    )


def _shift_slices(d: int, n: int) -> tuple[slice, slice]:
    """Target and source slices for a separation of d sites along an axis."""
    if d >= 0:
        return slice(d, n), slice(0, n - d)
    return slice(0, n + d), slice(-d, n)


def apply_g0_3d(sources: NDArray, cache: G0Cache3D, *, in_plane: InPlaneSweeps | None = None) -> NDArray:
    """Apply the full three-dimensional G0.

    A pure forward summation: no inversion, no embedding. Every order of
    multiple scattering is built by the Krylov iterations, not by the propagator.

    The partition is exact and is gated as an integer support count, not a
    tolerance. Same-depth pairs take the whole-space closed form, with the zero
    separation SKIPPED -- its entry is NaN, so forgetting to skip it poisons the
    output rather than quietly adding a wrong term. Every plane pair, the
    diagonal included, takes its layered block, and the diagonal's zero
    separation is kept because the self-return off a layer boundary is not
    inside T0.

    With ``in_plane`` the same-depth pairs are carried instead by the in-plane
    sweeps of the thesis's Algorithm 5.2 (in_plane_sweeps_3d), which never form
    the self-site either; the layered blocks are unchanged.

    Args:
        sources: Source 9-vectors, shape (n_z, n_x, n_y, 9).
        cache: Precomputed tables from build_g0_cache_3d.
        in_plane: The sweeps to use for the same-depth pairs, or None for the
            closed-form table.

    Returns:
        The field at every site, shape (n_z, n_x, n_y, 9).

    Raises:
        ValueError: on a source array of the wrong shape, or sweeps given a
            media list of the wrong length.
    """
    g = cache.grid
    want = (g.n_z, g.n_x, g.n_y, 9)
    if sources.shape != want:
        msg = (
            f"sources has shape {sources.shape}, expected {want}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, apply_g0_3d\n"
            f"  Valid: an array of shape (n_z, n_x, n_y, 9) = {want}\n"
            "  Fix:   the last axis is the 9-component state\n"
            "         (u_z, u_x, u_y, e_zz, e_xx, e_yy, 2e_xy, 2e_zy, 2e_zx); a\n"
            "         6-component Voigt state or a flattened lattice will not do."
        )
        raise ValueError(msg) from None
    want_sd = (g.n_z, 2 * g.n_x - 1, 2 * g.n_y - 1, 9, 9)
    if cache.same_depth.shape != want_sd:
        msg = (
            f"cache.same_depth has shape {cache.same_depth.shape}, expected {want_sd}.\n"
            "  Where: cubic_scattering/directional_sweeps.py, apply_g0_3d (G0Cache3D.same_depth)\n"
            "  Valid: one same-depth table per plane, shape (n_z, 2 n_x - 1, 2 n_y - 1, 9, 9)\n"
            f"         = {want_sd} here\n"
            "  Fix:   build the cache with build_g0_cache_3d, or stack one table per plane,\n"
            "         each from that plane's own medium (plane_reference_medium)."
        )
        raise ValueError(msg) from None

    if in_plane is None:
        out = np.zeros_like(sources, dtype=complex)
    else:
        if len(in_plane.refs) != g.n_z:
            msg = (
                f"in_plane has {len(in_plane.refs)} plane media for {g.n_z} planes.\n"
                "  Where: cubic_scattering/directional_sweeps.py, apply_g0_3d(in_plane=...)\n"
                "  Valid: InPlaneSweeps(refs=...) with one medium per plane, the cache's own\n"
                "  Fix:   pass the media the cache's same-depth tables were built from\n"
                "         (plane_reference_medium per plane for a LayerModel)."
            )
            raise ValueError(msg) from None
        out = in_plane_sweeps_3d(
            np.asarray(sources, dtype=complex),
            g.pitch,
            in_plane.omega,
            in_plane.refs,
            in_plane.nodes,
            chunk=in_plane.chunk,
        )
    for dx in range(-(g.n_x - 1), g.n_x):
        tx, sx = _shift_slices(dx, g.n_x)
        for dy in range(-(g.n_y - 1), g.n_y):
            ty, sy = _shift_slices(dy, g.n_y)
            i, j = dx + g.n_x - 1, dy + g.n_y - 1

            if in_plane is None and not (dx == 0 and dy == 0):
                # Same depth, whole space. The zero separation is the poisoned
                # entry and belongs to T0.
                out[:, tx, ty, :] += np.einsum(
                    "zab,zxyb->zxya", cache.same_depth[:, i, j], sources[:, sx, sy, :]
                )

            for lz in range(g.n_z):
                for mz in range(g.n_z):
                    out[lz, tx, ty, :] += np.einsum(
                        "ab,xyb->xya", cache.layered[lz, mz, i, j], sources[mz, sx, sy, :]
                    )
    return out
