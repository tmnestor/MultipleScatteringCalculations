#!/usr/bin/env python3
"""Leaves of different degrees in one octree: what the error law says it gains, before it is built.

THE QUESTION. Every tree solved so far carries leaves of one degree: constant cells (degree 0, 9 unknowns
a leaf) or cells of degree one (36 unknowns a leaf). The results point to a tree that mixes them, low
degree in small leaves at a surface and high degree in large leaves where only the wave has to be
resolved. The matrix-free product (``graded_voxel.octree_fft``) takes one degree for the whole tree, so
such a tree cannot be solved beyond the dense solver without changing the package. This script asks
first whether the change is worth making, with the law and with no change to the package.

WHAT THE LAW GIVES WITH NO SOLVE. The far-field error of a tree is, to the accuracy measured on the
single-degree trees,

    error = dT1 + (the part beyond first order),     |part beyond first order| = C_p x E_p,

where
  * dT1 is the error of the first-order (Born) term, a sum over the leaves of each leaf's Born far field
    less the exact Born far field. A leaf's Born far field depends on the leaf alone (its position, size
    and degree), so dT1 of any tree, of any mixture of degrees, is a sum of stored vectors;
  * E_p is the projection energy of the leaves of degree p: the sum over those leaves of the integral of
    (f - the leaf's L2 projection of f onto polynomials of degree p)^2, f being the factor of the
    contrast. It also depends on each leaf alone;
  * C_p is a constant of the body and the frequency. It is READ, not assumed: from the trees of degree p
    already solved by ``measure_octree_first_order_greedy.py`` (the files
    ``measure_octree_first_order_greedy_ka*_matrixfree.json``), as the mean of rest / projection_energy
    over the stored trees, with its smallest and largest value recorded beside it.
For a tree of mixed degrees the part beyond first order is taken as C_0 E_0 + C_1 E_1. THAT IS THE
PREMISE THIS SCRIPT TESTS: each solved tree small enough for the dense solver gives the measured part
beyond first order beside the predicted one.

THE GROWTH RULE. A tree is grown from the grid of two cells across by single steps. A step is one of
    split      a leaf into its eight children of the leaf's own degree;
    split to 0 a leaf of degree one into eight children of degree 0 (mixed trees only);
    raise      a leaf of degree 0 to degree one (mixed trees only).
Children that carry no contrast are dropped. Each step changes the first-order residual R (the vector
dT1 on 40 growth directions) and the energies E_p by known amounts and costs a known number of unknowns
dN. The quantity minimised is that of the two-term rule of ``measure_octree_first_order_greedy.py``,

    J = |R|^2 + (c_0 E_0 + c_1 E_1)^2,

c_p being the second-order error on the growth directions per unit of projection energy, read from the
same stored trees (``second_per_energy``). Because the steps now differ in cost, the step taken is the
one with the largest fall of J per unknown added, (J - J_after) / max(dN, 1). Two safeguards are kept
from the earlier script: if some step's own change of the first-order term exceeds ``--factor`` times
|R| (a leaf whose error other leaves are cancelling), the step with the largest own change per unknown
is taken among those; and if no step lowers J, the step that raises it least is taken.

The rule is a heuristic and the trees are not optimal. What it decides is fair in one direction only: a
mixed tree that beats both single-degree trees shows a gain; a mixed tree that does not may be the
rule's fault. The single-degree trees are grown here by the same rule (``--mode=p0``, ``--mode=p1``) so
that the three are compared like for like, and the stored trees of the earlier script stand beside them
as a check that the rule of this script does not handicap them.

THE GUARD AGAINST FITTING is that of the earlier script: grown on 40 directions over the sphere, judged
on the nine test directions the growth never sees.

WHAT IS STORED for each budget of unknowns asked for: the leaves by size and degree; dT1 on the test
directions; E_0 and E_1; the predicted part beyond first order C_0 E_0 + C_1 E_1; and two readings of
the predicted error, the sum dT1 + C E (the two in phase) and the difference |dT1 - C E| (in antiphase),
between which the error lies when the premise holds. Where dT1 is small against C E the two agree and
the prediction is C E. On the sharp sphere also: the leaves the surface cuts, the unknowns they carry
(and how many of those are in constant leaves), and the relative projection error (E_0 + E_1) over the
integral of f^2, which is the volume of the sphere.

THE DENSE CHECK (omit ``--dry``). A tree of at most 20,000 unknowns is assembled and solved by
``graded_voxel.octree`` with the degree of each leaf given leaf by leaf, which that module already
takes. Stored beside the prediction: the solved error, the measured part beyond first order (``rest``),
the second Born term's error (one product with the matrix), the two-term prediction with its phase, and
the measured constants rest / (E_0 + E_1) and second_per_energy.

THE BODIES are those of the earlier script: the graded shell (``s5``, the default), the halo
(``--shape=halo``, core_frac 0.2) and the uniform sphere with a sharp surface (``--shape=sharp``,
core_frac 1). On the sharp sphere a leaf holds the L2 projection of the indicator of the sphere at its
own degree: the fraction phi of its volume inside (degree 0), or phi + 3 m . xi (degree one), with the
moments computed as there.

Run small first:
    conda run -n seismic python -u scripts/measure_octree_mixed_degree.py 4 1 --shape=sharp \
        --mode=mixed --unknowns=3000 --dry
    ... <k_S a> <core_frac> [--shape=s5|halo|sharp] [--mode=p0|p1|mixed] [--unknowns=9000,18000]
        [--hmin=0.3125] [--factor=0.25] [--dry]
Writes ``scripts/measure_octree_mixed_degree_ka<ka>_core<c>[_<shape>]_<mode>.json`` (``_dry`` appended
when nothing is solved).
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from gate_sphere_cell_average_vs_mie import CONTRAST, REF, obs_points  # noqa: E402
from measure_graded_voxel_resolution import exact_field, radial  # noqa: E402
from measure_octree_first_order_greedy import (  # noqa: E402
    D_STEP,
    DENSE_LIMIT,
    EPS,
    K_HAT,
    N_GROWTH,
    sphere_directions,
)
from pilot_graded_sphere_vs_exact import RADIUS, THETA  # noqa: E402

from cubic_scattering.graded_voxel.octree import (  # noqa: E402
    born_octree,
    born_series_octree,
    octree_far_field,
    solve_graded_octree,
    uniform_leaves,
)

SIGNS = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
N_FUN = (1, 4)  # polynomials of degree at most 0 and at most 1
MODES = ("p0", "p1", "mixed")
SHAPES = ("s5", "halo", "sharp")


def _key(c: np.ndarray, h: float) -> tuple:
    return (round(float(c[0]), 9), round(float(c[1]), 9), round(float(c[2]), 9), round(h, 9))


class Body:
    """One radial body at one frequency: what each leaf holds, loses and radiates, by its degree."""

    def __init__(self, ka: float, core_frac: float, shape: str) -> None:
        self.ka, self.core_frac, self.shape = ka, core_frac, shape
        self.core = RADIUS * core_frac
        self.sharp = shape == "sharp"
        self.ref_shape = "s5" if self.sharp else shape  # core = radius: no shell for the exact solution
        self.omega = ka * REF.beta / RADIUS
        self.rf = 5e8 * RADIUS
        self.test_pts = obs_points(self.rf, THETA)
        grow_dirs = sphere_directions(N_GROWTH)
        self.n_grow = len(grow_dirs)
        self.all_pts = np.concatenate([self.rf * grow_dirs, self.test_pts])
        self.all_dirs = self.all_pts / self.rf
        self._fractions: dict = {}
        self._moments: dict = {}
        self._energies: dict = {}
        self._born: dict = {}
        self._scope: dict = {}
        self._mid = (2.0 * np.arange(64) + 1.0) / 64.0 - 1.0
        self._fine_mid = (np.arange(256) + 0.5) / 128.0 - 1.0
        gx, gw = np.polynomial.legendre.leggauss(6)
        self._gauss_xi = np.stack(np.meshgrid(gx, gx, gx, indexing="ij"), -1).reshape(-1, 3)
        self._gauss_ww = np.einsum("i,j,k->ijk", gw, gw, gw).ravel() / 8.0

    # ---- the exact solution and its first two terms in the contrast

    def exact_terms(self) -> None:
        def field(scale: float, pts: np.ndarray) -> np.ndarray:
            return exact_field(self.ref_shape, self.core, self.omega, scale, pts)

        self.born_exact = (field(EPS, self.all_pts) - field(-EPS, self.all_pts)) / (2 * EPS)
        self.exact = field(1.0, self.test_pts)

        def even_part(d: float) -> np.ndarray:
            return (field(d, self.all_pts) + field(-d, self.all_pts)) / (2 * d * d)

        self.second_exact = (4.0 * even_part(D_STEP) - even_part(2 * D_STEP)) / 3.0
        self.peak = float(np.abs(self.exact).max())

    # ---- the sharp sphere: what a cut leaf holds

    def fraction(self, c: np.ndarray, h: float) -> float:
        """The fraction of the leaf inside the sphere: exact along z, a 64 x 64 midpoint rule across."""
        key = _key(c, h)
        if key not in self._fractions:
            x, y = np.meshgrid(c[0] + h * self._mid, c[1] + h * self._mid, indexing="ij")
            half = np.sqrt(np.clip(RADIUS**2 - x**2 - y**2, 0.0, None))
            length = np.clip(np.minimum(c[2] + h, half) - np.maximum(c[2] - h, -half), 0.0, None)
            self._fractions[key] = float(length.mean() / (2.0 * h))
        return self._fractions[key]

    def linear_moments(self, c: np.ndarray, h: float) -> tuple[float, np.ndarray]:
        """The means over the leaf of the indicator of the sphere and of the indicator times each local
        coordinate: exact along z, a 256 x 256 midpoint rule across."""
        key = _key(c, h)
        if key not in self._moments:
            if np.linalg.norm(np.abs(c) + h) <= RADIUS:
                self._moments[key] = (1.0, np.zeros(3))
            elif np.linalg.norm(np.clip(np.abs(c) - h, 0.0, None)) >= RADIUS:
                self._moments[key] = (0.0, np.zeros(3))
            else:
                x, y = np.meshgrid(self._fine_mid, self._fine_mid, indexing="ij")
                half = np.sqrt(np.clip(RADIUS**2 - (c[0] + h * x) ** 2 - (c[1] + h * y) ** 2, 0.0, None))
                top = np.clip((np.minimum(c[2] + h, half) - c[2]) / h, -1.0, 1.0)
                bottom = np.clip((np.maximum(c[2] - h, -half) - c[2]) / h, -1.0, 1.0)
                length = np.clip(top - bottom, 0.0, None) / 2.0
                first_z = np.where(top > bottom, (top**2 - bottom**2) / 4.0, 0.0)
                self._moments[key] = (
                    float(length.mean()),
                    np.array(
                        [float((x * length).mean()), float((y * length).mean()), float(first_z.mean())]
                    ),
                )
        return self._moments[key]

    def held(self, c: np.ndarray, h: float, p: int) -> tuple:
        """(centre, half-width, mean, slopes) of the projection a leaf of degree p holds (sharp sphere)."""
        if p == 0:
            return (c, h, self.fraction(c, h), np.zeros(3))
        phi, m = self.linear_moments(c, h)
        return (c, h, phi, m)

    # ---- what a leaf loses of the medium

    def energy(self, c: np.ndarray, h: float, p: int) -> float:
        """The integral over the leaf of (f - its projection to degree p)^2."""
        key = (*_key(c, h), p)
        if key not in self._energies:
            if self.sharp and p == 0:
                phi = self.fraction(c, h)
                var = phi * (1.0 - phi)
            elif self.sharp:
                phi, m = self.linear_moments(c, h)
                var = max(phi * (1.0 - phi) - 3.0 * float(m @ m), 0.0)
            else:
                f = np.array(
                    [
                        radial(self.shape, self.core, float(np.linalg.norm(c + h * xi)))
                        for xi in self._gauss_xi
                    ]
                )
                var = float(self._gauss_ww @ f**2 - (self._gauss_ww @ f) ** 2)
                if p == 1:
                    var -= 3.0 * float(np.sum(((self._gauss_ww * f) @ self._gauss_xi) ** 2))
                var = max(var, 0.0)
            self._energies[key] = (2.0 * h) ** 3 * var
        return self._energies[key]

    # ---- the profile handed to the package

    def set_scope(self, cs: np.ndarray, hs: np.ndarray, ps: np.ndarray) -> None:
        """Name the leaves the profile of the sharp sphere is to be read on, each at its own degree."""
        if not self.sharp:
            return
        fine = float(np.min(hs))
        table: dict = {}
        for c, h, p in zip(cs, hs, ps, strict=True):
            m = round(float(h) / fine)
            steps = (2 * np.arange(m) + 1 - m) * fine
            value = self.held(c, float(h), int(p))
            for dx in steps:
                for dy in steps:
                    for dz in steps:
                        key = tuple(np.floor((c + (dx, dy, dz) + RADIUS) / (2.0 * fine)).astype(int))
                        table[key] = value
        self._scope["fine"], self._scope["table"] = fine, table

    def prof(self, pos: np.ndarray) -> float:
        if not self.sharp:
            return radial(self.shape, self.core, float(np.linalg.norm(pos)))
        key = tuple(np.floor((np.asarray(pos) + RADIUS) / (2.0 * self._scope["fine"])).astype(int))
        c, h, phi, m = self._scope["table"][key]
        return float(phi + 3.0 * m @ ((np.asarray(pos) - c) / h))

    # ---- what a leaf radiates at first order

    def born_of(self, c: np.ndarray, h: float, p: int) -> np.ndarray:
        """One leaf's Born far field at every direction, (directions, 3); zero if it lies outside."""
        key = (*_key(c, h), p)
        if key not in self._born:
            if np.linalg.norm(c) - np.sqrt(3.0) * h >= RADIUS:
                self._born[key] = np.zeros((len(self.all_dirs), 3), dtype=complex)
            else:
                one_c, one_h, one_p = c[None, :], np.array([h]), np.array([p])
                self.set_scope(one_c, one_h, one_p)
                res = born_octree(
                    self.omega, REF, CONTRAST, one_c, one_h, self.prof, K_HAT, K_HAT, "P", p=p, r=p
                )
                self._born[key] = sum(octree_far_field(res, self.all_dirs, self.rf))
        return self._born[key]

    def carries(self, c: np.ndarray, h: float) -> bool:
        return bool(np.abs(self.born_of(c, h, 0)).max() > 0.0)


def stored_constants(ka: float, core_frac: float, shape: str) -> dict:
    """C_p and c_p of the body from the single-degree trees already solved, with their ranges and files.

    C_p = rest / projection_energy on the nine test directions (in units of the peak of the exact field
    per unit of energy); c_p = second_per_energy on the growth directions.

    Raises:
        SystemExit: when no stored tree of some degree exists for this body and frequency.
    """
    tag = "" if shape == "s5" else f"_{shape}"
    out: dict = {}
    for p in (0, 1):
        stem = f"measure_octree_first_order_greedy_ka{ka:g}_core{core_frac:g}{tag}{'_p1' if p else ''}"
        files = [ROOT / "scripts" / f"{stem}_{rule}0.25_matrixfree.json" for rule in ("hybrid", "twoterm")]
        rest, second, used = [], [], []
        for path in files:
            if not path.exists():
                continue
            trees = [t for t in json.loads(path.read_text())["trees"] if "rest" in t]
            rest += [t["rest"] / t["projection_energy"] for t in trees]
            second += [t["second_per_energy"] for t in trees]
            used.append(path.name)
        if not rest:
            raise SystemExit(
                f"measure_octree_mixed_degree: no solved tree of degree {p} is stored for k_S a = {ka:g}, "
                f"core_frac = {core_frac:g}, shape {shape}; looked for {[f.name for f in files]} in "
                f"{ROOT / 'scripts'}. The constants C_{p} and c_{p} are read from those files. Fix: run "
                f"'measure_octree_first_order_greedy.py {ka:g} {core_frac:g} --shape={shape} --p={p} "
                "--rule=twoterm --factor=0.25 --matrixfree' first."
            )
        out[f"p{p}"] = {
            "C": float(np.mean(rest)),
            "C_min": float(np.min(rest)),
            "C_max": float(np.max(rest)),
            "c": float(np.mean(second)),
            "c_min": float(np.min(second)),
            "c_max": float(np.max(second)),
            "trees": len(rest),
            "files": used,
        }
    return out


class Tree:
    """The leaves, with every step open to each and what it would change."""

    def __init__(self, body: Body, mode: str, h_min: float) -> None:
        self.body, self.mode, self.h_min = body, mode, h_min
        self.leaves: dict[int, tuple[np.ndarray, float, int]] = {}
        self.total = np.zeros((len(body.all_dirs), 3), dtype=complex)
        self.energy = np.zeros(2)
        self.unknowns = 0
        self._next = 0
        n_res = body.n_grow * 3
        self._cap = 4096
        self._n = 0
        self._delta = np.zeros((self._cap, n_res), dtype=complex)  # change of R on the growth directions
        self._d_energy = np.zeros((self._cap, 2))
        self._d_unknowns = np.zeros(self._cap)
        self._leaf = np.zeros(self._cap, dtype=int)
        self._alive = np.zeros(self._cap, dtype=bool)
        self._steps: list = []  # per candidate: the leaves that replace the leaf

    def add(self, c: np.ndarray, h: float, p: int) -> None:
        body = self.body
        ident = self._next
        self._next += 1
        self.leaves[ident] = (c, h, p)
        own, e_own = body.born_of(c, h, p), body.energy(c, h, p)
        self.total = self.total + own
        self.energy[p] += e_own
        self.unknowns += 9 * N_FUN[p]
        if h > self.h_min * (1.0 + 1e-9):
            kids = [(c + 0.5 * h * s, 0.5 * h) for s in SIGNS]
            kids = [(kc, kh) for kc, kh in kids if body.carries(kc, kh)]
            for q in [p] + ([0] if self.mode == "mixed" and p > 0 else []):
                d_e = np.zeros(2)
                d_e[p] -= e_own
                d_e[q] += sum(body.energy(kc, kh, q) for kc, kh in kids)
                delta = sum(body.born_of(kc, kh, q) for kc, kh in kids) - own
                d_n = 9 * (N_FUN[q] * len(kids) - N_FUN[p])
                self._candidate(ident, [(kc, kh, q) for kc, kh in kids], delta, d_e, d_n)
        if self.mode == "mixed" and p == 0:
            d_e = np.array([-e_own, body.energy(c, h, 1)])
            self._candidate(ident, [(c, h, 1)], body.born_of(c, h, 1) - own, d_e, 9 * (N_FUN[1] - N_FUN[0]))

    def _candidate(self, ident: int, new: list, delta: np.ndarray, d_e: np.ndarray, d_n: int) -> None:
        if self._n == self._cap:
            keep = np.flatnonzero(self._alive[: self._n])
            if len(keep) > self._cap // 2:
                self._cap *= 2
            for name in ("_delta", "_d_energy", "_d_unknowns", "_leaf", "_alive"):
                old = getattr(self, name)
                fresh = np.zeros((self._cap, *old.shape[1:]), dtype=old.dtype)
                fresh[: len(keep)] = old[keep]
                setattr(self, name, fresh)
            self._steps = [self._steps[i] for i in keep]
            self._n = len(keep)
        i = self._n
        self._delta[i] = delta[: self.body.n_grow].ravel()
        self._d_energy[i] = d_e
        self._d_unknowns[i] = d_n
        self._leaf[i] = ident
        self._alive[i] = True
        self._steps.append(new)
        self._n += 1

    def step(self, c_second: np.ndarray, factor: float) -> bool:
        """Take one step; False when none is open."""
        live = np.flatnonzero(self._alive[: self._n])
        if len(live) == 0:
            return False
        body = self.body
        residual = (self.total - body.born_exact)[: body.n_grow].ravel()
        res_sq = float(np.vdot(residual, residual).real)
        j_now = res_sq + float(c_second @ self.energy) ** 2
        delta, d_e = self._delta[live], self._d_energy[live]
        cost = np.maximum(self._d_unknowns[live], 1.0)
        own_sq = np.einsum("ij,ij->i", delta.conj(), delta).real
        after = residual[None, :] + delta
        j_after = np.einsum("ij,ij->i", after.conj(), after).real + ((self.energy + d_e) @ c_second) ** 2
        guarded = own_sq > factor**2 * res_sq
        if guarded.any():
            own = np.where(guarded, (own_sq + (d_e @ c_second) ** 2) / cost, -np.inf)
            pick = int(np.argmax(own))
        else:
            gain = (j_now - j_after) / cost
            pick = int(np.argmax(gain)) if gain.max() > 0.0 else int(np.argmin(j_after))
        chosen = int(live[pick])
        ident = int(self._leaf[chosen])
        new = self._steps[chosen]
        self._alive[: self._n][self._leaf[: self._n] == ident] = False
        c, h, p = self.leaves.pop(ident)
        self.total = self.total - body.born_of(c, h, p)
        self.energy[p] -= body.energy(c, h, p)
        self.unknowns -= 9 * N_FUN[p]
        for kc, kh, q in new:
            self.add(kc, kh, q)
        return True

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cs = np.array([c for c, _, _ in self.leaves.values()])
        hs = np.array([h for _, h, _ in self.leaves.values()])
        ps = np.array([p for _, _, p in self.leaves.values()])
        return cs, hs, ps


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    dry = "--dry" in sys.argv
    ka, core_frac = float(args[0]), float(args[1])
    shape, mode = opts.get("shape", "s5"), opts.get("mode", "mixed")
    if shape not in SHAPES or mode not in MODES:
        raise SystemExit(
            f"measure_octree_mixed_degree: --shape={shape} --mode={mode}; allowed shapes are {SHAPES} and "
            f"allowed modes are {MODES} (p0: constant leaves only; p1: leaves of degree one only; mixed: "
            "both, with the steps split, split to 0 and raise). Fix: e.g. '--shape=sharp --mode=mixed'."
        )
    if shape == "sharp" and core_frac != 1.0:
        raise SystemExit(
            f"measure_octree_mixed_degree: --shape=sharp is the uniform sphere, whose core is the whole "
            f"sphere, but core_frac = {core_frac}. Fix: pass 1 as the second argument, e.g. "
            "'measure_octree_mixed_degree.py 4 1 --shape=sharp'."
        )
    targets = sorted(int(v) for v in opts.get("unknowns", "9000,18000").split(",") if v)
    h_min = float(opts.get("hmin", RADIUS / 32))
    factor = float(opts.get("factor", 0.25))
    constants = stored_constants(ka, core_frac, shape)
    c_rest = np.array([constants["p0"]["C"], constants["p1"]["C"]])
    c_second = np.array([constants["p0"]["c"], constants["p1"]["c"]])

    body = Body(ka, core_frac, shape)
    t0 = time.perf_counter()
    body.exact_terms()
    print(
        f"leaves of mixed degree by the error law: k_S a = {ka:g}, core = {core_frac:g} a, shape {shape}, "
        f"mode {mode}, smallest half-width {h_min:g}; exact terms in {time.perf_counter() - t0:.1f} s\n"
        f"  constants read from the solved single-degree trees: C_0 = {c_rest[0]:.3e} "
        f"({constants['p0']['C_min']:.3e} to {constants['p0']['C_max']:.3e}), C_1 = {c_rest[1]:.3e} "
        f"({constants['p1']['C_min']:.3e} to {constants['p1']['C_max']:.3e})",
        flush=True,
    )
    n_grow, peak = body.n_grow, body.peak

    tree = Tree(body, mode, h_min)
    centres0, hs0 = uniform_leaves(RADIUS, 2)
    for c, h in zip(centres0, hs0, strict=True):
        if body.carries(c, float(h)):
            tree.add(c, float(h), 1 if mode == "p1" else 0)

    suffix = ("" if shape == "s5" else f"_{shape}") + f"_{mode}" + ("_dry" if dry else "")
    out_path = ROOT / f"scripts/measure_octree_mixed_degree_ka{ka:g}_core{core_frac:g}{suffix}.json"
    result: dict = {
        "ka_s": ka,
        "core_frac": core_frac,
        "shape": shape,
        "mode": mode,
        "h_min": h_min,
        "guard_factor": factor,
        "growth_directions": N_GROWTH,
        "constants": constants,
        "trees": [],
    }
    block_cache: dict = {}
    t_start = time.perf_counter()
    steps = 0
    for target in targets:
        while tree.unknowns < target:
            if not tree.step(c_second, factor):
                break
            steps += 1
        cs, hs, ps = tree.arrays()
        d_t1 = (tree.total - body.born_exact)[n_grow:]
        first = float(np.abs(d_t1).max() / peak)
        medium = float(c_rest @ tree.energy)
        row = {
            "target": target,
            "unknowns": tree.unknowns,
            "cells": len(hs),
            "leaves": {
                f"h{float(h):g}_p{int(p)}": int(((hs == h) & (ps == p)).sum())
                for h in np.unique(hs)[::-1]
                for p in np.unique(ps[hs == h])
            },
            "dT1_test": first,
            "energy_p0": float(tree.energy[0]),
            "energy_p1": float(tree.energy[1]),
            "beyond_first_predicted": medium,
            "error_predicted_in_phase": first + medium,
            "error_predicted_antiphase": abs(first - medium),
            "steps": steps,
            "grow_seconds": time.perf_counter() - t_start,
        }
        if body.sharp:
            # leaves the surface cuts (their fraction inside is neither 0 nor 1), and what they carry
            cut = np.array(
                [1e-12 < body.fraction(c, float(h)) < 1.0 - 1e-12 for c, h in zip(cs, hs, strict=True)]
            )
            row.update(
                cut_leaves=int(cut.sum()),
                cut_unknowns=int(sum(9 * N_FUN[int(p)] for p in ps[cut])),
                cut_unknowns_p0=int(9 * N_FUN[0] * (cut & (ps == 0)).sum()),
                relative_projection_error=float(tree.energy.sum() / (4.0 * np.pi * RADIUS**3 / 3.0)),
            )
        line = (
            f"  {row['unknowns']:7d} unknowns, {row['cells']:6d} leaves {row['leaves']}: dT1 {first:.3e}, "
            f"C E {medium:.3e}, predicted error {row['error_predicted_antiphase']:.3e} to "
            f"{row['error_predicted_in_phase']:.3e}"
        )
        if not dry and tree.unknowns <= DENSE_LIMIT:
            t0 = time.perf_counter()
            body.set_scope(cs, hs, ps)
            tree_args = (body.omega, REF, CONTRAST, cs, hs, body.prof, K_HAT, K_HAT, "P")
            series = born_series_octree(*tree_args, 2, p=ps, r=ps, block_cache=block_cache)
            d_t2_all = sum(octree_far_field(series[1], body.all_dirs, body.rf)) - body.second_exact
            d_t2 = d_t2_all[n_grow:]
            first_again = sum(octree_far_field(series[0], body.test_pts / body.rf, body.rf))
            res = solve_graded_octree(*tree_args, p=ps, r=ps, block_cache=block_cache)
            err = sum(octree_far_field(res, body.test_pts / body.rf, body.rf)) - body.exact
            e_all = float(tree.energy.sum())
            row.update(
                error=float(np.abs(err).max() / peak),
                rest=float(np.abs(err - d_t1).max() / peak),
                dT2_test=float(np.abs(d_t2).max() / peak),
                two_term_test=float(np.abs(d_t1 + d_t2).max() / peak),
                beyond_two_terms=float(np.abs(err - d_t1 - d_t2).max() / peak),
                first_order_check=float(np.abs(first_again - tree.total[n_grow:]).max() / peak),
                rest_per_energy=float(np.abs(err - d_t1).max() / peak / e_all) if e_all > 0.0 else None,
                second_per_energy=float(np.linalg.norm(d_t2_all[:n_grow]) / e_all) if e_all > 0.0 else None,
                dense_seconds=time.perf_counter() - t0,
            )
            line += (
                f"; SOLVED error {row['error']:.3e}, beyond first order {row['rest']:.3e} (predicted "
                f"{medium:.3e}), two terms with phase {row['two_term_test']:.3e}, "
                f"{row['dense_seconds']:.0f} s"
            )
        result["trees"].append(row)
        print(line, flush=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"  wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
