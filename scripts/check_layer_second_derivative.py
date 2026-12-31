#!/usr/bin/env python3
"""The second-order scattering of the layer as a second derivative (Error paper, app:borndefect).

The scattered field is u(s) = s T1 + s^2 T2 + ..., so T1 is the first (Frechet) derivative of the field with respect
to the medium, at the background, and 2 T2 the second, both applied to the contrast. With a = omega^2 drho and
b = dM free to vary separately in depth, the second derivative is made of the kernels, for z above z' (z < z'),

    reflection    (a - b k^2)(z) (a + b k^2)(z') exp(2 i k z'),
    transmission  (a - b k^2)(z) (a - b k^2)(z')  +  (a + b k^2)(z) (a + b k^2)(z') exp(2 i k (z' - z)),

and of a local term, -+ (k^2 / M_P) int b^2. Three checks, each against the exact field of a stack of uniform layers
(transfer matrices, 50 digits, differentiated by central differences):

  [1] two parts of the layer apart in depth, each with its density or its modulus varied: the four kernels;
  [2] the whole layer, its modulus varied: the kernels and the local term;
  [3] the whole layer, its COMPLIANCE 1/M varied: the kernels alone, the local term gone.

and one at a finite contrast, the modulus of the whole layer raised by half:

  [4] the exact field against its first-order term, linear in the modulus or in the compliance. The scatterings
      repeated at one depth sum to a source exactly linear in the compliance, so the second difference vanishes
      with k D and the first does not.

Amplitudes are those of the reflected and the transmitted wave for an incident exp(i k z). The layer, the background
and the frequency are the paper's.

Run:  conda run -n seismic python scripts/check_layer_second_derivative.py
Writes scripts/check_layer_second_derivative.json.  SI units; e^{-i omega t}; z down.
"""

import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosscheck_second_moment_voxel import D_LAYER, M_P, RHO  # noqa: E402

OUT = Path(__file__).with_suffix(".json")
DIGITS = 50
OMEGA = 300
STEP = "1e-12"  # of the background's value; the error of the differences is its square
PARTS = ("0", "0.3", "0.7", "1")  # the layer cut in three, in units of its thickness
Field = tuple[mp.mpc, mp.mpc]


class Layer:
    """The paper's layer cut into parts, each with a density and a modulus of its own."""

    def __init__(self, omega: float = OMEGA) -> None:
        self.m, self.rho, self.omega = mp.mpf(M_P), mp.mpf(RHO), mp.mpf(omega)
        self.k = self.omega * mp.sqrt(self.rho / self.m)
        self.edges = [mp.mpf(p) * mp.mpf(D_LAYER) for p in PARTS]

    def field(self, drho: list[mp.mpf], dmod: list[mp.mpf]) -> Field:
        """Reflected and transmitted amplitudes, phases referred to z = 0."""
        ik, end = 1j * self.k, self.edges[-1]
        state = mp.matrix([mp.exp(ik * end), self.m * ik * mp.exp(ik * end)])  # displacement and traction
        for n in reversed(range(len(dmod))):
            m, h = self.m + dmod[n], self.edges[n + 1] - self.edges[n]
            q = self.omega * mp.sqrt((self.rho + drho[n]) / m)
            c, s = mp.cos(q * h), mp.sin(q * h)
            state = mp.matrix([[c, -s / (m * q)], [m * q * s, c]]) * state
        down = (state[0] + state[1] / (ik * self.m)) / 2
        up = (state[0] - state[1] / (ik * self.m)) / 2
        return up / down, 1 / down

    def pair(self, shallow: str, deep: str) -> tuple[Field, Field]:
        """Mixed second derivative in the first and the last part: exact, and from the kernels.

        Each parameter is a ("rho") or b ("M") of that part, in units of omega^2 rho or M_P.
        """
        e, zero = mp.mpf(STEP), mp.mpf(0)

        def at(x: mp.mpf, y: mp.mpf) -> Field:
            change = {"rho": [zero] * 3, "M": [zero] * 3}
            change[shallow][0] = x * (self.rho if shallow == "rho" else self.m)
            change[deep][2] = y * (self.rho if deep == "rho" else self.m)
            return self.field(change["rho"], change["M"])

        corners = [at(e, e), at(e, -e), at(-e, e), at(-e, -e)]
        exact = tuple((p - q - r + s) / (4 * e * e) for p, q, r, s in zip(*corners, strict=True))
        size = self.k**2 * self.m  # omega^2 rho = k^2 M_P, so a and b k^2 have the same unit
        sign = {"rho": 1, "M": -1}
        c, two_ik = 1j / (2 * self.m * self.k), 2j * self.k

        def integral(part: int, factor: mp.mpc) -> mp.mpc:
            lo, hi = self.edges[part], self.edges[part + 1]
            return (mp.exp(factor * hi) - mp.exp(factor * lo)) / factor

        width = [self.edges[n + 1] - self.edges[n] for n in range(3)]
        forward = sign[shallow] * width[0] * integral(2, two_ik)
        reflected = 2 * c**2 * size**2 * forward
        through = sign[shallow] * sign[deep] * width[0] * width[2]
        back = integral(0, -two_ik) * integral(2, two_ik)
        # down through both parts, or back up from the deep part and down again from the shallow one
        transmitted = c**2 * size**2 * (through + back)
        return exact, (reflected, transmitted)

    def whole(self, parameter: str) -> tuple[Field, Field, Field]:
        """Second derivative in the modulus or the compliance of the whole layer: exact, kernels, local term."""
        e = mp.mpf(STEP)
        change = {
            "modulus": lambda x: self.m * x,
            "compliance": lambda x: self.m / (1 + x) - self.m,
        }[parameter]
        zero = [mp.mpf(0)] * 3
        plus, none, minus = (self.field(zero, [change(x)] * 3) for x in (e, mp.mpf(0), -e))
        exact = tuple((p - 2 * q + r) / e**2 for p, q, r in zip(plus, none, minus, strict=True))
        c, size, d, two_ik = 1j / (2 * self.m * self.k), self.k**2 * self.m, self.edges[-1], 2j * self.k
        first = (mp.exp(two_ik * d) - 1) / two_ik  # int exp(2ikz)
        deep = (
            d * mp.exp(two_ik * d) - first
        ) / two_ik  # int z exp(2ikz): z' weighted by the depth above it
        back = (first - d) / two_ik  # int int_{z < z'} exp(2ik(z' - z))
        # twice the second-order term; in reflection both orders of the two depths give the same phase
        kernels = (-4 * (c * size) ** 2 * deep, 2 * (c * size) ** 2 * (d**2 / 2 + back))
        local = (-2 * c * size * first, 2 * c * size * d)
        return exact, kernels, local

    def finite(self, ratio: float) -> dict[str, list[float]]:
        """Relative error of the first-order term for the modulus ``ratio`` M_P, by the parameter it is linear in."""
        part = [self.m * (mp.mpf(ratio) - 1)] * 3
        exact, none = self.field([mp.mpf(0)] * 3, part), self.field([mp.mpf(0)] * 3, [mp.mpf(0)] * 3)
        scattered = tuple(p - q for p, q in zip(exact, none, strict=True))
        c, size, d, two_ik = 1j / (2 * self.m * self.k), self.k**2 * self.m, self.edges[-1], 2j * self.k
        first = (mp.exp(two_ik * d) - 1) / two_ik
        out = {}
        for name, x in (("modulus", mp.mpf(ratio) - 1), ("compliance", 1 - 1 / mp.mpf(ratio))):
            out[name] = difference((c * size * x * first, -c * size * x * d), scattered)
        return out


def difference(x: Field, y: Field) -> list[float]:
    """Relative difference, in reflection and in transmission."""
    return [float(abs(p - q) / abs(q)) for p, q in zip(x, y, strict=True)]


def measure(omega: float = OMEGA) -> dict:
    """The three checks at one frequency."""
    with mp.workdps(DIGITS):
        layer = Layer(omega)
        out: dict = {"omega": omega, "kD": float(layer.k * layer.edges[-1]), "pairs": {}, "whole": {}}
        for shallow in ("rho", "M"):
            for deep in ("rho", "M"):
                out["pairs"][f"{shallow} above {deep}"] = difference(*layer.pair(shallow, deep))
        exact, kernels, local = layer.whole("modulus")
        both = tuple(p + q for p, q in zip(kernels, local, strict=True))
        out["whole"]["modulus"] = difference(exact, both)
        in_modulus = exact
        exact, kernels, _ = layer.whole("compliance")
        out["size, compliance over modulus"] = [
            float(abs(p / q)) for p, q in zip(exact, in_modulus, strict=True)
        ]
        out["whole"]["compliance, kernels alone"] = difference(exact, kernels)
        out["first-order term at 1.5 M_P"] = layer.finite(1.5)
    return out


def main() -> None:
    """Measure at the paper's three frequencies and store the result."""
    rows = [measure(omega) for omega in (60, 300, 600)]
    for row in rows:
        print(f"omega = {row['omega']}, kD = {row['kD']:.3f}  (reflection, transmission)")
        for group in ("pairs", "whole"):
            for name, values in row[group].items():
                print(f"  {name:28s} " + "  ".join(f"{v:.1e}" for v in values))
        print("  size, compliance over modulus", row["size, compliance over modulus"])
        print("  first-order term at 1.5 M_P", row["first-order term at 1.5 M_P"])
    OUT.write_text(
        json.dumps({"digits": DIGITS, "step": STEP, "parts": PARTS, "rows": rows}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
