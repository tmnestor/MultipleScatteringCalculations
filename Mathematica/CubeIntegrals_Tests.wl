#!/usr/bin/env wolframscript
(* ============================================================================
   CubeIntegrals_Tests.wl

   Every closed-form integral of the paper on the integrals of polynomial cubes, tested.

   Each closed form is stated here from its definition and compared with an evaluation that does not use it:
   differentiation back to the integrand, quadrature to many digits, or a published value.  The lengths are in units
   of the half-width h of a cell, so a cell is [-1,1]^3 and the sides that occur are 2 and 4.

   PARTS
     1  the master integrals over a box, a face and an edge
     2  their hypergeometric forms
     3  box integrals known from the literature
     4  the six constants
     5  the separation integral of two cells, and the series of the Green's tensor
     6  parametric differentiation: in the scale of an axis, in the distance of a face, in the offset of the cells
     7  cells in contact: corner, edge, face and self
     8  the constants of the single cell
     9  Legendre moments, and pieces at the singular point
    10  cells that do not touch

   Every test prints PASS or FAIL and the largest difference found.  The results, and moments of the self and face
   contacts for a comparison with the Python package, are written to CubeIntegrals_Tests.json.

   Run:  wolframscript -file Mathematica/CubeIntegrals_Tests.wl
   ============================================================================ *)

(* Gauss rules of any precision *)
Needs["NumericalDifferentialEquationAnalysis`"];

base = DirectoryName[$InputFileName];
started = AbsoluteTime[];
$MaxExtraPrecision = 1000;
results = {};
sci[x_] := If[x == 0, "0", With[{e = Floor[Log10[Abs[N[x]]]]}, ToString[Round[N[x]/10.^e, 0.1]] <> "e" <> ToString[e]]];

(* the difference of two numbers, or, where they agree to all the digits they carry, the size of the last of those digits;
   then the largest relative difference of a list of pairs {value, reference} *)
gap[x_, y_] := Module[{d = N[x, 60] - N[y, 60]}, If[d == 0, If[Accuracy[d] === Infinity, 0, 10^-Accuracy[d]], Abs[d]]];
worst[pairs_] := Max[gap[#[[1]], #[[2]]]/Max[Abs[N[#[[2]], 60]], 10^-30] & /@ pairs];
largest[x_, y_] := Max[MapThread[gap, {Flatten[{x}], Flatten[{y}]}]];
check[part_, name_, size_, limit_] := Module[{ok = TrueQ[size < limit]},
   AppendTo[results, <|"part" -> part, "test" -> name, "difference" -> N[size], "limit" -> N[limit], "pass" -> ok|>];
   Print[If[ok, "PASS  ", "****FAIL****  "], name, ": ", sci[size], "   (", Round[AbsoluteTime[] - started], " s)"]];
prove[part_, name_, ok_] := check[part, name, If[TrueQ[ok], 0, 1], 1/2];

(* ============================================================================
   1. The master integrals

     box   I[p,q,r; a,b,c; n] = Int_0^a Int_0^b Int_0^c x^p y^q z^r (x^2+y^2+z^2)^(n/2) dz dy dx
     face  J[q,r; a; b,c; n]  = Int_0^b Int_0^c y^q z^r (a^2+y^2+z^2)^(n/2) dz dy
     edge  L[r; A; c; n]      = Int_0^c z^r (A^2+z^2)^(n/2) dz

   with n odd.  Euler's identity and the divergence theorem take the box to its three far faces; the derivative of
   y^(q-1) (a^2+y^2+z^2)^((n+2)/2) takes a face to its edges; the same step takes an edge to its ends.  The sides may be
   symbols, or numbers of either sign.
   ============================================================================ *)

ClearAll[edge, face, box];
edge[r_, A2_, c_, n_] := edge[r, A2, c, n] = Which[
    A2 === 0, c^(r + 1) Abs[c]^n/(r + n + 1),
    r >= 2, (c^(r - 1) (A2 + c^2)^((n + 2)/2) - (r - 1) edge[r - 2, A2, c, n + 2])/(n + 2),
    r == 1, ((A2 + c^2)^((n + 2)/2) - A2^((n + 2)/2))/(n + 2),
    n == -1, ArcSinh[c/Sqrt[A2]],
    n == -3, c/(A2 Sqrt[A2 + c^2]),
    n < -3, ((n + 3) edge[0, A2, c, n + 2] - c (A2 + c^2)^((n + 2)/2))/((n + 2) A2),
    True, (c (A2 + c^2)^(n/2) + n A2 edge[0, A2, c, n - 2])/(n + 1)];

face[q_, r_, a_, b_, c_, n_] := face[q, r, a, b, c, n] = Which[
    a === 0, (b^(q + 1) edge[r, b^2, c, n] + c^(r + 1) edge[q, c^2, b, n])/(q + r + n + 2),
    q >= 2, (b^(q - 1) edge[r, a^2 + b^2, c, n + 2] - (q - 1) face[q - 2, r, a, b, c, n + 2])/(n + 2),
    q == 1, (edge[r, a^2 + b^2, c, n + 2] - edge[r, a^2, c, n + 2])/(n + 2),
    r >= 1, face[r, q, a, c, b, n],
    n == -3, ArcTan[b c/(a Sqrt[a^2 + b^2 + c^2])]/a,
    n < -3, ((n + 4) face[0, 0, a, b, c, n + 2] - b edge[0, a^2 + b^2, c, n + 2] - c edge[0, a^2 + c^2, b, n + 2])/
      ((n + 2) a^2),
    True, (n a^2 face[0, 0, a, b, c, n - 2] + b edge[0, a^2 + b^2, c, n] + c edge[0, a^2 + c^2, b, n])/(n + 2)];

box[p_, q_, r_, a_, b_, c_, n_] := box[p, q, r, a, b, c, n] = If[MemberQ[{a, b, c}, 0], 0,
   (a^(p + 1) face[q, r, a, b, c, n] + b^(q + 1) face[p, r, b, a, c, n] + c^(r + 1) face[p, q, c, a, b, n])/
    (p + q + r + n + 3)];

(* Proof for symbolic sides.  The derivative of the integral with respect to each of its upper limits must be the
   integrand, exactly, and the integral must vanish with any side. *)
positive = a > 0 && b > 0 && c > 0;
boxCases = {{0, 0, 0, -1}, {1, 0, 0, -1}, {1, 1, 0, -3}, {2, 1, 0, -3}, {2, 2, 0, -3}, {1, 1, 1, 1}, {3, 2, 1, -3},
   {4, 2, 0, -5}, {2, 2, 2, -5}, {0, 0, 0, 5}};
prove[1, "box, symbolic sides: d^3 I/da db dc is the integrand", And @@ (Function[{p, q, r, n},
      Simplify[D[box[p, q, r, a, b, c, n], a, b, c] - a^p b^q c^r (a^2 + b^2 + c^2)^(n/2), positive] === 0] @@@ boxCases)];
faceCases = {{0, 0, -3}, {0, 0, -1}, {1, 0, -3}, {2, 0, -3}, {2, 1, -1}, {3, 2, -3}, {0, 0, 3}, {0, 0, -5}};
prove[1, "face, symbolic sides: d^2 J/db dc is the integrand", And @@ (Function[{q, r, n},
      Simplify[D[face[q, r, a, b, c, n], b, c] - b^q c^r (a^2 + b^2 + c^2)^(n/2), positive] === 0] @@@ faceCases)];
edgeCases = Flatten[Table[{r, n}, {r, 0, 4}, {n, -5, 3, 2}], 1];
prove[1, "edge, symbolic length: dL/dc is the integrand", And @@ (Function[{r, n},
      Simplify[D[edge[r, a^2, c, n], c] - c^r (a^2 + c^2)^(n/2), positive] === 0] @@@ edgeCases)];
tiny = 10^-40;
check[1, "box: vanishes with each side", Max[Table[Abs[N[box[p[[1]], p[[2]], p[[3]], Sequence @@ s, p[[4]]], 200]],
    {p, boxCases}, {s, {{tiny, 7/4, 9/10}, {13/10, tiny, 9/10}, {13/10, 7/4, tiny}}}]], 10^-30];

(* Quadrature.  For n < 0 a power of the distance is an integral of Gaussians,
     |t|^n = 2/Gamma(-n/2) Int_0^inf u^(-n-1) Exp[-u^2 |t|^2] du,
   and the box becomes one integral of a product of three incomplete gamma functions, with no recurrence.  For n > 0 the
   square of the distance is taken out until n is negative.  In the integral u = v^2. *)
gaussian[p_, q_, r_, a_, b_, c_, n_] := If[n < 0,
   4/Gamma[-n/2] NIntegrate[v^(-2 n - 1) Times @@ MapThread[Gamma[(#1 + 1)/2, 0, (v^2 #2)^2]/(2 v^(2 #1 + 2)) &,
        {{p, q, r}, {a, b, c}}], {v, 0, 1/2, 1, 2, 4, Infinity}, WorkingPrecision -> 40, PrecisionGoal -> 24, MaxRecursion -> 30],
   gaussian[p + 2, q, r, a, b, c, n - 2] + gaussian[p, q + 2, r, a, b, c, n - 2] + gaussian[p, q, r + 2, a, b, c, n - 2]];
sideSets = {{2, 2, 2}, {2, 4, 2}, {4, 4, 2}};
check[1, "box against one-dimensional quadrature", worst[Flatten[Table[
     {box @@ Join[p[[;; 3]], s, p[[{4}]]], gaussian @@ Join[p[[;; 3]], s, p[[{4}]]]}, {p, boxCases[[;; 9]]}, {s, sideSets}], 1]], 10^-20];
check[1, "box against three-dimensional quadrature, no transformation", worst[Table[
    {box @@ Join[p, {2, 4, 2, -1}], NIntegrate[x^p[[1]] y^p[[2]] z^p[[3]]/Sqrt[x^2 + y^2 + z^2], {x, 0, 2}, {y, 0, 4}, {z, 0, 2},
      PrecisionGoal -> 8, MaxPoints -> 10^7]}, {p, {{0, 0, 0}, {1, 1, 0}, {2, 1, 1}}}]], 10^-6];

(* ============================================================================
   2. The hypergeometric forms

   With H_v(x) = 2F1(1/2, v; 3/2; -x^2) and F2 the second function of Appell,
     L[0; A; c; n] = c A^n H_{-n/2}(c/A),
     J[q,r; a; b,c; n] = a^n b^(q+1) c^(r+1)/((q+1)(r+1)) F2(-n/2; (q+1)/2, (r+1)/2; (q+3)/2, (r+3)/2; -b^2/a^2, -c^2/a^2),
   and a box is the weighted sum of three faces, for any real n.
   ============================================================================ *)

hyp[v_, x_] := Hypergeometric2F1[1/2, v, 3/2, -x^2];
prove[2, "arsinh x = x H_1/2(x) and arctan x = x H_1(x)",
  FullSimplify[{x hyp[1/2, x] - ArcSinh[x], x hyp[1, x] - ArcTan[x]}, x > 0] === {0, 0}];
check[2, "ln(1+Sqrt 2), ln(2+Sqrt 3) and pi as values of H", worst[{
    {hyp[1/2, 1], Log[1 + Sqrt[2]]}, {Sqrt[2] hyp[1/2, 1/Sqrt[2]], Log[2 + Sqrt[3]]}, {2 Sqrt[3] hyp[1, 1/Sqrt[3]], Pi}}], 10^-50];
check[2, "edges as one 2F1", worst[Flatten[Table[{c0 A0^n0 hyp[-n0/2, c0/A0], edge[0, A0^2, c0, n0]},
     {A0, {2, 2 Sqrt[2], 2 Sqrt[5]}}, {c0, {2, 4}}, {n0, -5, 5, 2}], 2]], 10^-50];

(* F2 by its double integral, one variable of which gives a 2F1 *)
appell[v_, b1_, b2_, x_, y_] := NIntegrate[2 b1 t^(2 b1 - 1) (1 - x t^2)^(-v) Hypergeometric2F1[v, b2, b2 + 1, y/(1 - x t^2)],
   {t, 0, 1}, WorkingPrecision -> 30, PrecisionGoal -> 20];
faceF2[q_, r_, a_, b_, c_, n_] := faceF2[q, r, a, b, c, n] =
   a^n b^(q + 1) c^(r + 1)/((q + 1) (r + 1)) appell[-n/2, (q + 1)/2, (r + 1)/2, -b^2/a^2, -c^2/a^2];
boxF2[p_, q_, r_, a_, b_, c_, n_] := (a^(p + 1) faceF2[q, r, a, b, c, n] + b^(q + 1) faceF2[p, r, b, a, c, n] +
     c^(r + 1) faceF2[p, q, c, a, b, n])/(p + q + r + n + 3);
check[2, "faces as one F2", worst[Flatten[Table[{faceF2[q, r, Sequence @@ s, n0], face[q, r, Sequence @@ s, n0]},
     {q, 0, 2}, {r, 0, 1}, {s, {{2, 2, 2}, {2, 4, 2}}}, {n0, -3, 1, 2}], 3]], 10^-20];
check[2, "boxes as three F2, n = -1/2 and -5/2, against quadrature", worst[Flatten[Table[
     {boxF2 @@ Join[p, s, {n0}], gaussian @@ Join[p, s, {n0}]},
     {p, {{0, 0, 0}, {2, 1, 0}}}, {s, {{2, 2, 2}, {2, 4, 2}}}, {n0, {-1/2, -5/2}}], 2]], 10^-15];

(* ============================================================================
   3. Box integrals known from the literature

   Bailey, Borwein and Crandall (2007, 2010): the mean of the distance to the power s from a corner of the unit cube,
   B_3(s), and between two of its points, Delta_3(s).
   ============================================================================ *)

corner[s_] := box[0, 0, 0, 1, 1, 1, s];
pair[s_] := 8 Sum[(-1)^(p + q + r) box[p, q, r, 1, 1, 1, s], {p, 0, 1}, {q, 0, 1}, {r, 0, 1}];
published = {
   {corner[-1], -Pi/4 + 3/2 Log[2 + Sqrt[3]]},
   {corner[1], Sqrt[3]/4 + Log[2 + Sqrt[3]]/2 - Pi/24},
   {pair[-1], (6 - 10 Pi + 6 Sqrt[2] - 12 Sqrt[3] + 30 Log[1 + Sqrt[2]] + 30 Log[2 + Sqrt[3]])/15},
   {pair[1], (4 + 17 Sqrt[2] - 6 Sqrt[3] - 7 Pi + 21 Log[1 + Sqrt[2]] + 42 Log[2 + Sqrt[3]])/105}};
check[3, "B_3(-1), B_3(1), Delta_3(-1) and Delta_3(1) (Robbins)", worst[published], 10^-50];

(* ============================================================================
   4. The six constants

   With every side equal to 2, each master integral of odd n is a combination with rational coefficients of
   1, pi, Sqrt 2, Sqrt 3, ln(1+Sqrt 2) and ln(2+Sqrt 3).  The coefficients are read off the exact value.
   ============================================================================ *)

sixNames = {1, Pi, Sqrt[2], Sqrt[3], Log[1 + Sqrt[2]], Log[2 + Sqrt[3]]};
toSix[value_] := Module[{e, v},
   e = Expand[value /. {ArcSinh[1/Sqrt[2]] -> L3/2, ArcSinh[1] -> L2, ArcCsch[Sqrt[2]] -> L3/2, ArcCsch[1] -> L2} /.
       {Sqrt[2] -> s2, Sqrt[3] -> s3, 1/Sqrt[2] -> s2/2, 1/Sqrt[3] -> s3/3, Pi -> pp}];
   e = Expand[e //. {s2^k_ /; k >= 2 :> 2 s2^(k - 2), s3^k_ /; k >= 2 :> 3 s3^(k - 2)}];
   v = Coefficient[e, #] & /@ {pp, s2, s3, L2, L3};
   v = Prepend[v, e /. Thread[{pp, s2, s3, L2, L3} -> 0]];
   If[VectorQ[v, MatchQ[#, _Integer | _Rational] &] && Abs[N[v . sixNames, 60] - N[value, 60]] < 10^-40, v, $Failed]];
sixCases = Select[Flatten[Table[{p, q, r, n0}, {p, 0, 4}, {q, 0, p}, {r, 0, q}, {n0, -3, 5, 2}], 3], Total[#] > -3 &];
sixFound = toSix[box @@ Join[#[[;; 3]], {2, 2, 2}, #[[{4}]]]] & /@ sixCases;
Print[Length[sixCases], " monomials and powers; for example I[2,1,0;2,2,2;-3] = ",
  toSix[box[2, 1, 0, 2, 2, 2, -3]] . sixNames];
prove[4, "every box integral of sides 2 is rational on the six constants", FreeQ[sixFound, $Failed]];
prove[4, "all six are needed", And @@ (# > 0 & /@ Total[Abs[sixFound]])];

(* ============================================================================
   5. The separation integral, and the series of the Green's tensor

   A coupling block integrates over two cells.  The kernel sees only the separation, and the six-fold integral becomes
     U_ac(m, iota; o) = Int W_ac(s) d^iota r^m (2 o + s) d^3 s ,   W_ac(s) = product of w(a_i, c_i; s_i),
     w(e, f; s) = Int v^e (v - s)^f dv  over v in [-1,1] and v - s in [-1,1],
   a polynomial on [-2,0] and another on [0,2].
   ============================================================================ *)

wPiece[e_, f_, side_] := wPiece[e, f, side] = Expand[If[side < 0,
     Integrate[v^e (v - s)^f, {v, -1, s + 1}], Integrate[v^e (v - s)^f, {v, s - 1, 1}]]];

(* a polynomial kernel: the six-fold integral, exactly, against the three-fold one *)
between[poly_, limits_] := Total[(#[[2]] Times @@ MapThread[(#2[[2]]^(#1 + 1) - #2[[1]]^(#1 + 1))/(#1 + 1) &, {#[[1]], limits[[All, 2 ;; 3]]}]) & /@
     CoefficientRules[Expand[poly], limits[[All, 1]]]];
sixFold[t_, u_, off_, kernel_] := Module[{x, y},
   between[Times @@ (Array[x, 3]^t) Times @@ (Array[y, 3]^u) kernel @@ (2 off + Array[x, 3] - Array[y, 3]),
    Join[Table[{x[i], -1, 1}, {i, 3}], Table[{y[i], -1, 1}, {i, 3}]]]];
threeFold[t_, u_, off_, kernel_] := Total[Table[
    between[(wPiece[t[[1]], u[[1]], g[[1]]] /. s -> s1) (wPiece[t[[2]], u[[2]], g[[2]]] /. s -> s2) *
       (wPiece[t[[3]], u[[3]], g[[3]]] /. s -> s3) kernel @@ (2 off + {s1, s2, s3}),
     MapThread[{#1, Min[0, 2 #2], Max[0, 2 #2]} &, {{s1, s2, s3}, g}]], {g, Tuples[{-1, 1}, 3]}]];
quartic[x_, y_, z_] := (x^2 + y^2 + z^2)^2;
prove[5, "six-fold integral = three-fold integral, exactly, kernel r^4", And @@ (Function[{t, u, off},
      sixFold[t, u, off, quartic] === threeFold[t, u, off, quartic]] @@@
     {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, {{1, 0, 0}, {0, 1, 0}, {1, 1, 0}}, {{1, 0, 0}, {2, 0, 0}, {1, 0, 0}}, {{0, 1, 0}, {1, 0, 1}, {1, 1, 1}}})];

(* The Green's tensor, G = [k_S^2 delta g_S + d d (g_S - g_P)]/(4 pi mu k_S^2) with g = Exp[I k r]/r, against its series on
   delta r^(n-1) and d d r^(n+1).  gam is k_P/k_S. *)
rr = Sqrt[x1^2 + x2^2 + x3^2]; xs = {x1, x2, x3};
closed[i_, j_] := KroneckerDelta[i, j] Exp[I kS rr]/rr + D[(Exp[I kS rr] - Exp[I gam kS rr])/rr, xs[[i]], xs[[j]]]/kS^2;
series[i_, j_, top_] := Sum[(I kS)^n (KroneckerDelta[i, j] rr^(n - 1)/n! - (1 - gam^(n + 2)) D[rr^(n + 1), xs[[i]], xs[[j]]]/(n + 2)!),
   {n, 0, top}];
prove[5, "series of the Green's tensor, powers 0 to 4 of the wavenumber, exactly",
  And @@ (Simplify[Normal[Series[closed @@ #, {kS, 0, 4}]] - series[#[[1]], #[[2]], 4], x1 > 0 && x2 > 0 && x3 > 0] === 0 & /@ {{1, 1}, {1, 2}})];

(* ============================================================================
   6. Parametric differentiation

   An integral that depends on a parameter gives others when it is differentiated with respect to it.  Three parameters
   serve here.

   SCALE OF AN AXIS.  In Int (al x^2 + be y^2 + ga z^2)^(N/2) over the box, d/d al brings down x^2 and lowers the power of the
   distance by two.  The left side is a box integral with sides a Sqrt[al], b Sqrt[be], c Sqrt[ga].  So for each N the integrals
   with every exponent 0 or 1 (four of them, up to the order of the axes) give every monomial with p + q + r + n equal to
   the same total.
   ============================================================================ *)

seed[e_, NN_] := al^(-(e[[1]] + 1)/2) be^(-(e[[2]] + 1)/2) ga^(-(e[[3]] + 1)/2) *
   box[e[[1]], e[[2]], e[[3]], a Sqrt[al], b Sqrt[be], c Sqrt[ga], NN];
byScale[p_, q_, r_, n_] := Module[{e = Mod[{p, q, r}, 2], k, NN},
   k = ({p, q, r} - e)/2; NN = n + 2 Total[k];
   (D[seed[e, NN], {al, k[[1]]}, {be, k[[2]]}, {ga, k[[3]]}] /. {al -> 1, be -> 1, ga -> 1})/FactorialPower[NN/2, Total[k]]];
sides = {a -> 13/10, b -> 7/4, c -> 9/10};
scaleCases = {{2, 0, 0, -3}, {2, 1, 0, -3}, {2, 2, 0, -3}, {2, 2, 2, -5}, {3, 2, 1, -1}, {4, 2, 0, -3}, {4, 2, 2, -3}, {4, 4, 2, -3}};
scaleTable = Table[Module[{t1, t2, v1, v2, f = box @@ Join[k[[;; 3]], {a, b, c}, k[[{4}]]]},
    {t2, v2} = AbsoluteTiming[byScale @@ k];
    v1 = f /. sides;
    {k, LeafCount[f], LeafCount[v2], t2, N[v2 /. sides, 60], N[v1, 60], Abs[N[(f /. N[sides])/v1] - 1], Abs[N[(v2 /. N[sides])/v1] - 1]}],
   {k, scaleCases}];
check[6, "derivatives in the scales against the recurrences, sides 1.3, 1.75, 0.9", worst[scaleTable[[All, {5, 6}]]], 10^-50];

(* what it costs: the size of the two formulas, the time of the derivative, and the error of each in double precision *)
Print["monomial and power; size of the formula by recurrences, by the derivative; seconds; error in double precision of each"];
Scan[Print[#[[1]], "   ", #[[2]], "   ", #[[3]], "   ", sci[#[[4]]], "   ", sci[#[[7]]], "   ", sci[#[[8]]]] &, scaleTable];

(* The four starting integrals are square roots, inverse hyperbolic sines and arctangents with algebraic arguments, and
   polynomial factors.  A derivative in the scales gives no new transcendental function, only algebraic terms.  At equal
   sides that is a second proof that six constants are enough, for every even or odd degree. *)
prove[6, "the derivative route gives the same six rational coefficients at sides 2", And @@ Table[
    With[{v = toSix[Simplify[(byScale @@ k) /. {a -> 2, b -> 2, c -> 2}]]},
     VectorQ[v, NumericQ] && v === toSix[box @@ Join[k[[;; 3]], {2, 2, 2}, k[[{4}]]]]], {k, scaleCases[[;; 6]]}]];

(* DISTANCE OF A FACE.  d/d(a^2) lowers the power of the distance on a face by two: (n/2) J[n-2] = dJ[n]/d(a^2). *)
check[6, "derivative in the distance of a face: (2/n) dJ[n]/d(a^2) = J[n-2]", worst[Flatten[Table[
     {D[face[k[[1]], k[[2]], a, b, c, k[[3]]], a]/(k[[3]] a), face[k[[1]], k[[2]], a, b, c, k[[3]] - 2]} /. s,
     {k, {{0, 0, -1}, {0, 0, 1}, {1, 0, -1}, {2, 0, -1}, {2, 1, 1}, {0, 0, 3}}},
     {s, {sides, {a -> 2, b -> 4, c -> 2}, {a -> 1/3, b -> 5, c -> 7/2}}}], 1]], 10^-50];

(* OFFSET OF THE CELLS.  The derivatives of the kernel are derivatives with respect to the offset, and the weights do not
   depend on it, so
     U_ac(m, iota; R) = d^iota/dR^iota Phi(R) ,   Phi(R) = Int W_ac(s) |R + s|^m d^3 s :
   one scalar function for each pair of monomials and each m.  Let the weight w have the jumps J_(b,k) in its k-th derivative
   at the breakpoints b = -2, 0, 2.  Then Phi is a finite sum of repeated antiderivatives of r^m at the points R + b,
     Phi(R) = Sum over b and k of prod_i (-1)^(k_i+1) J_(b_i,k_i)  F_k(R + b) ,
     F_k(X) = Int_0^X1 Int_0^X2 Int_0^X3 prod_i (X_i - x_i)^k_i/k_i!  |x|^m d^3 x ,
   and a derivative only lowers an index: dF_k/dX_i = F_(k - e_i).  Below zero, the index -1 fixes x_i = X_i and each further step
   differentiates r^m there.  Nothing has to be moved from the kernel to the weight, and no delta function is written down. *)
jumps[e_, f_] := jumps[e, f] = Select[Flatten[Table[
      {b0, k, Switch[b0, -2, D[wPiece[e, f, -1], {s, k}], 0, D[wPiece[e, f, 1] - wPiece[e, f, -1], {s, k}],
          2, -D[wPiece[e, f, 1], {s, k}]] /. s -> b0}, {b0, {-2, 0, 2}}, {k, 0, e + f + 1}], 1], #[[3]] =!= 0 &];

(* the d-th derivative of (x^2 + ...)^(m/2) in x, as terms {coefficient, power of x, power of the distance} *)
radial[d_, m_] := Table[{d!/(i! (d - 2 i)! 2^i) Product[m - 2 l, {l, 0, d - i - 1}], d - 2 i, m - 2 (d - i)}, {i, 0, Floor[d/2]}];
taylor[k_, x_] := Table[{i, Binomial[k, i] x^(k - i) (-1)^i/k!}, {i, 0, k}];
master[{}, _, {p_, q_, r_}, n_, X_] := box[p, q, r, X[[1]], X[[2]], X[[3]], n];
master[{i_}, {u_, v_}, {q_, r_}, n_, X_] := face[q, r, X[[i]], X[[u]], X[[v]], n];
master[{i_, l_}, {u_}, {r_}, n_, X_] := edge[r, X[[i]]^2 + X[[l]]^2, X[[u]], n];
master[{_, _, _}, {}, {}, n_, X_] := (X . X)^(n/2);
anti[k_, m_, X_] := anti[k, m, X] = Module[{fixed = Select[{1, 2, 3}, k[[#]] < 0 &], free = Select[{1, 2, 3}, k[[#]] >= 0 &], terms = {{1, m}}},
    Do[terms = Flatten[Table[{t[[1]] g[[1]] X[[i]]^g[[2]], g[[3]]}, {t, terms}, {g, radial[-k[[i]] - 1, t[[2]]]}], 1], {i, fixed}];
    terms = Select[terms, #[[1]] =!= 0 &];
    Sum[t[[1]] Times @@ mono[[All, 2]] master[fixed, free, mono[[All, 1]], t[[2]], X], {t, terms}, {mono, Tuples[taylor[k[[#]], X[[#]]] & /@ free]}]];
check[6, "a derivative lowers an index of F_k", worst[Flatten[Table[
     {D[anti[k, m, {a, b, c}], a], anti[k - {1, 0, 0}, m, {a, b, c}]} /. s,
     {m, {-1, 1}}, {k, {{1, 1, 1}, {3, 2, 1}, {0, 1, 0}, {1, -1, 0}, {-1, 0, 1}, {-2, 1, -1}}}, {s, {sides, {a -> -2, b -> 4, c -> 2}}}], 2]], 10^-50];

(* For touching cells some points R + b lie on the planes, the axes or the vertex of the singular point, where single terms
   of the sum are infinite and only the sum is finite.  The sum is evaluated at an offset moved by 10^-50, with 200 digits,
   of which part 7 counts those that are left. *)
shift = 10^-50 {1, 2/3, 3/7}; digits = 200;
sumTerms[t_, u_, m_, iota_, off_] := Flatten[Table[(-1)^(j1[[2]] + j2[[2]] + j3[[2]] + 3) j1[[3]] j2[[3]] j3[[3]] *
     anti[{j1[[2]], j2[[2]], j3[[2]]} - iota, m, N[2 off + {j1[[1]], j2[[1]], j3[[1]]} + shift, digits]],
    {j1, jumps[t[[1]], u[[1]]]}, {j2, jumps[t[[2]], u[[2]]]}, {j3, jumps[t[[3]], u[[3]]]}]];
moment[t_, u_, m_, iota_, off_] := moment[t, u, m, iota, off] = Total[sumTerms[t, u, m, iota, off]];

(* The self cell is the hardest case.  There the fourth derivatives of r and the second derivatives of 1/r are
   distributions: Laplacian(1/r) = -4 pi delta and Laplacian^2 r = -8 pi delta, with W(0) = 8. *)
zero = {0, 0, 0}; unit[i_] := UnitVector[3, i];
check[6, "self cell: Int W Laplacian(1/r) = -32 pi, the delta function found", worst[{{Sum[moment[zero, zero, -1, 2 unit[i], zero], {i, 3}], -32 Pi}}], 10^-45];
check[6, "self cell: Int W Laplacian^2 r = -64 pi", worst[{{Sum[moment[zero, zero, 1, 2 unit[i] + 2 unit[l], zero], {i, 3}, {l, 3}], -64 Pi}}], 10^-45];
check[6, "self cell: Coulomb energy = 32 Delta_3(-1)", worst[{{moment[zero, zero, -1, zero, zero], 32 published[[3, 2]]}}], 10^-45];

(* The digits lost by the sum: its largest term over its value, for cells two widths apart *)
apart = Table[With[{terms = sumTerms[k[[1]], k[[2]], 1, k[[3]], {2, 2, 2}]}, N[Max[Abs[terms]]/Abs[Total[terms]]]],
   {k, {{zero, zero, zero}, {zero, zero, {2, 2, 0}}, {unit[1], unit[2], {2, 2, 0}}}}];
Print["largest term over the sum, offset (2,2,2): ", sci /@ apart];

(* ============================================================================
   7. Cells in contact

   Corner, edge and face contact against the stored forty-digit reference, which integrates over Duffy pyramids and uses no
   closed form: all 41 terms of the static block, for the 10 test and 35 source monomials of a field of degree two, which
   hold the 4 and 10 of a field of degree one.
   ============================================================================ *)

reference = Join[Import[FileNameJoin[{base, "GradedVoxel_corner_reference_quadratic.json"}], "RawJSON"],
   Import[FileNameJoin[{base, "GradedVoxel_face_reference_quadratic.json"}], "RawJSON"]];
spec = Import[FileNameJoin[{base, "GradedVoxel_CornerReference_spec.json"}], "RawJSON"];
tests = spec["test_exponents"]; sources = spec["source_exponents"];
number[text_] := ToExpression[StringReplace[text, "e" -> "*^"]];
Do[check[7, name <> " contact, 41 terms and 350 pairs, against the reference", Max[Table[
     With[{iota = Count[term["idx"], #] & /@ {0, 1, 2}, kept = Map[number, term["U"], {2}]},
      largest[Table[moment[t, u, term["m"], iota, spec["offsets"][name]], {t, tests}, {u, sources}], kept]/Max[Abs[kept]]],
     {term, reference[name]["terms"]}]], 10^-20], {name, {"corner", "edge", "face"}}];

(* In the self cell some terms are distributions, and that reference does not exist.  Where the kernel is an ordinary
   function the self and face moments are compared with a Gauss rule on the eight pieces of W, in the separation x = 2 o + s.  A piece with the
   singular point at a vertex is split into three pyramids about it.  Every term is written out for a comparison with the
   Python package. *)
gauss = GaussianQuadratureWeights[24, 0, 1, 40];
nodes = Transpose[Tuples[gauss[[All, 1]], 3]]; weights = Times @@ Transpose[Tuples[gauss[[All, 2]], 3]];
kernel[m_, iota_] := D[rr^m, {x1, iota[[1]]}, {x2, iota[[2]]}, {x3, iota[[3]]}];
onPiece[f_, low_] := Module[{corner = MapThread[If[#1 == 0, 1, If[#1 == -2, -1, 0]] &, {low}], radius = nodes[[1]], ray},
   If[FreeQ[corner, 0],
    Sum[ray = Insert[{radius nodes[[2]], radius nodes[[3]]}, radius, k];
     (8 weights radius^2) . (f /. Thread[xs -> 2 corner ray]), {k, 3}],
    (8 weights) . (f /. Thread[xs -> low + 2 nodes])]];
byQuadrature[t_, u_, m_, iota_, off_] := Total[Table[
    onPiece[Product[wPiece[t[[i]], u[[i]], g[[i]]] /. s -> xs[[i]] - 2 off[[i]], {i, 3}] kernel[m, iota],
     2 off + (Min[0, 2 #] & /@ g)], {g, Tuples[{-1, 1}, 3]}]];
ordinary = {{zero, zero, -1, zero}, {zero, zero, 1, {2, 0, 0}}, {unit[1], unit[1], 1, {0, 2, 0}}, {unit[1], {1, 0, 0}, -1, zero}};
Do[check[7, name[[1]] <> " contact against quadrature over pyramids", worst[
    Table[{moment @@ Append[k, name[[2]]], byQuadrature @@ Append[k, name[[2]]]}, {k, ordinary}]], 10^-20],
  {name, {{"self", {0, 0, 0}}, {"face", {1, 0, 0}}}}];
check[7, "face contact: Int W Laplacian(1/r) = 0, the point outside the support", Abs[Sum[moment[zero, zero, -1, 2 unit[i], {1, 0, 0}], {i, 3}]], 10^-45];

contacts = <|"self" -> {0, 0, 0}, "face" -> {1, 0, 0}|>;
exact = Association[Table[name -> Table[moment[t, u, term["m"], Count[term["idx"], #] & /@ {0, 1, 2}, contacts[name]],
      {term, reference["corner"]["terms"]}, {t, tests}, {u, sources}], {name, Keys[contacts]}]];
check[7, "self and face contact, 41 terms and 350 pairs: the digits lost in the sums leave an error", 10^-Min[Accuracy /@ Flatten[Values[exact]]], 10^-60];

(* moving the offset by 10^-50 changes a moment by about as much, so the first forty decimals are right *)
exported = Association[Table[name -> MapThread[<|"m" -> #1["m"], "idx" -> #1["idx"], "U" -> Map[ToString[CForm[N[Round[#, 10^-40], 20]]] &, #2, {2}]|> &,
     {reference["corner"]["terms"], exact[name]}], {name, Keys[contacts]}]];

(* ============================================================================
   8. The constants of the single cell

   A static channel of the cube has the constant mu N = p + b2 q, b2 = -(1 - beta^2/alpha^2)/2, the mean over the cell of the
   strain that a unit tensor field of the channel makes.  The fields are given as lists {monomial, tensor}.  The derivatives of
   the Green's tensor come from the offset, so the constants follow from Phi alone.
   ============================================================================ *)

chi2 = (Log[1 + Sqrt[2]] - Log[2 + Sqrt[3]]/2)/Pi;
chi1 = (1 - 2 Sqrt[2] + Sqrt[3])/Pi + 2 chi2;
chi0 = (2 - 3 Sqrt[2] + Sqrt[3])/(5 Pi) + chi2;
shear[i_, l_] := (Outer[Times, unit[i], unit[l]] + Outer[Times, unit[l], unit[i]])/2;

(* the parts of a channel on delta r^(n-1) and on d d r^(n+1), each over 4 pi M *)
contract[one_, two_, M_, part_] := Sum[If[x[[2, i, j]] y[[2, k, l]] === 0, 0, x[[2, i, j]] y[[2, k, l]] part[x[[1]], y[[1]], i, k, unit[j] + unit[l]]],
    {x, one}, {y, two}, {i, 3}, {j, 3}, {k, 3}, {l, 3}]/(4 Pi M);
partP[one_, two_, M_, n_] := contract[one, two, M, If[#3 == #4, moment[#1, #2, n - 1, #5, zero], 0] &];
partQ[one_, two_, M_, n_] := contract[one, two, M, moment[#1, #2, n + 1, #5 + unit[#3] + unit[#4], zero] &];
fields = <|
   "A1g" -> {{zero, IdentityMatrix[3]/Sqrt[3]}},
   "Eg" -> {{zero, DiagonalMatrix[{1, -1, 0}]/Sqrt[2]}},
   "T2g" -> {{zero, Sqrt[2] shear[1, 2]}},
   "A2u" -> {{unit[1], Sqrt[2/3] shear[2, 3]}, {unit[2], Sqrt[2/3] shear[1, 3]}, {unit[3], Sqrt[2/3] shear[1, 2]}},
   "Eu" -> {{unit[1], shear[2, 3]}, {unit[2], -shear[1, 3]}}|>;
size = <|"A1g" -> 8, "Eg" -> 8, "T2g" -> 8, "A2u" -> 8/3, "Eu" -> 8/3|>;
static = Association[Table[g -> {partP[fields[g], fields[g], size[g], 0], partQ[fields[g], fields[g], size[g], 0]}, {g, Keys[fields]}]];
check[8, "static P and Q of A1g, Eg and T2g against the closed forms", worst[Join @@ (Transpose[{static[#[[1]]], #[[2]]}] & /@
     {{"A1g", {-1/3, -2/3}}, {"Eg", {-1/3, 3 chi1 - 2/3}}, {"T2g", {-1/3, -2 chi1}}})], 10^-45];
check[8, "static P of A2u and Eu against the closed forms", worst[{{static["A2u"][[1]], -1/2 + 6 chi0}, {static["Eu"][[1]], -1/4 + 3 chi0}}], 10^-45];
b2 = -(1 - (3/5)^2)/2;
check[8, "the five values of the table, beta/alpha = 3/5", Max[Abs[Table[static[g] . {1, b2}, {g, {"A1g", "Eg", "T2g", "A2u", "Eu"}}] -
      {-0.1200, -0.2268, -0.2622, -0.2135, -0.1296}]], 0.6 10^-4];

(* the 2 x 2 strain block of T2u *)
t2u = {{{unit[1], DiagonalMatrix[{0, 1, -1}]/Sqrt[2]}}, {{unit[2], shear[1, 2]}, {unit[3], -shear[1, 3]}}};
t2uBlock = Table[partP[x, y, 8/3, 0] + b2 partQ[x, y, 8/3, 0], {x, t2u}, {y, t2u}];
check[8, "the two channels of T2u", Max[Abs[Sort[Eigenvalues[N[t2uBlock, 30]]] - {-0.3097, -0.1183}]], 0.6 10^-4];

(* the two shear channels average to the sphere's constant for every Poisson ratio: P and Q separately *)
check[8, "(2 Eg + 3 T2g)/5 = the sphere's shear constant, any Poisson ratio",
  Max[Abs[(2 static["Eg"] + 3 static["T2g"])/5 - {-1/3, -4/15}]], 10^-45];
prove[8, "-1/3 - (4/15) b2 = -(4 - 5 nu)/(15 (1 - nu))", Simplify[-1/3 - 4/15 (-1/(4 (1 - nu))) + (4 - 5 nu)/(15 (1 - nu))] === 0];

(* the linear shear channels at the static order and at the second power of the frequency, against the rational vectors
   derived in exact arithmetic (LatexPDFs/ExactCouplingIntegrals/data/self_blocks_irreps.txt) *)
overPi = {1/Pi, 1, Sqrt[2]/Pi, Sqrt[3]/Pi, Log[1 + Sqrt[2]]/Pi, Log[2 + Sqrt[3]]/Pi};
linearShear = {
   {partP, "A2u", 0, {12/5, -1/2, -18/5, 6/5, 6, -3}}, {partQ, "A2u", 0, {-326/15, 4/3, 764/15, -146/5, -20, 10}},
   {partP, "A2u", 2, {704/315, -7/9, -284/315, -142/105, 20/3, -4/3}}, {partQ, "A2u", 2, {-44, 16/5, 812/5, -120, -228/5, 204/5}},
   {partP, "Eu", 0, {6/5, -1/4, -9/5, 3/5, 3, -3/2}}, {partQ, "Eu", 0, {-74/15, -2/3, 116/15, -14/5, 4, -2}},
   {partP, "Eu", 2, {416/315, -5/18, -37/63, -61/105, 11/3, -4/3}}, {partQ, "Eu", 2, {-484/35, -8/5, 1352/35, -744/35, 24/5, -12/5}}};
check[8, "A2u and Eu at the powers 0 and 2 of the frequency, against the exact vectors", worst[
   {#1[fields[#2], fields[#2], size[#2], #3], #4 . overPi} & @@@ linearShear], 10^-45];

(* the first dynamic correction of the dilatation, and the radiation of the uniform displacement *)
check[8, "A1g at the second power of the frequency", worst[{{Pi partP[fields["A1g"], fields["A1g"], 8, 2],
     4/15 - 4 Pi/9 + 4 Sqrt[2]/15 - 8 Sqrt[3]/15 + 4/3 Log[1 + Sqrt[2]] + 4/3 Log[2 + Sqrt[3]]}}], 10^-45];
monopole = {threeFold[zero, zero, zero, 1 &], threeFold[zero, zero, zero, 2 &]}/(4 Pi 8);
prove[8, "radiation: 2 I (2 + gam^3)/(3 pi)", Simplify[I (monopole[[1]] - (1 - gam^3) monopole[[2]]/3!) - I (2 + gam^3)/(12 Pi) 8] === 0];

(* ============================================================================
   9. Legendre moments, and pieces at the singular point

   On a unit box away from the singular point, Lambda[k] = Int prod P_kj(x_j) S^m, x_j = 2(t_j - l_j) - 1.  The evaluation in
   double precision solves two relations between them.  Here both sides of the first are formed from the master integrals.
   For n = -3 the moments themselves cannot be formed so, as a box anchored at the singular point diverges for a constant,
   but both sides of the relation can: the factors S^2 and t_1 make every term converge.
   ============================================================================ *)

anchored[e_, l_, m_] := Sum[(-1)^(3 - Total[g]) box[Sequence @@ e, Sequence @@ (l + g), m], {g, Tuples[{0, 1}, 3]}];
integral[poly_, l_, m_] := Total[(#[[2]] anchored[#[[1]], l, m]) & /@ CoefficientRules[Expand[poly], {t1, t2, t3}]];
legendre[k_, l_] := Times @@ MapThread[If[#1 < 0, 0, LegendreP[#1, 2 (#2 - #3) - 1]] &, {k, {t1, t2, t3}, l}];
r2 = t1^2 + t2^2 + t3^2;
relation[k_, l_, m_] := With[{others = legendre[ReplacePart[k, 1 -> 0], l], p = 2 (t1 - l[[1]]) - 1},
   {(2 k[[1]] + 1) integral[legendre[k, l] r2, l, m],
    -(m + 2)/2 integral[(LegendreP[k[[1]] + 1, p] - LegendreP[k[[1]] - 1, p]) t1 others, l, m]}];
corners = {{1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {2, 0, 1}};
check[9, "the boundary-value relation of the Legendre moments", Max[Table[gap @@ relation[k, l, m],
    {k, {{1, 0, 0}, {2, 1, 0}, {3, 1, 2}}}, {l, corners}, {m, {-3, -1, 1}}]], 10^-30];
check[9, "Legendre moments against quadrature", Max[Table[gap[integral[legendre[k, l], l, m],
     weights . (legendre[k, l] r2^(m/2) /. Thread[{t1, t2, t3} -> l + nodes])],
    {k, {{1, 0, 0}, {2, 1, 0}, {3, 1, 2}}}, {l, corners[[2 ;;]]}, {m, {-1, 1}}]], 10^-20];

(* A piece at the singular point: three Duffy pyramids, the radial integral exact.  The test polynomial vanishes at the
   vertex as the weights do. *)
duffy = (t1 + t2 t3) (1 + t2) t1 t3;
pyramid[m_] := Sum[Module[{on = Expand[duffy /. Thread[{t1, t2, t3} -> rho Insert[{v1, v2}, 1, k]]]},
     Total[(#[[2]] face[#[[1, 2]], #[[1, 3]], 1, 1, 1, m]/(#[[1, 1]] + m + 3)) & /@ CoefficientRules[on, {rho, v1, v2}]]], {k, 3}];
direct[m_] := Total[(#[[2]] gaussian[Sequence @@ #[[1]], 1, 1, 1, m]) & /@ CoefficientRules[Expand[duffy], {t1, t2, t3}]];
check[9, "pyramids about the singular corner, against quadrature", worst[Table[{pyramid[m], direct[m]}, {m, {-3, -1}}]], 10^-20];

(* ============================================================================
   10. Cells that do not touch

   The kernel is smooth over both cells, so the Gauss rule of part 7 needs no pyramids.  The closed form of
   part 6 holds here too.
   ============================================================================ *)

farCases = {{zero, zero, -1, zero}, {zero, unit[1], 1, {2, 1, 0}}, {unit[1], unit[2], -1, {1, 1, 0}}, {unit[3], {1, 0, 1}, 1, {2, 0, 2}}, {zero, zero, 3, {1, 0, 1}}};
check[10, "offsets (2,0,1) and (2,2,1): closed form against a Gauss rule", Max[Table[
    gap[moment @@ Append[k, off], byQuadrature @@ Append[k, off]], {k, farCases}, {off, {{2, 0, 1}, {2, 2, 1}}}]], 10^-20];

(* ============================================================================
   Summary
   ============================================================================ *)

passed = Count[results, r_ /; r["pass"]];
Export[FileNameJoin[{base, "CubeIntegrals_Tests.json"}], <|"passed" -> passed, "tests" -> Length[results], "checks" -> results,
    "scale_derivatives" -> (<|"monomial" -> #[[1]], "size_recurrences" -> #[[2]], "size_derivative" -> #[[3]],
         "error_recurrences" -> #[[7]], "error_derivative" -> #[[8]]|> & /@ scaleTable),
    "largest_term_over_sum" -> apart,
    "static_channels" -> Map[ToString[CForm[N[#, 30]]] &, static, {2}],
    "test_exponents" -> tests, "source_exponents" -> sources, "moments" -> exported|>, "RawJSON"];
Print[passed, " of ", Length[results], " tests pass, in ", Round[AbsoluteTime[] - started], " s"];
If[passed < Length[results], Exit[1]];
