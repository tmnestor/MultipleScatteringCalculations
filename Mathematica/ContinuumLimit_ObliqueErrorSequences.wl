#!/usr/bin/env wolframscript
(* ============================================================================
   ContinuumLimit_ObliqueErrorSequences.wl  --  the errors of the uniform layer at oblique incidence and for an
   incident S wave, on every grid, in full machine precision.

   The orders themselves are not computed here.  scripts/compute_convergence_orders.py computes them from
   the file this script writes, Mathematica/ContinuumLimit_oblique_error_sequences.json.  This script only
   solves and stores.  It reproduces, call for call, the solvers of the notebooks named below:

     normalS      notebook 12 part 1 (ContinuumLimit_IncidentS.wl): notebook 7 with the S-wave substitution,
                  normal incidence, omega = 300, n = 1, 2, 4, 8, 16, collocation C, mean-only G0, first
                  moment G1; reflection R and transmission T;
     incidentP    notebook 9 (ContinuumLimit_Oblique.wl): P incident at 20 and 40 degrees, omega = 300,
                  n = 1, 2, 4, 8, lattice sum |p|, |q| <= 8; R_PP and R_PS, G0 and G1;
     incidentSV   notebook 12 part 2: SV incident at 20 and 30 degrees, R_SS and R_SP, G0 and G1;
     incidentSH   notebook 12 part 2: SH incident at 20 and 40 degrees, R_SH, G0 and G1.

   Layout: <|group -> <|angle -> <|scheme -> <|observable -> <|"n" -> grids, "error" -> relative errors|>|>|>|>|>
   (normalS has no angle level: scheme -> <|"n", "R", "T"|>).  The definitions are read from the notebooks'
   source, not copied; the notebooks are not modified.
   Run:  wolframscript -file Mathematica/ContinuumLimit_ObliqueErrorSequences.wl
   ============================================================================ *)

base = DirectoryName[$InputFileName];
t0 = AbsoluteTime[];
stamp[] := ToString[Round[AbsoluteTime[] - t0]] <> " s";

(* ---- normal incidence, S wave: notebook 12's substitution into notebook 7's definitions ---- *)
nb7 = Import[base <> "ContinuumLimit_FourthOrder.wl", "Text"];
nb7 = StringTake[nb7, StringPosition[nb7, "Print[\"==== ContinuumLimit_FourthOrder ::"][[1, 1]] - 1];
If[! StringContainsQ[nb7, "dM = dLam + 2 dMu;\n"], Print["ABORT: notebook 7's parameter line has changed"]; Exit[1]];
nb7 = StringReplace[nb7, "dM = dLam + 2 dMu;\n" -> "dM = dMu; mP = mu; al = be;   (* the S-wave substitution *)\n"];
ToExpression[nb7, InputForm];
om = 300;
exN = N[exactScat[om], 40];
ladderN = {1, 2, 4, 8, 16};
normalS = Association[Table[sc -> Module[{e},
      e = Table[Abs[(solveLayer[om, n, If[sc == "G1", 2, 1], If[sc == "C", "C", "G"]] - exN)/exN], {n, ladderN}];
      <|"n" -> ladderN, "R" -> N[e[[All, 1]]], "T" -> N[e[[All, 2]]]|>],
     {sc, {"C", "G0", "G1"}}]];
Print["normalS done (", stamp[], ")"];

(* ---- notebook 9's definitions, up to its lattice-sum line; notebook 12's incident-wave solver ---- *)
Clear[al, mP, dM, om];
nb9 = Import[base <> "ContinuumLimit_Oblique.wl", "Text"];
ToExpression[StringTake[nb9, StringPosition[nb9, "pMax = 8;"][[1, 1]] - 1], InputForm];
nb12 = Import[base <> "ContinuumLimit_IncidentS.wl", "Text"];
ToExpression[StringTake[nb12, {StringPosition[nb12, "(* the incident wave generalised"][[1, 1]],
    StringPosition[nb12, "pMax = 8;\n(* [3]"][[1, 1]] - 1}], InputForm];
pMax = 8;
ladder = {1, 2, 4, 8};
om0 = 300;
bases = <|"G0" -> {1}, "G1" -> {1, 2, 3}|>;

(* one angle, one incident wave: for each scheme the list of solutions on the ladder, then each observable's errors *)
sequences[kx_, inc_, exact_, obs_] := Association[Table[sc -> Module[{sols},
      sols = Table[Module[{r, tt}, tt = AbsoluteTiming[r = solveInc[om0, kx, n, bases[sc], pMax, inc]];
         Print["    ", inc, " ", sc, " n = ", n, ": ", Round[tt[[1]], 0.1], " s (", stamp[], ")"]; r], {n, ladder}];
      Association[Table[o[[1]] -> <|"n" -> ladder, "error" -> N[Table[relErr[o[[2]][s], o[[3]]], {s, sols}]]|>, {o, obs}]]],
     {sc, {"G0", "G1"}}]];

incidentP = Association[Table["deg" <> ToString[th] -> Module[{kx = N[om0/al Sin[th Degree], 20], ex},
      ex = exactRefl[om0, kx];
      sequences[kx, "P", ex, {{"RPP", #[[2]] &, ex[[1]]}, {"RPS", #[[1]] &, ex[[2]]}}]], {th, {20, 40}}]];
Print["incidentP done (", stamp[], ")"];

incidentSV = Association[Table["deg" <> ToString[th] -> Module[{kx = N[om0/be Sin[th Degree], 20], ex},
      ex = exactReflSV[om0, kx];
      sequences[kx, "SV", ex, {{"RSS", #[[1]] &, ex[[2]]}, {"RSP", #[[2]] &, ex[[1]]}}]], {th, {20, 30}}]];
Print["incidentSV done (", stamp[], ")"];

incidentSH = Association[Table["deg" <> ToString[th] -> Module[{kx = N[om0/be Sin[th Degree], 20], ex},
      ex = exactReflSH[om0, kx];
      sequences[kx, "SH", ex, {{"RSH", #[[1]] &, ex}}]], {th, {20, 40}}]];
Print["incidentSH done (", stamp[], ")"];

Export[base <> "ContinuumLimit_oblique_error_sequences.json",
  <|"normalS" -> normalS, "incidentP" -> incidentP, "incidentSV" -> incidentSV, "incidentSH" -> incidentSH|>, "RawJSON"];
Print["wrote ContinuumLimit_oblique_error_sequences.json (", stamp[], ")"];
