#!/usr/bin/env wolframscript
(* ============================================================================
   ContinuumLimit_ErrorSequences.wl  --  the errors of the uniform layer on every grid and at every
   frequency for which a paper quotes an order of convergence, written in full precision.

   The orders themselves are not computed here.  scripts/compute_convergence_orders.py computes them from
   the file this script writes, Mathematica/ContinuumLimit_error_sequences.json, by the registry
   scripts/convergence_orders.yml.  This script only solves and stores:

     chain    notebook 5 (ContinuumLimit_Chain.wl): the chain of the full 9x9 system against the exact
              layer, with the package T-matrix and with the collocation, omega = 60, 300, 600 rad/s,
              on the grids of ContinuumLimit_chain.json;
     layer    notebooks 7 and 14 (ContinuumLimit_FourthOrder.wl, ContinuumLimit_SecondMoment.wl): the
              one-dimensional scheme, reflection and transmission, in 40-digit arithmetic:
                C   collocation,              n = 1 .. 32, three frequencies
                G0  mean-only voxel,          n = 1 .. 32, three frequencies
                G1  first-moment voxel,       n = 1 .. 32, three frequencies
                G2  second-moment voxel,      n = 1 .. 8,  three frequencies
                G3  third-moment voxel,       n = 1 .. 8,  omega = 300 (its errors reach 1e-22)

   The solvers are the notebooks' own: their definitions are read from their source, not copied.
   Run:  wolframscript -file Mathematica/ContinuumLimit_ErrorSequences.wl
   ============================================================================ *)

base = DirectoryName[$InputFileName];
prefix[file_, stop_] := Module[{txt = Import[base <> file, "Text"]},
   StringTake[txt, StringPosition[txt, stop][[1, 1]] - 1]];
key[om_] := "w" <> ToString[om];

(* ---- the chain of notebook 5: its definitions and its table of errors, up to where it takes orders ---- *)
ToExpression[prefix["ContinuumLimit_Chain.wl", "orderOf[col_, om_] :="], InputForm];
chain = Association[Table[Module[{rows = Association[results][om]},
     key[om] -> <|"n" -> rows[[All, 1]], "package_T" -> N[rows[[All, 3]], 16], "collocation" -> N[rows[[All, 4]], 16]|>],
    {om, omegas}]];
Print["chain done: omega = ", omegas, ", n = ", ladder];

(* ---- the one-dimensional scheme of notebooks 7 and 14, up to where notebook 14 changes the contrast ---- *)
ToExpression[prefix["ContinuumLimit_SecondMoment.wl", "{dLam0, dMu0, dRho0} = {dLam, dMu, dRho};"], InputForm];
freqs = {60, 300, 600};
long = {1, 2, 4, 8, 16, 32};
short = {1, 2, 4, 8};
sequence[solve_, om_, grids_] := Module[{exO = N[exactScat[om], 40], e},
   e = Table[Abs[(solve[om, n] - exO)/exO], {n, grids}];
   <|"n" -> grids, "R" -> N[e[[All, 1]], 16], "T" -> N[e[[All, 2]], 16]|>];
layer = <|
   "C" -> Association[Table[key[om] -> sequence[solveLayer[#1, #2, 1, "C"] &, om, long], {om, freqs}]],
   "G0" -> Association[Table[key[om] -> sequence[solveLayerP[#1, #2, 1] &, om, long], {om, freqs}]],
   "G1" -> Association[Table[key[om] -> sequence[solveLayerP[#1, #2, 2] &, om, long], {om, freqs}]],
   "G2" -> Association[Table[key[om] -> sequence[solveLayerP[#1, #2, 3] &, om, short], {om, freqs}]],
   "G3" -> Association[Table[key[om] -> sequence[solveLayerP[#1, #2, 4] &, om, short], {om, {300}}]]|>;
Print["layer done"];

Export[base <> "ContinuumLimit_error_sequences.json", <|"chain" -> chain, "layer" -> layer|>, "RawJSON"];
Print["wrote ContinuumLimit_error_sequences.json;  G1 reflection at omega = 300, n = 32: ", layer["G1", "w300", "R"][[-1]],
  ";  chain collocation at omega = 300, n = 16: ", chain["w300", "collocation"][[-1]]];
