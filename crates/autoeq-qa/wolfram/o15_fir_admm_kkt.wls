(* autoeq-qa case autoeq-qa.o15-fir-admm-kkt.v1 (catalogue family O07).
   Independent exact solution of the unconstrained/regularized FIR least-squares
   problem minimized by solve_fir_admm:
     min_{h in R^L} Sum_{k=0}^{N-1} w_k |(F h)_k - d_k|^2 + mu ||h||_2^2
   via exact normal equations Re[F_L^H W F_L + mu I] h = Re[F_L^H W d]
   solved by LinearSolve (completely independent of ADMM iterations or rho).
   Covers:
   (a) L=1, N=4, non-uniform weights w={100,1,100,1}, d={0,1,0,1}, mu=0
       -> exact optimum h* = {1/101} (proves tail dual u[L..N] is mandatory).
   (b) L=1, N=4, uniform weights w={1,1,1,1}, d={1,1,1,1}, mu=1
       -> exact optimum h* = {4/5} (proves 1/N Parseval factor on energy_reg).
   (c) L=4, N=16, non-uniform weights + complex target + mu=0.5. *)

Off[General::munfl];

solveFirLs[nFft_, numTaps_, targetHalf_, wHalf_, mu_] := Module[
  {dFull, wFull, fMat, aMat, rhs, k},
  dFull = Table[
    Which[
      k <= nFft/2, targetHalf[[k + 1]],
      True, Conjugate[targetHalf[[nFft - k + 1]]]
    ],
    {k, 0, nFft - 1}
  ];
  wFull = Table[
    Which[
      k <= nFft/2, wHalf[[k + 1]],
      True, wHalf[[nFft - k + 1]]
    ],
    {k, 0, nFft - 1}
  ];
  fMat = Table[Exp[-I 2 Pi k n / nFft], {k, 0, nFft - 1}, {n, 0, numTaps - 1}];
  aMat = Re[ConjugateTranspose[fMat] . DiagonalMatrix[wFull] . fMat] + mu * IdentityMatrix[numTaps];
  rhs = Re[ConjugateTranspose[fMat] . (wFull * dFull)];
  N[LinearSolve[aMat, rhs], 16]
];

(* Case A: non-uniform weights, mu = 0 *)
hA = solveFirLs[4, 1, {0, 1, 0}, {100, 1, 100}, 0];

(* Case B: uniform weights, mu = 1 (Parseval scaling check) *)
hB = solveFirLs[4, 1, {1, 1, 1}, {1, 1, 1}, 1];

(* Case C: multi-tap L=4, N=16 with complex phase ramp, non-uniform weights, mu=0.5 *)
nC = 16;
lC = 4;
wC = {10, 8, 6, 4, 2, 1, 1, 1, 5};
dC = Table[
  If[k == 0 || k == nC/2,
    N[1.0 - 0.1*k/8, 16],
    N[(1.0 + 0.2*Cos[2 Pi k/nC]) * Exp[-I 2 Pi k * 1.5 / nC], 16]
  ],
  {k, 0, nC/2}
];
hC = solveFirLs[nC, lC, dC, wC, 1/2];
cPair[z_] := {N[Re[z], 16], N[Im[z], 16]};

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.o15-fir-admm-kkt.v1",
  "family" -> "O07",
  "units" -> "linear FIR taps",
  "case_a_n_fft" -> 4,
  "case_a_num_taps" -> 1,
  "case_a_target_re_im" -> (cPair /@ {0, 1, 0}),
  "case_a_weights" -> {100., 1., 100.},
  "case_a_mu" -> 0.,
  "case_a_h_opt" -> hA,
  "case_b_n_fft" -> 4,
  "case_b_num_taps" -> 1,
  "case_b_target_re_im" -> (cPair /@ {1, 1, 1}),
  "case_b_weights" -> {1., 1., 1.},
  "case_b_mu" -> 1.,
  "case_b_h_opt" -> hB,
  "case_c_n_fft" -> nC,
  "case_c_num_taps" -> lC,
  "case_c_target_re_im" -> (cPair /@ dC),
  "case_c_weights" -> N[wC, 16],
  "case_c_mu" -> 0.5,
  "case_c_h_opt" -> hC
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
