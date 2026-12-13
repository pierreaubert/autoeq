(* autoeq-qa case autoeq-qa.m07-bayesian-transition.v1 (catalogue family M01).
   Independent evaluation of continuous Schroeder-boundary Pass-2 Bayesian
   weights in bayesian_room_residual:
     f <= 0.8 fs:  w(f) = 1
     0.8 fs < f < 1.4 fs: linear ramp from 1 to w_upper(f)
     f >= 1.4 fs:  w_upper(f) = Clamp[rho(f)^3 * di_precision(f), 0, 0.65]
   where di_precision(f) = 1 / (1 + 0.15 * Max[SP_DI(f), 0]).
   Continuity requires Lim_{f -> (1.4 fs)^-} w(f) == w(1.4 fs). *)

Off[General::munfl];

fs = 250.;
freqs = {50., 100., 200., 275., 349.999, 350., 500., 1000., 2000., 4000.};

(* Case 1: Omnidirectional flat speaker (ON = LW = ER = SP = 80 dB)
   => rho = 1, SP_DI = 0, di_precision = 1, w_upper = 0.65 *)
evalWeight[f_, rho_, spDi_] := Module[{diPrec, upperW, alpha},
  diPrec = N[1./(1. + 0.15*Max[spDi, 0.]), 16];
  upperW = N[Min[Max[rho^3 * diPrec, 0.], 0.65], 16];
  Which[
    f <= fs*0.8, 1.,
    f < fs*1.4,
      alpha = Min[Max[(f - fs*0.8)/(fs*0.6), 0.], 1.];
      N[(1. - alpha) + alpha*upperW, 16],
    True, upperW
  ]
];

omniWeights = (evalWeight[#, 1., 0.] & /@ freqs);

(* Case 2: Constant-beaming speaker (ON = 84 dB, LW = 80 dB, ER = 77 dB, SP = 74 dB)
   Because ON-LW and SP-LW are constant (zero residual around log-linear trend),
   rho = 1 everywhere, while ANSI/CTA-2034-A SP_DI = LW - SP = 6 dB
   => di_precision = 1/(1 + 0.15*6) = 1/1.9 = 0.5263157894736842,
   w_upper = 1/1.9 <= 0.65. *)
beamWeights = (evalWeight[#, 1., 6.] & /@ freqs);

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.m07-bayesian-transition.v1",
  "family" -> "M01",
  "units" -> "Hz, dB, dimensionless weights",
  "schroeder_hz" -> fs,
  "freqs_hz" -> freqs,
  "omni_weights" -> omniWeights,
  "beam_sp_di_db" -> 6.,
  "beam_weights" -> beamWeights
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
