(* autoeq-qa case autoeq-qa.m06-cea2034-di-lfx.v1 (catalogue family M01).
   Independent ANSI/CTA-2034-A Directivity Index definitions:
     ER_DI(f) = LW(f) - ER(f)
     SP_DI(f) = LW(f) - SP(f)
   (strictly relative to Listening Window, NOT On-Axis)
   and smooth survival-integral LFX on a standard ISO 1/3-octave grid
   whose bins step 250 Hz -> 315 Hz (bracketing 300 Hz without a 300 Hz bin):
     LFX_hat = Log10[300] - Int_{Log10[20]}^{Log10[300]}
       Exp[Int_{xi}^{Log10[300]} 48 Log[sigma((SP(10^u) - LW_ref)/0.75)] du] dxi *)

Off[General::munfl];

(* --- (a) ANSI/CTA-2034-A ER_DI and SP_DI with ON != LW --- *)
diFreqs = {100., 500., 1000., 4000., 10000.};
onAxis = {80., 81.5, 82., 84., 85.};
lw = {80., 80., 80., 79.5, 79.};
er = {79., 78., 77., 75.5, 74.};
sp = {78., 76.5, 75., 73., 71.};
erDi = N[lw - er, 16];
spDi = N[lw - sp, 16];

(* --- (b) Smooth LFX on ISO 1/3-octave grid spanning 20 Hz .. 10 kHz --- *)
isoFreqs = {20., 25., 31.5, 40., 50., 63., 80., 100., 125., 160., 200., 250.,
            315., 400., 500., 630., 800., 1000., 1250., 1600., 2000., 2500.,
            3150., 4000., 5000., 6300., 8000., 10000.};
lwIso = ConstantArray[80., Length[isoFreqs]];
(* High-headroom flat SP (100 dB vs LW_ref = 74 dB): survival == 1 everywhere -> LFX == Log10[20] *)
spHigh = ConstantArray[100., Length[isoFreqs]];
(* Flat SP == LW == 80 dB (6 dB above LW_ref = 74 dB) *)
spFlat = ConstantArray[80., Length[isoFreqs]];
(* Rolled-off bass: -24 dB/oct below 60 Hz, 80 dB above *)
spRoll = (If[# >= 60., 80., N[80. + 24.*Log[2, #/60.], 16]] & /@ isoFreqs);

lfxSmoothRef[freqs_, lwVals_, spVals_] := Module[
  {lwIdx, lwRef, xs, xLo, xHi, steps = 128, dx, scaleDb = 0.75, rate = 48.,
   interpSp, logSurv = 0., integral = 0., k, xMid, spVal, z, sig},
  lwIdx = Flatten[Position[freqs, f_ /; f >= 300. && f <= 10000.]];
  lwRef = Mean[lwVals[[lwIdx]]] - 6.;
  xs = N[Log10 /@ freqs, 16];
  xLo = Max[xs[[1]], N[Log10[20.], 16]];
  xHi = Min[xs[[-1]], N[Log10[300.], 16]];
  dx = (xHi - xLo)/steps;
  interpSp[x_] := Module[{pos},
    If[x <= xs[[1]], Return[spVals[[1]]]];
    If[x >= xs[[-1]], Return[spVals[[-1]]]];
    pos = First[Flatten[Position[xs, v_ /; v >= x]]];
    If[pos == 1, Return[spVals[[1]]]];
    Module[{x0 = xs[[pos - 1]], x1 = xs[[pos]], t},
      t = (x - x0)/(x1 - x0);
      spVals[[pos - 1]]*(1. - t) + spVals[[pos]]*t
    ]
  ];
  For[k = steps - 1, k >= 0, k--,
    xMid = xLo + (k + 0.5)*dx;
    spVal = interpSp[xMid];
    z = Min[Max[(spVal - lwRef)/scaleDb, -40.], 40.];
    sig = 1./(1. + Exp[-z]);
    logSurv += Log[Max[sig, 10^-15]]*(rate*dx);
    integral += Exp[logSurv]*dx;
  ];
  N[Min[Max[Log10[300.] - integral, xLo], Log10[300.]], 16]
];

lfxHigh = lfxSmoothRef[isoFreqs, lwIso, spHigh];
lfxFlat = lfxSmoothRef[isoFreqs, lwIso, spFlat];
lfxRoll = lfxSmoothRef[isoFreqs, lwIso, spRoll];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.m06-cea2034-di-lfx.v1",
  "family" -> "M01",
  "units" -> "Hz, dB, log10(Hz)",
  "di_freqs_hz" -> diFreqs,
  "on_axis_db" -> onAxis,
  "lw_db" -> lw,
  "er_db" -> er,
  "sp_db" -> sp,
  "er_di_db" -> erDi,
  "sp_di_db" -> spDi,
  "iso_freqs_hz" -> isoFreqs,
  "iso_lw_db" -> lwIso,
  "iso_sp_high_db" -> spHigh,
  "iso_sp_flat_db" -> spFlat,
  "iso_sp_roll_db" -> spRoll,
  "lfx_high_log10" -> lfxHigh,
  "lfx_flat_log10" -> lfxFlat,
  "lfx_roll_log10" -> lfxRoll
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
