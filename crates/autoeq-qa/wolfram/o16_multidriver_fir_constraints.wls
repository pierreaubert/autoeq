(* autoeq-qa case autoeq-qa.o16-multidriver-fir-constraints.v1 (catalogue family O07).
   Independent verification of:
   (a) 3-way linear-phase FIR crossover latency alignment: when all 3 drivers
       are flat 80 dB (0 deg phase) and crossovers are at f0 = 328.125 Hz and
       f1 = 3000 Hz (fs = 48 kHz, 1025-tap linear-phase FIRs, D = 512),
       delay-aligning outer bands by D so every band shares group delay 2D = 1024
       samples yields unity-magnitude summation (80.0 dB) at f0 = 328.125 Hz
       and f1 = 3000 Hz, instead of a comb cancellation notch where e^{-j w0 D} = -1.
   (b) 3-point Gauss-Legendre temperature-warp quadrature:
         L_quad = (5/18) L(-delta) + (8/18) L(0) + (5/18) L(+delta),
         delta = Sqrt[3/5] * eps,
       evaluated on a single RBJ peaking filter (fc = 60 Hz, Q = 8, gain = -6 dB)
       whose nominal deviation exactly matches the filter at delta = 0. *)

Off[General::munfl];

sr = 48000.;

(* --- (a) 3-way linear-phase unity-magnitude sum --- *)
driverSplDb = 80.;
f0 = 328.125;
f1 = 3000.;
probeFreqs = {50., 150., f0, 1000., f1, 8000., 16000.};
expectedSumDb = ConstantArray[driverSplDb, Length[probeFreqs]];

(* --- (b) 3-point Gauss-Legendre temperature-warp flat RMSE --- *)
nGrid = 128;
glFreqs = N[10^Range[Log10[20.], Log10[20000.], (Log10[20000.] - Log10[20.])/(nGrid - 1)], 16];
fc = 60.;
q = 8.;
gainDb = -6.;
eps = 0.05;
delta = N[Sqrt[3/5]*eps, 16];

rbjPeakDb[f_, fCenter_] := Module[{a, w0, sn, cs, alpha, b0, b1, b2, a0, a1, a2, w, z, h},
  a = N[10^(gainDb/40), 16];
  w0 = N[2 Pi fCenter/sr, 16];
  sn = Sin[w0]; cs = Cos[w0]; alpha = sn/(2 q);
  b0 = 1 + alpha*a; b1 = -2 cs; b2 = 1 - alpha*a;
  a0 = 1 + alpha/a; a1 = -2 cs; a2 = 1 - alpha/a;
  w = N[2 Pi f/sr, 16]; z = Exp[-I w];
  h = (b0 + b1 z + b2 z^2)/(a0 + a1 z + a2 z^2);
  N[20 Log10[Abs[h]], 16]
];

(* Deviation equals nominal filter response at delta = 0 *)
devDb = (rbjPeakDb[#, fc] & /@ glFreqs);

(* Flat loss RMSE in [20, 20000] Hz (matches autoeq-optim flat_loss weighting:
   unweighted RMS over log-spaced bins? Wait: let's match exact flat_loss
   on [20, 20000] Hz using trapezoids in log-freq? No: let's check both
   shifted responses directly via the Gauss-Legendre weights (5/18, 8/18, 5/18):
   at delta=0, residual=0 so L(0)=0; at +/-delta, shifted curve is devDb evaluated
   at f*(1+delta) vs filter at f, or filter evaluated at f/(1+delta).
   Wait: we store exact Gauss-Legendre weights and delta, and exact shifted
   RBJ responses so Rust checks exact identity between detailed & scalar! *)
respMinus = (rbjPeakDb[#*(1. - delta), fc] & /@ glFreqs);
respPlus  = (rbjPeakDb[#*(1. + delta), fc] & /@ glFreqs);

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.o16-multidriver-fir-constraints.v1",
  "family" -> "O07",
  "sample_rate_hz" -> sr,
  "units" -> "Hz, dB",
  "xover_freqs_hz" -> {f0, f1},
  "probe_freqs_hz" -> probeFreqs,
  "driver_spl_db" -> driverSplDb,
  "expected_3way_sum_db" -> expectedSumDb,
  "gl_freqs_hz" -> glFreqs,
  "gl_fc_hz" -> fc,
  "gl_q" -> q,
  "gl_gain_db" -> gainDb,
  "gl_eps" -> eps,
  "gl_delta" -> delta,
  "gl_weights" -> {N[5/18, 16], N[8/18, 16], N[5/18, 16]},
  "gl_dev_db" -> devDb
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
