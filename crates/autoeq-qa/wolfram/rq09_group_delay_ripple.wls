(* autoeq-qa case autoeq-qa.rq09-group-delay-ripple.v1 (catalogue family RQ05).
   Independent group-delay ripple RMS evaluation:
   (a) Wrapped pure 1.0 ms delay crossing +/-180 deg on mismatched pre/post grids:
       phi(f) = Arg[Exp[-I 2 Pi f * 0.001]] (in degrees).
       True group delay is constant 1.0 ms -> exact ripple RMS = 0.0 ms.
   (b) Unwrapped pure 10.0 ms delay on mismatched pre/post grids:
       phi(f) = -360 * f * 0.010 (in degrees).
       True group delay is constant 10.0 ms -> exact ripple RMS = 0.0 ms.
   (c) 1st-order continuous allpass phase phi(f) = -2 ArcTan[f / 500] (plus
       0 ms bulk latency) evaluated on a shared dense grid: exact discrete
       group-delay ripple RMS around its mean. *)

Off[General::munfl];

(* --- (a) Wrapped pure 1.0 ms delay --- *)
preFreqA  = {400., 500., 600.};
postFreqA = {400., 480., 520., 600.};
wrapDeg[deg_] := Module[{r = Mod[deg + 180., 360.] - 180.},
  If[r == -180. && deg > 0., 180., r]
];
postPhaseA = (N[wrapDeg[-360. * # * 0.001], 16] & /@ postFreqA);

(* --- (b) Unwrapped pure 10.0 ms delay --- *)
preFreqB  = {100., 200., 300.};
postFreqB = {100., 300.};
postPhaseB = (N[-360. * # * 0.010, 16] & /@ postFreqB);

(* --- (c) Non-zero analytical 1st-order allpass ripple on [200, 1000] Hz --- *)
apFreqs = {200., 400., 600., 800., 1000.};
apPhaseDeg = (N[-2.*ArcTan[#/500.] * 180./Pi, 16] & /@ apFreqs);
apPhaseRad = (N[-2.*ArcTan[#/500.], 16] & /@ apFreqs);
apDelaysMs = Table[
  N[-(apPhaseRad[[i + 1]] - apPhaseRad[[i]]) / (2 Pi (apFreqs[[i + 1]] - apFreqs[[i]])) * 1000., 16],
  {i, Length[apFreqs] - 1}
];
apMean = Mean[apDelaysMs];
apRippleRms = N[Sqrt[Mean[(apDelaysMs - apMean)^2]], 16];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.rq09-group-delay-ripple.v1",
  "family" -> "RQ05",
  "units" -> "Hz, deg, ms",
  "case_a_pre_freqs_hz" -> preFreqA,
  "case_a_post_freqs_hz" -> postFreqA,
  "case_a_post_phase_deg" -> postPhaseA,
  "case_a_bulk_latency_ms" -> 1.,
  "case_a_expected_ripple_ms" -> 0.,
  "case_b_pre_freqs_hz" -> preFreqB,
  "case_b_post_freqs_hz" -> postFreqB,
  "case_b_post_phase_deg" -> postPhaseB,
  "case_b_bulk_latency_ms" -> 10.,
  "case_b_expected_ripple_ms" -> 0.,
  "case_c_freqs_hz" -> apFreqs,
  "case_c_phase_deg" -> apPhaseDeg,
  "case_c_expected_ripple_ms" -> apRippleRms
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
