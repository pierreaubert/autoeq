(* autoeq-qa case autoeq-qa.m05-clock-warp-rms.v1 (catalogue family M03).
   Independent evaluation of:
   (a) Affine clock-correction pull resampling under device stamp model
       t_obs = t_ref * (1 + drift) + offset, where a true signal x_true(t)
       is recorded at device indices k with x_obs[k] = x_true((k/fs - offset)/(1+drift)).
       Reconstructing x_true(i/fs) requires evaluating x_obs at forward
       position pos = (i/fs * (1 + drift) + offset) * fs with linear
       interpolation (clamped to buffer endpoints).
   (b) Degenerate-variance (coincident reference times) clock marker fit
       RMS residual Sqrt[Mean[r_i^2]] when observed timestamps disagree. *)

Off[General::munfl];

fs = 1000.;
nSamples = 21;
offsetS = 0.002;
ratePpm = 10000.;
drift = ratePpm * 10^-6;

(* Markers satisfying t_obs = t_ref*(1 + drift) + offset *)
mRef = {0., 0.010, 0.020};
mObs = (N[#*(1. + drift) + offsetS, 16] & /@ mRef);

(* Recorded linear ramp x_true(t) = 1000*t sampled at device timestamps k/fs:
   x_obs[k] = x_true((k/fs - offset)/(1 + drift)) = (k - offset*fs)/(1 + drift) *)
rampObs = Table[N[(k - offsetS*fs)/(1. + drift), 16], {k, 0, nSamples - 1}];

pullLinear[buf_, pos_] := Module[{n = Length[buf], lo, frac},
  If[pos <= 0., Return[buf[[1]]]];
  If[pos >= n - 1, Return[buf[[n]]]];
  lo = Floor[pos];
  frac = pos - lo;
  N[buf[[lo + 1]]*(1. - frac) + buf[[lo + 2]]*frac, 16]
];

rampCorrected = Table[
  Module[{tRef = N[i/fs, 16], tObs, pos},
    tObs = tRef*(1. + drift) + offsetS;
    pos = tObs*fs;
    pullLinear[rampObs, pos]
  ],
  {i, 0, nSamples - 1}
];

(* Pure offset case (rate_ppm = 0, offset = +0.002 s): x_obs[k] = k - 2 *)
offObs = Table[N[k - 2., 16], {k, 0, nSamples - 1}];
offCorrected = Table[
  pullLinear[offObs, N[i + 2., 16]],
  {i, 0, nSamples - 1}
];

(* Coincident reference-time markers (var == 0) with non-zero residuals *)
coincRef = {1., 1., 1.};
coincObs = {1.01, 1.02, 1.03};
coincOffset = N[Mean[coincObs] - Mean[coincRef], 16];
coincRes = Table[N[coincObs[[i]] - (coincRef[[i]] + coincOffset), 16], {i, Length[coincRef]}];
coincRms = N[Sqrt[Mean[#^2 & /@ coincRes]], 16];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.m05-clock-warp-rms.v1",
  "family" -> "M03",
  "sample_rate_hz" -> fs,
  "units" -> "seconds, ppm, dimensionless linear samples",
  "offset_s" -> offsetS,
  "rate_ppm" -> ratePpm,
  "markers_ref_s" -> mRef,
  "markers_obs_s" -> mObs,
  "ramp_obs" -> rampObs,
  "ramp_corrected" -> rampCorrected,
  "offset_only_obs" -> offObs,
  "offset_only_corrected" -> offCorrected,
  "coinc_ref_s" -> coincRef,
  "coinc_obs_s" -> coincObs,
  "coinc_offset_s" -> coincOffset,
  "coinc_residuals_s" -> coincRes,
  "coinc_rms_residual_s" -> coincRms
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
