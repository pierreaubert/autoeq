(* autoeq-qa case autoeq-qa.c09-evidence-quality.v1 (catalogue family C07).
   Independent verification of:
   (a) Repeat-evidence uncertainty combination preserving common calibration bias:
         sigma_ind^2 = Mean[Max[s_i^2 - c^2, 0]]
         sigma_comb  = Sqrt[c^2 + sigma_ind^2 / N]
       and symmetry/rejection whenever repeats disagree on common_bias
       (including None vs Some(c) in either order).
   (b) Multi-seat spatial standard deviation:
         sigma_spatial(f) = Sqrt[Mean[(y_m(f) - Mean[y(f)])^2]]
       exceeding 6.0 dB across high-confidence seats (coherence 0.95, SNR 30+ dB). *)

Off[General::munfl];

(* (a) Matched common bias combination *)
spreads = {1.0, 1.2, 0.8};
commonBias = 0.6;
nRep = Length[spreads];
indVar = N[Mean[(Max[#^2 - commonBias^2, 0.] & /@ spreads)], 16];
combSpread = N[Sqrt[commonBias^2 + indVar/nRep], 16];

(* (b) Two high-confidence seats with broadband 20 dB offset -> std dev = 10 dB > 6 dB *)
qFreqs = {100., 1000., 10000.};
seat1 = {70., 70., 70.};
seat2 = {90., 90., 90.};
spatialStd = Table[
  Module[{vals = {seat1[[i]], seat2[[i]]}, mu},
    mu = Mean[vals];
    N[Sqrt[Mean[(vals - mu)^2]], 16]
  ],
  {i, Length[qFreqs]}
];
maxSpatialStd = Max[spatialStd];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.c09-evidence-quality.v1",
  "family" -> "C07",
  "units" -> "Hz, dB",
  "repeat_spreads_db" -> spreads,
  "common_bias_db" -> commonBias,
  "combined_spread_db" -> combSpread,
  "quality_freqs_hz" -> qFreqs,
  "seat1_spl_db" -> seat1,
  "seat2_spl_db" -> seat2,
  "spatial_std_db" -> spatialStd,
  "max_spatial_std_db" -> maxSpatialStd
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
