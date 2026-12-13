(* autoeq-qa case autoeq-qa.ex04-mimo-passthrough-and-sub-gain.v1 (catalogue family EX02).
   Independent verification of:
   (a) 3-channel MIMO active-damping transfer matrix Y(z) = W(z) X(z) for
       channels {FL, FR, LFE} with explicit routes:
         FL -> FL  : h00 = {1.0, 0.0}
         FL -> FR  : h10 = {0.0, -0.25}
         FL -> LFE : h20 = {0.0, -0.35}
         FR -> FR  : h11 = {1.0, 0.0}
       Because LFE has no explicit diagonal self-route (LFE -> LFE), the
       exporter MUST supply a unity passthrough W[LFE, LFE](z) = 1.0 even
       though LFE receives cross-channel route FL -> LFE.
       Under unit LFE excitation X = {0, 0, 1}, Y = {0, 0, 1} (0.0 dB).
       Under unit FL + LFE excitation at DC (z = 1), Y_LFE = 1.0 + (-0.35) = 0.65.
   (b) Routed home-cinema subwoofer training-branch net gain identity:
       When sub pre-EQ level is L_pre = 80 dB, crossover optimization selects
       sub_gain_raw = +6 dB, final sub_gain_post = +6 dB, and route gain is
       g_route = +6 dB, the common sub branch before route application has
       adjustment g_post - g_route = 0 dB (NOT g_post - g_raw - g_route = -6 dB),
       so after route gain +g_route the delivered bass branch is L_pre + g_post = 86 dB. *)

Off[General::munfl];

fs = 48000.;
probeFreqs = {50., 100., 150.};
h00 = {1., 0.};
h10 = {0., -0.25};
h20 = {0., -0.35};
h11 = {1., 0.};
h22 = {1., 0.}; (* required unity passthrough LFE -> LFE *)

firEval[h_, f_] := Module[{w = N[2 Pi f/fs, 16]},
  Sum[h[[k]] * Exp[-I w (k - 1)], {k, 1, Length[h]}]
];
cPair[z_] := {N[Re[z], 16], N[Im[z], 16]};

(* Transfer matrix W(f) * X_LFE where X_LFE = {0, 0, 1} *)
yLfeOnly = Table[
  {cPair[0], cPair[0], cPair[firEval[h22, f]]},
  {f, probeFreqs}
];

(* Transfer matrix W(f) * X_FL_plus_LFE where X = {1, 0, 1} *)
yFlPlusLfe = Table[
  {cPair[firEval[h00, f]], cPair[firEval[h10, f]], cPair[firEval[h20, f] + firEval[h22, f]]},
  {f, probeFreqs}
];

(* Sub training branch gain identity *)
lPre = 80.;
gRaw = 6.;
gPost = 6.;
gRoute = 6.;
expectedAdjustDb = N[gPost - gRoute, 16];
expectedNetSubDb = N[lPre + expectedAdjustDb + gRoute, 16];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.ex04-mimo-passthrough-and-sub-gain.v1",
  "family" -> "EX02",
  "sample_rate_hz" -> fs,
  "units" -> "Hz, complex pressure, dB",
  "probe_freqs_hz" -> probeFreqs,
  "y_lfe_only_re_im" -> yLfeOnly,
  "y_fl_plus_lfe_re_im" -> yFlPlusLfe,
  "l_pre_db" -> lPre,
  "g_raw_db" -> gRaw,
  "g_post_db" -> gPost,
  "g_route_db" -> gRoute,
  "expected_adjust_db" -> expectedAdjustDb,
  "expected_net_sub_db" -> expectedNetSubDb
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
