(* autoeq-qa case autoeq-qa.re25-delay-ledger-advance.v1 (catalogue family RE11).
   Independent causal delay-ledger conservation law:
   Given per-channel delays d_i >= 0 and common_latency_s L, advancing
   channel j by Delta > d_j sets:
     r = Delta - d_j
     d'_j = 0
     d'_i = d_i + r   for all i != j
     L' = L + r
   so that every pairwise physical relative delay shifts by exactly -Delta:
     (L' + d'_j) - (L' + d'_i) == (L + d_j) - (L + d_i) - Delta
   while all delays remain strictly nonnegative. *)

Off[General::munfl];

initMainL = 0.0;
initMainR = 0.001;
initSub = 0.002;
initCommon = 0.0;
advanceSub = 0.005;

addedCommon = N[advanceSub - initSub, 16];
outSub = 0.0;
outMainL = N[initMainL + addedCommon, 16];
outMainR = N[initMainR + addedCommon, 16];
outCommon = N[initCommon + addedCommon, 16];

(* Verify relative timing conservation *)
relSubMainL = N[(outSub - outMainL) - ((initSub - initMainL) - advanceSub), 16];
relSubMainR = N[(outSub - outMainR) - ((initSub - initMainR) - advanceSub), 16];
relMainLMainR = N[(outMainL - outMainR) - (initMainL - initMainR), 16];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.re25-delay-ledger-advance.v1",
  "family" -> "RE11",
  "sample_rate_hz" -> 48000.,
  "units" -> "seconds",
  "init_delays_s" -> {initMainL, initMainR, initSub},
  "advance_sub_s" -> advanceSub,
  "expected_delays_s" -> {outMainL, outMainR, outSub},
  "expected_common_latency_s" -> outCommon,
  "expected_added_common_s" -> addedCommon,
  "conservation_errors_s" -> {relSubMainL, relSubMainR, relMainLMainR}
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
