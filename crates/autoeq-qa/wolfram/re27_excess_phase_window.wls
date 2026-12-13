(* autoeq-qa case autoeq-qa.re27-excess-phase-window.v1 (catalogue family RA05).
   Independent reference for zero-excess-phase FIR correction proposal when
   max_added_latency_ms * fs / 1000 > max_taps (e.g., 10 ms = 480 samples at
   48 kHz with max_taps = 256).
   The design delay must be clamped inside the FIR window (<= taps - taps/2 = 128),
   yielding a causal unit impulse at index 128:
     fir[128] = 1, fir[k != 128] = 0,
     |H(f)| = 1 (0.0 dB deviation at every valid bin),
     added_latency_ms = 128 * 1000 / 48000 = 2.666666666666667 ms. *)

Off[General::munfl];

fs = 48000.;
maxTaps = 256;
maxLatencyMs = 10.;
nFreqs = 64;
freqs = N[10^Range[Log10[40.], Log10[18000.], (Log10[18000.] - Log10[40.])/(nFreqs - 1)], 16];

expectedDelaySamples = Floor[maxTaps/2];
expectedLatencyMs = N[expectedDelaySamples * 1000. / fs, 16];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.re27-excess-phase-window.v1",
  "family" -> "RA05",
  "sample_rate_hz" -> fs,
  "units" -> "Hz, ms, dB, samples",
  "max_taps" -> maxTaps,
  "max_added_latency_ms" -> maxLatencyMs,
  "freqs_hz" -> freqs,
  "expected_delay_samples" -> expectedDelaySamples,
  "expected_added_latency_ms" -> expectedLatencyMs,
  "expected_max_mag_dev_db" -> 0.,
  "expected_peak_amplitude" -> 1.
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
