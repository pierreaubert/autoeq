(* autoeq-qa case autoeq-qa.re26-fir-group-delay-exact.v1 (catalogue family RE06).
   Independent exact analytical FIR group delay:
     tau_g(omega) = Re[ (Sum_{n=0}^{N-1} n h[n] Exp[-I omega n]) /
                        (Sum_{n=0}^{N-1} h[n] Exp[-I omega n]) ] * 1000 / fs
   Free of 2 Pi phase-wrapping aliasing even for 8192- and 16384-tap FIRs.
   Evaluates:
   (a) 16384-tap pure delay at index 8192, fs = 48 kHz, f = 4000 Hz
       -> exact 8192/48 = 170.6666666666667 ms (wrapped FD returns 45.667 ms!).
   (b) 8192-tap pure delay at index 4096, fs = 48 kHz, f = 8000 Hz
       -> exact 4096/48 = 85.3333333333333 ms (wrapped FD returns 19.883 ms!).
   (c) Asymmetric 4-tap FIR h = {0.2, 0.5, 0.25, 0.05} at f = 1000 Hz, 4000 Hz, 10000 Hz. *)

Off[General::munfl];

fs = 48000.;

exactGdMs[coeffs_, f_] := Module[{w = N[2 Pi f/fs, 16], n = Length[coeffs], num, den},
  num = Sum[(k - 1)*coeffs[[k]]*Exp[-I w (k - 1)], {k, 1, n}];
  den = Sum[coeffs[[k]]*Exp[-I w (k - 1)], {k, 1, n}];
  N[Re[num/den]*1000./fs, 16]
];

gd16384 = N[8192.*1000./fs, 16];
gd8192  = N[4096.*1000./fs, 16];

asymCoeffs = {0.2, 0.5, 0.25, 0.05};
asymFreqs = {1000., 4000., 10000.};
asymGd = (exactGdMs[asymCoeffs, #] & /@ asymFreqs);

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.re26-fir-group-delay-exact.v1",
  "family" -> "RE06",
  "sample_rate_hz" -> fs,
  "units" -> "Hz, ms",
  "delay16384_idx" -> 8192,
  "delay16384_len" -> 16384,
  "delay16384_freq_hz" -> 4000.,
  "delay16384_ms" -> gd16384,
  "delay8192_idx" -> 4096,
  "delay8192_len" -> 8192,
  "delay8192_freq_hz" -> 8000.,
  "delay8192_ms" -> gd8192,
  "asym_coeffs" -> asymCoeffs,
  "asym_freqs_hz" -> asymFreqs,
  "asym_gd_ms" -> asymGd
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
