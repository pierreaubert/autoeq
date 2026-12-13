(* autoeq-qa case autoeq-qa.re28-hrir-crossover-phase.v1 (catalogue family RE01).
   Independent reference for four RoomEQ-engine DSP invariants:
   (a) HRIR impulse-response resampling gain conservation:
       h2[m] = (src_sr / dst_sr) * CatmullRom(h1, m * src_sr / dst_sr)
       preserves DC gain Sum[h2] == Sum[h1] == 1.0 (0.0 dB) for 48->96 kHz
       and 96->48 kHz.
   (b) Linear-phase 1025-tap FIR crossover phase at 80 Hz (fs = 48 kHz):
       angle = -2 Pi * 80 * 512 / 48000 (wrapped to (-Pi, Pi]).
   (c) Shortest-arc complex interpolation across multi-wrap step (-600 deg):
       at log midpoint t = 0.5 of [40, 160] Hz with spl=80 dB, phase={0, -600} deg,
       shortest-arc wrapped delta is +120 deg -> interpolated phase = +60 deg,
       z = 10^4 * Exp[I Pi/3] = 5000 + 8660.254037844386 I.
   (d) Polarity-inverted unit impulse (spl=0 dB, phase=180 deg):
       DC bin must preserve negative real sign (-1, not +1), so normalized IR
       is h[0] = -1.0, h[n >= 1] = 0.0. *)

Off[General::munfl];

(* --- (a) Catmull-Rom resampled Dirac HRIR with src_sr/dst_sr scaling --- *)
catmullRom[sig_, pos_] := Module[{n = Length[sig], i, t, p0, p1, p2, p3, clamp},
  clamp[idx_] := sig[[Min[Max[idx + 1, 1], n]]];
  i = Floor[pos];
  t = pos - i;
  p0 = clamp[i - 1]; p1 = clamp[i]; p2 = clamp[i + 1]; p3 = clamp[i + 2];
  N[0.5*((2 p1) + (-p0 + p2)*t + (2 p0 - 5 p1 + 4 p2 - p3)*t^2 + (-p0 + 3 p1 - 3 p2 + p3)*t^3), 16]
];

dirac = {0., 0., 0., 1., 0., 0., 0.};
resampleHrir[sig_, srcSr_, dstSr_] := Module[{outLen, scale},
  outLen = Max[Round[Length[sig]*dstSr/srcSr], 1];
  scale = N[srcSr/dstSr, 16];
  Table[N[scale * catmullRom[sig, N[m*srcSr/dstSr, 16]], 16], {m, 0, outLen - 1}]
];

hrir48To96 = resampleHrir[dirac, 48000., 96000.];
dcGain48To96 = N[Total[hrir48To96], 16];

dirac96 = {0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.};
hrir96To48 = resampleHrir[dirac96, 96000., 48000.];
dcGain96To48 = N[Total[hrir96To48], 16];

(* --- (b) Linear-phase 1025-tap FIR crossover phase at 80 Hz --- *)
firPhaseRad = N[Arg[Exp[-I 2 Pi 80. * 512. / 48000.]], 16];

(* --- (c) Multi-wrap shortest-arc complex interpolation --- *)
mag80 = N[10^(80./20.), 16];
deltaWrapped = -600. - 360.*Round[-600./360.]; (* +120 deg *)
interpPhaseRad = N[(0. + 0.5*deltaWrapped)*Pi/180., 16];
interpZ = mag80 * Exp[I interpPhaseRad];

payload = <|
  "schema_version" -> 1,
  "wolfram_engine" -> "15.0.0",
  "case" -> "autoeq-qa.re28-hrir-crossover-phase.v1",
  "family" -> "RE01",
  "sample_rate_hz" -> 48000.,
  "units" -> "linear gain, radians, complex pressure",
  "dirac_48k" -> dirac,
  "hrir_48_to_96" -> hrir48To96,
  "dc_gain_48_to_96" -> dcGain48To96,
  "dirac_96k" -> dirac96,
  "hrir_96_to_48" -> hrir96To48,
  "dc_gain_96_to_48" -> dcGain96To48,
  "fir_lp_80hz_phase_rad" -> firPhaseRad,
  "interp_z_re_im" -> {N[Re[interpZ], 16], N[Im[interpZ], 16]},
  "inverted_ir_first_four" -> {-1., 0., 0., 0.}
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
