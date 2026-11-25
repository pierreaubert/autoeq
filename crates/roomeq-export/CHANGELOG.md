# Changelog

## Unreleased

- Added `format_observations`: the strongest independent observation on record per external format, with exact scope and runner, so missing runners (Wavelet Android playback, Roon zone) stay visible gaps.

- Fixed Equalizer APO static mixing. APO now reads positive and inverted sends together, replaces all declared outputs simultaneously and silences inputs that feed only the mix. The stock benchmark checks all six channels of a 5.1 WAV.
- CamillaDSP and PipeWire export errors now identify the source and subwoofer when a route has too little delay for its shared output control. The message includes the total, required and missing delay in milliseconds.
- Version 2 DSP identities preserve the selected bass routes, matrix coefficients, delays, polarity and convolution bytes while excluding routing advisories and explanations of the stereo search. The version 1 algorithm remains available for archived receipts.
- EasyEffects accepts distinct EQ and trims on a named stereo pair. It pads the shorter bank with disabled slots and preserves unequal levels with the stock equalizer's input gain and balance. Playback tests detect swapped banks and a lost 0.010 dB interchannel difference.
- Equalizer APO marks fractional timing in serial, pre-route, route and post-route delay commands at the selected clock. Positive delay settings below the nine-decimal display precision retain their value in the preset. The stock benchmark captures the signed arrival on each speaker at three rates.
- Coefficient export and its capability query refuse nonfinite section values and overflowing channel totals. A failed conversion preserves the previous preset. The coefficient round-trip verifier uses the public renderer and refuses bass routing recorded in metadata.
- The portable export suite plays the CLI’s stereo coefficient files at 44.1, 48 and 96 kHz. Its signed impulses detect crossed chains, a feedback-sign error and polarity inversion. Its ideal delay-phase check measures both relative and common delay.
- Equalizer APO now writes the native resonance of each LR24 and LR48 crossover section, the requested fractional corner frequency and nonzero channel trims. Stock Benchmark.exe plays the serial stereo cases at 44.1, 48 and 96 kHz and the two routed crossover cases at 48 kHz. The isolated Wine recipe compares signed samples on both channels and includes a reversed-polarity control.
- Wavelet profiles use all 127 published integer frequencies. The exporter refuses missing frequency support, all-pass stages, non-biquad topology and standalone nonzero trim. `just qa-export-wavelet` checks three operating rates and quantifies a narrow-peak approximation.
- The eight formats use distinct default destinations for native sources with standard, custom or missing extensions. APO keeps the original text path. Wavelet and REW use `.wavelet.txt` and `.rew.txt`.
- All eight external renderers refuse native warped biquads and Kautz modal filters. APO also checks pre-route and post-route stages in static mixes. The regression exercises public target advice and rendering.
- Default JSON destinations retain the native filename stem and add `.easyeffects.json`, `.roon.json` or `.biquads.json`. Conversion and optimization can both deliver a JSON preset beside the saved session.
- EasyEffects presets activate the equalizer and reproduce native fixed-slope shelves. The exporter supports all 32 slots, uses one disabled slot for gain-only playback and reports controls outside the receiver’s range. `just qa-export-easyeffects` checks the stock Ubuntu receiver and retains its measured output.
- CamillaDSP retains the stored precision of each channel trim and route gain. Four frozen two-sub configurations now play against an attributed excerpt of measured responses from two rooms.
- `just qa-export-camilladsp` now exercises real PCM playback as well as the renderer. The shared CI receipt counts the required signal tests and separately verifies that CamillaDSP accepted the routed configuration.

- The portable export command discovers all library and integration tests. The focused CI crate job also runs the integration fixtures, including stock REW preset readback. Dedicated receiver jobs run the opt-in playback tests.
- PipeWire fixed shelves, variable-Q pass filters and LR24/LR48 crossovers reproduce their tested native transfer on PipeWire 1.0.5 and 1.4.2. The receiver checks both impulse polarities, summed bass feeds and changes in graph clock.
- REW Generic sheets preserve RoomEQ’s fixed shelf slope and print only the fields the selected control accepts. The release check compares 39 filter impulses at 44.1, 48 and 96 kHz against the native coefficients. REW 5.40 beta 132 preserved the 48 kHz peak and fixed shelves across a native file save and reopen.
- Equalizer APO serial and routed presets use centre-frequency `LSC 12 dB` and `HSC 12 dB` shelves. Bass routes retain nine decimal places for millisecond delays. The portable lane reports the Benchmark test as ignored. The Windows and Wine recipes require audio from the engine.
- CamillaDSP shelves use the native fixed slope, and biquad parameters retain their stored precision. The backend suite checks 18 signed-impulse cases and catches the previous variable-Q mapping through the real consumer.
- PipeWire refuses a stream that mixes named speakers and auxiliary positions. PipeWire 1.0.5 and 1.4.2 silenced the auxiliary feeds on that layout. Both versions played six supported layouts at 48 kHz, including height speakers and all-AUX endpoints. CamillaDSP 4.1.3 played the original mixed layout.

- CamillaDSP plays separate signed inputs through filtered, delayed subwoofer feeds at 48 and 96 kHz. Sample checks catch a gain or delay moved from one input onto the shared bus. CI retains the native graph, exported preset and first mismatched sample for both faults.

- Added configuration-level routing and protection advice for playback target selection. Added a two-logical-input stereo-plus-sub consumer fixture and regressions for delay precision and distinct subwoofer assignments in emitted presets.
- Required CamillaDSP playback now verifies signed mixed FIR/IIR filters at 48 and 96 kHz. The package check plays a relocated set of sidecars with colliding source filenames and detects an incorrect replacement.
- Fixed the PipeWire position for mixed-case physical subwoofer names such as `Sub1`. Linux playback tests verify the stereo feeds and silent outputs through the real filter graph for 2.1, 2.2 and 5.1 layouts.

## 0.5.10

- Delay extraction refuses missing/non-numeric/non-finite `delay_ms`
  by plugin index instead of silently exporting a wrong chain delay,
  and preserves representable delays at or below the historical
  0.001 ms cutoff.

- Render the selected logical-input-to-physical-output bass matrix in
  CamillaDSP and Equalizer APO exports, preserving named subwoofer identities,
  exposing only `L`/`R` for stereo and canonical `LFE` for home cinema, and
  applying each route, gain, and crossover exactly once.

- Reuse content-identical convolution resources and existing sidecars, share
  immutable package buffers, and hash with bounded scratch memory.
- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.5.9

- Support the updated optional STI output contract when constructing channel graphs; require the updated model and engine dependencies.

## 0.4.51

- Established `roomeq-export` as the canonical external DSP rendering and packaging boundary.
