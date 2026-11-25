# Set up mains and a sub with RoomEQ

After unzipping, open [the worked results](results.html) in a browser. The page works offline and shows the target, playback routing, modelled benefit and the next sweep to take. It includes a separate room study where the starting subwoofer pair gave a better worst-position result.

## Play the included preset

With Python 3 and CamillaDSP on your path, open a terminal in the extracted `roomeq` directory and run the command below. The exercise was tested with CamillaDSP 4.1.3. [CamillaDSP downloads](https://github.com/HEnquist/camilladsp/releases)

```sh
python3 check_playback.py
```

The check sends short test signals through the [included 48 kHz preset](reference-2.1.yaml) using standard input and output. It prints the peak level at L, R and Sub1 for each input. The opposite main should be silent. Both inputs should feed Sub1, add together for equal signals and cancel for opposite signals. You can do this with your audio interface disconnected.

## Reproduce the solve

Use your installed `roomeq` binary or install it from the AutoEQ source checkout with `cargo install --locked --path crates/roomeq-cli --bin roomeq`. These configurations use the native SotF graph at 48 kHz. The last command in each example reopens the saved bundle and exports a CamillaDSP configuration.

The three CSVs contain generated transfer functions with a resonance, a low-frequency roll-off and phase in degrees. They model one listening position. Levels share a nominal 75 dB reference. The example includes no absolute SPL calibration or independent seat measurement. Keep the CSVs for this exercise. For your own system, make a separate copy with your measurements.

## Stereo

Fit three parametric filters per main between 35 and 300 Hz against a flat target.

```sh
roomeq --config stereo.json --output stereo-dsp.json --dry-run
roomeq --config stereo.json --output stereo-dsp.json
roomeq --convert stereo-dsp.json --export-format camilladsp --export-path stereo.yaml
```

## Mains and sub

The configuration maps L and R to the mains and Sub1 to the sub. It uses a Harman target and specifies an 80 Hz Linkwitz–Riley crossover. Inspect the delivered crossover, routing and headroom in the saved graph.

```sh
roomeq --config 2.1.json --output 2.1-dsp.json --dry-run
roomeq --config 2.1.json --output 2.1-dsp.json
roomeq --convert 2.1-dsp.json --export-format camilladsp --export-path 2.1.yaml
```

## Read the result

Keep each `*-dsp.json` together with its `*-dsp_files` directory when moving it. Open the JSON in the SotF RoomEQ report. In `metadata.correction_acceptance`, read `outcome` and any `violations` before interpreting the curves. In `acoustic_quality.final_seats`, compare the pre- and post-correction residual for each evaluated route at this one modelled seat. A safe fallback means the requested filter set did not qualify. An export describes the selected graph and its channel mapping.

If CamillaDSP refuses a configuration that requires the runtime subwoofer limiter, choose native SotF playback with the saved `2.1-dsp.json` and its `2.1-dsp_files` directory. A previously exported `2.1.yaml` still represents the earlier settings.

To check a real setup, confirm the processor, rate and physical output order. Keep the reference level and protection settings fixed. Reserve a microphone position before fitting, then sweep at that position with the baseline and the applied preset. Compare those recordings with the predictions. The demo's generated curves provide a reproducible software check.
