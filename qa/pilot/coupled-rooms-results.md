# Measured coupled-room placement check

The geometry-only adaptive placement had a lower worst blind-patch error in five of six area-band comparisons. The fixed layout was better on the kitchen side at 40–80 Hz. Errors reached 27.5 dB, so neither layout supports a general accuracy claim. This is a single source and a one-dimensional path through two coupled areas. It is not an independent-building test or a commissioned field pilot.

The source is McKenzie, Schlecht, and Pulkki's measured office-to-kitchen transition, version 1.4. Its 101 listener positions run from `(0, 0, 1.55)` to `(5, 0, 1.55)` metres at 5 cm intervals. The source position is `(-0.59, 0.15, 1.50)` metres. The authors' record describes one source in the office with line of sight. Their response data were denoised. The analysis uses the ACN 0 omnidirectional spherical-harmonic component, with a 48 kHz rate. It does not assume a calibrated microphone SPL or a validated low-frequency source response. [Dataset and published file](https://zenodo.org/records/7848561)

Zenodo's record API and Aalto's catalogue identify the dataset license as CC BY 4.0. The SOFA file's embedded `License` field instead says that no license was provided. This discrepancy is reported here so a downstream user can review the record before redistribution. The extracted response data stay in the ignored `target/research/coupled-rooms` directory. [Aalto license record](https://research.aalto.fi/fi/datasets/a-dataset-of-measured-spatial-room-impulse-responses-for-the-tran/)

The [preregistration](coupled-rooms-preregistration.md) fixes the two 40-position areas, two four-position blind blocks per area, the nine-sweep layouts, and the frequency bands before response extraction. Positions near the doorway are excluded. The first area uses original indices 0–39 and the second uses 61–100. Both selections start and end at the same measured endpoints and have 1.95 m monotone travel. Geometry determines the adaptive selection without response measurements. This is a geometry-adaptive layout, not a sequential response-adaptive algorithm.

Both layouts use inverse-distance-squared interpolation of magnitude in dB, as in the earlier MeshRIR study. The 32,768-sample FFT uses the first 0.683 seconds at 48 kHz. Each table cell gives the largest absolute error over either reserved block. It also gives the lower of the two blocks' fractions covered by the training leave-one-out 95th percentile error. That fraction is descriptive for these frequency bins and positions. It is not a calibrated confidence guarantee.

| Area | Band | Fixed worst error | Fixed lower coverage | Geometry-adaptive worst error | Geometry-adaptive lower coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| Office side | 40–80 Hz | 4.696 dB | 0.991 | 4.287 dB | 0.991 |
| Office side | 80–160 Hz | 15.781 dB | 0.973 | 12.916 dB | 0.982 |
| Office side | 160–320 Hz | 19.945 dB | 0.972 | 19.656 dB | 0.982 |
| Kitchen side | 40–80 Hz | 4.935 dB | 0.991 | 5.684 dB | 0.991 |
| Kitchen side | 80–160 Hz | 17.715 dB | 0.936 | 15.280 dB | 0.964 |
| Kitchen side | 160–320 Hz | 28.394 dB | 0.950 | 27.526 dB | 0.952 |

The measured-position subset contains 46 distinct positions. Retrieval used 61 byte-range requests and transferred 254,874,350 bytes from a 1,139,872,494-byte source file. The subset SHA-256 is `bc68bdda89fcecd244b436b90ca496f970b699382f7ca1ca20fab606e1eb0ef6`. The source record publishes MD5 `bbaf18a659518cb7402d51396d9a495a` for the complete SOFA file. The full-file checksum was not checked because only selected byte ranges were downloaded. The saved acquisition metadata SHA-256 is `6f26204e66efc9f173218b023bc4de07062c3f84f2c55c200911fa3486fa49b1`. The saved result SHA-256 is `0a510ab3c9e904904c0bc8303362bda08089e2f7740c860a3aa1eea679946e61`.

The selection, coordinate guard, checksum guard, and constant-transfer reconstruction are covered by two tests. Reproduce with Python, NumPy, and h5py installed. The fetcher enforces a 384 MiB transfer limit and records per-range hashes on future fetches. It needs network access to Zenodo. The original acquisition metadata predates the addition of per-range hashes.

```sh
python scripts/coupled_rooms_fetch.py --metadata target/research/coupled-rooms/metadata.json --extract target/research/coupled-rooms/subset.npz
python scripts/coupled_rooms_study.py target/research/coupled-rooms/subset.npz target/research/coupled-rooms/metadata.json > target/research/coupled-rooms/results.json
python -m unittest discover -s scripts -p test_coupled_rooms_study.py -v
```

A meaningful next test needs independent rooms, two-dimensional listener regions, repeated captures, reliable low-frequency source and noise characterization, and a placement policy that adapts to measurements. The two areas here share the source and coupled boundary, so their agreement does not establish cross-room generalization.
