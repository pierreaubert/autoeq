# Changelog

## Unreleased

## 0.5.2

- IR group delay validates the time axis before the FFT: steps must
  be finite, positive, and within the declared rounding tolerance of
  the median step. Gaps, duplicates, and reversals return unavailable
  instead of a plausible trace on the wrong time base (the former
  nonuniform-axis golden now expects unavailable).

- Early-reflection candidate figures now plot the measured 1–8 kHz
  envelope behind the discrete candidate stems, and predicted-after-EQ
  candidate figures are derived from the saved predicted post-EQ IR
  when one exists.
- Render the Crossover Configuration summary from deployed channel, driver,
  and route metadata in the shared Rust/WASM producer. Driver crossover rows
  now remain visible when measured curves are stored externally or absent.
- Documented the report payload schema, shared rendering boundary, and
  separation between the renderer library and WebAssembly export shell.
