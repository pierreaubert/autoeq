# roomeq-cli

Use `roomeq` to set up speakers and subwoofers in a room. Start with the stereo
or 2.1 example, save the native DSP graph and reopen it for export. For an
individual loudspeaker or headphone curve use `autoeq --curve`.
[RoomEQ quick start](../../examples/roomeq/README.md) · [AutoEQ CLI](../autoeq-cli/README.md)

## Ownership

- Owns argument parsing, command selection, startup, and user-facing diagnostics.
- Delegates production behavior to `roomeq-workflow`; it does not own DSP algorithms or QA policy.

## Testing

```bash
cargo test -p roomeq-cli --lib
```
