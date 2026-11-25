# autoeq-cli

Use `autoeq` to fit an individual speaker or headphone curve. Use `roomeq` when
you need to route mains and a subwoofer or compare multiple listening seats.
The downloadable stereo and 2.1 examples include the measurements and commands.
[RoomEQ quick start](../../examples/roomeq/README.md)

## Ownership

- Owns argument parsing, command selection, startup, and user-facing diagnostics.
- Delegates application behavior to `autoeq-workflow`; it does not own optimization algorithms.

## Testing

```bash
cargo test -p autoeq-cli --lib
```
