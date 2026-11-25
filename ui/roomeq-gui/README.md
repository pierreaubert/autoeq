# RoomEQ configuration and report viewer

Install the `roomeq` executable from the `roomeq-cli` crate and install this package in a Python environment with `gpui-toolkit` available. From the repository root, open the working stereo example with these commands.

```sh
python -m pip install ./ui/roomeq-gui
roomeq-gui --config examples/roomeq/stereo.json
```

Use `--roomeq PATH` to select a specific executable. Use `--result FILE` to open a saved DSP result. The CLI validates the configuration and runs the optimizer. [RoomEQ quick start](../../examples/roomeq/README.md)
