"""Play the included RoomEQ preset through CamillaDSP and check its software outputs."""

import argparse
import math
from pathlib import Path
import shutil
import struct
import subprocess


IMPULSE_AMPLITUDE = 1 << 26


def check_playback(backend, preset, layout):
    outputs = ("left", "right") if layout == "stereo" else ("L", "R", "Sub1")
    frames = 16384

    def play(left, right):
        stereo = bytearray(frames * 2 * 4)
        struct.pack_into("<ii", stereo, 256 * 8, left, right)
        result = subprocess.run([str(backend), preset.name], cwd=preset.parent, input=stereo,
                                capture_output=True, timeout=30)
        if result.returncode:
            detail = result.stderr.decode(errors="replace").strip()
            raise RuntimeError(f"CamillaDSP exited with status {result.returncode} while playing {preset.name}\n{detail}")
        if len(result.stdout) != frames * len(outputs) * 4:
            raise ValueError(f"Expected {frames} frames on {len(outputs)} outputs from {preset.name}, "
                             f"received {len(result.stdout)} bytes")
        return list(struct.iter_unpack("<" + "i" * len(outputs), result.stdout))

    left_only = play(IMPULSE_AMPLITUDE, 0)
    right_only = play(0, IMPULSE_AMPLITUDE)
    for source, (label, response) in enumerate(zip(("Left", "Right"), (left_only, right_only))):
        levels = []
        for channel, name in enumerate(outputs):
            peak = max(abs(frame[channel]) for frame in response)
            active = channel == source or name == "Sub1"
            if (active and peak < IMPULSE_AMPLITUDE // 65536) or (not active and peak > 2):
                raise ValueError(f"{label} input to {name} expected {'signal' if active else 'silence'}, "
                                 f"measured peak {peak} in signed 32-bit PCM")
            peak_level = f"{20 * math.log10(peak / (1 << 31)):.1f} dBFS" if peak else "silent"
            levels.append(f"{name} {peak_level}")
        print(f"{label} input peak | " + " | ".join(levels))

    if layout == "2.1":
        # Both bass feeds in the example have the same positive gain and output EQ.
        if sum(frame[2] for frame in left_only) <= 0:
            raise ValueError("Left input to Sub1 has lost its positive low-frequency gain")
        for sign, label in ((1, "equal inputs"), (-1, "opposite-polarity inputs")):
            combined = play(IMPULSE_AMPLITUDE, sign * IMPULSE_AMPLITUDE)
            for index, (left, right, actual) in enumerate(zip(left_only, right_only, combined)):
                expected = (left[0], sign * right[1], (1 + sign) * left[2])
                for name, value, wanted in zip(outputs, actual, expected):
                    # Rounding signed 32-bit samples can cost two counts when doubling a solo response.
                    if abs(value - wanted) > 2:
                        raise ValueError(f"With {label}, {name} at frame {index} expected {wanted}, got {value}")
        print("Equal bass feeds added at Sub1. Opposite-polarity feeds cancelled there.")
    print(f"Verified {preset.name} at the software outputs.")
    return left_only, right_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camilladsp", default="camilladsp", metavar="PATH", help="path to the CamillaDSP executable")
    args = parser.parse_args()
    backend = shutil.which(args.camilladsp)
    if backend is None:
        parser.exit(1, "Install CamillaDSP and put it on PATH, or supply --camilladsp PATH.\n")
    preset = Path(__file__).resolve().with_name("reference-2.1.yaml")
    try:
        check_playback(Path(backend).resolve(), preset, "2.1")
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Playback check failed. {error}\n")


if __name__ == "__main__":
    main()
