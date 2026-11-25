"""Time-domain reference for playback checks using RoomEQ's normalized biquads."""

import cmath
import math


def native_impulse(sections, length):
    samples = [1.0] + [0.0] * (length - 1)
    for c in sections:
        x1 = x2 = y1 = y2 = 0.0
        for i, x in enumerate(samples):
            y = c["b0"] * x + c["b1"] * x1 + c["b2"] * x2 - c["a1"] * y1 - c["a2"] * y2
            samples[i] = y
            x2, x1, y2, y1 = x1, x, y1, y
    return samples


def transfer(impulse, frequency_hz, rate):
    z = cmath.exp(-2j * math.pi * frequency_hz / rate)
    total = 0j
    for sample in reversed(impulse):
        total = sample + z * total
    return total
