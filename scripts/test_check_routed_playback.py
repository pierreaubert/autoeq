import array
import unittest

from scripts.check_routed_playback import check_pcm


class RoutedPcmTest(unittest.TestCase):
    def test_second_sub_swap_is_detected(self):
        amplitude, spacing, frames = 1024, 8, 32
        mains = ["FL", "FR"]
        inputs = mains + ["LFE"]
        outputs = mains + ["LFE", "LFE2"]
        pcm = array.array("i", [0]) * (frames * len(outputs))
        gains = [[1, 0, 0], [0, 1, 0], [.5, .25, .125], [.25, .125, .0625]]
        for destination, row in enumerate(gains):
            for source, gain in enumerate(row):
                pcm[(source * spacing + 1) * len(outputs) + destination] = round(amplitude * gain)
        check_pcm("2.2", mains, inputs, outputs, pcm.tobytes(), amplitude, spacing)
        for frame in range(frames):
            left, right = frame * len(outputs) + 2, frame * len(outputs) + 3
            pcm[left], pcm[right] = pcm[right], pcm[left]
        with self.assertRaisesRegex(AssertionError, "2.2 FL -> LFE: expected 512, got 256"):
            check_pcm("2.2", mains, inputs, outputs, pcm.tobytes(), amplitude, spacing)
