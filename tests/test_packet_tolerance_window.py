"""Sample-precise AAC duration checks using synthetic probe results."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from production_render import mux_video


class PacketToleranceWindowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def destination(self, name, sample_rate):
        destination = self.root/name
        (destination/"frames").mkdir(parents=True)
        Image.new("RGBA", (2, 2), (12, 34, 56, 255)).save(destination/"frames/000000.png")
        with wave.open(str(destination/"audio.wav"), "wb") as master:
            master.setnchannels(1)
            master.setsampwidth(2)
            master.setframerate(sample_rate)
            master.writeframes(b"\0\0"*(sample_rate//2))
        manifest = {"fps": {"numerator": 2, "denominator": 1}, "frame_count": 1,
                    "resolution": [2, 2], "audio": {"path": "audio.wav", "sample_rate": sample_rate}}
        (destination/"render-manifest.json").write_text(json.dumps(manifest))
        return destination

    def mux_with_duration(self, destination, duration):
        probe = {"streams": [
            {"codec_type": "video", "nb_read_frames": "1", "avg_frame_rate": "2/1",
             "color_range": "tv", "color_space": "smpte170m",
             "color_transfer": "iec61966-2-1", "color_primaries": "bt709"},
            {"codec_type": "audio", "duration": str(duration)},
        ]}
        def simulated_process(command, **kwargs):
            if str(command[0]) == "ffmpeg":
                Path(command[-1]).write_bytes(b"encoded review movie")
                return SimpleNamespace(returncode=0, stderr="")
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(probe))
        with patch("production_render.validate_render"), \
                patch("production_render.subprocess.run", side_effect=simulated_process):
            return mux_video(destination, ffmpeg="ffmpeg", ffprobe="ffprobe")

    def test_signed_sample_offsets_bracket_tolerance_and_preserve_publication(self):
        expected = Fraction(1, 2)
        for sample_rate in (44100, 48000):
            for offset in (-1025, -1024, 1024, 1025):
                with self.subTest(sample_rate=sample_rate, sample_offset=offset):
                    destination = self.destination(f"rate-{sample_rate}-offset-{offset}", sample_rate)
                    target = destination/"review.mp4"
                    target.write_bytes(b"earlier complete movie")
                    duration = expected + Fraction(offset, sample_rate)
                    if abs(offset) == 1024:
                        receipt = self.mux_with_duration(destination, float(duration))
                        self.assertEqual(target.read_bytes(), b"encoded review movie")
                        self.assertAlmostEqual(receipt["audio_duration_seconds"], float(duration))
                        self.assertTrue((destination/"mux-receipt.json").is_file())
                    else:
                        with self.assertRaisesRegex(ValueError, "encoded audio duration exceeds one AAC packet"):
                            self.mux_with_duration(destination, float(duration))
                        self.assertEqual(target.read_bytes(), b"earlier complete movie")
                        self.assertFalse((destination/"mux-receipt.json").exists())

    def test_same_duration_has_rate_dependent_verdict(self):
        duration = Fraction(1, 2) + Fraction(22, 1000)
        verdicts = {}
        for sample_rate in (44100, 48000):
            with self.subTest(sample_rate=sample_rate):
                destination = self.destination(f"shared-duration-{sample_rate}", sample_rate)
                try:
                    self.mux_with_duration(destination, float(duration))
                    verdicts[sample_rate] = "accepted"
                except ValueError as error:
                    self.assertRegex(str(error), "encoded audio duration exceeds one AAC packet")
                    verdicts[sample_rate] = "rejected"
        self.assertEqual(verdicts, {44100: "accepted", 48000: "rejected"})


if __name__ == "__main__":
    unittest.main()
