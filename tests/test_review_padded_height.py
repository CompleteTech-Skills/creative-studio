"""Review movie color selection follows the encoded height after padding."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from production_render import mux_video


class ReviewPaddedHeightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.destination = Path(self.temporary.name)
        self.fps = {"numerator": 24, "denominator": 1}

    def _manifest(self, height):
        (self.destination / "render-manifest.json").write_text(json.dumps({
            "fps": self.fps,
            "frame_count": 1,
            "resolution": [1280, height],
            "audio": {"path": "audio.wav", "sample_rate": 48000},
        }))

    def _probe(self, matrix):
        return {"streams": [
            {"codec_type": "video", "nb_read_frames": "1", "avg_frame_rate": "24/1",
             "color_range": "tv", "color_space": matrix,
             "color_transfer": "iec61966-2-1", "color_primaries": "bt709"},
            {"codec_type": "audio", "duration": str(1 / 24)},
        ]}

    def _run_with_probe(self, matrix):
        def fake_run(command, **_kwargs):
            if command[0] == "encoder-stub":
                Path(command[-1]).write_bytes(b"tiny encoded movie")
                return SimpleNamespace(returncode=0, stderr="")
            self.assertEqual(command[0], "probe-stub")
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(self._probe(matrix)))

        return patch("production_render.subprocess.run", side_effect=fake_run)

    def test_movie_color_uses_padded_height_and_rejects_unpadded_matrix(self):
        expected = {718: "smpte170m", 719: "bt709", 720: "bt709"}
        for height, matrix in expected.items():
            with self.subTest(height=height):
                self._manifest(height)
                with patch("production_render.validate_render"), self._run_with_probe(matrix) as run:
                    receipt = mux_video(self.destination, ffmpeg="encoder-stub", ffprobe="probe-stub")

                command = run.call_args_list[0].args[0]
                video_filter = command[command.index("-vf") + 1]
                self.assertLess(video_filter.index("pad="), video_filter.index("scale="))
                self.assertIn(f"out_color_matrix={matrix}", video_filter)
                self.assertEqual(command[command.index("-colorspace") + 1], matrix)
                self.assertEqual(video_filter.count("out_color_matrix="), 1)
                self.assertEqual(command.count("-colorspace"), 1)
                target = self.destination / "review.mp4"
                encoded = b"tiny encoded movie"
                self.assertEqual(target.read_bytes(), encoded)
                self.assertEqual(receipt["sha256"], hashlib.sha256(encoded).hexdigest())

        self._manifest(719)
        target = self.destination / "review.mp4"
        target.write_bytes(b"previous complete movie")
        with patch("production_render.validate_render"), self._run_with_probe("smpte170m"):
            with self.assertRaisesRegex(ValueError, "color tags"):
                mux_video(self.destination, ffmpeg="encoder-stub", ffprobe="probe-stub")
        self.assertEqual(target.read_bytes(), b"previous complete movie")


if __name__ == "__main__":
    unittest.main()
