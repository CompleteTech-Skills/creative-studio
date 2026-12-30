"""Review-movie input duration excludes consecutive frames past the manifest."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from production_render import file_hash, mux_video, render_shot
from test_production_render import fixture_project


class MuxInputBoundTests(unittest.TestCase):
    def make_render(self, root, fps):
        root = Path(root)
        bundle = fixture_project(root / "project")
        bundle["project"]["render"]["fps"] = {"numerator": Fraction(fps).numerator,
                                                "denominator": Fraction(fps).denominator}
        destination = root / "render"
        render_shot(bundle, "first", destination)
        extra = destination / "frames/000006.png"
        with Image.open(destination / "frames/000005.png") as last_frame:
            Image.new("RGBA", last_frame.size, (255, 0, 255, 255)).save(extra)
        # Keep the valid render manifest intact; the extra consecutive file is outside its sequence.
        return destination

    def probe(self, count, fps):
        return {"streams": [
            {"codec_type": "video", "nb_read_frames": str(count),
             "avg_frame_rate": str(fps), "color_range": "tv",
             "color_space": "smpte170m", "color_transfer": "iec61966-2-1",
             "color_primaries": "bt709"},
            {"codec_type": "audio", "duration": str(float(Fraction(6, 1) / Fraction(fps)))},
        ]}

    def process_stub(self, probe):
        def run(command, **kwargs):
            if command[0] == "ffmpeg":
                Path(command[-1]).write_bytes(b"stub encoded movie")
                return SimpleNamespace(returncode=0, stderr="")
            return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(probe))
        return run

    def test_duration_bounds_manifest_sequence_at_rational_and_integer_rates(self):
        for fps in ("30000/1001", "24/1"):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as temporary:
                root = self.make_render(Path(temporary).resolve(), fps)
                target = root / "review.mp4"
                target.write_bytes(b"keep existing movie")
                with patch("production_render.subprocess.run",
                           side_effect=self.process_stub(self.probe(6, fps))) as run:
                    mux_video(root, ffmpeg="ffmpeg", ffprobe="ffprobe")
                command = run.call_args_list[0].args[0]
                duration = Fraction(command[command.index("-t") + 1])
                expected = Fraction(6, 1) / Fraction(fps)
                self.assertLessEqual(abs(duration - expected), Fraction(1, 2000000))
                self.assertLess(command.index("-t"), command.index("-i"))
                self.assertNotIn("-frames:v", command)
                self.assertEqual(command[command.index("-framerate") + 1], fps)
                self.assertEqual(command[command.index("-i") + 1], str(root / "frames/%06d.png"))
                with Image.open(root / "frames/000005.png") as last_frame, \
                     Image.open(root / "frames/000006.png") as extra_frame:
                    self.assertNotEqual(last_frame.convert("RGBA").tobytes(), extra_frame.tobytes())

    def test_probe_extra_frame_refuses_publication_and_preserves_existing_movie(self):
        fps = "30000/1001"
        with tempfile.TemporaryDirectory() as temporary:
            root = self.make_render(Path(temporary).resolve(), fps)
            target = root / "review.mp4"
            target.write_bytes(b"keep existing movie")
            with patch("production_render.subprocess.run",
                       side_effect=self.process_stub(self.probe(7, fps))):
                with self.assertRaisesRegex(ValueError, "incorrect video/audio stream or frame count"):
                    mux_video(root, ffmpeg="ffmpeg", ffprobe="ffprobe")
            self.assertEqual(target.read_bytes(), b"keep existing movie")
            self.assertFalse((root / "mux-receipt.json").exists())


if __name__ == "__main__":
    unittest.main()
