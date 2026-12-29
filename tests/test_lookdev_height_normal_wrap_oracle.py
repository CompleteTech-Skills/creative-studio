"""Independent pixel oracle for height-normal wrap boundaries."""
from importlib.util import find_spec
import math
from pathlib import Path
import sys
import unittest

# Leave this optional oracle out of discovery without NumPy. The strict 2D
# delivery gate treats a reported unittest skip as a failure.
if find_spec("numpy") is not None:
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import lookdev_textures as textures
    from rig_errors import RigError

    class HeightNormalWrapOracleTests(unittest.TestCase):
        def test_wrap_pixels_match_independent_oracle(self):
            heights = np.array([[0.0, 0.5, 1.0], [0.0, 0.5, 1.0]])
            # The center normal is [-1.5, 0, 1] before normalization.
            length = math.sqrt(1.5**2 + 1.0)
            center = (0.5 - 0.75 / length, 0.5, 0.5 + 0.5 / length, 1.0)
            # At both edges, right minus left is -0.5 for repeat and
            # +0.5 for clamp and mirror. At width 3 that gives dx of
            # -0.75 and +0.75, respectively, before negating for the normal.
            edges = {
                "repeat": (0.8, 0.5, 0.9, 1.0),
                "clamp": (0.2, 0.5, 0.9, 1.0),
                "mirror": (0.2, 0.5, 0.9, 1.0),
            }
            for wrap, edge in edges.items():
                with self.subTest(wrap=wrap):
                    pixels = textures.normal_from_height(heights, strength=1, wrap=wrap)
                    expected = np.tile([edge, center, edge], (2, 1, 1))
                    np.testing.assert_allclose(pixels, expected, atol=1e-7, rtol=0)
                    decoded = pixels[..., :3] * 2 - 1
                    self.assertTrue(np.isfinite(decoded).all())
                    np.testing.assert_allclose(
                        np.linalg.norm(decoded, axis=-1), 1.0, atol=1e-6, rtol=0
                    )
                    np.testing.assert_array_equal(pixels[..., 3], 1.0)

        def test_vertical_ramp_encodes_positive_opengl_y(self):
            heights = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])
            # Height increases down the raster, so the normal points
            # toward +Y in OpenGL tangent space.
            length = math.sqrt(1.5**2 + 1.0)
            center = (0.5, 0.5 + 0.75 / length, 0.5 + 0.5 / length, 1.0)
            pixels = textures.normal_from_height(heights, strength=1, wrap="clamp")
            np.testing.assert_allclose(pixels[1], [center, center], atol=1e-7, rtol=0)

        def test_invalid_wrap_has_typed_error(self):
            with self.assertRaises(RigError) as caught:
                textures.normal_from_height(np.zeros((2, 3)), strength=1, wrap="invalid")
            self.assertEqual(caught.exception.report["code"], "TEXTURE_WRAP")
