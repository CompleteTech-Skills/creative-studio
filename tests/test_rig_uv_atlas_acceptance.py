"""Offline acceptance coverage for projecting and packing hard-surface UVs."""
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from model3d_primitives import primitive
from rig_import import load_character_model
from rig_models import Geometry, TextureImage
from uv_diagnostics import inspect_uvs
from uv_pack import export_atlas
from uv_unwrap import box_project


def _base_color_image(size, variant):
    """Build an asymmetric texture whose pixels identify both axis directions."""
    width, height = size
    image = Image.new('RGBA', size)
    for y in range(height):
        for x in range(width):
            image.putpixel((x, y), ((19 + variant * 83 + 29 * x + 11 * y) % 256,
                                    (37 + variant * 47 + 7 * x + 31 * y) % 256,
                                    (53 + variant * 61 + 17 * x + 13 * y) % 256, 255))
    stream = io.BytesIO()
    image.save(stream, format='PNG')
    return image, stream.getvalue()


def _box_geometry():
    """Two hard-surface primitives with distinct dimensions and no source UVs."""
    specs = [((1.5, 2.0, 2.5), (9, 7)), ((3.0, 1.0, 1.5), (6, 10))]
    meshes, images, textures, materials, source_images, input_corners = [], [], [], [], [], []
    for index, (dimensions, image_size) in enumerate(specs):
        mesh = primitive('box', dict(zip(('width', 'height', 'depth'), dimensions)),
                         name=f'hard-surface-{index}', mesh_id=f'hard-surface-{index}',
                         normal_mode='flat').mesh
        mesh.attributes.pop('TEXCOORD_0', None)
        input_corners.append(mesh.positions[mesh.triangles].copy())
        mesh = box_project(mesh)
        image, encoded = _base_color_image(image_size, index)
        source_images.append(image)
        images.append(TextureImage(f'base-{index}', 'image/png', encoded))
        textures.append({'source': index, 'sampler': 0})
        materials.append({'pbrMetallicRoughness': {
            'baseColorFactor': [1., 1., 1., 1.],
            'baseColorTexture': {'index': index},
            'metallicFactor': 0., 'roughnessFactor': .8,
        }})
        mesh.material = index
        meshes.append(mesh)
    geometry = Geometry(meshes, materials, images, textures,
                        [{'magFilter': 9728, 'minFilter': 9728,
                          'wrapS': 33071, 'wrapT': 33071}])
    return geometry, source_images, input_corners


def _pixel(image, uv):
    x = min(image.width - 1, max(0, int(float(uv[0]) * image.width)))
    y = min(image.height - 1, max(0, int(float(uv[1]) * image.height)))
    return image.getpixel((x, y))


class RigUVAtlasAcceptanceTests(unittest.TestCase):
    def test_box_project_pack_export_native_import_and_sample(self):
        source, source_images, input_corners = _box_geometry()
        self.assertEqual(len(source.meshes), 2)
        self.assertNotEqual(source_images[0].size, source_images[1].size)

        for mesh in source.meshes:
            self.assertIn('TEXCOORD_0', mesh.attributes)
            report = inspect_uvs(mesh)
            self.assertEqual(report['out_of_range_ratio'], 0)
            self.assertEqual(report['overlapping_triangle_pairs'], 0)

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'packed'
            rectangles = export_atlas(source, (32, 24), 1, destination)
            self.assertTrue((destination / 'model.glb').is_file())
            self.assertTrue((destination / 'atlas.png').is_file())
            with Image.open(destination / 'atlas.png') as atlas_file:
                atlas = atlas_file.convert('RGBA')
            imported = load_character_model(destination / 'model.glb').geometry

            self.assertEqual(len(imported.meshes), 2)
            self.assertEqual(len(rectangles), 2)
            # Face-corner positions stay stable across projection seam splits
            # and native GLB decoding.
            for original, restored, before_projection in zip(
                    source.meshes, imported.meshes, input_corners):
                np.testing.assert_allclose(
                    original.positions[original.triangles],
                    before_projection, atol=1e-12, rtol=0)
                np.testing.assert_allclose(
                    original.positions[original.triangles],
                    restored.positions[restored.triangles], atol=1e-6, rtol=0)
                uv = restored.attributes['TEXCOORD_0']
                self.assertTrue(np.all(np.isfinite(uv)))
                self.assertTrue(np.all((uv >= 0.) & (uv <= 1.)))

            # Atlas UV scaling must preserve texel density at the actual image
            # resolutions, which differ for both source parts and the atlas.
            for index, (before, after) in enumerate(zip(source.meshes, imported.meshes)):
                before_stats = inspect_uvs(before, source_images[index].size)['texel_density_px_per_m']
                after_stats = inspect_uvs(after, atlas.size)['texel_density_px_per_m']
                for key in ('min', 'median', 'max'):
                    self.assertAlmostEqual(before_stats[key], after_stats[key], places=4)

            offsets = (0, len(imported.meshes[0].positions))
            combined = type(source.meshes[0])(
                'packed-parts',
                np.concatenate([mesh.positions for mesh in imported.meshes]),
                np.concatenate([mesh.triangles + offset for mesh, offset in
                                zip(imported.meshes, offsets)]),
                attributes={'TEXCOORD_0': np.concatenate([
                    mesh.attributes['TEXCOORD_0'] for mesh in imported.meshes])})
            self.assertEqual(inspect_uvs(combined, atlas.size)['overlapping_triangle_pairs'], 0)

            # Source textures vary independently in both axes and between
            # parts, so these samples catch swapped tiles and mirrored rows.
            for original, restored, source_image in zip(
                    source.meshes, imported.meshes, source_images):
                source_uv = original.attributes['TEXCOORD_0']
                atlas_uv = restored.attributes['TEXCOORD_0']
                self.assertEqual(len(source_uv), len(atlas_uv))
                for old_uv, new_uv in zip(source_uv, atlas_uv):
                    self.assertEqual(_pixel(source_image, old_uv), _pixel(atlas, new_uv))

    def test_packing_failure_publishes_no_result(self):
        source, _, _ = _box_geometry()
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'too-small'
            with self.assertRaisesRegex(ValueError, 'fit'):
                export_atlas(source, (10, 8), 1, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
