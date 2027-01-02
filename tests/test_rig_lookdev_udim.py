import hashlib
import io
import errno
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from PIL import Image
from rig_errors import RigError
import lookdev_udim as u
import lookdev_textures as t


CAN_READ_TILES = (os.name == 'posix' and os.open in os.supports_dir_fd and
                  hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'))
requires_tile_reads = unittest.skipUnless(
    CAN_READ_TILES, 'descriptor-relative no-follow open unavailable')


def image(mode='RGB', size=(2, 2)):
    out = io.BytesIO()
    Image.new(mode, size).save(out, format='PNG')
    return out.getvalue()


def solid_image(rgb, size=(4, 4)):
    out = io.BytesIO()
    Image.new('RGB', size, rgb).save(out, format='PNG')
    return out.getvalue()


class UdimTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.payload = image()
        self.manifest = {'pattern': 'maps/tile.<UDIM>.png', 'tiles': [],
                         'role': 'base-color', 'encoding': 'srgb'}
        (self.root / 'maps').mkdir()

    def add(self, number, data=None):
        data = self.payload if data is None else data
        (self.root / 'maps' / f'tile.{number}.png').write_bytes(data)
        self.manifest['tiles'].append({'id': number, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})

    def verify(self, **kwargs):
        return u.verify_udim_set(self.root, self.manifest, **kwargs)

    def error(self, code, **kwargs):
        with self.assertRaises(RigError) as context:
            self.verify(**kwargs)
        self.assertEqual(context.exception.report['code'], code)

    def mesh_error(self, code, uvs, triangles):
        with self.assertRaises(RigError) as context:
            u.convert_udim_mesh(self.root, self.manifest, uvs, triangles)
        self.assertEqual(context.exception.report['code'], code)

    @requires_tile_reads
    def test_sparse_tiles_feed_atlas_in_sorted_order(self):
        self.add(1011)
        self.add(1002)
        tiles = self.verify()
        self.assertEqual(list(tiles), [1002, 1011])
        self.assertEqual(t.atlas_udim(tiles)['missing_tiles'], [1001, 1012])

    @requires_tile_reads
    def test_upper_boundary_tile_feeds_atlas(self):
        self.add(1100)
        self.add(1001)
        tiles = self.verify()
        self.assertEqual(list(tiles), [1001, 1100])
        atlas = t.atlas_udim(tiles)
        self.assertEqual(atlas['tiles'], [1001, 1100])
        self.assertEqual((atlas['columns'], atlas['rows']), (10, 10))
        self.assertEqual(atlas['uv_scale'], [0.1, 0.1])
        self.assertNotIn(1100, atlas['missing_tiles'])

    def test_unsupported_platform_rejects_valid_manifest(self):
        self.add(1001)
        if CAN_READ_TILES:
            with mock.patch.object(u.os, 'supports_dir_fd', set()):
                self.error('UDIM_PLATFORM')
        else:
            self.error('UDIM_PLATFORM')

    def test_duplicate_id(self):
        self.add(1001)
        self.manifest['tiles'].append(dict(self.manifest['tiles'][0]))
        self.error('UDIM_MANIFEST')

    @requires_tile_reads
    def test_missing_and_changed(self):
        self.add(1001)
        path = self.root / 'maps/tile.1001.png'
        path.unlink()
        self.error('UDIM_FILE')
        path.write_bytes(image(size=(3, 2)))
        self.error('UDIM_HASH')

    @requires_tile_reads
    def test_incompatible_channels_dimensions_and_format(self):
        self.add(1001)
        jpeg = io.BytesIO()
        Image.new('RGB', (2, 2)).save(jpeg, format='JPEG')
        for data in (image('RGBA'), image(size=(3, 2)), jpeg.getvalue()):
            with self.subTest(data=len(data)):
                self.manifest['tiles'] = self.manifest['tiles'][:1]
                self.add(1002, data)
                self.error('UDIM_METADATA')

    def test_aggregate_overflow(self):
        self.add(1001)
        self.add(1002)
        self.error('UDIM_LIMIT', total_bytes=len(self.payload) * 2 - 1)

    def test_paths_and_ids(self):
        self.add(1001)
        for pattern, code in (('../<UDIM>.png', 'LOOKDEV_PATH'), ('/<UDIM>.png', 'LOOKDEV_PATH'),
                              ('x.png', 'UDIM_MANIFEST'), ('<UDIM><UDIM>.png', 'UDIM_MANIFEST')):
            self.manifest['pattern'] = pattern
            with self.subTest(pattern=pattern):
                self.error(code)
        self.manifest['pattern'] = 'maps/tile.<UDIM>.png'
        self.manifest['tiles'][0]['id'] = 1101
        self.error('UDIM_MANIFEST')

    @requires_tile_reads
    def test_role_encoding_and_memory_limit(self):
        self.add(1001)
        self.add(1002)
        self.manifest['encoding'] = 'data'
        self.error('TEXTURE_ENCODING')
        self.manifest['encoding'] = 'srgb'
        for number in range(1003, 1008): self.add(number)
        self.error('UDIM_LIMIT', limits=t.Limits(working_bytes=400))

    def test_invalid_role_type(self):
        self.add(1001)
        self.manifest['role'] = []
        self.error('UDIM_MANIFEST')

    @requires_tile_reads
    def test_mesh_mapping_receipt_shared_integer_edge_and_asymmetric_atlas_samples(self):
        # Distinct colors across rows make row direction and tile placement
        # observable after atlas decode.
        colors = {1001: (220, 30, 20), 1002: (170, 160, 20),
                  1011: (30, 40, 220)}
        for number, color in colors.items():
            self.add(number, solid_image(color))
        uvs = [[0.2, 0.2], [1.0, 0.2], [0.2, 0.8],
               [1.0, 0.2], [1.8, 0.2], [1.8, 0.8],
               [.2, 1.2], [.8, 1.2], [.2, 1.8]]
        triangles = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        before_uvs = [row[:] for row in uvs]
        before_triangles = [row[:] for row in triangles]
        result = u.convert_udim_mesh(self.root, self.manifest, uvs, triangles)
        self.assertEqual(result['receipt']['tiles'], [1001, 1002, 1011])
        self.assertEqual(result['receipt']['missing_tiles'], [1012])
        self.assertEqual(uvs, before_uvs)
        self.assertEqual(triangles, before_triangles)
        self.assertEqual(len(result['uvs']), 3)
        # The edge u=1 is assigned by each face's interior on either side.
        self.assertAlmostEqual(result['uvs'][0][1][0], .5)
        self.assertAlmostEqual(result['uvs'][1][0][0], .5)

    @requires_tile_reads
    def test_mesh_shared_border_and_sparse_hole_sampling(self):
        colors = {1001: (220, 30, 20), 1002: (170, 160, 20), 1011: (30, 40, 220)}
        for number, color in colors.items():
            self.add(number, solid_image(color))
        # Left and right faces meet at u=1.0; that shared border is resolved
        # independently from each triangle's interior.
        uvs = [[.2, .2], [1., .2], [.2, .8], [1., .2], [1.8, .2], [1.8, .8],
               [.2, 1.2], [.8, 1.2], [.2, 1.8]]
        triangles = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        result = u.convert_udim_mesh(self.root, self.manifest, uvs, triangles)
        self.assertEqual(result['receipt']['missing_tiles'], [1012])
        atlas = t.decode_texture(result['receipt']['png'], role='base-color', encoding='srgb')
        for face, expected_color in enumerate((colors[1001], colors[1002], colors[1011])):
            mapped = [sum(result['uvs'][face][i][axis] for i in range(3)) / 3 for axis in (0, 1)]
            # Locate a source UV strictly inside the corresponding tile and
            # compare the atlas sample; nearest pixel avoids filter ambiguity.
            cols, rows = result['receipt']['columns'], result['receipt']['rows']
            x = min(atlas.width - 1, int(mapped[0] * atlas.width))
            y = atlas.height - 1 - min(atlas.height - 1, int(mapped[1] * atlas.height))
            source = t.decode_texture(solid_image(expected_color), role='base-color', encoding='srgb')
            self.assertTrue((atlas.pixels[y, x, :3] == source.pixels[1, 1, :3]).all())

    @requires_tile_reads
    def test_mesh_rejects_missing_straddling_bad_indices_and_nonfinite(self):
        self.add(1001)
        valid = [[.2, .2], [.8, .2], [.2, .8]]
        self.mesh_error('TEXTURE_UV', valid, [[0, 1, 4]])
        self.mesh_error('UDIM_TILE', [[1.2, .2], [1.8, .2], [1.2, .8]], [[0, 1, 2]])
        self.mesh_error('UDIM_TILE', [[.2, .2], [1.2, .2], [.2, .8]], [[0, 1, 2]])
        self.mesh_error('TEXTURE_UV', [[.2, .2], [float('nan'), .2], [.2, .8]], [[0, 1, 2]])
        self.mesh_error('TEXTURE_UV', [[.2, .2], [.8, .2], [.2, .8]], [[0, 0, 2]])

    @requires_tile_reads
    def test_symlink_rejected(self):
        self.add(1001)
        path = self.root / 'maps/tile.1001.png'
        path.unlink()
        try: path.symlink_to(self.root / 'outside')
        except OSError: self.skipTest('symlinks unavailable')
        self.error('UDIM_FILE')

    @requires_tile_reads
    def test_descriptor_failures_are_reported_and_acquired_descriptors_closed(self):
        self.add(1001)
        original_open, original_dup, original_close = os.open, os.dup, os.close
        for failure in ('dup', 'parent_close', 'directory_close', 'root_close', 'fdopen'):
            with self.subTest(failure=failure):
                acquired = []
                closed = []

                def track_open(*args, **kwargs):
                    fd = original_open(*args, **kwargs)
                    acquired.append(fd)
                    return fd

                def track_dup(fd):
                    if failure == 'dup':
                        raise OSError(errno.EMFILE, 'too many files')
                    duplicate = original_dup(fd)
                    acquired.append(duplicate)
                    return duplicate

                def track_close(fd):
                    closed.append(fd)
                    original_close(fd)
                    index = {'root_close': 0, 'parent_close': 1, 'directory_close': 2}.get(failure)
                    if index is not None and fd == acquired[index]:
                        raise OSError(errno.EIO, 'close failed')

                with mock.patch.object(u.os, 'open', side_effect=track_open), \
                     mock.patch.object(u.os, 'dup', side_effect=track_dup), \
                     mock.patch.object(u.os, 'close', side_effect=track_close):
                    with mock.patch.object(u.os, 'supports_dir_fd', {u.os.open}):
                        if failure == 'fdopen':
                            with mock.patch.object(u.os, 'fdopen', side_effect=OSError(errno.EMFILE, 'fdopen failed')):
                                self.error('UDIM_FILE')
                        else:
                            self.error('UDIM_FILE')
                # fdopen owns and closes the tile descriptor when it succeeds.
                if failure in ('dup', 'parent_close', 'fdopen'):
                    self.assertCountEqual(closed, acquired)


if __name__ == '__main__': unittest.main()
