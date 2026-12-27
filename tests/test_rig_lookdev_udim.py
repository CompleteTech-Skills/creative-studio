import hashlib
import io
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from PIL import Image
from rig_errors import RigError
import lookdev_udim as u
import lookdev_textures as t


def image(mode='RGB', size=(2, 2)):
    out = io.BytesIO()
    Image.new(mode, size).save(out, format='PNG')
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

    def test_sparse_tiles_feed_atlas_in_sorted_order(self):
        self.add(1011)
        self.add(1002)
        tiles = self.verify()
        self.assertEqual(list(tiles), [1002, 1011])
        self.assertEqual(t.atlas_udim(tiles)['missing_tiles'], [1001, 1012])

    def test_duplicate_id(self):
        self.add(1001)
        self.manifest['tiles'].append(dict(self.manifest['tiles'][0]))
        self.error('UDIM_MANIFEST')

    def test_missing_and_changed(self):
        self.add(1001)
        path = self.root / 'maps/tile.1001.png'
        path.unlink()
        self.error('UDIM_FILE')
        path.write_bytes(image(size=(3, 2)))
        self.error('UDIM_HASH')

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
        for pattern in ('../<UDIM>.png', '/<UDIM>.png', 'x.png', '<UDIM><UDIM>.png'):
            self.manifest['pattern'] = pattern
            with self.subTest(pattern=pattern):
                with self.assertRaises(RigError): self.verify()
        self.manifest['pattern'] = 'maps/tile.<UDIM>.png'
        self.manifest['tiles'][0]['id'] = 1100
        self.error('UDIM_MANIFEST')

    def test_role_encoding_and_memory_limit(self):
        self.add(1001)
        self.add(1002)
        self.manifest['encoding'] = 'data'
        self.error('TEXTURE_ENCODING')
        self.manifest['encoding'] = 'srgb'
        for number in range(1003, 1008): self.add(number)
        self.error('UDIM_LIMIT', limits=t.Limits(working_bytes=400))
        self.manifest['role'] = []
        self.error('UDIM_MANIFEST')

    def test_symlink_rejected(self):
        self.add(1001)
        path = self.root / 'maps/tile.1001.png'
        path.unlink()
        try: path.symlink_to(self.root / 'outside')
        except OSError: self.skipTest('symlinks unavailable')
        self.error('UDIM_FILE')


if __name__ == '__main__': unittest.main()
