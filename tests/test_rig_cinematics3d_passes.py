import array
import pathlib
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_passes as passes
from cinematics3d_passes import validate_passes


def channel(*values):
    return array.array('f', values)


def fixture():
    layout = {'beauty': ('rgba', ('R', 'G', 'B', 'A')),
              'mask': ('matte', ('coverage',)),
              'depth': ('depth', ('Z',)),
              'normal': ('normal', ('X', 'Y', 'Z')),
              'motion': ('vector', ('X', 'Y'))}
    values = {'beauty': (channel(4, 0), channel(0, 0), channel(0, 0), channel(1, 0)),
              'mask': (channel(1, 0),), 'depth': (channel(2, 0),),
              'normal': (channel(0, 0), channel(1, 1), channel(0, 0)),
              'motion': (channel(-3, 0), channel(2, 0))}
    buffers = {name: {'kind': kind, 'channels': dict(zip(names, values[name])),
                      'width': 2, 'height': 1, 'camera': 'camera', 'frame': 4,
                      'view_layer': 'main'} for name, (kind, names) in layout.items()}
    return layout, buffers


class PassTests(unittest.TestCase):
    def test_aligned_hdr_signed_and_background(self):
        layout, buffers = fixture()
        buffers['normal']['channels']['Y'][1] = 0
        result = validate_passes(layout, buffers, visibility='mask')
        self.assertEqual(result['motion']['X'][0], -3)
        self.assertEqual(result['beauty']['R'][0], 4)
        self.assertEqual(result['mask']['coverage'][1], 0)

    def test_missing_and_swapped_channels(self):
        layout, buffers = fixture()
        validate_passes(layout, buffers)
        del buffers['mask']
        with self.assertRaisesRegex(ValueError, 'Requested pass names'): validate_passes(layout, buffers)
        layout, buffers = fixture()
        validate_passes(layout, buffers)
        channels = buffers['motion']['channels']
        buffers['motion']['channels'] = {'Y': channels['Y'], 'X': channels['X']}
        with self.assertRaisesRegex(ValueError, 'Channel names or order'): validate_passes(layout, buffers)
        layout, buffers = fixture()
        validate_passes(layout, buffers)
        del buffers['motion']['channels']['Y']
        with self.assertRaisesRegex(ValueError, 'Channel names or order'): validate_passes(layout, buffers)

    def test_identity_dimensions_and_bytes(self):
        for field, value in [('frame', 5), ('camera', 'other'), ('view_layer', 'other'), ('width', 1)]:
            layout, buffers = fixture()
            validate_passes(layout, buffers)
            buffers['motion'][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Pass dimensions or frame identity differ'): validate_passes(layout, buffers)
        layout, buffers = fixture()
        validate_passes(layout, buffers)
        buffers['depth']['channels']['Z'] = bytes(8)
        with self.assertRaisesRegex(ValueError, 'Channel must be contiguous'): validate_passes(layout, buffers)
        layout, buffers = fixture()
        validate_passes(layout, buffers)
        buffers['depth']['channels']['Z'] = array.array('d', [1, 0])
        with self.assertRaisesRegex(ValueError, 'Channel must be contiguous'): validate_passes(layout, buffers)

    def test_invalid_values(self):
        for name, ch, value in [('normal', 'Y', .5), ('depth', 'Z', float('nan')),
                                ('depth', 'Z', -1), ('mask', 'coverage', 1.1),
                                ('beauty', 'A', -0.1)]:
            layout, buffers = fixture()
            buffers[name]['channels'][ch][0] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                validate_passes(layout, buffers, visibility='mask')

    def test_zero_data_is_not_missing(self):
        layout = {'mask': ('matte', ('coverage',))}
        _, buffers = fixture()
        self.assertEqual(validate_passes(layout, {'mask': buffers['mask']})['mask']['coverage'][1], 0)
        with self.assertRaises(ValueError): validate_passes(layout, {})



class PreflightTests(unittest.TestCase):
    def test_all_metadata_checked_before_decoding(self):
        for change in ('identity', 'visibility'):
            with self.subTest(change=change):
                layout, buffers = fixture()
                visibility = None
                if change == 'identity':
                    buffers['motion']['frame'] += 1
                else:
                    visibility = 'beauty'
                with patch.object(passes, '_samples') as spy:
                    with self.assertRaises(ValueError):
                        validate_passes(layout, buffers, visibility=visibility)
                    spy.assert_not_called()

if __name__ == '__main__':
    unittest.main()
