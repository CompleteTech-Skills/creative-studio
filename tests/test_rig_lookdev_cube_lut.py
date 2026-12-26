"""Strict .cube parsing, tetrahedral lookup and analytic LUT generation."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from rig_errors import RigError
import lookdev_cube_lut as cube

ROWS = [f'{r} {g} {b}' for b in (0, 1) for g in (0, 1) for r in (0, 1)]


def text(header=('LUT_3D_SIZE 2',), rows=ROWS, ending='\n'):
    return (ending.join((*header, *rows)) + ending).encode('latin-1')


def scalar_tetrahedral(lut, color):
    """The textbook six-case formula, written independently of the module."""
    n = lut.size
    position = [(min(max(v, a), b) - a) / (b - a) * (n - 1)
                for v, a, b in zip(color, lut.domain_min, lut.domain_max)]
    base = [min(int(p), n - 2) for p in position]
    r, g, b = (p - i for p, i in zip(position, base))
    def at(i, j, k):
        return lut.table[base[2] + k, base[1] + j, base[0] + i]
    black, white = at(0, 0, 0), at(1, 1, 1)
    if r > g:
        if g > b:
            return (1-r)*black + (r-g)*at(1, 0, 0) + (g-b)*at(1, 1, 0) + b*white
        if r > b:
            return (1-r)*black + (r-b)*at(1, 0, 0) + (b-g)*at(1, 0, 1) + g*white
        return (1-b)*black + (b-r)*at(0, 0, 1) + (r-g)*at(1, 0, 1) + g*white
    if b > g:
        return (1-b)*black + (b-g)*at(0, 0, 1) + (g-r)*at(0, 1, 1) + r*white
    if b > r:
        return (1-g)*black + (g-b)*at(0, 1, 0) + (b-r)*at(0, 1, 1) + r*white
    return (1-g)*black + (g-r)*at(0, 1, 0) + (r-b)*at(1, 1, 0) + b*white


class CubeTests(unittest.TestCase):
    def rejects(self, code, action, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            action(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, str(caught.exception))
        return caught.exception

    def random_lut(self, size=5, **domain):
        return cube.CubeLUT(np.random.default_rng(7).uniform(-2, 9, (size, size, size, 3)), **domain)


class DocumentationTests(unittest.TestCase):
    def test_guide_qualifies_diagonal_lookup_by_normalized_coordinates(self):
        guide = Path(cube.__file__).parents[1] / 'references' / 'lookdev-cube-lut.md'
        self.assertRegex(guide.read_text(encoding='utf-8'),
                         r'Equal normalized RGB\s+coordinates[^.]+diagonal')

    def test_agx_curve_credits_three_js_and_explains_filament_difference(self):
        module = Path(cube.__file__)
        guide = module.parents[1] / 'references' / 'lookdev-cube-lut.md'
        guide_text = guide.read_text(encoding='utf-8')
        row = next(line for line in guide_text.splitlines() if line.startswith('| `agx_punchy_curve` |'))
        comment = next(line for line in module.read_text(encoding='utf-8').splitlines()
                       if line.startswith('# AgX matrices and curve fit'))
        for attribution in (row, comment):
            with self.subTest(attribution=attribution):
                self.assertIn('three.js', attribution)
                self.assertNotIn('Filament', attribution)
        self.assertRegex(guide_text, r"Filament's punchy look[^.]*different curve[^.]*luma before[^.]*power")

    def test_apply_cube_help_names_the_generated_tone_maps_input_encoding(self):
        self.assertIn("lut_encoding='log2-srgb'", cube.apply_cube.__doc__)
        self.assertIn('GENERATORS', cube.apply_cube.__doc__)


class ParserTests(CubeTests):
    def test_red_varies_fastest_and_defaults_are_the_unit_domain(self):
        lut = cube.parse_cube(text())
        self.assertEqual((lut.size, lut.title, lut.domain_min, lut.domain_max),
                         (2, '', (0.0,) * 3, (1.0,) * 3))
        for r, g, b in itertools.product((0, 1), repeat=3):
            self.assertEqual(lut.table[b, g, r].tolist(), [r, g, b])
        self.assertFalse(lut.table.flags.writeable)

    def test_header_comments_spacing_and_line_endings(self):
        header = ('# made by hand', '', ' TITLE "Warm # look"', 'DOMAIN_MIN -1 0 .5',
                  'DOMAIN_MAX 1e0\t2. +4', 'LUT_3D_SIZE 2')
        for ending in ('\n', '\r\n'):
            with self.subTest(ending=ending):
                lut = cube.parse_cube(text(header, [ROWS[0] + ' ', '# between rows', '', *ROWS[1:]], ending))
                self.assertEqual(lut.title, 'Warm # look')
                self.assertEqual((lut.domain_min, lut.domain_max), ((-1.0, 0.0, 0.5), (1.0, 2.0, 4.0)))

    def test_resolve_input_range_sets_the_domain(self):
        lut = cube.parse_cube(text(('LUT_3D_SIZE 2', 'LUT_3D_INPUT_RANGE -0.5 4')))
        self.assertEqual((lut.domain_min, lut.domain_max), ((-0.5,) * 3, (4.0,) * 3))
        self.rejects('CUBE_DOMAIN', cube.parse_cube,
                     text(('LUT_3D_SIZE 2', 'LUT_3D_INPUT_RANGE 0 1', 'DOMAIN_MAX 1 1 1')))

    def test_hdr_and_negative_values_survive_a_byte_stable_round_trip(self):
        lut = self.random_lut(domain_min=(-0.1, 0, 0), domain_max=(1/3, 16, 65504), title='HDR')
        data = cube.serialize_cube(lut)
        again = cube.parse_cube(data)
        np.testing.assert_array_equal(again.table, lut.table)
        self.assertEqual((again.domain_min, again.domain_max, again.title),
                         (lut.domain_min, lut.domain_max, lut.title))
        self.assertEqual(cube.serialize_cube(again), data)
        zeros = np.zeros((2, 2, 2, 3))
        self.assertEqual(cube.serialize_cube(cube.CubeLUT(-zeros)), cube.serialize_cube(cube.CubeLUT(zeros)))

    def test_rejects_malformed_and_truncated_tables(self):
        size = 'LUT_3D_SIZE 2'
        cases = {
            'missing row': ('CUBE_TRUNCATED', text(rows=ROWS[:-1])),
            'no rows': ('CUBE_TRUNCATED', text(rows=[])),
            'cut inside the last number': ('CUBE_TRUNCATED', text(rows=[*ROWS[:-1], '1 1 0.95'])[:-2]),
            'extra row': ('CUBE_ROWS', text(rows=[*ROWS, '1 1 1'])),
            'two numbers': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1'])),
            'four numbers': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 1 1'])),
            'text in a row': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 x'])),
            'trailing comment': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 1 # end'])),
            'comma decimals': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1,0 1,0 1,0'])),
            'underscore digits': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 1_0'])),
            'hexadecimal': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 0x1'])),
            'nan': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 nan'])),
            'minus infinity': ('CUBE_ROW', text(rows=[*ROWS[:-1], '1 1 -inf'])),
            'overflow': ('CUBE_VALUE', text(rows=[*ROWS[:-1], '1 1 1e999'])),
            'excessive value': ('CUBE_VALUE', text(rows=[*ROWS[:-1], '1 1 1e10'])),
            'size missing': ('CUBE_SIZE', text(header=(), rows=['TITLE "x"'])),
            'size after rows': ('CUBE_SIZE', text(header=(), rows=[*ROWS, size])),
            'keyword after rows': ('CUBE_KEYWORD', text(rows=[ROWS[0], 'TITLE "x"', *ROWS[1:]])),
            'repeated keyword': ('CUBE_KEYWORD', text((size, size))),
            'unknown keyword': ('CUBE_KEYWORD', text((size, 'LUT_4D_SIZE 2'))),
            '1D table': ('CUBE_1D', text(('LUT_1D_SIZE 8',))),
            '1D shaper': ('CUBE_1D', text(('LUT_1D_SIZE 2', size))),
            'unquoted title': ('CUBE_TITLE', text((size, 'TITLE look'))),
            'one quote': ('CUBE_TITLE', text((size, 'TITLE "'))),
            'inner quote': ('CUBE_TITLE', text((size, 'TITLE "a"b"'))),
            'long title': ('CUBE_TITLE', text((size, 'TITLE "' + 'x' * 201 + '"'))),
            'short domain': ('CUBE_DOMAIN', text((size, 'DOMAIN_MIN 0 0'))),
            'long range': ('CUBE_DOMAIN', text((size, 'LUT_3D_INPUT_RANGE 0 1 2'))),
            'domain without numbers': ('CUBE_DOMAIN', text((size, 'DOMAIN_MAX'))),
            'long line': ('CUBE_LIMIT', text((size, '#' + 'x' * 250))),
            'control byte': ('CUBE_TEXT', text((size, '# \x00'))),
            'non-ASCII byte': ('CUBE_TEXT', text((size, '# \xe9'))),
            'lone carriage return': ('CUBE_TEXT', text(ending='\r') + b'\n'),
            'byte order mark': ('CUBE_TEXT', b'\xef\xbb\xbf' + text()),
            'UTF-16': ('CUBE_TEXT', text().decode().encode('utf-16-le') + b'\n'),
            'empty': ('CUBE_LIMIT', b''),
            'text object': ('CUBE_INPUT', text().decode()),
        }
        for value in ('0', '1', '66', '256', '-2', '2.0', '02', '2 2', '', '9' * 100):
            cases['size ' + value[:9]] = ('CUBE_SIZE', text(('LUT_3D_SIZE ' + value,)))
        for name, (code, data) in cases.items():
            with self.subTest(name):
                self.rejects(code, cube.parse_cube, data)

    def test_every_truncation_of_a_file_is_rejected(self):
        data = text(('TITLE "x"', 'LUT_3D_SIZE 2'))
        for length in range(len(data)):
            with self.subTest(length=length), self.assertRaises(RigError):
                cube.parse_cube(data[:length])

    def test_errors_name_the_line(self):
        size = 'LUT_3D_SIZE 2'
        cases = (
            ('CUBE_ROW', text(rows=[*ROWS[:4], 'oops', *ROWS[4:]]), 6, ()),
            ('CUBE_TRUNCATED', text(rows=[*ROWS[:-1], '# end']), 9, ()),
            ('CUBE_TRUNCATED', text(ending='\r\n')[:-2], 9, ()),
            ('CUBE_SIZE', text(header=(), rows=['# comment', '']), 2, ()),
            ('CUBE_DOMAIN', text((size, 'DOMAIN_MIN 0 2 0', '# gap', 'DOMAIN_MAX 1 1 1')),
             4, ('DOMAIN_MIN (line 2)', 'DOMAIN_MAX (line 4)')),
            ('CUBE_DOMAIN', text((size, 'DOMAIN_MAX 1 1 1', 'DOMAIN_MIN 0 2 0')),
             3, ('DOMAIN_MAX (line 2)', 'DOMAIN_MIN (line 3)')),
            ('CUBE_DOMAIN', text((size, 'DOMAIN_MIN 1 1 1')), 2, ('DOMAIN_MIN (line 2)',)),
            ('CUBE_DOMAIN', text((size, 'DOMAIN_MAX 0 1 1')), 2, ('DOMAIN_MAX (line 2)',)),
            ('CUBE_DOMAIN', text((size, 'LUT_3D_INPUT_RANGE 1 0')), 2, ('LUT_3D_INPUT_RANGE (line 2)',)),
            ('CUBE_DOMAIN', text((size, 'DOMAIN_MAX 1 1 1', 'LUT_3D_INPUT_RANGE 0 1')),
             3, ('DOMAIN_MAX (line 2)', 'LUT_3D_INPUT_RANGE (line 3)')),
            ('CUBE_DOMAIN', text((size, 'LUT_3D_INPUT_RANGE 0 1', 'DOMAIN_MIN 0 0 0', 'DOMAIN_MAX 1 1 1')),
             4, ('LUT_3D_INPUT_RANGE (line 2)', 'DOMAIN_MIN (line 3)', 'DOMAIN_MAX (line 4)')),
        )
        for code, data, line, headers in cases:
            with self.subTest(code=code, data=data):
                error = self.rejects(code, cube.parse_cube, data)
                self.assertTrue(str(error).startswith(f'Line {line}:'), str(error))
                self.assertEqual(error.report['asset'], f'line {line}')
                for header in headers:
                    self.assertIn(header, str(error))
        short = self.rejects('CUBE_TRUNCATED', cube.parse_cube, text(rows=ROWS[:-1]))
        self.assertEqual((short.report['expected'], short.report['observed']), (8, 7))

    def test_rejects_domains_that_do_not_increase(self):
        for low, high in (('0 0 0', '1 0 1'), ('0 2 0', '1 1 1'), ('0 0 1', '1 1 1'), ('1 1 1', '0 0 0')):
            with self.subTest(low=low, high=high):
                self.rejects('CUBE_DOMAIN', cube.parse_cube,
                             text(('LUT_3D_SIZE 2', 'DOMAIN_MIN ' + low, 'DOMAIN_MAX ' + high)))
        self.rejects('CUBE_DOMAIN', cube.parse_cube, text(('LUT_3D_SIZE 2', 'LUT_3D_INPUT_RANGE 1 1')))
        self.rejects('CUBE_VALUE', cube.parse_cube, text(('LUT_3D_SIZE 2', 'DOMAIN_MAX 1 1 1e999')))

    def test_oversized_input_stops_early(self):
        self.rejects('CUBE_LIMIT', cube.parse_cube, b'\n' * (cube.MAX_CUBE_BYTES + 1))
        error = self.rejects('CUBE_LIMIT', cube.parse_cube, b'\n' * cube.MAX_CUBE_BYTES)
        self.assertIn(f'Line {cube.MAX_LINES + 1}:', str(error))
        # One line with no break is refused without scanning it as text.
        self.rejects('CUBE_LIMIT', cube.parse_cube, b'1' * 5_000_000 + b'\n')
        # Rows beyond the declared size stop at the first extra one.
        error = self.rejects('CUBE_ROWS', cube.parse_cube, text() + b'0 0 0\n' * 1_000_000)
        self.assertIn('Line 10:', str(error))

    def test_direct_construction_is_checked_and_copied(self):
        good = np.zeros((2, 2, 2, 3))
        lut = cube.CubeLUT(good)
        good[:] = 5
        self.assertEqual(lut.table.max(), 0)
        for shape in ((2, 2, 3), (2, 2, 3, 3), (1, 1, 1, 3), (2, 2, 2, 4), (66, 66, 66, 3)):
            with self.subTest(shape=shape):
                self.rejects('CUBE_SIZE', cube.CubeLUT, np.zeros(shape))
        for value in (np.nan, np.inf, 1e10):
            with self.subTest(value=value):
                self.rejects('CUBE_VALUE', cube.CubeLUT, np.full((2, 2, 2, 3), value))
        self.rejects('CUBE_TABLE', cube.CubeLUT, np.zeros((2, 2, 2, 3), complex))
        self.rejects('CUBE_TABLE', cube.CubeLUT, good.tolist())
        self.rejects('CUBE_DOMAIN', cube.CubeLUT, good, domain_max=(1, float('nan'), 1))
        self.rejects('CUBE_DOMAIN', cube.CubeLUT, good, domain_min=(0, 0))
        for title in ('a"b', 'a\nLUT_3D_SIZE 9', 'caf\xe9', 'x' * 201, 'x\n', None):
            with self.subTest(title=title):
                self.rejects('CUBE_TITLE', cube.CubeLUT, good, title=title)


class LookupTests(CubeTests):
    def test_identity_17_reproduces_ramps(self):
        lut = cube.parse_cube(cube.serialize_cube(cube.generate_cube('identity', size=17)))
        ramp = np.linspace(0, 1, 1001)
        flat = np.zeros_like(ramp)
        ramps = [np.stack(c, axis=-1) for c in ((ramp, ramp, ramp), (ramp, flat, flat), (flat, ramp, flat),
                                                (flat, flat, ramp), (ramp, ramp[::-1], ramp ** 2))]
        ramps.append(np.random.default_rng(1).random((20000, 3)))
        for index, values in enumerate(ramps):
            for dtype in (np.float32, np.float64):
                with self.subTest(index=index, dtype=dtype.__name__):
                    pixels = values.astype(dtype)
                    result = cube.apply_cube(lut, pixels)
                    self.assertEqual(result.dtype, dtype)
                    self.assertLessEqual(np.abs(result - pixels).max(), 1e-6)

    def test_identity_preserves_non_native_byte_order_and_alpha(self):
        lut = cube.generate_cube('identity', size=17)
        for scalar in (np.float32, np.float64):
            dtype = np.dtype(scalar).newbyteorder('S')
            for channels in (3, 4):
                with self.subTest(dtype=dtype, channels=channels):
                    pixels = np.array([[0.25, 0.5, 0.75, 1.25][:channels]], dtype=dtype)
                    result = cube.apply_cube(lut, pixels)
                    self.assertEqual(result.dtype, dtype)
                    np.testing.assert_array_equal(result, pixels)

    def test_matches_the_textbook_tetrahedral_formula(self):
        lut = self.random_lut(domain_min=(-1, 0, 0.25), domain_max=(1, 2, 8))
        colors = np.random.default_rng(3).uniform((-1.5, -0.5, 0), (1.5, 2.5, 9), (3000, 3))
        # Equal fractions sit on the faces that neighbouring tetrahedra share.
        ties = np.array(list(itertools.product((-1, -0.75, 0, 0.75, 1), (0, 0.25, 1, 1.75, 2), (0.25, 8))), float)
        colors = np.concatenate((colors, ties))
        expected = np.array([scalar_tetrahedral(lut, color) for color in colors])
        np.testing.assert_allclose(cube.apply_cube(lut, colors), expected, rtol=0, atol=1e-12)

    def test_lattice_points_are_exact_and_outside_values_clamp(self):
        lut = self.random_lut()
        points = np.array(list(itertools.product(range(5), repeat=3)))
        np.testing.assert_array_equal(cube.apply_cube(lut, points / 4),
                                      lut.table[points[:, 2], points[:, 1], points[:, 0]])
        outside = np.array([[-3.0, 0.5, 2.0], [1e30, -1e30, 0.25]])
        np.testing.assert_array_equal(cube.apply_cube(lut, outside), cube.apply_cube(lut, np.clip(outside, 0, 1)))

    def test_neutral_input_only_reads_the_neutral_diagonal(self):
        table = np.full((5, 5, 5, 3), 9.0)
        for i in range(5):
            table[i, i, i] = i / 4
        gray = np.repeat(np.linspace(0, 1, 333)[:, None], 3, axis=1)
        np.testing.assert_allclose(cube.apply_cube(cube.CubeLUT(table), gray), gray, atol=1e-12)

    def test_gray_can_use_off_diagonal_vertices_with_uneven_domains(self):
        table = np.ones((2, 2, 2, 3))
        table[0, 0, 0] = table[1, 1, 1] = 0
        lut = cube.CubeLUT(table, domain_max=(1, 2, 4))
        np.testing.assert_array_equal(cube.apply_cube(lut, np.array([0.5, 0.5, 0.5])), [0.375] * 3)

    def test_alpha_is_copied_and_input_is_untouched(self):
        lut = self.random_lut()
        pixels = np.random.default_rng(4).random((300, 260, 4)).astype(np.float32)
        before = pixels.copy()
        result = cube.apply_cube(lut, pixels)
        np.testing.assert_array_equal(pixels, before)
        np.testing.assert_array_equal(result[..., 3], pixels[..., 3])
        # 78,000 pixels span two blocks: each pixel must not depend on its block.
        np.testing.assert_array_equal(result[-1], cube.apply_cube(lut, pixels[-1]))
        np.testing.assert_array_equal(result, cube.apply_cube(lut, pixels))
        # The memory layout of the input must not matter.
        for layout in (np.asfortranarray(pixels), pixels[:, :].transpose(1, 0, 2).copy().transpose(1, 0, 2)):
            np.testing.assert_array_equal(cube.apply_cube(lut, layout), result)
        np.testing.assert_array_equal(cube.apply_cube(lut, pixels[::2, ::-3]), result[::2, ::-3])
        self.assertEqual(cube.apply_cube(lut, np.zeros((0, 3))).shape, (0, 3))

    def test_encodings_convert_before_the_lookup(self):
        lut = cube.generate_cube('identity', size=33)
        linear = np.array([[0.0, 0.18, 1.0], [0.5, 0.02, 0.9]])
        encoded = cube.linear_to_srgb(linear)
        def apply(pixels, **encodings):
            return cube.apply_cube(lut, pixels, **encodings)
        np.testing.assert_allclose(apply(linear, lut_encoding='srgb'), encoded, atol=1e-9)
        np.testing.assert_allclose(apply(encoded, pixel_encoding='srgb', lut_encoding='linear-srgb'), linear, atol=1e-9)
        np.testing.assert_allclose(apply(encoded, pixel_encoding='srgb'), encoded, atol=1e-9)
        log = apply(linear, lut_encoding='log2-srgb')
        self.assertEqual(log[0, 0], 0)
        self.assertAlmostEqual(log[0, 2], 12.47393 / 16.499999, places=6)
        np.testing.assert_allclose(apply(log, pixel_encoding='log2-srgb', lut_encoding='linear-srgb'), linear, atol=1e-8)

    def test_wide_srgb_domain_receives_converted_hdr_values(self):
        low = (-200_000, 0, 0)
        high = (200_000, 1_000_000_000, 200_000)
        table = cube.parse_cube(text()).table * (np.array(high) - low) + low
        lut = cube.CubeLUT(table, domain_min=low, domain_max=high)
        pixels = np.array([[1e12, 1e21, 1e12], [-1e4, np.finfo(np.float64).max, 1e15]])
        expected = [[1.055 * value ** (1 / 2.4) - 0.055 for value in pixels[0]],
                    [-129_200, high[1], high[2]]]
        with np.errstate(over='raise', invalid='raise'):
            result = cube.apply_cube(lut, pixels, lut_encoding='srgb')
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-9)

    def test_extreme_finite_pixels_clamp_without_overflow(self):
        lut = cube.generate_cube('identity', size=17)
        pixels = np.array([[1.7e308, -1.7e308, 0]])
        with np.errstate(all='raise'):
            for source, target in itertools.product(cube.ENCODINGS, repeat=2):
                with self.subTest(source=source, target=target):
                    result = cube.apply_cube(lut, pixels, pixel_encoding=source, lut_encoding=target)
                    np.testing.assert_allclose(result, [[1, 0, 0]], atol=1e-9)

    def test_rejects_unusable_pixels_and_encodings(self):
        lut = cube.generate_cube('identity', size=17)
        for pixels in ([[0, 0, 0]], np.zeros((4, 3), np.uint8), np.zeros((4, 3), np.float16), np.zeros((4, 2)),
                       np.float64(1), np.array([[0, np.nan, 0]]), np.array([[0, 0, 0, np.inf]])):
            with self.subTest(pixels=repr(pixels)):
                self.rejects('CUBE_PIXELS', cube.apply_cube, lut, pixels)
        for key in ('pixel_encoding', 'lut_encoding'):
            self.rejects('CUBE_ENCODING', cube.apply_cube, lut, np.zeros((1, 3)), **{key: 'rec709'})
        self.rejects('CUBE_INPUT', cube.apply_cube, 'identity', np.zeros((1, 3)))
        self.rejects('CUBE_INPUT', cube.serialize_cube, lut.table)

    def test_rejects_arrays_as_encodings(self):
        lut = cube.generate_cube('identity', size=17)
        pixels = np.zeros((1, 3))
        for key in ('pixel_encoding', 'lut_encoding'):
            for value in (np.array(['linear-srgb', 'srgb']), np.array(['linear-srgb']), np.array('linear-srgb')):
                with self.subTest(parameter=key, value=value):
                    self.rejects('CUBE_ENCODING', cube.apply_cube, lut, pixels, **{key: value})


class GeneratorTests(CubeTests):
    def test_generated_files_round_trip_at_every_size(self):
        for kind in cube.GENERATORS:
            for size in (17, 33):
                with self.subTest(kind=kind, size=size):
                    lut = cube.generate_cube(kind, size=size)
                    data = cube.serialize_cube(lut)
                    self.assertEqual(lut.size, size)
                    self.assertTrue(lut.title.startswith(kind))
                    np.testing.assert_array_equal(cube.parse_cube(data).table, lut.table)
                    self.assertEqual(cube.serialize_cube(cube.generate_cube(kind, size=size)), data)
        # The largest supported table has to fit the parser's own byte limit.
        lut = cube.generate_cube('srgb_to_acescg_matrix', size=65)
        np.testing.assert_array_equal(cube.parse_cube(cube.serialize_cube(lut)).table, lut.table)

    def test_acescg_matrix_follows_from_the_published_primaries(self):
        def to_xyz(primaries, white):
            columns = np.array([[x / y, 1, (1 - x - y) / y] for x, y in primaries]).T
            target = np.array([white[0] / white[1], 1, (1 - white[0] - white[1]) / white[1]])
            return columns * np.linalg.solve(columns, target), target
        srgb, d65 = to_xyz(((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), (0.3127, 0.3290))
        ap1, d60 = to_xyz(((0.713, 0.293), (0.165, 0.830), (0.128, 0.044)), (0.32168, 0.33767))
        cone = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
        adapt = np.linalg.inv(cone) @ np.diag((cone @ d60) / (cone @ d65)) @ cone
        np.testing.assert_allclose(cube.SRGB_TO_ACESCG, np.linalg.inv(ap1) @ adapt @ srgb, atol=1e-9)

    def test_acescg_lut_is_exact_because_the_transform_is_linear(self):
        for domain_max in (1, 16.0):
            lut = cube.generate_cube('srgb_to_acescg_matrix', size=17, domain_max=domain_max)
            colors = np.random.default_rng(5).random((5000, 3)) * domain_max
            expected = colors @ np.array(cube.SRGB_TO_ACESCG).T
            np.testing.assert_allclose(cube.apply_cube(lut, colors), expected, atol=1e-9)
            np.testing.assert_allclose(cube.apply_cube(lut, np.ones((1, 3))), 1, atol=1e-9)

    def test_tone_maps_match_pinned_reference_colors(self):
        # Computed from the published formulas with plain Python floats.
        for function, expected in ((cube.aces_filmic, ACES_REFERENCE), (cube.agx_punchy, AGX_REFERENCE)):
            for color, value in expected.items():
                with self.subTest(function=function.__name__, color=color):
                    np.testing.assert_allclose(function(np.array(color)), value, atol=1e-6)

    def test_tone_map_luts_follow_their_formula_over_hdr_input(self):
        colors = np.exp2(np.random.default_rng(6).uniform(-8, 4, (20000, 3)))
        for kind, function in (('aces_filmic_tonemap', cube.aces_filmic), ('agx_punchy_curve', cube.agx_punchy)):
            errors = []
            for size in (17, 33):
                lut = cube.generate_cube(kind, size=size)
                graded = cube.apply_cube(lut, colors, lut_encoding='log2-srgb')
                errors.append(np.abs(graded - function(colors)))
                self.assertGreaterEqual(graded.min(), 0)
                self.assertLessEqual(graded.max(), 1)
            with self.subTest(kind=kind, means=[e.mean() for e in errors]):
                self.assertLess(errors[1].mean(), 0.0025)
                self.assertLess(np.quantile(errors[1], 0.99), 0.025)
                self.assertLess(errors[1].mean(), errors[0].mean() / 2)

    def test_tone_maps_keep_black_and_rise_on_the_gray_axis(self):
        gray = np.concatenate(([0], np.exp2(np.linspace(-12, 4, 400))))
        gray = np.repeat(gray[:, None], 3, axis=1)
        for kind in ('aces_filmic_tonemap', 'agx_punchy_curve'):
            with self.subTest(kind=kind):
                graded = cube.apply_cube(cube.generate_cube(kind), gray, lut_encoding='log2-srgb')
                self.assertEqual(graded[0].tolist(), [0, 0, 0])
                self.assertGreaterEqual(np.diff(graded, axis=0).min(), 0)
                self.assertGreater(graded[-1].min(), 0.99)
                self.assertLess(np.ptp(graded, axis=1).max(), 1e-3)

    def test_rejects_unsupported_requests(self):
        for kind in ('filmic', '', None, ['identity']):
            self.rejects('CUBE_GENERATOR', cube.generate_cube, kind)
        for size in (2, 16, 34, 66, 33.0, True, '33'):
            self.rejects('CUBE_SIZE', cube.generate_cube, 'identity', size=size)
        for domain_max in (0, 0.5, 65505, float('nan'), float('inf'), '2', True):
            self.rejects('CUBE_DOMAIN', cube.generate_cube, 'identity', domain_max=domain_max)
        self.rejects('CUBE_DOMAIN', cube.generate_cube, 'agx_punchy_curve', domain_max=2)


ACES_REFERENCE = {
    (0.18, 0.18, 0.18): (0.35845739, 0.35845739, 0.35845567),
    (1.0, 1.0, 1.0): (0.80895403, 0.80895403, 0.80895043),
    (0.8, 0.2, 0.05): (0.77823664, 0.40660208, 0.17711625),
    (0.1, 0.4, 2.5): (0.42395171, 0.59354469, 0.93433639),
    (12.0, 9.0, 3.0): (0.99291408, 0.98645650, 0.95750609),
}
AGX_REFERENCE = {
    (0.18, 0.18, 0.18): (0.38885128, 0.38879235, 0.38880361),
    (1.0, 1.0, 1.0): (0.72924082, 0.72917225, 0.72916599),
    (0.8, 0.2, 0.05): (0.78949885, 0.39724077, 0.13963068),
    (0.1, 0.4, 2.5): (0.32305215, 0.64507668, 1.00000000),
    (12.0, 9.0, 3.0): (0.99181271, 0.96558758, 0.89433473),
}

if __name__ == '__main__':
    unittest.main()
