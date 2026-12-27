"""2D sprite mesh: exact coverage, bone weights, smooth bends, bounded input."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import puppet2d_mesh as puppet

ORANGE, BLUE = (216, 96, 48, 255), (48, 96, 192, 255)
ARM = [{'id': 'upper', 'head': [30, 50], 'tail': [100, 50]},
       {'id': 'fore', 'head': [100, 50], 'tail': [170, 50], 'parent': 'upper'}]


def arm():
    """A 160x30 arm: orange up to the elbow at x=100, blue past it."""
    image = Image.new('RGBA', (200, 100))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((20, 35, 179, 64), 15, fill=ORANGE)
    image.paste(Image.composite(Image.new('RGBA', (100, 100), BLUE), Image.new('RGBA', (100, 100)),
                                image.getchannel('A').crop((100, 0, 200, 100))), (100, 0))
    return image


def outside_count(alpha):
    """Count empty pixels reachable from the border, leaving enclosed holes out."""
    padded = Image.new('L', (alpha.width + 2, alpha.height + 2))
    padded.paste(alpha.point([255 * (v > 0) for v in range(256)]), (1, 1))
    ImageDraw.floodfill(padded, (0, 0), 128)
    return padded.histogram()


def edges(mesh):
    return [pair for a, b, c in mesh.triangles for pair in ((a, b), (b, c), (c, a))]


class MeshTests(unittest.TestCase):
    def check_mesh(self, image, size):
        mesh = puppet.build_mesh(image, size)
        directed = edges(mesh)
        self.assertEqual(len(directed), len(set(directed)), 'an edge has two triangles on one side')
        rim = {(a, b) for a, b in directed if (b, a) not in set(directed)}
        self.assertEqual(rim, {pair for loop in mesh.outlines for pair in zip(loop, loop[1:] + loop[:1])})
        for triangle in mesh.triangles:
            self.assertGreater(puppet._orient(*(mesh.vertices[index] for index in triangle)), 0)
        for a, b in rim:
            self.assertLessEqual(math.dist(mesh.vertices[a], mesh.vertices[b]), size)
        # Exact pixels at rest prove that the mesh covers every visible pixel once.
        rest = puppet.render_mesh(image, mesh, mesh.vertices)
        self.assertEqual(rest.tobytes(), image.tobytes())
        return mesh

    def test_unmoved_mesh_reproduces_random_sprites_exactly(self):
        rng = random.Random(761)
        for case in range(80):
            width, height = rng.randint(1, 40), rng.randint(1, 40)
            alpha = Image.new('L', (width, height))
            draw = ImageDraw.Draw(alpha)
            for _ in range(rng.randint(1, 6)):
                x, y = rng.randint(-5, width), rng.randint(-5, height)
                box = (x, y, x + rng.randint(1, 25), y + rng.randint(1, 25))
                rng.choice((draw.ellipse, draw.rectangle))(box, fill=rng.choice((0, 1, 90, 255)))
            if case % 4 == 0:  # speckles: single pixels, pinholes and corner contacts
                alpha = Image.frombytes('L', (width, height), bytes(rng.choice((0, 7, 255)) for _ in range(width * height)))
            if alpha.getbbox() is None:
                continue
            color = Image.frombytes('RGBA', (width, height), rng.randbytes(width * height * 4))
            color.putalpha(alpha)
            sprite = Image.new('RGBA', (width, height))
            sprite.paste(color, (0, 0), alpha.point([255 * (v > 0) for v in range(256)]))
            with self.subTest(case=case):
                self.check_mesh(sprite, rng.choice((2, 5, 16)))

    def test_mesh_follows_the_silhouette_and_its_holes(self):
        image = Image.new('RGBA', (120, 90))
        draw = ImageDraw.Draw(image)
        draw.ellipse((5, 5, 84, 84), fill=ORANGE)
        draw.ellipse((25, 25, 64, 64), fill=(0, 0, 0, 0))
        draw.rectangle((90, 10, 110, 80), fill=BLUE)   # 5 px from the ring: a separate part
        mesh = self.check_mesh(image, 10)
        self.assertEqual(len(mesh.outlines), 3)
        visible = image.getchannel('A').load()
        for x, y in mesh.vertices:
            near = min(math.hypot(max(column - x, 0, x - column - 1), max(row - y, 0, y - row - 1))
                       for column in range(max(0, int(x) - 3), min(120, int(x) + 4))
                       for row in range(max(0, int(y) - 3), min(90, int(y) + 4)) if visible[column, row])
            self.assertLessEqual(near, puppet.OUTLINE_TOLERANCE + 1e-9, (x, y))
        area = sum(puppet._orient(*(mesh.vertices[i] for i in triangle)) for triangle in mesh.triangles) / 2
        covered = sum(image.getchannel('A').histogram()[1:])
        self.assertTrue(covered <= area <= 1.05 * covered, (covered, area))
        linked = {0}
        while grown := {b for a, b in edges(mesh) if a in linked} - linked:
            linked |= grown
        self.assertLess(len(linked), len(mesh.vertices))

    def test_stair_stepped_diagonals_become_straight_edges(self):
        image = Image.new('RGBA', (100, 100), ORANGE)
        ImageDraw.Draw(image).polygon(((10, 0), (90, 0), (50, 60)), fill=(0, 0, 0, 0))
        self.assertLess(len(self.check_mesh(image, 200).vertices), 24)

    def test_triangle_size_controls_density(self):
        coarse, fine = (len(puppet.build_mesh(arm(), size).triangles) for size in (16, 6))
        self.assertGreater(fine, 3 * coarse)
        self.assertEqual(puppet.build_mesh(arm()), puppet.build_mesh(arm()))

    def test_rejects_empty_and_oversized_input(self):
        with self.assertRaisesRegex(ValueError, 'empty'):
            puppet.build_mesh(Image.new('RGBA', (32, 32), (255, 0, 0, 0)))
        faint = Image.new('RGBA', (32, 32), (255, 0, 0, 9))
        self.assertTrue(puppet.build_mesh(faint).triangles)
        with self.assertRaisesRegex(ValueError, 'empty'):
            puppet.build_mesh(faint, alpha_threshold=9)
        for size in (0, 1, 2.5, True, '16', None, 10 ** 9):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'triangle_size_px'):
                puppet.build_mesh(arm(), size)
        with self.assertRaisesRegex(ValueError, 'per side'):
            puppet.build_mesh(Image.new('RGBA', (puppet.MAX_SIDE + 1, 1), ORANGE))
        checker = Image.new('RGBA', (400, 400))
        checker.putalpha(Image.frombytes('L', (400, 400), bytes(255 * ((x + y) % 2) for y in range(400) for x in range(400))))
        with mock.patch.object(puppet, 'MAX_OUTLINE_EDGES', 1000), self.assertRaisesRegex(ValueError, 'outline exceeds'):
            puppet.build_mesh(checker)
        with self.assertRaisesRegex(ValueError, 'vertices'):
            puppet.build_mesh(Image.new('RGBA', (900, 900), ORANGE), 4)


class BoneTests(unittest.TestCase):
    def test_weights_are_normalized_bounded_and_follow_the_nearest_bone(self):
        mesh = puppet.build_mesh(arm(), 8)
        bones = [{'id': str(i), 'head': [20 + 27 * i, 50], 'tail': [47 + 27 * i, 50]} for i in range(6)]
        for (x, _), row in zip(mesh.vertices, puppet.bind_bones(mesh, bones)):
            self.assertLessEqual(len(row), 4)
            self.assertAlmostEqual(sum(weight for _, weight in row), 1)
            self.assertTrue(all(0 <= weight <= 1 for _, weight in row))
            nearest = min(range(6), key=lambda i: max(20 + 27 * i - x, x - 47 - 27 * i, 0))
            self.assertAlmostEqual(row[0][1], max(weight for _, weight in row))
            self.assertAlmostEqual(dict(row)[nearest], row[0][1])
        far = [{'id': 'far', 'head': [900000, 0], 'tail': [900000, 9]}]
        self.assertEqual({row for row in puppet.bind_bones(mesh, far, falloff=16)}, {((0, 1.0),)})

    def test_pose_is_hierarchical_clockwise_and_independent_of_bone_order(self):
        upper, fore = puppet.pose_bones(ARM, {'upper': 90, 'fore': 90}, (5, 7))
        reversed_fore, _ = puppet.pose_bones(ARM[::-1], {'upper': 90, 'fore': 90}, (5, 7))
        self.assertEqual(fore, reversed_fore)

        def apply(m, x, y):
            return m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]
        for actual, expected in ((apply(upper, 100, 50), (35, 127)), (apply(fore, 100, 50), (35, 127)),
                                 (apply(fore, 170, 50), (-35, 127))):
            for a, b in zip(actual, expected):
                self.assertAlmostEqual(a, b)

    def test_rejects_malformed_bones_and_poses(self):
        good = ARM[0]
        for bones in (None, [], {}, [1], [{}], [good, good], [good] * 200, [{**good, 'extra': 1}],
                      [{**good, 'id': ''}], [{**good, 'head': [1]}], [{**good, 'head': [float('nan'), 1]}],
                      [{**good, 'head': [10 ** 400, 1]}], [{**good, 'head': [True, 1]}],
                      [{**good, 'tail': good['head']}], [{**good, 'parent': 'missing'}], [{**good, 'parent': 3}],
                      [{**good, 'parent': 'upper'}], [{**ARM[0], 'parent': 'fore'}, ARM[1]]):
            with self.subTest(bones=str(bones)[:60]), self.assertRaises(ValueError):
                puppet.load_bones(bones)
        for rotations in ({'nobody': 1}, {'fore': float('inf')}, {'fore': '45'}, {'fore': 10 ** 400}, [], None):
            with self.subTest(rotations=str(rotations)[:60]), self.assertRaises(ValueError):
                puppet.pose_bones(ARM, rotations)


class DeformationTests(unittest.TestCase):
    def test_elbow_bends_45_degrees_without_a_gap_and_keeps_its_colors(self):
        image = arm()
        result, summary = puppet.deform_sprite(image, ARM, {'fore': 45}, triangle_size_px=8, pad=30)
        self.assertFalse(summary['clipped'])
        histogram = outside_count(result.getchannel('A'))
        self.assertEqual(histogram[0], 0, 'enclosed holes')
        sprite = result.getchannel('A').point([255 * (v > 0) for v in range(256)])
        ImageDraw.floodfill(sprite, (130, 80), 128)
        self.assertEqual(sprite.histogram()[255], 0, 'the forearm separated from the upper arm')

        # Flat areas stay exact; only pixels on the color boundary may mix.
        colors = {color: count for count, color in result.getcolors(1 << 20) if color[3] == 255}
        pure = colors[ORANGE] + colors[BLUE]
        self.assertGreater(pure, .95 * sum(colors.values()))
        for red, green, blue, _ in colors:
            self.assertEqual(green, 96)
            self.assertTrue(48 <= red <= 216 and 48 <= blue <= 192)
        self.assertEqual({(r, g, b) for _, (r, g, b, a) in result.getcolors(1 << 20) if not a}, {(0, 0, 0)})

        # Both ends reach their posed places.
        half = math.sqrt(.5)
        self.assertEqual(result.getpixel((60, 80)), ORANGE)
        self.assertEqual(result.getpixel((round(130 + 60 * half), round(80 + 60 * half))), BLUE)
        self.assertEqual(result.getpixel((190, 80))[3], 0, 'the forearm left a copy behind')

    def test_centerline_turns_gradually_through_the_elbow(self):
        mesh = puppet.build_mesh(arm(), 6)
        weights = puppet.bind_bones(mesh, ARM)
        turned = puppet.deform_vertices(mesh, weights, puppet.pose_bones(ARM, {'fore': 45}))
        top = sorted((x, turned[index]) for index, (x, y) in enumerate(mesh.vertices) if y == 35 and 45 <= x <= 155)
        headings = [math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) for (_, a), (_, b) in zip(top, top[1:])]
        steps = [b - a for a, b in zip(headings, headings[1:])]
        self.assertLess(max(map(abs, steps)), 15)
        self.assertGreaterEqual(sum(5 < heading < 40 for heading in headings), 3)
        self.assertAlmostEqual(headings[0], 0, delta=3)
        self.assertAlmostEqual(headings[-1], 45, delta=3)

    def test_dual_quaternion_blend_keeps_width_at_a_sharp_bend(self):
        mesh = puppet.build_mesh(arm(), 8)
        weights, transforms = puppet.bind_bones(mesh, ARM), puppet.pose_bones(ARM, {'fore': 130})
        near = [i for i, (x, y) in enumerate(mesh.vertices) if y == 35 and abs(x - 100) < 4]
        self.assertTrue(near)

        def radius(blend):
            moved = puppet.deform_vertices(mesh, weights, transforms, blend=blend)
            return min(math.dist(moved[i], (100, 50)) for i in near)
        self.assertLess(radius('linear'), 10)
        self.assertGreater(radius('dual-quaternion'), 14.9)
        # With one bone both methods are the same rigid motion.
        alone, turn = puppet.bind_bones(mesh, ARM[:1]), puppet.pose_bones(ARM[:1], {'upper': 200}, (3, 4))
        for a, b in zip(puppet.deform_vertices(mesh, alone, turn),
                        puppet.deform_vertices(mesh, alone, turn, blend='dual-quaternion')):
            self.assertLess(math.dist(a, b), 1e-9)
        # Turning the whole arm past 180 degrees must not change the elbow's shape.
        bent = puppet.deform_vertices(mesh, weights, puppet.pose_bones(ARM, {'fore': 20}), blend='dual-quaternion')
        both = puppet.deform_vertices(mesh, weights, puppet.pose_bones(ARM, {'upper': 170, 'fore': 20}),
                                      blend='dual-quaternion')
        for a, b, c, d in zip(bent, bent[1:], both, both[1:]):
            self.assertAlmostEqual(math.dist(a, b), math.dist(c, d))
        with self.assertRaisesRegex(ValueError, 'scale or shear'):
            puppet.deform_vertices(mesh, alone, [(2, 0, 0, 0, 2, 0)], blend='dual-quaternion')

    def test_half_transparent_sprite_shows_no_triangle_seams(self):
        image = Image.new('RGBA', (90, 60), (200, 100, 50, 100))
        bones = [{'id': 'body', 'head': [45, 30], 'tail': [80, 30]}]
        result, _ = puppet.deform_sprite(image, bones, {'body': 33}, triangle_size_px=7, pad=20)
        inside = result.crop((45, 30, 85, 70))
        self.assertEqual(inside.getcolors(), [(1600, (200, 100, 50, 100))])
        # Edges fade in alpha only: color is never darkened by empty pixels.
        for _, color in result.getcolors(1 << 20):
            self.assertIn(color[:3], ((200, 100, 50), (0, 0, 0)))
        # Alpha is averaged and rounded, so the sprite keeps its total opacity.
        total = sum(value * count for value, count in enumerate(result.getchannel('A').histogram()))
        self.assertAlmostEqual(total / (90 * 60 * 100), 1, delta=.00015)

    def test_later_bones_cover_earlier_ones_where_a_limb_folds(self):
        pose = {'fore': 170}
        over, _ = puppet.deform_sprite(arm(), ARM, pose, triangle_size_px=8, pad=30)
        under, _ = puppet.deform_sprite(arm(), ARM[::-1], pose, triangle_size_px=8, pad=30)
        self.assertEqual(over.getpixel((85, 88)), BLUE)
        self.assertEqual(under.getpixel((85, 88)), ORANGE)

    def test_drawing_is_bounded_and_survives_collapsed_poses(self):
        image = arm()
        mesh = puppet.build_mesh(image)
        for x, y in ((0, 0), (1e-7, 1), (1, 1e-7), (1e6, 1e6)):
            moved = [(min(1e6, a * x), min(1e6, b * y)) for a, b in mesh.vertices]
            self.assertEqual(puppet.render_mesh(image, mesh, moved).size, image.size)
        with self.assertRaises(ValueError):
            puppet.render_mesh(image, mesh, [(float('nan'), 0)] * len(mesh.vertices))
        with mock.patch.object(puppet, 'MAX_RASTER_WORK', 1000), self.assertRaisesRegex(ValueError, 'too far'):
            puppet.render_mesh(image, mesh, mesh.vertices)
        for options in ({'size': (0, 5)}, {'size': (8000, 8000)}, {'supersample': 9}, {'offset': (0,)}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                puppet.render_mesh(image, mesh, mesh.vertices, **options)
        with self.assertRaisesRegex(ValueError, 'belong together'):
            puppet.render_mesh(image.crop((0, 0, 50, 50)), mesh, mesh.vertices)


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.sprite, self.rig = self.home / 'arm.png', self.home / 'rig.json'
        arm().save(self.sprite)
        self.rig.write_text(json.dumps({'bones': ARM}), encoding='utf-8')

    def run_main(self, *extra, sprite=None, output='bent.png'):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                puppet.main(['--sprite', str(sprite or self.sprite), '--rig', str(self.rig),
                             '--output', str(self.home / output), *extra])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_command_works_without_numpy_and_never_replaces_a_file(self):
        command = [str(ROOT / 'scripts/puppet2d_mesh.py'), '--sprite', str(self.sprite), '--rig', str(self.rig),
                   '--rotate', 'fore=-45', '--pad', '30', '--output', str(self.home / 'bent.png')]
        blocked = 'import runpy, sys; sys.modules["numpy"] = None; sys.argv = sys.argv[1:]; ' \
                  'sys.path.insert(0, sys.argv[0].rpartition("puppet2d_mesh")[0]); runpy.run_path(sys.argv[0], run_name="__main__")'
        done = subprocess.run([sys.executable, '-c', blocked, *command], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        summary = json.loads(done.stdout)
        self.assertEqual((summary['size'], summary['clipped']), ([260, 160], False))
        written = (self.home / 'bent.png').read_bytes()
        with Image.open(self.home / 'bent.png') as image:
            self.assertEqual((image.mode, image.size), ('RGBA', (260, 160)))
            self.assertEqual(image.getpixel((172, 38)), BLUE)
        code, _, error = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn('new .png file', error)
        self.assertEqual((self.home / 'bent.png').read_bytes(), written)
        self.assertEqual(sorted(path.name for path in self.home.iterdir()), ['arm.png', 'bent.png', 'rig.json'])

    def test_summary_reports_a_pose_that_leaves_the_canvas(self):
        code, out, _ = self.run_main('--rotate', 'fore=45')
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)['clipped'])

    def test_bad_input_ends_in_one_error_line_and_no_output(self):
        blank, broken, frames = (self.home / name for name in ('blank.png', 'broken.png', 'frames.png'))
        Image.new('RGBA', (8, 8)).save(blank)
        broken.write_bytes(self.sprite.read_bytes()[:90])
        Image.new('RGBA', (8, 8), 'red').save(frames, save_all=True, append_images=[Image.new('RGBA', (8, 8), 'blue')])
        cases = [({'sprite': path}, ()) for path in (blank, broken, frames, self.home / 'missing.png', self.rig)]
        cases += [({}, extra) for extra in (('--rotate', 'nobody=5'), ('--rotate', 'fore=nan'), ('--falloff', 'nan'),
                                            ('--rotate', 'fore=1', '--rotate', 'fore=2'), ('--pad', '-1'),
                                            ('--pad', '8000'), ('--triangle-size', '0'))]
        cases.append(({'output': 'bent.jpg'}, ()))
        for options, extra in cases:
            with self.subTest(options=options, extra=extra):
                code, out, error = self.run_main(*extra, **options)
                self.assertEqual((code, out, error.count('\n')), (1, '', 1), error)
        for text in ('', '[]', '{"bones": []}', '{"bones": 1, "x": 2}', '{"bones": NaN}', '[' * 5000, '{"bones":1,"bones":2}'):
            self.rig.write_text(text, encoding='utf-8')
            with self.subTest(rig=text[:30]):
                code, out, error = self.run_main()
                self.assertEqual((code, out, error.count('\n')), (1, '', 1), error)
        self.assertFalse(list(self.home.glob('bent*')))


if __name__ == '__main__':
    unittest.main()
