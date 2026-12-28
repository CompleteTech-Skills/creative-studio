"""Comic bubbles: SVG and PNG agree, tails end at the speaker, text fits, and hostile input is refused."""
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ElementTree

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'vfx2d_bubbles.py'
sys.path.insert(0, str(ROOT / 'scripts'))

from PIL import Image, ImageDraw, ImageFont

import vfx2d_bubbles
from vfx2d_bubbles import STYLES, main, render_bubble, write_bubble

FRAME, RECT, SPEAKER = (320, 200), (30, 20, 230, 110), (270, 170)
INK, FILL = (255, 0, 0, 255), (0, 255, 0, 255)


def draw(text='Did you hear that?', **options):
    return render_bubble(text, **{'speaker_xy': SPEAKER, 'bubble_rect': RECT, 'frame': FRAME, 'ink': '#ff0000',
                                  'fill': '#00ff00', **options})


def paths(svg):
    """The outline, body and text of an SVG, each a list of closed polygons; read without the script's help."""
    result = []
    for element in ElementTree.fromstring(svg).iter('{http://www.w3.org/2000/svg}path'):
        polygons = []
        for command, numbers in re.findall('([MLQZ])([^MLQZ]*)', element.get('d')):
            at = [float(number) for number in numbers.split()]
            if command == 'M':
                polygons.append([tuple(at)])
            elif command == 'L':
                polygons[-1].append(tuple(at))
            elif command == 'Q':
                x, y = polygons[-1][-1]
                for t in (.25, .5, .75, 1):
                    polygons[-1].append(tuple((1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
                                              for a, b, c in ((x, at[0], at[2]), (y, at[1], at[3]))))
        result.append(polygons)
    return result


def edges(polygons):
    return [(a, b) for polygon in polygons for a, b in zip(polygon, polygon[1:] + polygon[:1]) if a != b]


def inside(sides, x, y):
    """Nonzero winding rule, as an SVG viewer applies it."""
    turns = 0
    for (ax, ay), (bx, by) in sides:
        if (ay <= y) != (by <= y) and (ax + (y - ay) * (bx - ax) / (by - ay) > x):
            turns += 1 if by > ay else -1
    return turns != 0


def gap(sides, x, y):
    """Distance from a point to the nearest edge."""
    best = math.inf
    for (ax, ay), (bx, by) in sides:
        dx, dy = bx - ax, by - ay
        t = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(ax + t * dx - x, ay + t * dy - y))
    return best


class PictureTests(unittest.TestCase):
    def test_png_shows_what_the_svg_describes(self):
        for style in STYLES:
            svg, image, record = draw('Boo & 8!', style=style, frame=(150, 110), bubble_rect=(10, 8, 120, 70), speaker_xy=(135, 100))
            outline, body, text = map(edges, paths(svg))
            self.assertEqual(outline, body)
            self.assertIn(f'stroke-width="{2 * record["outline"]}" stroke-linejoin="round"', svg)
            seen = {}
            for y in range(0, 110, 3):
                for x in range(y % 7, 150, 5):
                    at = x + .5, y + .5
                    in_body, from_body = inside(body, *at), gap(body, *at)
                    if in_body and gap(text, *at) > 1 and from_body > 1:
                        expected = INK if inside(text, *at) else FILL
                    elif not in_body and abs(from_body - record['outline']) > 1 and from_body > 1:
                        expected = INK if from_body < record['outline'] else (0, 0, 0, 0)
                    else:
                        continue                               # too close to an edge to have one color
                    seen[expected] = seen.get(expected, 0) + 1
                    self.assertEqual(image.getpixel((x, y)), expected, (style, x, y))
            self.assertEqual(len(seen), 3)

    def test_svg_is_self_contained(self):
        for style in STYLES:
            svg, image, _ = draw(style=style)
            root = ElementTree.fromstring(svg)
            self.assertEqual((root.get('width'), root.get('height'), root.get('viewBox')), ('320', '200', '0 0 320 200'))
            self.assertEqual([element.tag.split('}')[1] for element in root], ['title', 'path', 'path', 'path'])
            self.assertEqual({name for element in root for name in element.attrib},
                             {'fill', 'stroke', 'stroke-width', 'stroke-linejoin', 'd'})
            self.assertEqual((image.mode, image.size), ('RGBA', FRAME))

    def test_markup_in_the_text_stays_text(self):
        words = '</title><script>alert("1")</script>&lt; <!-- ]]>'
        svg, _, _ = draw(words, bubble_rect=(0, 0, 320, 150))
        root = ElementTree.fromstring(svg)
        self.assertEqual([element.tag.split('}')[1] for element in root.iter()], ['svg', 'title', 'path', 'path', 'path'])
        self.assertEqual(root[0].text, words)

    def test_clear_pixels_hold_no_hidden_color(self):
        for style in STYLES:
            data = draw(style=style)[1].tobytes()
            self.assertEqual({data[at:at + 4] for at in range(0, len(data), 4) if not data[at + 3]}, {b'\0\0\0\0'})

    def test_bubble_fills_its_rectangle_and_no_more(self):
        for style in STYLES:
            for outline in (1, 3, 6):
                # Seen from the two sides that have no tail.
                box = draw(style=style, outline=outline, frame=(400, 260), bubble_rect=(90, 80, 290, 170), speaker_xy=(390, 250))[1].getbbox()
                other = draw(style=style, outline=outline, frame=(400, 260), bubble_rect=(90, 80, 290, 170), speaker_xy=(10, 10))[1].getbbox()
                spare = box[0] - 90, box[1] - 80, 290 - other[2], 170 - other[3]
                self.assertGreaterEqual(min(spare), 0, (style, outline, spare))
                self.assertLessEqual(max(spare), 2, (style, outline, spare))

    def test_colors_and_outline_are_used(self):
        _, image, record = draw(fill='#FFEE00', ink='#112233', outline=5)
        self.assertEqual((record['fill'], record['ink'], record['outline']), ('#ffee00', '#112233', 5))
        column = [image.getpixel((130, y)) for y in range(20, 28)]
        self.assertEqual(column, [(17, 34, 51, 255)] * 5 + [(255, 238, 0, 255)] * 3)


class TailTests(unittest.TestCase):
    def test_tail_ends_exactly_at_the_speaker(self):
        rect = 110, 70, 210, 130
        for style in STYLES:
            for index in range(24):
                angle = math.tau * index / 24
                speaker = 160 + 88 * math.cos(angle), 100 + 88 * math.sin(angle)
                svg, image, record = draw('Hm', style=style, bubble_rect=rect, speaker_xy=speaker)
                with self.subTest(style=style, index=index):
                    self.assertLess(math.dist(record['tail_tip'], speaker), .01)
                    body = edges(paths(svg)[1])
                    # The outline reaches the speaker, and nothing lies beyond.
                    self.assertAlmostEqual(gap(body, *speaker), record['outline'], delta=.05)
                    alpha = image.getchannel('A')
                    past = [round(speaker[i] + 3 * (math.cos(angle), math.sin(angle))[i]) for i in (0, 1)]
                    self.assertEqual(alpha.getpixel(tuple(past)), 0)
                    before = [math.floor(160 + 85.5 * math.cos(angle)), math.floor(100 + 85.5 * math.sin(angle))]
                    self.assertGreater(max(alpha.crop((before[0] - 1, before[1] - 1, before[0] + 2, before[1] + 2)).tobytes()), 250)

    def test_large_thought_dot_stroke_ends_at_the_speaker(self):
        speaker = (1613, 1027)
        svg, _, record = draw('Hm', style='thought', frame=(1800, 1100), bubble_rect=(0, 0, 1006, 1006),
                              speaker_xy=speaker, outline=3)
        self.assertEqual(record['tail_tip'], list(speaker))
        stroke = ElementTree.fromstring(svg).find('{http://www.w3.org/2000/svg}path')
        all_edges = edges(paths(svg)[0])
        self.assertFalse(inside(all_edges, *speaker))
        self.assertAlmostEqual(gap(all_edges, *speaker), float(stroke.get('stroke-width')) / 2, delta=.05)

    def test_thought_tail_uses_the_clearance_of_its_last_dot(self):
        frame, rect = (1280, 720), (900, 350, 1240, 700)
        for speaker in ((60, 700), (24, 711)):
            with self.subTest(speaker=speaker):
                svg, _, record = draw('Hm', style='thought', frame=frame, bubble_rect=rect, speaker_xy=speaker)
                rings = paths(svg)[1]
                dots = rings[-3:]
                # The earlier dots are full size, with their own room for the outline.
                for dot, fraction in zip(dots, (.085, .06, .04)):
                    xs, ys = zip(*dot)
                    self.assertAlmostEqual(max(xs) - min(xs), 2 * fraction * 334, delta=.02)
                    self.assertGreaterEqual(min(*xs, *ys), 3 - .01)
                    self.assertLessEqual(max(xs), frame[0] - 3 + .01)
                    self.assertLessEqual(max(ys), frame[1] - 3 + .01)
                tip = record['tail_tip']
                self.assertLessEqual(math.dist(tip, speaker), 6)
                if speaker == (60, 700):
                    self.assertEqual(tip, list(speaker))
                all_edges = edges(rings)
                self.assertFalse(inside(all_edges, *tip))
                self.assertAlmostEqual(gap(all_edges, *tip), record['outline'], delta=.05)

    def test_thought_tail_preserves_the_speaker_at_the_corner(self):
        speaker = (319, 199)
        svg, _, record = draw('Hm', style='thought', speaker_xy=speaker)
        tip = record['tail_tip']
        self.assertLess(math.dist(tip, speaker), 3)
        all_edges = edges(paths(svg)[1])
        self.assertFalse(inside(all_edges, *tip))
        self.assertAlmostEqual(gap(all_edges, *tip), record['outline'], delta=.05)

    def test_in_frame_tails_near_each_edge_and_corner(self):
        frame, rect, outline = (720, 560), (270, 130, 570, 415), 12
        speakers = ((0, 145), (719, 470), (210, 0), (50, 559),
                    (0, 0), (719, 0), (0, 559), (719, 559))
        for style in STYLES:
            for speaker in speakers:
                with self.subTest(style=style, speaker=speaker):
                    svg, _, record = draw('Hm', style=style, frame=frame, bubble_rect=rect,
                                          speaker_xy=speaker, outline=outline)
                    rings = paths(svg)[1]
                    xs, ys = zip(*(point for ring in rings for point in ring))
                    self.assertGreaterEqual(min(*xs, *ys), outline - .01)
                    self.assertLessEqual(max(xs), frame[0] - outline + .01)
                    self.assertLessEqual(max(ys), frame[1] - outline + .01)
                    tip = record['tail_tip']
                    last = rings[-1]
                    radius = (max(x for x, _ in last) - min(x for x, _ in last)) / 2 if style == 'thought' else 0
                    self.assertLessEqual(math.dist(tip, speaker), outline + radius + .01)
                    all_edges = edges(rings)
                    self.assertFalse(inside(all_edges, *tip))
                    self.assertAlmostEqual(gap(all_edges, *tip), outline, delta=.12)

    def test_pointed_tails_grazing_a_frame_edge_reach_the_speaker(self):
        frame, rect, speaker = (1280, 720), (900, 350, 1240, 700), (24, 719)
        for style in ('speech', 'shout'):
            with self.subTest(style=style):
                svg, _, record = draw('Hm', style=style, frame=frame, bubble_rect=rect, speaker_xy=speaker)
                tip = record['tail_tip']
                self.assertLessEqual(math.dist(tip, speaker), record['outline'])
                rings = paths(svg)[1]
                self.assertLessEqual(max(y for _, y in rings[-1]), frame[1] - record['outline'])
                all_edges = edges(rings)
                self.assertFalse(inside(all_edges, *tip))
                self.assertAlmostEqual(gap(all_edges, *tip), record['outline'], delta=.05)

    def test_frame_clearance_does_not_bury_a_pointed_tail(self):
        # Shifting the cap center inward from a frame edge can leave no exposed tail or bury tail_tip in the body stroke.
        refused = (
            ((4096, 64), (0, 0, 4096, 63), (3900, 63.9), 6),
            ((4096, 64), (0, 0, 4096, 63), (4096, 64.5), 6),
            ((1600, 64), (0, 0, 1600, 62), (1500, 63.9), 3),
            ((1600, 64), (0, 2, 1600, 64), (1500, 0.1), 3),
            ((64, 1600), (0, 0, 62, 1600), (63.9, 1500), 3),
            ((64, 1600), (2, 0, 64, 1600), (0.1, 1500), 3),
        )
        for style in ('speech', 'shout'):
            for frame, rect, speaker, outline in refused:
                with self.subTest(style=style, frame=frame, rect=rect, speaker=speaker, outline=outline):
                    with self.assertRaisesRegex(ValueError, 'no room for'):
                        draw('Hi', style=style, frame=frame, bubble_rect=rect, speaker_xy=speaker, outline=outline)
        accepted = (
            ((1600, 64), (0, 0, 1600, 59), (1500, 63.9), 3),
            ((1600, 64), (0, 5, 1600, 64), (1500, 0.1), 3),
            ((64, 1600), (0, 0, 59, 1600), (63.9, 1500), 3),
            ((64, 1600), (5, 0, 64, 1600), (0.1, 1500), 3),
        )
        for style in ('speech', 'shout'):
            for frame, rect, speaker, outline in accepted:
                with self.subTest(style=style, frame=frame, rect=rect, speaker=speaker, outline=outline):
                    svg, _, record = draw('Hi', style=style, frame=frame, bubble_rect=rect, speaker_xy=speaker, outline=outline)
                    tip = record['tail_tip']
                    rings = paths(svg)[1]
                    all_edges = edges(rings)
                    self.assertLessEqual(math.dist(tip, speaker), outline + .01)
                    self.assertFalse(inside(all_edges, *tip))
                    self.assertAlmostEqual(gap(all_edges, *tip), outline, delta=.05)
                    self.assertGreater(gap(edges(rings[:-1]), *tip), outline)

    def test_corner_clearance_keeps_the_thought_dots_separate(self):
        svg, _, record = draw('Hm', style='thought', frame=(900, 700), bubble_rect=(300, 300, 860, 660),
                              speaker_xy=(2, 2), outline=31)
        rings = paths(svg)[1]
        dots = []
        for ring in rings[-3:]:
            xs, ys = zip(*ring)
            center = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            dots.append((center, (max(xs) - min(xs)) / 2 + record['outline']))
        for (a, radius_a), (b, radius_b) in zip(dots, dots[1:]):
            self.assertGreater(math.dist(a, b), radius_a + radius_b)
        last, radius = dots[-1]
        tip = record['tail_tip']
        self.assertLessEqual(math.dist(tip, (2, 2)), radius)
        self.assertAlmostEqual(math.dist(last, tip), radius, delta=.02)
        all_edges = edges(rings)
        self.assertFalse(inside(all_edges, *tip))
        self.assertAlmostEqual(gap(all_edges, *tip), record['outline'], delta=.05)

    def test_a_pointed_tail_is_joined_and_a_thought_has_three_shrinking_dots(self):
        for style in STYLES:
            _, image, record = draw('Hm', style=style, bubble_rect=(110, 10, 210, 70), speaker_xy=(160, 180), outline=2)
            row = [image.crop((0, y, 320, y + 1)).getchannel('A').getbbox() for y in range(75, 180)]
            widths = [box[2] - box[0] if box else 0 for box in row]
            if style == 'thought':
                runs = re.findall('1+', ''.join('1' if width else '0' for width in widths))
                self.assertEqual(len(runs), 3)
                self.assertEqual(sorted(map(len, runs), reverse=True), list(map(len, runs)))
                self.assertGreater(len(runs[0]), len(runs[2]) + 3)
            else:
                self.assertTrue(all(widths))
                self.assertEqual(sorted(widths, reverse=True), widths)
                self.assertGreater(widths[0], 2 * widths[-10])

    def test_speaker_outside_the_frame_keeps_the_tail_inside(self):
        for style in STYLES:
            for index in range(24):
                angle = math.tau * index / 24
                for outline, far in ((2, 200), (5, 900_000)):
                    svg, _, record = draw('Hm', style=style, outline=outline, bubble_rect=(80, 60, 240, 140),
                                          speaker_xy=(160 + far * math.cos(angle), 100 + far * math.sin(angle)))
                    with self.subTest(style=style, index=index, outline=outline):
                        rings = paths(svg)[0]
                        xs, ys = zip(*(point for polygon in rings for point in polygon))
                        self.assertGreaterEqual(min(*xs, *ys), outline - .01)
                        self.assertLessEqual(max(xs), 320 - outline + .01)
                        self.assertLessEqual(max(ys), 200 - outline + .01)
                        x, y = record['tail_tip']
                        self.assertLess(min(x, y, 320 - x, 200 - y), 10)
                        all_edges = edges(rings)
                        self.assertFalse(inside(all_edges, x, y))
                        self.assertAlmostEqual(gap(all_edges, x, y), outline, delta=.05)

    def test_no_room_for_a_tail_is_refused(self):
        for style in STYLES:
            for options in (dict(speaker_xy=(130, 65)), dict(speaker_xy=(130, 111)), dict(speaker_xy=(30, 65)),
                            dict(bubble_rect=(0, 20, 200, 110), speaker_xy=(-50, 65))):
                with self.subTest(style=style, **options), self.assertRaisesRegex(ValueError, 'no room for'):
                    draw(style=style, **options)

    def test_short_thought_tail_shrinks_its_dots(self):
        svg, _, record = draw('Hm', style='thought', speaker_xy=(130, 155))
        self.assertEqual(record['tail_tip'], [130, 155])
        dots = [polygon for polygon in paths(svg)[1] if min(y for _, y in polygon) > 107]
        self.assertEqual(len(dots), 3)
        with self.assertRaisesRegex(ValueError, 'dots'):
            draw('Hm', style='thought', speaker_xy=(130, 132))

    def test_speaker_inside_the_outline_of_a_wide_bubble_is_refused(self):
        # The bottom stroke of this bubble spans y=110 to 120. A shallow tail
        # travels far beyond y=110 before it reaches a point inside the stroke.
        for style in STYLES:
            for y in (111, 115, 118, 119.5):
                with self.subTest(style=style, y=y), self.assertRaisesRegex(ValueError, 'no room for'):
                    draw('Hi', style=style, frame=(1600, 300), bubble_rect=(0, 0, 1600, 120),
                         speaker_xy=(1500, y), outline=10)
        svg, _, record = draw('Hi', frame=(1600, 300), bubble_rect=(0, 0, 1600, 120), speaker_xy=(1500, 160), outline=10)
        self.assertLess(math.dist(record['tail_tip'], (1500, 160)), .01)

    def test_painted_outline_is_not_counted_as_room_for_a_grazing_tail(self):
        # Just below the painted edge a grazing tail has barely any visible length.
        for style in STYLES:
            for y in (120.5, 122, 123):
                with self.subTest(style=style, y=y), self.assertRaisesRegex(ValueError, 'no room for'):
                    draw('Hi', style=style, frame=(1600, 300), bubble_rect=(0, 0, 1600, 120),
                         speaker_xy=(1500, y), outline=10)

    def test_first_thought_dot_keeps_a_gap_from_the_painted_cloud(self):
        def clearance(svg, outline):
            """Gap between the painted first dot and the painted cloud."""
            *cloud, first, _, _ = paths(svg)[1]
            xs, ys = zip(*first)
            near = 2 * outline + 5
            close = [(a, b) for a, b in edges(cloud) if min(a[0], b[0]) < max(xs) + near and max(a[0], b[0]) > min(xs) - near
                     and min(a[1], b[1]) < max(ys) + near and max(a[1], b[1]) > min(ys) - near]
            nearby = [point for ring in cloud for point in ring if (min(xs) - near < point[0] < max(xs) + near
                                                                  and min(ys) - near < point[1] < max(ys) + near)]
            first_edges = edges([first])
            return min(min(gap(close, *point) for point in first), min((gap(first_edges, *point) for point in nearby), default=math.inf)) - 2 * outline

        # Squeezed into the corner, these dots would lie over the cloud, so the tail is refused.
        with self.assertRaisesRegex(ValueError, 'no room for the dots'):
            draw('Hm', style='thought', frame=(720, 560), bubble_rect=(179, 216, 681, 537), speaker_xy=(2, 2), outline=31)
        # The cloud's stroke reaches y=110 here, so 149 leaves 39 pixels for the three dots.
        with self.assertRaisesRegex(ValueError, 'no room for'):
            draw('Hi', style='thought', speaker_xy=(130, 149), outline=3)
        svg, _, _ = draw('Hi', style='thought', speaker_xy=(130, 156), outline=3)
        self.assertGreater(clearance(svg, 3), 0)
        checked = 0
        for outline in (1, 3, 6):
            for x in range(10, 311, 50):
                for y in (118, 140, 160, 195):
                    for speaker in ((x, y), (x, 5)):
                        try:
                            svg, _, _ = draw('Hi', style='thought', speaker_xy=speaker, outline=outline)
                        except ValueError as error:
                            self.assertRegex(str(error), 'no room for')
                            continue
                        checked += 1
                        with self.subTest(outline=outline, speaker=speaker):
                            self.assertGreater(clearance(svg, outline), 0)
        self.assertGreater(checked, 40)


class TextTests(unittest.TestCase):
    TEXT = 'I told you, the kitchen door was open when we came home yesterday!'

    def test_text_lies_well_inside_the_bubble(self):
        for style in STYLES:
            for rect in (RECT, (10, 10, 90, 190), (10, 10, 310, 90), (10, 10, 180, 180)):
                for text in (self.TEXT, 'WWWWW', 'g', 'MMM\nMMM\nMMM'):
                    svg, _, record = draw(text, style=style, bubble_rect=rect, speaker_xy=(315, 195), outline=2)
                    _, body, letters = paths(svg)
                    body = edges(body)
                    xs, ys = zip(*(point for polygon in letters for point in polygon))
                    # Even the corners of the block of text keep a little air to the outline.
                    for x in (min(xs) - 2, (min(xs) + max(xs)) / 2, max(xs) + 2):
                        for y in (min(ys) - 2, (min(ys) + max(ys)) / 2, max(ys) + 2):
                            self.assertTrue(inside(body, x, y), (style, rect, text))

    def test_every_word_is_kept_in_order(self):
        for style in STYLES:
            record = draw(self.TEXT, style=style)[2]
            self.assertEqual(' '.join(record['lines']), self.TEXT)
            self.assertGreater(len(record['lines']), 1)

    def test_chosen_size_is_the_largest_that_fits(self):
        for style in STYLES:
            for text in (self.TEXT, 'Hi', 'jj', 'x', '.', 'M\nM\nM'):
                size = draw(text, style=style)[2]['font_size']
                self.assertEqual(draw(text, style=style, font_size=size)[2]['font_size'], size)
                with self.assertRaisesRegex(ValueError, f'does not fit its bubble at font size {size + 1}'):
                    draw(text, style=style, font_size=size + 1)
        # Three lines take 2 line heights and one capital, 3.1 times the size, of the 58 free pixels.
        self.assertEqual(draw('M\nM\nM')[2]['font_size'], 18)

    def test_exact_size_sets_the_letter_height(self):
        for size in (10, 30):
            _, _, letters = paths(draw('H', font_size=size)[0])
            ys = [y for _, y in letters[0]]
            self.assertAlmostEqual(max(ys) - min(ys), .7 * size, delta=.03 * size)
            self.assertAlmostEqual((max(ys) + min(ys)) / 2, 65, delta=.02)      # the middle of RECT
            xs = [x for x, _ in letters[0]]
            self.assertAlmostEqual((max(xs) + min(xs)) / 2, 130, delta=.02 * size)

    def test_line_breaks_and_spacing(self):
        self.assertEqual(draw('\n  one\ttwo \r\n\nthree\u00a0 four\n', font_size=12)[2]['lines'], ['one two', '', 'three four'])
        # A last word is not left alone when the lines can be evened out.
        self.assertEqual(draw('aaa bbb ccc ddd eee', bubble_rect=(30, 20, 132, 110), font_size=16)[2]['lines'], ['aaa bbb', 'ccc ddd', 'eee'])
        self.assertEqual(draw('aa bb cc dd', bubble_rect=(30, 20, 132, 110), font_size=16)[2]['lines'], ['aa bb', 'cc dd'])

    def test_text_that_cannot_fit_is_refused(self):
        for text in ('x' * 200, self.TEXT * 7, 'a\n' * 100 + 'a'):
            with self.assertRaisesRegex(ValueError, 'does not fit'):
                draw(text, bubble_rect=(30, 20, 130, 110))

    def test_every_letter_matches_freetype(self):
        """Outlines read by the script cover what FreeType draws from the same font."""
        font, size = vfx2d_bubbles._font(), 200
        reference = ImageFont.truetype(io.BytesIO(ImageFont.load_default(size=20).font_bytes), size,
                                       layout_engine=ImageFont.Layout.BASIC)
        self.assertGreaterEqual(set(font.widths), set(map(chr, range(32, 127))))
        for letter in font.widths:
            with self.subTest(letter=letter):
                self.assertAlmostEqual(font.widths[letter] * size / font.unit, reference.getlength(letter), delta=2)
                drawn = Image.new('L', (400, 400))
                shapes = vfx2d_bubbles._letter_rings([letter], vfx2d_bubbles.Rect(0, 0, 400, 400), font, size, 0, 0)
                drawn = vfx2d_bubbles._mask((400, 400), vfx2d_bubbles._letter_shapes(shapes))
                box = drawn.getbbox()
                expected = Image.new('L', (400, 400))
                ImageDraw.Draw(expected).text((100, 300), letter, fill=255, font=reference, anchor='ls')
                other = expected.getbbox()
                self.assertEqual(box is None, other is None)
                if box:
                    self.assertAlmostEqual(box[2] - box[0], other[2] - other[0], delta=2)
                    self.assertAlmostEqual(box[3] - box[1], other[3] - other[1], delta=2)
                    self.assertAlmostEqual(sum(drawn.tobytes()) / sum(expected.tobytes()), 1, delta=.05)


class RepeatTests(unittest.TestCase):
    def test_same_files_in_another_process(self):
        with tempfile.TemporaryDirectory() as folder:
            for style in STYLES:
                records = [write_bubble(Path(folder) / f'{style}-here', 'Look: "<&>"', speaker_xy=(-20, 90.5), bubble_rect=(60, 20, 260, 110),
                                        frame=FRAME, style=style)]
                for hash_seed in '1', '2':
                    output = Path(folder) / f'{style}-{hash_seed}'
                    done = subprocess.run([sys.executable, str(SCRIPT), '--text', 'Look: "<&>"', '--speaker=-20,90.5', '--rect',
                                           '60,20,260,110', '--frame', '320x200', '--style', style, '--output', str(output)],
                                          env={**os.environ, 'PYTHONHASHSEED': hash_seed}, capture_output=True, text=True)
                    self.assertEqual((done.returncode, done.stderr), (0, ''))
                    record = json.loads(done.stdout)
                    self.assertTrue(record.pop('ok'))
                    records.append(record)
                    self.assertEqual(sorted(os.listdir(output)), ['bubble.json', 'bubble.png', 'bubble.svg'])
                    self.assertEqual(json.loads((output / 'bubble.json').read_text(encoding='utf-8')), record)
                    for name in ('bubble.svg', 'bubble.png'):
                        self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), record['files'][name]['sha256'])
                    with Image.open(output / 'bubble.png') as image:
                        self.assertEqual((image.format, image.mode), ('PNG', 'RGBA'))
                        self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), record['files']['bubble.png']['pixels_sha256'])
                self.assertEqual(records[1:], records[:1] * 2)


class HostileInputTests(unittest.TestCase):
    def run_main(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = main(['--text', 'Hi', '--frame', '320x200', '--rect', '30,20,230,110', '--speaker', '270,170', *arguments])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_bad_settings_are_refused_before_drawing(self):
        nan, inf, huge = float('nan'), float('inf'), 10 ** 400
        bad = [dict(text=value) for value in ('', ' \n\t', None, 5, b'Hi', ['Hi'], 'x' * 501, 'caf\u00e9', '\u4f60\u597d', 'a\x00b', '\x1b[31m',
                                              '\ud800', '\U0001f600', '\u202eabc', '\uffff')]
        bad += [dict(style=value) for value in ('whisper', '', None, 1, ['speech'])]
        bad += [dict(frame=value) for value in ((31, 200), (320, 31), (4097, 100), (2000, 2000), (0, 0), (-320, 200), (320., 200),
                                                (True, 200), (320,), (320, 200, 1), '320x200', None, 320, (huge, 200))]
        bad += [dict(bubble_rect=value) for value in ((230, 20, 30, 110), (30, 110, 230, 20), (30, 20, 53, 110), (30, 20, 230, 43),
                                                      (-1, 20, 230, 110), (30, 20, 321, 110), (30, 20, 230, 201), (nan, 20, 230, 110),
                                                      (30, 20, inf, 110), (30, 20, 230), None, 'abcd', (30, 20, '230', 110), (False, 20, 230, 110))]
        bad += [dict(speaker_xy=value) for value in ((nan, 0), (0, inf), (-inf, 0), (huge, 0), (1e7, 0), (1,), (1, 2, 3), None, '12', (None, 1), (True, 1))]
        bad += [dict(font_size=value) for value in (5, 513, 0, -12, 12., True, '12', nan)]
        bad += [dict(outline=value) for value in (0, 33, -1, 3., True, None, 30)]
        bad += [{name: value} for name in ('fill', 'ink') for value in ('#fff', 'red', 'ffffff', '#ffffff\n', '#gggggg', None, 0xffffff,
                                                                       '#fff"/><script', '#\uff11\uff11ffff')]
        with mock.patch.object(Image, 'new', side_effect=AssertionError('drawing started')):
            for options in bad:
                with self.subTest(options=repr(options)[:80]), self.assertRaises(ValueError):
                    draw(**{'text': 'Hi', **options})

    def test_unknown_characters_are_named_by_code(self):
        with self.assertRaisesRegex(ValueError, r'no character U\+00E9;'):
            draw('caf\u00e9')

    def test_command_line_refusals_leave_nothing_behind(self):
        with tempfile.TemporaryDirectory() as folder:
            output = str(Path(folder) / 'new')
            for code, arguments in ((2, ['--style', 'whisper']), (2, ['--frame', '320']), (2, ['--frame', '9' * 5000 + 'x1']),
                                    (2, ['--rect', '1,2,3']), (2, ['--rect', 'nan,20,230,110']), (2, ['--rect', '1e2,20,230,110']),
                                    (2, ['--speaker', '9' * 5000 + ',1']), (2, ['--font-size', '9' * 5000]),
                                    (1, ['--frame', '99999x99999']), (1, ['--speaker', '9999999,1']), (1, ['--text', '']),
                                    (1, ['--text', 'x' * 100_000]), (1, ['--ink', 'black']), (1, ['--outline', '99']), (1, ['--font-size', '300'])):
                with self.subTest(arguments=[value[:20] for value in arguments]):
                    got, out, err = self.run_main('--output', output, *arguments)
                    self.assertEqual((got, out), (code, ''))
                    if code == 1:
                        self.assertFalse(json.loads(err)['ok'])
                        self.assertLess(len(err), 400)
                    self.assertEqual(os.listdir(folder), [])

    def test_existing_output_is_never_replaced_and_no_path_is_printed(self):
        with tempfile.TemporaryDirectory(prefix='private-') as folder:
            taken, blocker = Path(folder) / 'taken', Path(folder) / 'file'
            taken.mkdir()
            blocker.write_bytes(b'keep')
            for output in (taken, blocker, blocker / 'below'):
                code, out, err = self.run_main('--output', str(output))
                self.assertEqual((code, out, json.loads(err)['ok']), (1, '', False))
                self.assertNotIn('private-', err)
            self.assertEqual((sorted(os.listdir(folder)), os.listdir(taken), blocker.read_bytes()), (['file', 'taken'], [], b'keep'))

    def test_a_folder_that_appears_meanwhile_is_kept(self):
        with tempfile.TemporaryDirectory(prefix='private-') as folder:
            target, render = Path(folder) / 'late', render_bubble

            def slow(*args, **options):
                target.mkdir()
                return render(*args, **options)
            with mock.patch.object(vfx2d_bubbles, 'render_bubble', slow):
                code, out, err = self.run_main('--output', str(target))
            self.assertEqual((code, out), (1, ''))
            self.assertTrue(json.loads(err)['error'].startswith('cannot write the output: '))
            self.assertNotIn('private-', err)
            self.assertEqual((os.listdir(folder), os.listdir(target)), (['late'], []))

    def test_a_failed_write_leaves_no_partial_output(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(Path, 'write_bytes', side_effect=OSError('disk full')):
                code, out, err = self.run_main('--output', str(Path(folder) / 'new'))
            self.assertEqual((code, out, json.loads(err)['ok'], os.listdir(folder)), (1, '', False, []))

    def test_missing_pillow_gives_the_projects_own_error(self):
        program = ('import runpy, sys; sys.modules["PIL"] = None; sys.argv = sys.argv[1:]; '
                   'sys.path.insert(0, sys.argv[0].rpartition("/")[0]); runpy.run_path(sys.argv[0], run_name="__main__")')
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([sys.executable, '-c', program, SCRIPT.as_posix(), '--text', 'Hi', '--frame', '320x200', '--rect',
                                   '30,20,230,110', '--speaker', '270,170', '--output', str(Path(folder) / 'new')],
                                  capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout, os.listdir(folder)), (1, '', []))
            self.assertIn('Pillow 10.1 or newer is needed', json.loads(done.stderr)['error'])

    def test_unreadable_lettering_gives_the_projects_own_error(self):
        data = ImageFont.load_default(size=20).font_bytes
        self.addCleanup(vfx2d_bubbles._font.cache_clear)
        broken = [mock.Mock(font_bytes=value, getname=lambda: ('a', 'b')) for value in
                  (b'', b'\xff' * 9000, *(data[:size] for size in range(4, len(data) - 3000, 997)))]
        for effect in [ImportError('no FreeType'), OSError('x'), TypeError('size'), *([item] for item in broken), [object()]]:
            vfx2d_bubbles._font.cache_clear()
            with mock.patch.object(ImageFont, 'load_default', side_effect=effect), self.assertRaisesRegex(ValueError, 'lettering'):
                draw('Hi')


if __name__ == '__main__':
    unittest.main()
