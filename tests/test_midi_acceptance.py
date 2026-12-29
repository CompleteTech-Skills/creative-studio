"""Offline acceptance of a composed native score in both piano-roll formats."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_compose
import midi_viz
from midi_contracts import validate_contract


class ScorePianoRollAcceptanceTest(unittest.TestCase):
    def test_seeded_dorian_score_to_piano_roll(self):
        args = ('D', 'dorian', 120, 4, 1157)
        score = midi_compose.compose(*args)
        self.assertEqual(score, midi_compose.compose(*args))
        original = deepcopy(score)
        validate_contract(score)
        self.assertEqual(score['tempo_events'], [{'tick': 0, 'bpm': 120}])
        self.assertEqual(score['keys'], [{'tick': 0, 'tonic': 'D', 'scale': 'dorian'}])
        self.assertEqual(len(score['time_signatures']), 1)
        meter = score['time_signatures'][0]
        self.assertEqual((meter['tick'], meter['numerator'], meter['denominator']), (0, 4, 4))
        bar_ticks = score['ppqn'] * 4 * meter['numerator'] // meter['denominator']
        length = score['length_ticks']
        self.assertEqual(length, 4 * bar_ticks)
        records = [(track['id'], note) for track in score['tracks'] for note in track['notes']]
        self.assertTrue(records)
        low = min(note['pitch'] for _, note in records)
        high = max(note['pitch'] for _, note in records)

        for width in (800, 1200):
            with self.subTest(width=width):
                # The visible grid has 48 px at the left and 16 px at the right.
                # Round each tick position to the nearest pixel, with halves up.
                span = width - 64
                def x(tick):
                    return 48 + (2 * tick * span + length) // (2 * length)

                intervals = {}
                for track_id, note in records:
                    start = min(x(note['tick']), 48 + span - 1)
                    end = max(start + 1, x(note['tick'] + note['duration_ticks']))
                    intervals.setdefault(note['pitch'], []).append((start, end, track_id, note))
                # Count concurrent pixel intervals, independently of renderer layout.
                lanes = {}
                for pitch in range(low, high + 1):
                    edges = [(start, 1) for start, _, _, _ in intervals.get(pitch, [])]
                    edges += [(end, -1) for _, end, _, _ in intervals.get(pitch, [])]
                    active = peak = 0
                    for _, delta in sorted(edges):
                        active += delta
                        peak = max(peak, active)
                    lanes[pitch] = max(1, peak)

                svg = midi_viz.render_svg(score, width=width)
                png = midi_viz.render_png(score, width=width)
                self.assertEqual(svg, midi_viz.render_svg(score, width=width))
                self.assertEqual(png, midi_viz.render_png(score, width=width))
                self.assertEqual(score, original)
                root = ET.fromstring(svg)
                image = Image.open(BytesIO(png)).convert('RGB')
                self.assertEqual(image.size, (width, int(root.get('height'))))
                bars = root.findall('.//{*}line[@class="bar"]')
                self.assertEqual([(int(bar.get('data-tick')), int(bar.get('x1')),
                                   int(bar.get('x2'))) for bar in bars],
                                 [(tick, x(tick), x(tick)) for tick in range(0, length, bar_ticks)])
                for tick in range(0, length, bar_ticks):
                    self.assertEqual(image.getpixel((x(tick), 24)), (119, 119, 119))

                rects = root.findall('.//{*}rect[@class="note"]')
                self.assertEqual(len(rects), len(records))
                # Exercise multiple tracks and the last bar. Only choose notes with
                # an unshared pitch row, so no other note can obscure their pixels.
                chosen = []
                for track_id in ('chords', 'bass', 'arpeggio'):
                    candidates = [(i, note) for i, (tid, note) in enumerate(records)
                                  if tid == track_id and lanes[note['pitch']] == 1
                                  and (track_id != 'arpeggio' or note['tick'] >= 3 * bar_ticks)]
                    self.assertTrue(candidates, track_id)
                    chosen.append((track_id, *candidates[0]))
                self.assertTrue(any(note['tick'] >= 3 * bar_ticks for _, _, note in chosen))
                for track_id, index, note in chosen:
                    rect = rects[index]
                    start = x(note['tick'])
                    end = x(note['tick'] + note['duration_ticks'])
                    y = 25 + 14 * sum(lanes[p] for p in range(note['pitch'] + 1, high + 1))
                    self.assertEqual((rect.get('data-track'), int(rect.get('data-pitch'))),
                                     (track_id, note['pitch']))
                    self.assertEqual(tuple(int(rect.get(k)) for k in ('x', 'y', 'width', 'height')),
                                     (start, y, max(1, end - start), 12))
                    color = tuple(bytes.fromhex(rect.get('fill')[1:]))
                    self.assertGreater(end - start, 1)
                    body = image.crop((start + 1, y, end, y + 12))
                    self.assertEqual(body.getextrema(), tuple((c, c) for c in color))
                    row = intervals[note['pitch']]
                    touching = any(other_end == start for _, other_end, _, _ in row)
                    for offset in range(12):
                        marked = touching and (offset // 6 == start % 2)
                        self.assertEqual(image.getpixel((start, y + offset)),
                                         (0, 0, 0) if marked else color)

                    # Check the pixels just outside the note, allowing for a
                    # neighboring note, its attack mark, or a vertical bar line.
                    for column in (start - 1, end):
                        offset = 6 if column % 2 == 0 else 0
                        neighbors = [(a, b, tid, n) for a, b, tid, n in row
                                     if a <= column < b]
                        if neighbors:
                            a, _, tid, neighbor = neighbors[0]
                            neighbor_index = records.index((tid, neighbor))
                            expected = tuple(bytes.fromhex(rects[neighbor_index].get('fill')[1:]))
                        elif column in {x(tick) for tick in range(0, length, bar_ticks)}:
                            expected = (119, 119, 119)
                        else:
                            expected = (255, 255, 255)
                        self.assertEqual(image.getpixel((column, y + offset)), expected)
        self.assertEqual(score, original)

    def test_png_extent_assertions_reject_one_pixel_errors(self):
        from PIL import ImageDraw

        original_rectangle = ImageDraw.ImageDraw.rectangle
        for left_delta, right_delta in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
            with self.subTest(left_delta=left_delta, right_delta=right_delta):
                def displaced(draw, xy, *args, **kwargs):
                    x1, y1, x2, y2 = xy
                    if y2 - y1 == 11:
                        xy = (x1 + left_delta, y1, x2 + right_delta, y2)
                    return original_rectangle(draw, xy, *args, **kwargs)

                result = unittest.TestResult()
                case = ScorePianoRollAcceptanceTest('test_seeded_dorian_score_to_piano_roll')
                with patch.object(ImageDraw.ImageDraw, 'rectangle', displaced):
                    case.run(result)
                self.assertFalse(result.errors)
                self.assertEqual(len(result.failures), 2, result.failures)
                for width in (800, 1200):
                    self.assertTrue(any(f'width={width}' in str(test)
                                        for test, _ in result.failures))


if __name__ == '__main__':
    unittest.main()
