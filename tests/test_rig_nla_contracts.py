"""NLA F-curve and timeline validation, and dependency-free discovery."""
import contextlib
from copy import deepcopy
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import nla_animation
from generate_schemas import build as generated_schemas
from nla_contracts import (BLEND_MODES, COMPUTED_HANDLES, EXTRAPOLATION_MODES, HANDLE_MODES, KINDS, LIMITS,
                           TOLERANCE, schemas, validate_contract)
from rig_errors import MAX_JSON_BYTES, RigError


def header(name):
    return dict(schema_version=1, kind='nla-' + name, id='sample', version='1.0.0')


def key(frame, value, mode='AUTO_CLAMPED', left=None, right=None):
    """Handles are (frame, value) pairs in absolute coordinates."""
    left, right = (point and dict(frame=point[0], value=point[1]) for point in (left, right))
    return dict(frame=frame, value=value, handle_left=left, handle_right=right, handle_mode=mode)


def fcurve(*keys, before='HOLD', after='HOLD'):
    keys = keys or (key(0, 0, 'FREE', (-3, 0), (4, 2)), key(10, 1, 'ALIGNED', (8, .5), (14, 2)),
                    key(20, 3, 'VECTOR'), key(30, 1))
    return dict(header('fcurve'), keyframes=list(keys), extrapolation_before=before, extrapolation_after=after)


def strip(start, end, blend_in=0, blend_out=0, **changes):
    return dict(dict(clip_id='walk', start_frame=start, end_frame=end, scale=1, repeat=1, blend_in_frames=blend_in,
                     blend_out_frames=blend_out, blend_mode='REPLACE', influence=1, muted=False), **changes)


def timeline(*tracks):
    tracks = tracks or ([strip(0, 40, 0, 10), strip(30, 60, 10, 0)], [strip(10, 50, 5, 5, blend_mode='ADD')])
    return dict(header('timeline'), fps=dict(numerator=30000, denominator=1001),
                tracks=[dict(id='track-' + str(index), strips=list(strips)) for index, strips in enumerate(tracks)])


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(part) if part.isdigit() else part for part in path.split('/')]
    target = value
    for part in parents:
        target = target[part]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


class NlaContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (fcurve(), timeline()):
            with self.subTest(kind=value['kind']):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        places = ((fcurve(), ''), (fcurve(), 'keyframes/1/'), (fcurve(), 'keyframes/1/handle_left/'),
                  (timeline(), ''), (timeline(), 'fps/'), (timeline(), 'tracks/0/'), (timeline(), 'tracks/0/strips/0/'))
        for value, prefix in places:
            target = value
            for part in prefix.split('/')[:-1]:
                target = target[int(part) if part.isdigit() else part]
            for name in target:
                with self.subTest(kind=value['kind'], missing=prefix + name):
                    self.rejects(edit(value, prefix + name, KeyError), 'NLA_KIND' if name == 'kind' else 'NLA_SCHEMA')
            with self.subTest(kind=value['kind'], extra=prefix):
                self.rejects(edit(value, prefix + 'extra', 1), 'NLA_SCHEMA')
        for value in (None, [], {}, 'nla-fcurve', dict(kind='animation_track_3d'), dict(kind=['nla-fcurve'])):
            with self.subTest(value=value):
                self.rejects(value, 'NLA_KIND')
        for version in (2, True, '1', None):
            self.rejects(edit(fcurve(), 'schema_version', version), 'NLA_SCHEMA')

    def test_types_and_ranges(self):
        for path, bad in (('frame', (True, '1', None, 1e7 + 1, -1e7 - 1)), ('value', (True, '1', [1], 1.1e9, -1.1e9)),
                          ('handle_mode', ('AUTO', 'free', None)), ('handle_left', ([8, .5], 0, {})),
                          ('handle_left/value', (1.1e9, None)), ('handle_right/frame', (1e7 + 1, '14'))):
            for item in bad:
                with self.subTest(path=path, value=item):
                    self.rejects(edit(fcurve(), 'keyframes/1/' + path, item), 'NLA_SCHEMA')
        for path, bad in (('scale', (0, -1, -.5, 1e-300, 1001, '1', True)), ('repeat', (0, -1, 1e-300, 1e7 + 1)),
                          ('influence', (-.1, 1.1, None)), ('blend_in_frames', (-1, 2e7 + 1)),
                          ('blend_out_frames', (-1, 2e7 + 1)), ('blend_mode', ('add', 'OVERRIDE')), ('muted', (0, 'no')),
                          ('clip_id', ('', '../walk', 'a b', 'walk\n', 'x' * 129, 7)), ('start_frame', (-1e7 - 1,)),
                          ('end_frame', (1e7 + 1,))):
            for item in bad:
                with self.subTest(path=path, value=item):
                    self.rejects(edit(timeline(), 'tracks/0/strips/0/' + path, item), 'NLA_SCHEMA')
        self.rejects(edit(fcurve(), 'extrapolation_after', 'cycle'), 'NLA_SCHEMA')
        self.rejects(edit(fcurve(), 'keyframes', []), 'NLA_SCHEMA')
        self.rejects(edit(timeline(), 'tracks', []), 'NLA_SCHEMA')
        self.rejects(edit(fcurve(), 'version', '1.0'), 'NLA_SCHEMA')
        # Python may refuse to print this integer in the schema message.
        self.rejects(edit(fcurve(), 'keyframes/0/frame', 10 ** 5000), 'NLA_SCHEMA')

    def test_nonfinite_numbers_are_rejected_everywhere(self):
        for value, path in ((fcurve(), 'keyframes/0/frame'), (fcurve(), 'keyframes/0/value'),
                            (fcurve(), 'keyframes/1/handle_left/value'), (timeline(), 'tracks/0/strips/0/scale'),
                            (timeline(), 'tracks/0/strips/0/end_frame')):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')

    def test_limits(self):
        strips = [strip(index, index + 1) for index in range(LIMITS['strips_per_track'] + 1)]
        validate_contract(timeline(strips[:-1]))
        self.rejects(timeline(strips), 'NLA_SCHEMA', '/tracks/0/strips')
        tracks = [[]] * (LIMITS['tracks'] + 1)
        validate_contract(timeline(*tracks[:-1]))
        self.rejects(timeline(*tracks), 'NLA_SCHEMA', '/tracks')
        # Read from the schema: a full-size curve takes seconds to validate.
        self.assertEqual(schemas()['nla-fcurve.schema.json']['properties']['keyframes']['maxItems'], LIMITS['keyframes'])

    def test_generated_schemas_are_strict_and_detached(self):
        for name, schema in schemas().items():
            Draft202012Validator.check_schema(schema)
            stored = json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8'))
            self.assertEqual(stored, schema)
            self.assertEqual(generated_schemas()[ROOT / 'profiles' / name], schema)
            schema['properties'].clear()
            self.assertEqual(schemas()[name], stored)
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS.values()})

    def test_extensions_are_optional_portable_file_records(self):
        payload = dict(path='notes/a.json', sha256='0' * 64, bytes=2)

        def extended(value, *payloads):
            return dict(value, extensions=[dict(namespace='studio.notes', payload=item) for item in payloads])

        for value in (fcurve(), timeline()):
            validate_contract(extended(value))
            validate_contract(extended(value, payload, payload))
            for path in ('../a.json', '/a.json', 'C:/a.json', 'a\\b.json', 'nul.json', ''):
                with self.subTest(kind=value['kind'], path=path):
                    self.rejects(extended(value, dict(payload, path=path)), 'NLA_SCHEMA')
            self.rejects(extended(value, payload, dict(payload, path='notes/A.json')), 'NLA_PATH')
            self.rejects(extended(value, dict(payload, path='cafe\u0301.json')), 'NLA_PATH')
            self.rejects(extended(value, payload, dict(payload, bytes=3)), 'NLA_HASH_CONFLICT')

    # Curves

    def test_keyframes_must_increase(self):
        for frames, bad in (((0, 0), 1), ((0, 10, 5), 2), ((5, -5), 1), ((0, 1, 1 + TOLERANCE / 2), 2)):
            with self.subTest(frames=frames):
                self.rejects(fcurve(*(key(frame, 0) for frame in frames)), 'NLA_KEY_ORDER', '/keyframes/' + str(bad))
        validate_contract(fcurve(key(-10.5, 0), key(-10.25, 1), key(0, 2)))
        validate_contract(fcurve(key(1e7 - 2 * TOLERANCE, 0), key(1e7, 1)))

    def test_only_authored_modes_carry_handles(self):
        point = dict(frame=5, value=0)
        for mode in HANDLE_MODES:
            authored = mode not in COMPUTED_HANDLES
            for left, right in ((None, None), (point, point), (point, None), (None, point)):
                value = fcurve(key(0, 0), dict(key(5, 0, mode), handle_left=left, handle_right=right), key(10, 0))
                with self.subTest(mode=mode, left=left, right=right):
                    if (left is not None, right is not None) == (authored, authored):
                        validate_contract(value)
                    else:
                        self.rejects(value, 'NLA_HANDLE_MODE', '/keyframes/1')

    def test_handles_stay_inside_their_segments(self):
        def middle(left, right):
            return fcurve(key(0, 0), key(10, 5, 'FREE', (left, 9), (right, -9)), key(20, 0))

        for left, right in ((0, 20), (10, 10), (3.5, 19)):
            validate_contract(middle(left, right))
        for left, right in ((-.001, 12), (10.001, 12), (8, 9.999), (8, 20.001)):
            with self.subTest(left=left, right=right):
                self.rejects(middle(left, right), 'NLA_HANDLE_TIME', '/keyframes/1')
        # The outer handles have no neighbor to cross, but still keep their side.
        validate_contract(fcurve(key(0, 0, 'FREE', (-900, 0), (900, 0))))
        self.rejects(fcurve(key(0, 0, 'FREE', (1, 0), (2, 0))), 'NLA_HANDLE_TIME', '/keyframes/0')

    def test_accepted_handles_keep_time_monotonic(self):
        generator = random.Random(872)
        for _ in range(200):
            right, left = generator.uniform(0, 10), generator.uniform(0, 10)
            validate_contract(fcurve(key(0, 0, 'FREE', (0, 0), (right, 5)), key(10, 1, 'FREE', (left, -5), (10, 1))))
            steps = [index / 64 for index in range(65)]
            times = [3 * (1 - u) ** 2 * u * right + 3 * (1 - u) * u * u * left + 10 * u ** 3 for u in steps]
            self.assertTrue(all(a <= b + 1e-12 for a, b in zip(times, times[1:])), (right, left))

    def test_aligned_handles_share_one_line(self):
        def aligned(left, right, value=1, mode='ALIGNED'):
            return fcurve(key(0, 0), key(30, value, mode, left, right), key(60, 0))

        good = (((20, 0), (50, 3)), ((20, 1), (40, 1)), ((30, 0), (30, 4)), ((30, 1), (40, 9)),
                ((30 - 1 / 3, 1 - .1 / 3), (30.7, 1.07)), ((20, 1.0000001), (40, 1)), ((20, .333333), (39, 1.6)))
        for left, right in good:
            with self.subTest(left=left, right=right):
                validate_contract(aligned(left, right))
        bad = (((20, 0), (40, 0)), ((20, 0), (40, 2.001)), ((30, 0), (40, 2)), ((30, 0), (30, -4)),
               ((30 - 1e-7, 0), (30 + 1e-7, 0)), ((20, 1), (40, 1.001)))
        for left, right in bad:
            with self.subTest(left=left, right=right):
                self.rejects(aligned(left, right), 'NLA_HANDLE_ALIGNMENT', '/keyframes/1')
                validate_contract(aligned(left, right, mode='FREE'))
        # Rounding at the largest value must not break a straight line.
        slope, top = 1234.567 / 7, 1e9 - 1e4
        validate_contract(aligned((30 - 29.9, top - 29.9 * slope), (30 + 13.3, top + 13.3 * slope), top))

    def test_cycles_need_two_keyframes(self):
        for mode in EXTRAPOLATION_MODES:
            for before, after in ((mode, 'HOLD'), ('HOLD', mode), (mode, mode)):
                with self.subTest(before=before, after=after):
                    validate_contract(fcurve(before=before, after=after))
                    single = fcurve(key(0, 0), before=before, after=after)
                    if mode == 'HOLD':
                        validate_contract(single)
                    else:
                        self.rejects(single, 'NLA_EXTRAPOLATION')

    # Timelines

    def test_frame_rate_is_bounded(self):
        for numerator, denominator in ((24, 1), (24.0, 1), (1, 1000), (1000, 1)):
            validate_contract(edit(timeline(), 'fps', dict(numerator=numerator, denominator=denominator)))
        for numerator, denominator in ((1, 1001), (1001, 1)):
            self.rejects(edit(timeline(), 'fps', dict(numerator=numerator, denominator=denominator)), 'ANIMATION_RATE')
        for numerator, denominator in ((24, 0), (0, 1), (-24, 1), (23.976, 1)):
            self.rejects(edit(timeline(), 'fps', dict(numerator=numerator, denominator=denominator)), 'NLA_SCHEMA')

    def test_track_ids_are_unique_and_tracks_may_be_empty(self):
        validate_contract(timeline([]))
        self.rejects(edit(timeline(), 'tracks/1/id', 'track-0'), 'NLA_DUPLICATE')

    def test_strip_interval_and_blends(self):
        for start, end in ((10, 10), (10, 9), (10, 10 + TOLERANCE / 2)):
            for muted in (False, True):
                with self.subTest(start=start, end=end, muted=muted):
                    self.rejects(timeline([], [strip(start, end, muted=muted)]), 'NLA_STRIP_RANGE',
                                 '/tracks/1/strips/0')
        for blend_in, blend_out in ((10, 0), (0, 10), (4, 6), (10 / 3, 20 / 3)):
            validate_contract(timeline([strip(-5, 5, blend_in, blend_out)]))
        validate_contract(timeline([strip(0, .3, .1, .2)]))  # .1 + .2 > .3 in floating point.
        for blend_in, blend_out in ((10.01, 0), (0, 10.01), (6, 6)):
            with self.subTest(blend_in=blend_in, blend_out=blend_out):
                self.rejects(timeline([strip(-5, 5, blend_in, blend_out)]), 'NLA_BLEND_RANGE')

    def test_same_track_overlap_must_be_a_crossfade(self):
        validate_contract(timeline([strip(0, 20), strip(20, 40)]))
        validate_contract(timeline([strip(0, 20), strip(20 - TOLERANCE / 2, 40, blend_mode='ADD')]))
        for mode in BLEND_MODES:
            strips = strip(0, 20, 0, 5, blend_mode=mode), strip(15, 40, 5, blend_mode=mode)
            validate_contract(timeline(strips))
            validate_contract(timeline(strips[::-1]))
        # Longer fades only lower the sum. Thirds must not fail on rounding.
        validate_contract(timeline([strip(0, 20, 0, 9), strip(15, 40, 6, influence=.5)]))
        validate_contract(timeline([strip(0, 2 / 3, 0, .333333), strip(1 / 3, 1, 1 / 3)]))
        conflicts = {
            'no fades': (strip(0, 20), strip(15, 40)),
            'only out': (strip(0, 20, 0, 5), strip(15, 40)),
            'only in': (strip(0, 20), strip(15, 40, 5)),
            'short out': (strip(0, 20, 0, 4.9), strip(15, 40, 5)),
            'short in': (strip(0, 20, 0, 5), strip(15, 40, 4.9)),
            'modes': (strip(0, 20, 0, 5), strip(15, 40, 5, blend_mode='ADD')),
            'low influence': (strip(0, 20, influence=.1), strip(15, 40, influence=.1)),
            'same interval': (strip(0, 20, 0, 20), strip(0, 20, 20)),
            'same start': (strip(0, 20, 0, 20), strip(0, 40, 20)),
            'same end': (strip(0, 40, 0, 20), strip(20, 40, 20)),
            'nested': (strip(0, 40, 0, 30), strip(10, 20, 10)),
        }
        for name, strips in conflicts.items():
            for order in (strips, strips[::-1]):
                with self.subTest(name=name, first=order[0]['start_frame']):
                    self.rejects(timeline(order), 'NLA_STRIP_OVERLAP')
            # The same strips are fine on separate tracks, or with one of them muted.
            validate_contract(timeline([strips[0]], [strips[1]]))
            validate_contract(timeline([strips[0], dict(strips[1], muted=True)]))
        self.rejects(timeline([strip(0, 20), strip(5, 6, muted=True), strip(15, 40)]), 'NLA_STRIP_OVERLAP',
                     '/tracks/0/strips/2')

    def test_accepted_tracks_never_stack_weight(self):
        """Independently sample the fades of small random tracks and compare with the verdict."""
        def smooth(x):
            x = min(max(x, 0), 1)
            return x * x * (3 - 2 * x)

        def weight(item, frame):
            if not item['start_frame'] < frame < item['end_frame']:
                return 0
            fades = [smooth((frame - item['start_frame']) / item['blend_in_frames']) if item['blend_in_frames'] else 1,
                     smooth((item['end_frame'] - frame) / item['blend_out_frames']) if item['blend_out_frames'] else 1]
            return min(fades)

        generator, seen = random.Random(872), {True: 0, False: 0}
        for _ in range(4000):
            strips = []
            for _ in range(generator.randint(2, 3)):
                start, length = generator.randint(0, 12), generator.randint(1, 8)
                blend_in = generator.randint(0, length)
                strips.append(strip(start, start + length, blend_in, generator.randint(0, length - blend_in)))
            peak = max(sum(weight(item, frame / 8 + .01) for item in strips) for frame in range(161))
            try:
                validate_contract(timeline(strips))
                accepted = True
            except RigError as exc:
                self.assertEqual(exc.report['code'], 'NLA_STRIP_OVERLAP')
                accepted = False
            seen[accepted] += 1
            if accepted:
                self.assertLessEqual(peak, 1 + 1e-9, strips)
        self.assertGreater(min(seen.values()), 200, seen)

    # Command line

    def run_cli(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = nla_animation.main([str(item) for item in arguments])
        return status, output.getvalue(), errors.getvalue()

    def test_examples_validate_from_the_command_line(self):
        examples = sorted((ROOT / 'examples/nla').glob('*.json'))
        kinds = set()
        for path in examples:
            status, output, errors = self.run_cli('validate', '--file', path)
            result = json.loads(output)
            self.assertEqual((status, errors), (0, ''))
            self.assertTrue(result['ok'] and result['contract_valid'])
            self.assertFalse(result['clips_resolved'] or result['payloads_verified'] or result['network_calls'])
            kinds.add(result['kind'])
        self.assertEqual(kinds, set(KINDS.values()))

    def test_command_line_failures_are_json_on_stderr(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'document.json'
            cases = ((json.dumps(timeline([strip(0, 9), strip(5, 12)])), 'NLA_STRIP_OVERLAP'),
                     (json.dumps(edit(timeline(), 'tracks/0/strips/0/scale', 0)), 'NLA_SCHEMA'),
                     ('{"kind": "nla-fcurve", "kind": "nla-timeline"}', 'RIG_JSON_DUPLICATE'),
                     ('{"kind": "nla-fcurve", "id": 1e999}', 'RIG_NONFINITE'), ('{"kind": NaN}', 'RIG_NONFINITE'),
                     ('[' * 100000, 'RIG_JSON'), ('{', 'RIG_JSON'), ('', 'RIG_JSON'), ('[]', 'NLA_KIND'))
            for content, code in cases:
                path.write_text(content, encoding='utf-8')
                with self.subTest(code=code, content=content[:40]):
                    status, output, errors = self.run_cli('validate', '--file', path)
                    report = json.loads(errors)
                    self.assertEqual((status, output, report['ok'], report['error']['code']), (2, '', False, code))
            path.write_bytes(b' ' * (MAX_JSON_BYTES + 1))
            status, _, errors = self.run_cli('validate', '--file', path)
            self.assertEqual((status, json.loads(errors)['error']['code']), (2, 'RIG_LIMIT_JSON'))
            for missing in (path.with_name('missing.json'), temporary):
                status, _, errors = self.run_cli('validate', '--file', missing)
                self.assertEqual((status, json.loads(errors)['error']['code']), (2, 'NLA_IO'))

    def test_validation_names_a_missing_dependency(self):
        # A new process, because the schemas are cached after the first import of Pillow.
        for name in ('jsonschema', 'PIL'):
            code = ('import sys; sys.modules[sys.argv[2]] = None; sys.path.insert(0, sys.argv[1])\n'
                    'import nla_animation; raise SystemExit(nla_animation.main(["validate", "--file", sys.argv[3]]))')
            run = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts'), name,
                                  str(ROOT / 'examples/nla/walk-wave.timeline.json')],
                                 capture_output=True, text=True, timeout=60, check=False)
            with self.subTest(missing=name):
                self.assertEqual((run.returncode, json.loads(run.stderr)['error']['code']), (2, 'NLA_DEPENDENCY'))

    def test_capabilities_need_only_the_standard_library(self):
        # -S hides installed packages; the import hook also fails on any attempt.
        code = ('import sys\n'
                'class Block:\n'
                '    def find_spec(self, name, path=None, target=None):\n'
                '        if name.split(".")[0] in ("numpy", "PIL", "pygltflib", "bpy"): raise AssertionError(name)\n'
                'sys.meta_path.insert(0, Block()); sys.path.insert(0, sys.argv[1])\n'
                'import nla_animation\n'
                'assert "jsonschema" not in sys.modules\n'
                'raise SystemExit(nla_animation.main(["capabilities"]))')
        run = subprocess.run([sys.executable, '-S', '-c', code, str(ROOT / 'scripts')], capture_output=True, text=True,
                             timeout=60, check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result['contracts'], ['nla-fcurve', 'nla-timeline'])
        self.assertEqual(result['handle_modes'], list(HANDLE_MODES))
        self.assertEqual(result['implemented'], ['contract-validation'])
        self.assertFalse(result['validation_available'] or result['network_calls'])


if __name__ == '__main__':
    unittest.main()
