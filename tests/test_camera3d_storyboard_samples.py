"""Exact random access sampling of pinned Camera3D storyboards."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import sys
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_contracts as contracts
from cinematics3d_transitions import Schedule
from camera3d_storyboard_samples import sample_storyboard


def pointer(kind, name, path=None):
    return dict(id=name, version='1.0.0', path=path or name + '.json',
                sha256='0' * 64, kind=kind)


def fixture(root, triple=False):
    """Write a complete native closure and return its actual exact references."""
    from test_rig_camera3d_contracts import fixtures

    values = fixtures()
    from test_production_render import fixture_project
    production_root = root / 'production'
    fixture_project(production_root)
    legacy_scene = __import__('json').loads((production_root / 'scene-one.json').read_text())
    legacy_shot = legacy_scene['shots'][0]
    legacy_bytes = contracts.canonical_bytes(legacy_shot)
    legacy_path = 'legacy-production-shot.json'
    (root / legacy_path).write_bytes(legacy_bytes)
    legacy_ref = dict(id=legacy_shot['id'], version='1.0.0', kind='hatch-production-shot',
                      path=legacy_path, sha256=hashlib.sha256(legacy_bytes).hexdigest())
    fps = dict(numerator=3, denominator=2)
    docs = {}
    # The existing contract fixture supplies valid optics, render, camera,
    # binding, scene and provenance values; these shots exercise only timing.
    for index in range(3):
        transition = deepcopy(values['transition'])
        transition['id'] = f'transition-{index}'
        transition['type'] = 'dissolve' if index else 'cut'
        transition['duration_frames'] = (4 if triple else 2) if index else 0
        transition['overlap'] = 'tail-head' if index else 'none'
        docs[('camera3d-transition', transition['id'])] = transition

        shot = deepcopy(values['shot'])
        shot['id'] = f'shot-{index}'
        start = index * (2 if triple else 4)
        shot_data = shot['shot']
        shot_data.update(duration_frames=6, fps=fps, start_frame=start,
                         transition=pointer('camera3d-transition', transition['id']))
        if index == 1:
            shot_data.clear()
            shot_data.update(render_mode='2d', legacy_shot=legacy_ref,
                             duration_frames=6, fps=fps, start_frame=start,
                             transition=pointer('camera3d-transition', transition['id']))
        docs[('camera3d-shot', shot['id'])] = shot

    board = deepcopy(values['storyboard'])
    board['shots'] = [pointer('camera3d-shot', f'shot-{i}') for i in range(3)]
    board.update(fps=fps, total_frames=10 if triple else 14)
    docs[('camera3d-storyboard', board['id'])] = board

    # External scene payloads are opaque to registry loading. Replace the
    # fixture scene reference with a real byte-pinned resource.
    scene_payload = b'{"fixture":"sampler test scene"}\n'
    scene = pointer('scene3d-scene', 'scene')
    scene['sha256'] = hashlib.sha256(scene_payload).hexdigest()
    (root / scene['path']).write_bytes(scene_payload)

    refs = {('scene3d-scene', 'scene'): scene,
            ('hatch-production-shot', legacy_ref['id']): legacy_ref}
    order = ['camera3d-optics', 'camera3d-render', 'camera3d-camera',
             'camera3d-binding', 'camera3d-transition', 'camera3d-shot',
             'camera3d-storyboard']
    for kind in order:
        for key, original in docs.items():
            if key[0] != kind:
                continue
            # Existing fixture dependencies are materialized first as canonical
            # bytes with their references rewritten after each resource is saved.
            doc = deepcopy(original)
            def resolve(value):
                if isinstance(value, dict):
                    if set(value) == {'id', 'version', 'path', 'sha256', 'kind'}:
                        target = (value['kind'], value['id'])
                        if target in refs:
                            return deepcopy(refs[target])
                        # Seed immutable dependencies from the fixture records.
                        source = next((d for d in values.values()
                                       if isinstance(d, dict) and d.get('id') == value['id']
                                       and d.get('kind') == value['kind']), None)
                        if source is None:
                            raise AssertionError(f'missing fixture dependency: {target}')
                        source = resolve(deepcopy(source))
                        payload = contracts.canonical_bytes(source)
                        (root / value['path']).write_bytes(payload)
                        result = deepcopy(value)
                        result['sha256'] = hashlib.sha256(payload).hexdigest()
                        refs[target] = result
                        return deepcopy(result)
                    return {k: resolve(v) for k, v in value.items()}
                if isinstance(value, list):
                    return [resolve(v) for v in value]
                return value
            doc = resolve(doc)
            payload = contracts.canonical_bytes(doc)
            path = f'{doc["id"]}.json'
            (root / path).write_bytes(payload)
            refs[key] = dict(id=doc['id'], version=doc['version'], kind=doc['kind'],
                             path=path, sha256=hashlib.sha256(payload).hexdigest())

    registry = deepcopy(values['registry'])
    registry['resources'] = list(refs.values())
    return registry, refs[('camera3d-storyboard', 'storyboard')]


class StoryboardSampleTests(unittest.TestCase):
    def test_fractional_rate_boundaries_and_shuffled_random_access(self):
        with tempfile.TemporaryDirectory() as directory:
            registry, board = fixture(Path(directory))
            expected = {
                0: [('shot-0', Fraction(0), Fraction(1))],
                4: [('shot-0', Fraction(4), Fraction(1)), ('shot-1', Fraction(0), Fraction(0))],
                5: [('shot-0', Fraction(5), Fraction(1, 2)), ('shot-1', Fraction(1), Fraction(1, 2))],
                6: [('shot-1', Fraction(2), Fraction(1))],
                8: [('shot-1', Fraction(4), Fraction(1)), ('shot-2', Fraction(0), Fraction(0))],
                9: [('shot-1', Fraction(5), Fraction(1, 2)), ('shot-2', Fraction(1), Fraction(1, 2))],
                10: [('shot-2', Fraction(2), Fraction(1))],
                Fraction(9, 2): [('shot-0', Fraction(9, 2), Fraction(3, 4)),
                                 ('shot-1', Fraction(1, 2), Fraction(1, 4))],
                Fraction(27, 2): [('shot-2', Fraction(11, 2), Fraction(1))],
            }
            for frame in (9, 0, Fraction(9, 2), 4, 10, 5, 8, Fraction(27, 2), 6):
                sampled = sample_storyboard(directory, registry, board, frame)
                with self.subTest(frame=frame):
                    self.assertEqual(sampled['frame'], Fraction(frame))
                    self.assertEqual(sampled['seconds'], Fraction(frame) / Fraction(3, 2))
                    self.assertEqual([(s['reference']['id'], s['local_frame'], s['weight'])
                                      for s in sampled['shots']], expected[frame])
                    self.assertEqual([s['legacy_2d'] for s in sampled['shots']],
                                     [s['reference']['id'] == 'shot-1' for s in sampled['shots']])
                    if len(sampled['shots']) == 2:
                        self.assertEqual([s['overlap_progress'] for s in sampled['shots']],
                                         [Fraction(frame - (4 if frame < 8 else 8), 2)] * 2)
                        self.assertEqual({s['transition']['id'] for s in sampled['shots']},
                                         {'transition-1' if frame < 8 else 'transition-2'})
                    else:
                        self.assertTrue(all(s['transition'] is None and s['overlap_progress'] is None
                                            for s in sampled['shots']))
                    self.assertTrue(all(s['local_seconds'] == s['local_frame'] / Fraction(3, 2)
                                        for s in sampled['shots']))

    def test_half_open_range_missing_pin_stale_bytes_and_ambiguous_triple_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry, board = fixture(root)
            for frame in (-1, 14, Fraction(28, 2)):
                with self.subTest(frame=frame), self.assertRaises(ValueError):
                    sample_storyboard(root, registry, board, frame)
            missing = deepcopy(registry)
            missing['resources'] = [r for r in missing['resources'] if r != board]
            with self.assertRaises(ValueError):
                sample_storyboard(root, missing, board, 0)
            stale = deepcopy(registry)
            path = root / board['path']
            path.write_bytes(path.read_bytes() + b' ')
            with self.assertRaises(ValueError):
                sample_storyboard(root, stale, board, 0)

    def test_two_shot_dissolve_matches_cinematics_schedule(self):
        from copy import deepcopy
        import json
        with tempfile.TemporaryDirectory() as directory:
            registry, board = fixture(Path(directory))
            cinematic = json.loads((ROOT / 'examples/cinematics3d/shot.json').read_text())
            def position(frame):
                return dict(frame=frame, ticks=0, ticks_per_frame=1000000)
            outgoing = deepcopy(cinematic)
            incoming = deepcopy(cinematic)
            outgoing.update(id='shot-0', fps={'numerator': 3, 'denominator': 2},
                            start=position(0), end=position(6))
            incoming.update(id='shot-1', fps={'numerator': 3, 'denominator': 2},
                            start=position(4), end=position(10))
            schedule = Schedule(outgoing, incoming,
                                {'type': 'dissolve', 'duration': position(2)},
                                [(position(0), position(20))] * 2)
            for frame in (4, 5):
                sampled = sample_storyboard(directory, registry, board, frame)
                comparable = [(shot['reference']['id'], shot['local_seconds'], shot['weight'])
                              for shot in sampled['shots']]
                self.assertEqual(comparable, schedule.sample(frame))

    def test_rejects_triple_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            registry, board = fixture(Path(directory), triple=True)
            with self.assertRaises(ValueError):
                sample_storyboard(directory, registry, board, 5)


if __name__ == '__main__':
    unittest.main()
