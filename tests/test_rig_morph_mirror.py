from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import numpy as np
from rig_test_helpers import fixture
import rig
import rig_morph_mirror
from rig_corrections import apply_rig_corrections
from rig_errors import RigError, timestamp
from rig_facial import expression_catalog
from rig_gltf import export_geometry
from rig_import import load_character_model
from rig_models import Geometry, Mesh, load_rig, rig_signature
from rig_morph_mirror import (correct_morph, left_side, mirror_morph, mirror_partners, opposite_name,
                              split_deltas, split_morph)

FLIP = np.array([-1., 1., 1.])
NEAR = float(np.float32(.2))  # The fixture's blink, as its GLB stores it.


def face(columns=9, rows=6):
    """A curved symmetric sheet, 0.2 m wide, with a column on the X = 0 plane."""
    half = np.linspace(0, .1, columns//2+1)
    x, y = np.meshgrid(np.r_[-half[:0:-1], half], np.linspace(-.1, .1, rows))
    points = np.c_[x.ravel(), y.ravel(), .05-3*x.ravel()**2+.2*y.ravel()]
    index = np.arange(len(points)).reshape(rows, columns)
    a, b, c, d = (part.ravel() for part in (index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]))
    return Mesh('face', points, np.r_[np.c_[a, b, c], np.c_[b, d, c]])


def with_morph(mesh, name, **fields):
    mesh.morphs[name] = {key: np.asarray(value, dtype=float) for key, value in fields.items()}
    return mesh


def random_deltas(count, seed=0):
    return np.random.default_rng(seed).normal(size=(count, 3))*.03


class MorphMirrorTests(unittest.TestCase):
    def refused(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code)
        return caught.exception.report

    # Splitting

    def test_halves_sum_to_the_source_exactly(self):
        rng = np.random.default_rng(606)
        positions = rng.uniform(-.03, .03, (20000, 3))
        deltas = rng.normal(size=(20000, 3))*10.**rng.integers(-300, 300, (20000, 3))
        for falloff in (1e-9, .01, .02, 5.):
            left, right = split_deltas(positions, deltas, falloff)
            np.testing.assert_array_equal(left+right, deltas)
            self.assertTrue(np.all(np.abs(left) <= np.abs(deltas)) and np.all(np.abs(right) <= np.abs(deltas)))

    def test_weight_is_a_smoothstep_with_left_at_negative_x(self):
        x = np.array([-.5, -.01, -.0075, -.005, 0., .0025, .005, .01, .5])
        left, right = split_deltas(np.c_[x, x*0, x*0], np.ones((len(x), 3)), .01)
        s = np.clip((.01-x)/.02, 0, 1)
        np.testing.assert_allclose(left[:, 0], s*s*(3-2*s), rtol=0, atol=1e-15)
        self.assertEqual(left[:, 0].tolist()[:2]+left[:, 0].tolist()[-2:], [1., 1., 0., 0.])
        self.assertEqual((left[4, 1], right[4, 1]), (.5, .5))
        np.testing.assert_array_equal(left[:, 0], left[:, 2])
        np.testing.assert_array_equal(split_deltas(-np.c_[x, x*0, x*0], np.ones((len(x), 3)), .01)[1], left)
        swapped = split_deltas(np.c_[x, x*0, x*0], np.ones((len(x), 3)), .01, side='positive-x')
        np.testing.assert_array_equal(swapped, (right, left))

    def test_split_keeps_the_source_and_shares_every_field(self):
        mesh = face();count = len(mesh.positions)
        fields = dict(POSITION=random_deltas(count), NORMAL=random_deltas(count, 1), TANGENT=random_deltas(count, 2))
        with_morph(mesh, 'mouthSmile', **fields);before = deepcopy(mesh)
        result, report = split_morph(mesh, 'mouthSmile', falloff_m=.03)
        self.assertEqual(list(mesh.morphs), ['mouthSmile'])
        self.assertEqual(list(result.morphs), ['mouthSmile', 'mouthSmileLeft', 'mouthSmileRight'])
        np.testing.assert_array_equal(result.positions, before.positions)
        for key, value in fields.items():
            np.testing.assert_array_equal(result.morphs['mouthSmile'][key], value)
            np.testing.assert_array_equal(result.morphs['mouthSmileLeft'][key]+result.morphs['mouthSmileRight'][key], value)
        x = mesh.positions[:, 0]
        self.assertFalse(result.morphs['mouthSmileLeft']['POSITION'][x >= .03].any())
        np.testing.assert_array_equal(result.morphs['mouthSmileLeft']['POSITION'][x <= -.03], fields['POSITION'][x <= -.03])
        self.assertEqual(report['moving_vertices'], dict(left=int((x < .03).sum()), right=int((x > -.03).sum())))
        self.assertEqual(report['unmatched_vertices'], dict(count=0, first=[]))

    def test_split_reports_vertices_without_a_partner(self):
        mesh = face();mesh.positions[8, 1] += .002
        with_morph(mesh, 'smile', POSITION=random_deltas(len(mesh.positions)))
        result, report = split_morph(mesh, 'smile', left='a', right='b')
        self.assertEqual(report['unmatched_vertices'], dict(count=2, first=[0, 8]))
        np.testing.assert_array_equal(result.morphs['a']['POSITION']+result.morphs['b']['POSITION'], mesh.morphs['smile']['POSITION'])

    def test_split_refuses_a_target_without_two_halves(self):
        mesh = face();deltas = random_deltas(len(mesh.positions))
        with_morph(mesh, 'wink', POSITION=np.where(mesh.positions[:, :1] < -.02, deltas, 0))
        report = self.refused('RIG_MORPH_ONE_SIDED', split_morph, mesh, 'wink')
        self.assertEqual(report['observed']['right'], 0)
        with_morph(mesh, 'still', POSITION=deltas*0)
        self.refused('RIG_MORPH_ONE_SIDED', split_morph, mesh, 'still')

    # Mirroring

    def test_left_only_target_becomes_its_exact_reflection(self):
        mesh = face();x = mesh.positions[:, 0]
        deltas = np.where(x[:, None] < -.02, random_deltas(len(x)), 0)
        with_morph(mesh, 'mouthSmileLeft', POSITION=deltas, NORMAL=deltas[:, [1, 2, 0]])
        result, report = mirror_morph(mesh, 'mouthSmileLeft')
        created = result.morphs['mouthSmileRight']
        rows = np.arange(len(x)).reshape(6, 9)[:, ::-1].ravel()
        np.testing.assert_array_equal(created['POSITION'], deltas[rows]*FLIP)
        np.testing.assert_array_equal(created['NORMAL'], deltas[rows][:, [1, 2, 0]]*FLIP)
        self.assertFalse(np.signbit(created['POSITION'][x < .02]).any())
        self.assertFalse(created['POSITION'][x < .02].any())
        self.assertEqual((report['created'], report['moving_vertices']), ('mouthSmileRight', int((x < -.02).sum())))
        back, _ = mirror_morph(result, 'mouthSmileRight', to='again')
        np.testing.assert_array_equal(back.morphs['again']['POSITION'], deltas)
        self.assertEqual(list(mesh.morphs), ['mouthSmileLeft'])

    def test_partners_agree_with_an_exhaustive_search(self):
        rng = np.random.default_rng(7)
        for spread, tolerance in ((.001, 1e-4), (.0004, 1e-4), (.0004, 3e-5), (.01, 0.)):
            base = rng.uniform(-spread, spread, (150, 3))
            noise = rng.uniform(-1.2e-4, 1.2e-4, base.shape)*(rng.random((150, 1)) < .7)
            points = rng.permutation(np.r_[base, base*FLIP+noise])
            mesh = Mesh('cloud', points, np.arange(300).reshape(-1, 3))
            distance = np.linalg.norm(points[None]-(points*FLIP)[:, None], axis=2)
            expected = np.where(distance.min(axis=1) <= tolerance, distance.argmin(axis=1), -1)
            self.assertTrue((expected < 0).any() and (expected >= 0).any())
            np.testing.assert_array_equal(mirror_partners(mesh, tolerance), expected)
            with patch.object(rig_morph_mirror, '_BLOCK', 7):
                np.testing.assert_array_equal(mirror_partners(mesh, tolerance), expected)

    def test_zero_tolerance_pairs_exact_positions_only(self):
        mesh = face();mesh.positions[8, 1] += 1e-9
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            partner = mirror_partners(mesh, 0)
        self.assertEqual(np.flatnonzero(partner < 0).tolist(), [0, 8])
        self.assertEqual(partner[4], 4)

    def test_tolerance_decides_whether_a_moving_vertex_has_a_partner(self):
        mesh = face();mesh.positions[8, 1] += 5e-5
        with_morph(mesh, 'smileLeft', POSITION=np.where(mesh.positions[:, :1] < 0, .01, 0)*np.ones(3))
        result, _ = mirror_morph(mesh, 'smileLeft')
        np.testing.assert_array_equal(result.morphs['smileRight']['POSITION'][8], [-.01, .01, .01])
        report = self.refused('RIG_MORPH_ASYMMETRIC', mirror_morph, mesh, 'smileLeft', tolerance_m=1e-5)
        self.assertEqual(report['observed'], dict(count=1, first=[0]))

    def test_vertices_that_stay_still_need_no_partner(self):
        mesh = face();mesh.positions[8, 1] += .002
        deltas = np.zeros_like(mesh.positions);deltas[[10, 53]] = [.01, .02, .03];deltas[0] = 1e-7
        result, report = mirror_morph(with_morph(mesh, 'smileLeft', POSITION=deltas), 'smileLeft')
        self.assertEqual(report['unmatched_vertices'], dict(count=2, first=[0, 8]))
        np.testing.assert_array_equal(np.flatnonzero(result.morphs['smileRight']['POSITION'].any(axis=1)), [16, 45])

    def closed_mouth(self):
        """Two strips that touch along y = 0; only the lower one opens."""
        points, triangles, opens = [], [], []
        for edge, y in ((0, .02), (1, -.02)):
            first = len(points)
            # The lower lip lists its vertices right to left, so order gives no hint.
            for x in (-.02, 0., .02) if not edge else (.02, 0., -.02):
                points += [[x, 0, 0], [x, y, 0]]
            for i in (first, first+2):
                triangles += [[i, i+2, i+1], [i+1, i+2, i+3]]
            opens += [bool(edge)]*6
        mesh = Mesh('mouth', np.array(points, dtype=float), np.array(triangles))
        deltas = np.where(np.array(opens)[:, None], [.001, -.01, .002], 0.)
        return with_morph(mesh, 'jawLeft', POSITION=np.where(mesh.positions[:, :1] < 0, deltas, 0)), np.array(opens)

    def test_closed_lips_keep_their_own_motion(self):
        mesh, opens = self.closed_mouth()
        created = mirror_morph(mesh, 'jawLeft')[0].morphs['jawRight']['POSITION']
        moved = opens & (mesh.positions[:, 0] > 0)
        np.testing.assert_array_equal(created[moved], [[-.001, -.01, .002]]*2)
        self.assertFalse(created[~moved].any())

    def test_hard_edges_pair_by_their_surface_direction(self):
        # Two walls that share one edge position on each side, in different vertex orders.
        side = lambda s: [[s, 0, 0], [s, 1, 0], [s, 0, 1]]
        roof = lambda s: [[s, 0, 0], [s, 0, 1], [2*s, 0, 0]]
        mesh = Mesh('box', np.array(side(-1)+roof(-1)+roof(1)+side(1), dtype=float),
                    np.array([[0, 1, 2], [3, 5, 4], [6, 7, 8], [9, 11, 10]]))
        self.assertEqual(mirror_partners(mesh).tolist(), [9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2])

    def test_indistinguishable_vertices_that_part_are_refused(self):
        mesh = face();count = len(mesh.positions)
        double = Mesh('double', np.r_[mesh.positions, mesh.positions], np.r_[mesh.triangles, mesh.triangles+count])
        deltas = np.zeros((2*count, 3));deltas[:count, 1] = .01
        report = self.refused('RIG_MORPH_AMBIGUOUS', mirror_morph, with_morph(double, 'aLeft', POSITION=deltas), 'aLeft')
        self.assertEqual(report['observed']['count'], count)
        deltas[count:, 1] = .01
        result, _ = mirror_morph(with_morph(double, 'aLeft', POSITION=deltas), 'aLeft')
        np.testing.assert_array_equal(result.morphs['aRight']['POSITION'], deltas)

    def test_nearly_equal_surroundings_still_count_as_a_tie(self):
        mesh = face();count = len(mesh.positions)
        copy = mesh.positions.copy();copy[22] += [1e-10, 0, 0]
        double = Mesh('double', np.r_[mesh.positions, copy], np.r_[mesh.triangles, mesh.triangles+count])
        deltas = np.zeros((2*count, 3));deltas[:count, 1] = .01
        report = self.refused('RIG_MORPH_AMBIGUOUS', mirror_morph, with_morph(double, 'aLeft', POSITION=deltas), 'aLeft')
        self.assertEqual(report['observed']['count'], count-1)

    def test_two_sided_sheet_pairs_within_each_side(self):
        mesh = face();count = len(mesh.positions)
        back = Mesh('sheet', np.r_[mesh.positions, mesh.positions], np.r_[mesh.triangles, mesh.triangles[:, ::-1]+count])
        single = mirror_partners(mesh)
        np.testing.assert_array_equal(mirror_partners(back), np.r_[single, single+count])
        same = Mesh('copy', back.positions, np.r_[mesh.triangles, mesh.triangles+count])
        np.testing.assert_array_equal(mirror_partners(same), np.r_[single, single])

    def test_mirrored_texture_coordinates_reverse_tangent_deltas(self):
        for reverse in (1., -1.):
            mesh = face();count = len(mesh.positions);left = mesh.positions[:, :1] < 0
            mesh.attributes['TANGENT'] = np.where(left, [1., 0., 0., 1.], [-reverse, 0., 0., 1.])
            deltas = np.where(left, random_deltas(count), 0)
            result, _ = mirror_morph(with_morph(mesh, 'aLeft', POSITION=deltas, TANGENT=deltas), 'aLeft')
            created = result.morphs['aRight']
            np.testing.assert_array_equal(created['TANGENT'], created['POSITION']*reverse)

    def test_crowded_vertices_are_bounded(self):
        points = np.random.default_rng(1).uniform(-1e-5, 1e-5, (300, 3))
        mesh = Mesh('dust', points, np.arange(300).reshape(-1, 3))
        with patch.object(rig_morph_mirror, 'MAX_PAIR_TESTS', 1000):
            self.refused('RIG_LIMIT_MORPH_PAIRS', mirror_partners, mesh)

    # Names, sides and refused input

    def test_side_suffixes(self):
        for name, expected in {'mouthSmileLeft': 'mouthSmileRight', 'mouthsmileright': 'mouthsmileleft',
                               'BLINK_LEFT': 'BLINK_RIGHT', 'eye_blink_l': 'eye_blink_r', 'blink.R': 'blink.L',
                               'eyeBlinkL': 'eyeBlinkR', 'eyeLookInLeft': 'eyeLookInRight'}.items():
            self.assertEqual(opposite_name(name), expected)
        for name in ('smile', 'jawOpen', 'Left', 'browL2', 'control', 'leftEye'):
            self.refused('RIG_MORPH_SIDE', opposite_name, name)

    def test_left_follows_the_skeleton_then_the_contract(self):
        bones = lambda x: dict(bones=[dict(role='head', head=[.4, 0, 0]), dict(role='eye.left', head=[x, 0, 0]),
                                      dict(role='eye.right', head=[-x, 0, 0]), dict(role='ear.left', head=[-9, 0, 0])])
        self.assertEqual(left_side(bones(-.1)), ('negative-x', 'skeleton'))
        self.assertEqual(left_side(bones(.1)), ('positive-x', 'skeleton'))
        for skeleton in (None, dict(bones=[]), bones(0.), bones(1e-9)):
            self.assertEqual(left_side(skeleton), ('negative-x', 'contract'))
        mesh = with_morph(face(), 'smile', POSITION=random_deltas(54));request = dict(action='split', name='smile')
        result, report = correct_morph(mesh, request, bones(.1))
        self.assertEqual((report['left_side'], report['left_side_from']), ('positive-x', 'skeleton'))
        self.assertTrue(result.morphs['smileLeft']['POSITION'][8].any())
        _, report = correct_morph(mesh, {**request, 'left_side': 'negative-x'}, bones(.1))
        self.assertEqual((report['left_side'], report['left_side_from']), ('negative-x', 'explicit'))

    def test_invalid_input_has_a_structured_refusal(self):
        good = face();count = len(good.positions);deltas = random_deltas(count);with_morph(good, 'smile', POSITION=deltas)
        with_morph(good, 'smileLeft', POSITION=deltas)
        for value in (np.nan, np.inf, -np.inf):
            broken = deltas.copy();broken[3, 1] = value
            self.refused('RIG_NONFINITE', split_deltas, good.positions, broken)
            mesh = with_morph(face(), 'aLeft', POSITION=broken)
            self.refused('RIG_NONFINITE', split_morph, mesh, 'aLeft')
            self.refused('RIG_NONFINITE', mirror_morph, mesh, 'aLeft')
        self.refused('RIG_VERTICES', split_deltas, good.positions*np.nan, deltas)
        self.refused('RIG_MORPH_TOPOLOGY', split_deltas, good.positions, deltas[1:])
        self.refused('RIG_MORPH_TOPOLOGY', mirror_morph, with_morph(face(), 'aLeft', POSITION=deltas[1:]), 'aLeft')
        self.refused('RIG_MORPH_MISSING', split_morph, good, 'frown')
        self.refused('RIG_MORPH_MISSING', mirror_morph, good, 'frownLeft')
        for falloff in (0, -1, np.nan, np.inf, True, '1', None, 10**400):
            self.refused('RIG_MORPH_INPUT', split_morph, good, 'smile', falloff_m=falloff)
        for tolerance in (-1e-9, 1.01e-4, np.nan, True, '0'):
            self.refused('RIG_MORPH_INPUT', split_morph, good, 'smile', left='a', tolerance_m=tolerance)
            self.refused('RIG_MORPH_INPUT', mirror_morph, good, 'smileLeft', tolerance_m=tolerance)
        self.refused('RIG_MORPH_INPUT', split_morph, good, 'smile', side='left')
        self.refused('RIG_MORPH_INPUT', split_morph, good, 'smile', replace=1)
        for name in ('', 'a b', 'smile\n', 'caf\u00e9', 'bad\udcff', '-a', 'a'*129, 7, None, ['a']):
            self.refused('RIG_MORPH_NAME', split_morph, good, name)
            if name is not None:
                self.refused('RIG_MORPH_NAME', split_morph, good, 'smile', left=name)
                self.refused('RIG_MORPH_NAME', mirror_morph, good, 'smileLeft', to=name)
        self.refused('RIG_MORPH_NAME', split_morph, good, 'smile', left='same', right='same')
        self.refused('RIG_MORPH_EXISTS', split_morph, good, 'smile')
        self.refused('RIG_MORPH_EXISTS', split_morph, good, 'smile', left='smile', replace=True)
        self.refused('RIG_MORPH_EXISTS', mirror_morph, good, 'smileLeft', to='smile')
        self.refused('RIG_MORPH_EXISTS', mirror_morph, good, 'smileLeft', to='smileLeft', replace=True)
        self.assertEqual(list(split_morph(good, 'smile', replace=True)[0].morphs), ['smile', 'smileLeft', 'smileRight'])
        for request in (dict(action='split'), dict(action='split', name='smile', to='x'),
                        dict(action='mirror', name='smileLeft', falloff_m=.1)):
            self.refused('RIG_MORPH_EDIT', correct_morph, good, request)

    # Files

    def test_halves_survive_a_glb_round_trip(self):
        mesh = with_morph(face(), 'smile', POSITION=random_deltas(54))
        result, _ = split_morph(mesh, 'smile')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'face.glb';export_geometry(Geometry([result], [dict(name='skin')]), path, provenance={})
            loaded = load_character_model(path).geometry.meshes[0].morphs
        self.assertEqual(list(loaded), ['smile', 'smileleft', 'smileright'])
        np.testing.assert_allclose(loaded['smileleft']['POSITION']+loaded['smileright']['POSITION'],
                                   loaded['smile']['POSITION'], rtol=0, atol=1e-6)


class MorphMirrorRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name);self.root = Path(self.rig.root)

    def run_cli(self, *arguments, root=None):
        output = io.StringIO()
        with redirect_stdout(output):
            status = rig.main([arguments[0], '--run-dir', str(root or self.root), *arguments[1:]])
        return status, json.loads(output.getvalue())

    def correction(self, value, target='strip'):
        manifest = self.rig.manifest
        return dict(schema_version=1, kind='hatch-3d-rig-correction', rig_id=manifest['id'], rig_version=manifest['version'],
                    expected_sha256=rig_signature(manifest), author='fixture', reason='Derive a target', created_at=timestamp(),
                    edits=[dict(operation='morph', target=target, value=value)])

    def test_commands_add_versioned_targets_to_a_run(self):
        source = self.rig.manifest['source']['sha256']
        status, result = self.run_cli('split-morph', '--mesh', 'strip', '--morph', 'blink', '--falloff-m', '0.01')
        self.assertEqual(status, 0)
        report, = result['result']['morphs']
        self.assertEqual((report['left'], report['right'], report['falloff_m']), ('blinkLeft', 'blinkRight', .01))
        loaded = load_rig(self.root);morphs = loaded.geometry.meshes[0].morphs
        np.testing.assert_array_equal(morphs['blinkLeft']['POSITION'][:, 2], [0, NEAR, 0, NEAR])
        np.testing.assert_array_equal(morphs['blinkRight']['POSITION'][:, 2], [NEAR, 0, NEAR, 0])
        self.assertEqual(loaded.manifest['facial']['morph_targets'], {'strip': ['blink', 'blinkLeft', 'blinkRight']})
        self.assertEqual(loaded.manifest['source']['sha256'], source)
        self.assertEqual(set(loaded.weights), {'strip'})
        self.assertEqual(expression_catalog(loaded)['availability']['wink-left']['control'], 'blinkLeft')

        status, result = self.run_cli('mirror-morph', '--mesh', 'strip', '--morph', 'blinkLeft')
        self.assertEqual((status, result['error']['code']), (1, 'RIG_MORPH_EXISTS'))
        status, result = self.run_cli('mirror-morph', '--mesh', 'strip', '--morph', 'blinkLeft', '--to', 'wink', '--tolerance-m', '0')
        report, = result['result']['morphs']
        self.assertEqual((status, report['created'], report['tolerance_m']), (0, 'wink', 0.))
        morphs = load_rig(self.root).geometry.meshes[0].morphs
        np.testing.assert_array_equal(morphs['wink']['POSITION'], morphs['blinkRight']['POSITION'])

    def test_equal_requests_store_equal_geometry(self):
        hashes = set()
        for name in ('one', 'two'):
            other = fixture(self.temp.name, name=name)
            self.assertEqual(self.run_cli('split-morph', '--mesh', 'strip', '--morph', 'blink', root=other.root)[0], 0)
            hashes.add(load_rig(other.root).manifest['geometry']['data']['sha256'])
        self.assertEqual(len(hashes), 1)

    def test_only_a_new_target_drops_clips_with_weights(self):
        self.run_cli('split-morph', '--mesh', 'strip', '--morph', 'blink', '--left', 'l', '--right', 'r')
        before = load_rig(self.root)
        before.clips['kept'] = {**deepcopy(self.rig.clips['bend']), 'id': 'kept'}
        before.clips['kept']['tracks'] = [dict(target='strip', path='weights', interpolation='LINEAR', times=[0., 1.],
                                               values=[[0., 0., 0.], [1., 0., 0.]])]
        value = dict(action='split', name='blink', left='l', right='r', replace=True, left_side='positive-x')
        self.rig = before
        result, report = apply_rig_corrections(before, self.correction(value), persist=False)
        self.assertEqual((report['invalidated'], 'kept' in result.clips), ([], True))
        # A new target changes the count, so the weight track no longer fits.
        _, report = apply_rig_corrections(before, self.correction({**value, 'left': 'new'}), persist=False)
        self.assertEqual(report['invalidated'], ['clip:kept'])
        np.testing.assert_array_equal(result.geometry.meshes[0].morphs['l']['POSITION'][:, 2], [NEAR, 0, NEAR, 0])

    def test_correction_takes_the_left_side_from_the_rig(self):
        with patch.object(rig_morph_mirror, 'left_side', return_value=('positive-x', 'skeleton')) as chosen:
            _, report = apply_rig_corrections(self.rig, self.correction(dict(action='split', name='blink')), persist=False)
        self.assertEqual(chosen.call_args.args, (self.rig.skeleton,))
        self.assertEqual(report['morphs'][0]['left_side'], 'positive-x')

    def test_refused_requests_leave_the_run_unchanged_and_name_no_path(self):
        snapshot = lambda: {str(p.relative_to(self.root)): p.read_bytes() for p in sorted(self.root.rglob('*')) if p.is_file()}
        before = snapshot()
        for code, arguments in {
                'RIG_MESH': ('split-morph', '--mesh', 'other', '--morph', 'blink'),
                'RIG_MORPH_MISSING': ('split-morph', '--mesh', 'strip', '--morph', 'smile'),
                'RIG_MORPH_SIDE': ('mirror-morph', '--mesh', 'strip', '--morph', 'blink'),
                'RIG_MORPH_INPUT': ('split-morph', '--mesh', 'strip', '--morph', 'blink', '--falloff-m', 'nan'),
                'RIG_MORPH_NAME': ('mirror-morph', '--mesh', 'strip', '--morph', 'blink', '--to', 'bad\udcff')}.items():
            status, result = self.run_cli(*arguments)
            self.assertEqual((status, result['error']['code']), (1, code))
            self.assertNotIn(Path(self.temp.name).name, json.dumps(result))
        self.assertEqual(snapshot(), before)
        for code, value, target in (('RIG_MORPH_EDIT', dict(action='split', name='blink'), 'other'),
                                    ('RIG_MORPH_EDIT', dict(action='mirror'), 'strip'),
                                    ('RIG_MORPH_NAME', dict(action='split', name=['blink']), 'strip')):
            with self.assertRaises(RigError) as caught:
                apply_rig_corrections(self.rig, self.correction(value, target))
            self.assertEqual(caught.exception.report['code'], code)
        self.assertEqual(snapshot(), before)


if __name__ == '__main__':
    unittest.main()
