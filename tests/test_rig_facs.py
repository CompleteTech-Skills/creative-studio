from copy import deepcopy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from rig_test_helpers import fixture
from test_rig_specializations import eyelid_fixture
import rig
import rig_facs
from rig_contracts import validate_contract
from rig_corrections import apply_rig_corrections
from rig_demo import create_demo
from rig_errors import RigError, timestamp
from rig_facial import EXPRESSION_ALIASES, VISEMES, apply_expressions
from rig_models import load_rig, rig_signature
from rig_operations import pose_operation
from rig_skeleton import neutral_pose
from rig_skinning import evaluate_deformation

# Written out independently of the implementation's generated vocabulary.
ARKIT = '''
browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft
cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight
eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft
eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft
mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight
mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft
mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft
noseSneerRight tongueOut'''.split()


def set_morphs(mesh, names, *, empty=()):
    mesh.morphs = {};mesh.morph_defaults = {}
    for index, name in enumerate(names):
        delta = np.zeros_like(mesh.positions)
        if name not in empty:delta[:, 2] = .01*(index+1)
        mesh.morphs[name] = {'POSITION': delta}


def expression(morphs, incompatible=()):
    return dict(schema_version=1, morphs=morphs, bones={}, incompatible=list(incompatible))


class FacsVocabularyTests(unittest.TestCase):
    def test_vocabulary_is_exactly_the_52_arkit_channels(self):
        self.assertEqual(len(ARKIT), 52);self.assertEqual(list(rig_facs.CHANNELS), sorted(ARKIT))

    def test_mirroring_pairs_every_left_with_its_right_and_keeps_central_channels(self):
        self.assertEqual(len(rig_facs.SYMMETRY_PAIRS), 20)
        for name in ARKIT:
            partner = (name[:-4]+'Right' if name.endswith('Left') else name[:-5]+'Left' if name.endswith('Right') else name)
            self.assertEqual(rig_facs.MIRROR[name], partner)

    def test_every_channel_accepts_its_documented_spellings(self):
        import re
        for name in ARKIT:
            snake = re.sub('([A-Z])', r'_\1', name).lower()
            spellings = [name, name.lower(), name.upper(), snake, snake.replace('_', '-'), snake.replace('_', ' ')]
            for side in ('Left', 'Right'):
                if name.endswith(side):
                    base = name[:-len(side)]
                    spellings += [base+side[0], base+'_'+side[0], base+'.'+side[0].lower(), snake[:-len(side)]+side[0].lower()]
            for spelling in spellings:
                with self.subTest(spelling=spelling):self.assertEqual(rig_facs.normalize_channel(spelling), name)

    def test_short_aliases_agree_with_existing_facial_labels(self):
        for spelling, channel in {'blink.L': 'eyeBlinkLeft', 'blink_r': 'eyeBlinkRight', 'smile.l': 'mouthSmileLeft',
                                  'sneer-right': 'noseSneerRight', 'jaw_l': 'jawLeft', 'mouth.R': 'mouthRight'}.items():
            self.assertEqual(rig_facs.normalize_channel(spelling), channel)
        for control, channel in {'wink-left': 'eyeBlinkLeft', 'wink-right': 'eyeBlinkRight', 'jaw-open': 'jawOpen',
                                 'mouth-corner-left': 'mouthSmileLeft', 'mouth-corner-right': 'mouthSmileRight'}.items():
            for label in EXPRESSION_ALIASES[control]:
                self.assertEqual(rig_facs.normalize_channel(label), channel, label)

    def test_ambiguous_or_unknown_names_are_not_guessed(self):
        for name in ('', '...', 'blink', 'eyeBlink', 'smile', 'wink', 'mouthCorner', 'jaw', 'mouth', 'cheekPuffLeft',
                     'jawOpenLeft', 'blink.L.001', 'eyeBlinkLeft (2)', 'face.eyeBlinkLeft', 'Lblink', '\u5de6blink', 'aa'):
            with self.subTest(name=name):self.assertIsNone(rig_facs.normalize_channel(name))

    def test_mixes_cover_the_existing_controls_with_valid_distinct_weights(self):
        self.assertEqual(set(rig_facs.EXPRESSION_MIXES), set(EXPRESSION_ALIASES))
        self.assertEqual(set(rig_facs.VISEME_MIXES), set(VISEMES))
        for mix in (*rig_facs.EXPRESSION_MIXES.values(), *rig_facs.VISEME_MIXES.values()):
            self.assertLessEqual(set(mix), set(ARKIT))
            self.assertTrue(all(0 < weight <= 1 for weight in mix.values()))
        self.assertEqual(len({json.dumps(mix, sort_keys=True) for mix in rig_facs.VISEME_MIXES.values()}), 15)

    def test_vocabulary_import_needs_no_3d_dependency(self):
        code = 'import sys;sys.path.insert(0,sys.argv[1]);import rig_facs,rig;assert not {"numpy","jsonschema"}&set(sys.modules)'
        scripts = Path(rig_facs.__file__).parent
        subprocess.run([sys.executable, '-c', code, str(scripts)], check=True)


class FacsCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name, animated=False);self.mesh = self.rig.geometry.meshes[0]
        self.rig.manifest['facial']['expressions'] = {}

    def add_mesh(self, identifier, names, **options):
        mesh = deepcopy(self.mesh);mesh.id = identifier;set_morphs(mesh, names, **options)
        self.rig.geometry.meshes.append(mesh);return mesh

    def assert_partition(self, report):
        self.assertEqual(sorted(report['mapped']+report['empty']+report['missing']), sorted(ARKIT))

    def test_complete_rig_maps_all_52_and_composes_every_control(self):
        set_morphs(self.mesh, ARKIT);report = rig_facs.facs_coverage(self.rig)
        self.assertEqual(report['mapped'], sorted(ARKIT));self.assertEqual(report['missing'], [])
        self.assertEqual(report['unmapped_morphs'], [])
        for name in ARKIT:
            channel = report['channels'][name]
            self.assertEqual([(t['mesh'], t['morph']) for t in channel['targets']], [('strip', name)])
            self.assertEqual((channel['minimum'], channel['maximum'], channel['default']), (0., 1., 0.))
        for name, value in {**report['expressions'], **report['visemes']}.items():
            self.assertIn(value['status'], ('direct', 'composed', 'rest'), name);self.assertEqual(value['missing'], [])
        controls = {name: value['control'] for name, value in
                    {**report['channels'], **report['expressions'], **report['visemes']}.items()}
        validate_contract({**self.rig.manifest['facial'], 'expressions': controls}, 'FacialController')

    def test_aliased_subset_reports_exact_missing_and_unmapped(self):
        set_morphs(self.mesh, ['eye_blink_l', 'blink.r', 'jaw-open', 'mouthSmile', 'viseme_aa', 'body-shape'])
        report = rig_facs.facs_coverage(self.rig);mapped = ['eyeBlinkLeft', 'eyeBlinkRight', 'jawOpen']
        self.assertEqual(report['mapped'], mapped);self.assertEqual(report['empty'], [])
        self.assertEqual(report['missing'], [name for name in sorted(ARKIT) if name not in mapped])
        self.assertEqual({item['morph']: (item['reason'], item['channels'], item['controls']) for item in report['unmapped_morphs']}, {
            'mouthSmile': ('both-sides', ['mouthSmileLeft', 'mouthSmileRight'], ['smile']),
            'viseme_aa': ('no-channel', [], ['viseme-aa']), 'body-shape': ('no-channel', [], [])})
        self.assertEqual(report['expressions']['smile']['status'], 'direct')
        self.assertEqual(report['expressions']['blink']['status'], 'composed')
        self.assertEqual(report['expressions']['surprise']['status'], 'partial')
        self.assertIsNone(report['expressions']['surprise']['control'])
        self.assertEqual(report['expressions']['surprise']['missing'],
                         ['browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'eyeWideLeft', 'eyeWideRight'])
        self.assertEqual(report['expressions']['anger']['status'], 'unavailable')
        self.assertEqual(report['visemes']['viseme-aa']['status'], 'direct')
        self.assertEqual(report['visemes']['viseme-sil']['status'], 'rest')

    def test_names_survive_the_lowercasing_model_import(self):
        from rig_gltf import export_geometry
        from rig_jobs import create_run
        set_morphs(self.mesh, ARKIT);source = Path(self.temp.name)/'face.glb'
        export_geometry(self.rig.geometry, source, provenance={'fixture': True})
        imported = create_run(source, Path(self.temp.name)/'face', identifier='face')
        self.assertIn('eyeblinkleft', imported.geometry.meshes[0].morphs)
        self.assertEqual(rig_facs.facs_coverage(imported)['mapped'], sorted(ARKIT))

    def test_zero_deltas_are_empty_not_mapped_and_no_geometry_is_created(self):
        set_morphs(self.mesh, ['jawOpen', 'tongueOut'], empty=['tongueOut'])
        before = {name: value['POSITION'].copy() for name, value in self.mesh.morphs.items()}
        manifest = deepcopy(self.rig.manifest);report = rig_facs.facs_coverage(self.rig)
        self.assertEqual((report['mapped'], report['empty']), (['jawOpen'], ['tongueOut']));self.assert_partition(report)
        self.assertIsNone(report['channels']['tongueOut']['control'])
        self.assertEqual(report['visemes']['viseme-TH']['missing'], ['tongueOut'])
        self.assertEqual(self.rig.manifest, manifest);self.assertEqual(list(self.mesh.morphs), list(before))
        for name, value in before.items():np.testing.assert_array_equal(self.mesh.morphs[name]['POSITION'], value)

    def test_one_channel_drives_every_mesh_but_never_two_spellings_on_one(self):
        set_morphs(self.mesh, ['blink.L', 'eye_blink_l']);self.add_mesh('lashes', ['blink_l'])
        self.add_mesh('teeth', ['eyeBlinkLeft'], empty=['eyeBlinkLeft'])
        report = rig_facs.facs_coverage(self.rig)
        self.assertEqual(report['channels']['eyeBlinkLeft']['control']['morphs'],
                         {'strip::eye_blink_l': 1., 'lashes::blink_l': 1.})
        self.assertEqual([(i['morph'], i['reason'], i['channels']) for i in report['unmapped_morphs']],
                         [('blink.L', 'duplicate', ['eyeBlinkLeft'])])
        # An empty placeholder never hides a real shape under another spelling.
        set_morphs(self.mesh, ['eyeBlinkLeft', 'blink.L'], empty=['eyeBlinkLeft'])
        self.assertIn('strip::blink.L', rig_facs.facs_coverage(self.rig)['channels']['eyeBlinkLeft']['control']['morphs'])

    def test_malformed_region_metadata_and_unaddressable_mesh_ids_stay_diagnosable(self):
        set_morphs(self.mesh, ['blink', 'jawOpen'])
        for region in ({}, [], None, 3, 'missing-bone'):
            self.mesh.region = region
            with self.subTest(region=region):
                self.assertEqual(rig_facs.facs_coverage(self.rig)['unmapped_morphs'][0]['reason'], 'both-sides')
        self.mesh.id = 'strip::face';report = rig_facs.facs_coverage(self.rig)
        self.assertEqual(report['mapped'], ['jawOpen']);self.assertIsNone(report['channels']['jawOpen']['control'])

    def test_control_is_withheld_beyond_the_expression_contract(self):
        set_morphs(self.mesh, ['jawOpen'])
        for index in range(127):self.add_mesh(f'part-{index}', ['jawOpen'])
        self.assertEqual(len(rig_facs.facs_coverage(self.rig)['channels']['jawOpen']['control']['morphs']), 128)
        self.add_mesh('part-127', ['jawOpen']);report = rig_facs.facs_coverage(self.rig)
        self.assertEqual(report['mapped'], ['jawOpen']);self.assertIsNone(report['channels']['jawOpen']['control'])

    def test_geometry_without_a_skeleton_is_reported(self):
        set_morphs(self.mesh, ['jawOpen']);self.rig.manifest['skeleton'] = None
        report = rig_facs.facs_coverage(self.rig)
        self.assertEqual((report['mapped'], report['skeletal']), (['jawOpen'], []))

    def test_controls_inherit_authored_conflicts_in_both_directions(self):
        set_morphs(self.mesh, ['mouthSmileLeft', 'mouthSmileRight', 'jawOpen', 'frown'])
        self.rig.manifest['facial']['expressions'] = {
            'grin': expression({'mouthSmileLeft': 1., 'mouthSmileRight': 1.}, ['pout']), 'pout': expression({'frown': 1.}),
            'smile': expression({'strip::mouthSmileLeft': .5}), 'gasp': expression({'jawOpen': 1.}, ['smile'])}
        report = rig_facs.facs_coverage(self.rig);channels = report['channels']
        self.assertEqual(channels['mouthSmileLeft']['control']['incompatible'], ['gasp', 'pout'])
        self.assertEqual(channels['mouthSmileRight']['control']['incompatible'], ['pout'])
        self.assertEqual(channels['jawOpen']['control']['incompatible'], ['smile'])
        self.assertEqual(report['expressions']['smile']['status'], 'authored')
        self.assertEqual(report['expressions']['smile']['control'], self.rig.manifest['facial']['expressions']['smile'])
        self.rig.manifest['facial']['expressions']['mouthSmileLeft'] = channels['mouthSmileLeft']['control']
        pose = neutral_pose(self.rig.skeleton)
        for other in ('gasp', 'pout'):
            with self.assertRaises(RigError) as caught:apply_expressions(self.rig, pose, {'mouthSmileLeft': .5, other: .5})
            self.assertEqual(caught.exception.report['code'], 'RIG_EXPRESSION_CONFLICT')
        with self.assertRaises(RigError) as caught:apply_expressions(self.rig, pose, {'mouthSmileLeft': 1.1})
        self.assertEqual(caught.exception.report['code'], 'RIG_EXPRESSION_INTENSITY')

    def test_a_control_never_conflicts_with_its_own_name(self):
        set_morphs(self.mesh, ['jawOpen'])
        self.rig.manifest['facial']['expressions'] = {'yawn': expression({'jawOpen': 1.}, ['jaw-open', 'jawOpen', 'blink'])}
        report = rig_facs.facs_coverage(self.rig)
        self.assertEqual(report['channels']['jawOpen']['control']['incompatible'], ['blink', 'jaw-open'])
        self.assertEqual(report['expressions']['jaw-open']['control']['incompatible'], ['blink', 'jawOpen'])

    def test_installed_control_moves_only_its_real_vertices(self):
        set_morphs(self.mesh, ['jawOpen', 'mouthFunnel'])
        from rig_jobs import save_rig
        save_rig(self.rig, operation='facs-fixture')
        control = rig_facs.facs_coverage(self.rig)['visemes']['viseme-oh']['control']
        correction = dict(schema_version=1, kind='hatch-3d-rig-correction', rig_id=self.rig.manifest['id'],
            rig_version=self.rig.manifest['version'], expected_sha256=rig_signature(self.rig.manifest), author='fixture',
            reason='Install a composed viseme', created_at=timestamp(),
            edits=[dict(operation='expression', target='viseme-oh', value=control)])
        apply_rig_corrections(self.rig, correction);updated = load_rig(self.rig.root)
        neutral = neutral_pose(updated.skeleton);pose = apply_expressions(updated, neutral, {'viseme-oh': 1.})
        moved = evaluate_deformation(updated, pose)['strip']['positions']-evaluate_deformation(updated, neutral)['strip']['positions']
        np.testing.assert_allclose(moved[:, 2], .4*.01+.6*.02, atol=1e-7)
        self.assertEqual(rig_facs.facs_coverage(updated)['visemes']['viseme-oh']['status'], 'authored')

    def test_cli_prints_the_report_without_changing_the_run(self):
        set_morphs(self.mesh, ['jaw_open'])
        from rig_jobs import save_rig
        save_rig(self.rig, operation='facs-fixture')
        root = self.rig.root;before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()};output = io.StringIO()
        with redirect_stdout(output):self.assertEqual(rig.main(['facial-facs', '--run-dir', str(root)]), 0)
        self.assertEqual(json.loads(output.getvalue()), rig_facs.facs_coverage(load_rig(root)))
        self.assertEqual({p: p.read_bytes() for p in root.rglob('*') if p.is_file()}, before)
        output = io.StringIO()
        with redirect_stdout(output):self.assertEqual(rig.main(['facial-facs']), 1)
        self.assertEqual(json.loads(output.getvalue())['error']['code'], 'RIG_ARGUMENT')


class FacsSkeletalTests(unittest.TestCase):
    def test_demo_humanoid_reports_eye_shapes_and_skeletal_jaw(self):
        with tempfile.TemporaryDirectory() as directory:
            demo, _ = create_demo(Path(directory)/'human', 'humanoid', animate=False)
            report = rig_facs.facs_coverage(load_rig(demo.root))
        self.assertEqual(report['mapped'], ['eyeBlinkLeft', 'eyeBlinkRight']);self.assertEqual(len(report['missing']), 50)
        for side in ('left', 'right'):
            targets = report['channels']['eyeBlink'+side.title()]['targets']
            self.assertEqual([(t['mesh'], t['match']) for t in targets],
                             [('eye-white-'+side, 'eye-region'), ('pupil-'+side, 'eye-region')])
            self.assertEqual(report['channels']['eyeLookUp'+side.title()]['bones'], ['eye.'+side])
        self.assertEqual(report['channels']['jawOpen'],
            dict(status='missing', minimum=0., maximum=1., default=0., mirror='jawOpen', targets=[], bones=['jaw'], control=None))
        self.assertIn('jawOpen', report['missing'])
        self.assertEqual(report['skeletal'], [n for n in sorted(ARKIT) if n.startswith('eyeLook')]+['jawOpen'])
        self.assertEqual(report['expressions']['blink']['status'], 'authored')
        self.assertEqual(report['expressions']['wink-left']['control']['morphs'], {'eye-white-left::blink': 1., 'pupil-left::blink': 1.})
        self.assertFalse(any(value['status'] in ('direct', 'composed') for value in report['visemes'].values()))

    def test_only_configured_eye_joints_count_as_skeletal(self):
        character = eyelid_fixture();character.manifest['facial']['eyes'] = ['eye.left']
        self.assertEqual(rig_facs.facs_coverage(character)['skeletal'],
                         ['eyeLookDownLeft', 'eyeLookInLeft', 'eyeLookOutLeft', 'eyeLookUpLeft'])

    def test_gripper_jaws_are_not_a_face(self):
        with tempfile.TemporaryDirectory() as directory:
            demo, _ = create_demo(Path(directory)/'robot', 'robotic', animate=False)
            self.assertTrue(any(b['role'] == 'jaw.left' for b in demo.skeleton['bones']))
            self.assertEqual(rig_facs.facs_coverage(demo)['skeletal'], [])

    def test_gaze_keeps_eyelid_ownership_over_an_installed_channel(self):
        owned = eyelid_fixture();mesh = owned.geometry.meshes[0]
        mesh.morphs['eyeBlinkLeft'] = mesh.morphs.pop('lift');mesh.morph_defaults = {'eyeBlinkLeft': .25}
        owned.manifest['facial']['eyelids'][0]['morph'] = 'eyeBlinkLeft'
        report = rig_facs.facs_coverage(owned);channel = report['channels']['eyeBlinkLeft']
        self.assertEqual(channel['targets'][0]['eyelid_owner'], 'eye.left')
        owned.manifest['facial']['expressions'] = {'eyeBlinkLeft': channel['control']}
        gaze = pose_operation(owned, dict(gaze=[0, 2, 2]))
        both = pose_operation(owned, dict(gaze=[0, 2, 2], expressions={'eyeBlinkLeft': 1.}))
        self.assertEqual(both['morphs'], gaze['morphs'])
        self.assertEqual(pose_operation(owned, dict(expressions={'eyeBlinkLeft': 1.}))['morphs'], {'lid.left': {'eyeBlinkLeft': 1.}})
        # A binding that already breaks the ownership rules is still refused.
        owned.manifest['facial']['eyelids'].append(deepcopy(owned.manifest['facial']['eyelids'][0]))
        with self.assertRaises(RigError) as caught:rig_facs.facs_coverage(owned)
        self.assertEqual(caught.exception.report['code'], 'RIG_EYELID_CONFLICT')


if __name__ == '__main__':unittest.main()
