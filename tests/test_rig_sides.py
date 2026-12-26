"""The character's own left from template to export, and older files that meant the viewer's (#1107)."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from generate_rig_templates import build_templates
from rig import main
from rig_animation import evaluate_animation, validate_animation
from rig_corrections import apply_rig_corrections
from rig_demo import create_demo, ellipsoid, make_geometry
from rig_errors import RigError, atomic_json, object_hash, read_json, timestamp
from rig_facial import appendage_controls
from rig_gltf import export_geometry, export_gltf
from rig_import import load_character_model
from rig_jobs import create_run
from rig_models import Geometry, load_rig, rig_signature
from rig_operations import mutate, pose_operation
from rig_retarget import build_retarget_profile, retarget_animation, retarget_pose
from rig_sides import name_side, side_report, swap_name
from rig_skeleton import evaluate_fk, neutral_pose, validate_skeleton
from rig_skinning import evaluate_deformation, generate_skin_weights
from rig_templates import ROOT, generate_skeleton, list_templates, load_rig_template
from rig_validation import validate_rig

RIG_GATE = 'skinning'  # The gate of scripts/test_rig_gate.py that runs this file.
EXAMPLES = Path(__file__).resolve().parents[1]/'examples/rig-3d'
OLD = ROOT/'v1'
SIDED = ('humanoid', 'quadruped', 'winged-creature')


def middle(bone):
    return (np.asarray(bone['head'])+bone['tail'])/2


def pairs(bones):
    index = {b['role']: b for b in bones}
    return [(b, index[r[:-4]+'right']) for r, b in index.items() if r.endswith('.left')]


def swapped(name):
    return name.replace('left', '#').replace('right', 'left').replace('#', 'right')


def correction(rig, *edits):
    return dict(schema_version=1, kind='hatch-3d-rig-correction', rig_id=rig.manifest['id'],
                rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
                author='Sides test', reason='Check the side names.', created_at=timestamp(), edits=list(edits))


class SideCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def refused(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:call(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        self.assertNotIn(str(self.root), json.dumps(caught.exception.report))
        return caught.exception.report

    def cli(self, command, rig, *arguments):
        with redirect_stdout(StringIO()) as output:main([command, '--run-dir', str(rig.root), *arguments])
        return json.loads(output.getvalue())

    def character(self, name='person', template=None, *, landmarks=None, replace=False):
        """A plain body whose own left hand is large, fitted from the bounds alone."""
        source = self.root/(name+'.glb')
        if not source.exists():
            parts = [ellipsoid('body', [0, 1.02, 0], [.3, 1.02, .3], 0), ellipsoid('big-hand', [.72, .95, 0], [.13, .1, .1], 0),
                     ellipsoid('small-hand', [-.80, .95, 0], [.05, .1, .1], 0)]
            face = ellipsoid('face', [0, 1.79, .1], [.2, .2, .2], 0)
            x = face.positions[:, 0]
            for shape, side in (('eyeBlinkLeft', x > .02), ('eyeBlinkRight', x < -.02)):
                delta = np.zeros_like(face.positions);delta[side, 1] = -.01;face.morphs[shape] = dict(POSITION=delta)
            delta = np.zeros_like(face.positions);delta[:, 0] = .01;face.morphs['jawLeft'] = dict(POSITION=delta)
            export_geometry(Geometry([*parts, face], [dict(name='skin')]), source)
        run = self.root/('run-'+name)
        if not run.exists():create_run(source, run, identifier='person')
        parameters = dict(template=str(template or 'humanoid'), replace=replace)
        if landmarks is not None:parameters['landmarks'] = landmarks
        mutate(run, 'auto', parameters)
        return load_rig(run)


class TemplateSideTests(SideCase):
    def test_current_templates_name_the_characters_own_sides(self):
        for name in SIDED:
            template = load_rig_template(name)
            self.assertEqual((template['version'], template['side_convention']), ('2.0.0', 'character'))
            index = {b['id']: b for b in template['bones']}
            for front in [b for b in index if b.startswith(('eye.', 'toe.', 'paw.'))]:
                self.assertGreater(index[front]['tail'][2], index[front]['head'][2], front+' must face +Z')
            found = pairs(template['bones'])
            self.assertGreater(len(found), 5)
            for left, right in found:
                with self.subTest(template=name, joint=left['id']):
                    self.assertGreater(middle(left)[0], 0)
                    np.testing.assert_allclose(middle(left)*[-1, 1, 1], middle(right), atol=1e-12)
            for chain in template['ik']:
                if chain['id'].endswith('.left'):self.assertGreater(chain['pole'][0], 0, chain['id'])

    def test_robotic_jaws_are_named_along_the_reach_of_the_arm(self):
        template = load_rig_template('robotic');index = {b['id']: b for b in template['bones']}
        reach = np.subtract(index['gripper']['tail'], index['gripper']['head'])
        own_left = np.cross([0, 1, 0], reach)
        self.assertGreater(np.subtract(index['jaw.left']['head'], index['jaw.right']['head']) @ own_left, 0)
        self.assertNotIn('side_convention', template)

    def test_first_templates_keep_their_exact_content(self):
        frozen = {'custom': '6015435a1f27ccf579dd1a4741d18dac5a2938f4466c127fb1a69f5f53428a15', 'humanoid': 'c7deb96509bb258b9fb5f1c00ced0b2a40d5bffa5d632315c796fefb94241ce4', 'quadruped': '740af21da66bfbe6b31a3cea6dbfd126d544cedc152fee5ea7b2aacaed357a22',
                  'winged-creature': '09b22410ab4e85ad34c6f3ae1a062744d4046380be88fca5b0b7dd23bb27ae1a'}
        self.assertEqual({p.stem for p in OLD.glob('*.json')}, set(frozen))
        for name, expected in frozen.items():
            self.assertEqual(object_hash(read_json(OLD/(name+'.json'))), expected, name)
        self.assertEqual(object_hash(build_templates()['custom']), frozen['custom'])
        self.assertEqual({t['id']: t['side_convention'] for t in list_templates()},
                         {'custom': None, 'robotic': None, **{name: 'character' for name in SIDED}})

    def test_composed_template_must_mean_one_left(self):
        for name in ('custom', 'quadruped'):atomic_json(self.root/(name+'.json'), read_json(ROOT/(name+'.json')))
        horn = lambda side, x: dict(id='horn.'+side, role='horn.'+side, parent='head', head=[x, 1.1, .6],
                                    tail=[x, 1.3, .6], deform=True, mirror=None, roll=0.)
        child = dict(read_json(ROOT/'custom.json'), id='goat', extends=['quadruped'], bones=[horn('left', -.1), horn('right', .1)])
        atomic_json(self.root/'goat.json', child)
        self.refused('RIG_TEMPLATE_SIDES', load_rig_template, self.root/'goat.json')
        child.update(bones=[horn('left', .1), horn('right', -.1)], side_convention='character')
        atomic_json(self.root/'goat.json', child)
        self.assertEqual(load_rig_template(self.root/'goat.json')['side_convention'], 'character')
        # Without side names of its own a child takes the meaning of its parent.
        plain = dict(child, bones=[]);del plain['side_convention'];atomic_json(self.root/'goat.json', plain)
        self.assertEqual(load_rig_template(self.root/'goat.json')['side_convention'], 'character')
        atomic_json(self.root/'goat.json', dict(plain, side_convention='viewer'))
        self.refused('RIG_TEMPLATE_SIDES', load_rig_template, self.root/'goat.json')

    def test_names_that_carry_a_side(self):
        sides = dict(eyeBlinkLeft='left', eyelookupright='right', browRight='right', thumbright='right', blink_L='left',
                     **{'eye.R': 'right', 'eye-white-left': 'left', 'L_blink': 'left', 'left-eye-blink': 'left'})
        for name, side in sides.items():self.assertEqual(name_side(name), side, name)
        for name in ('blink', 'bright', 'viseme-bright', 'cleft', 'L', 'RR', 'curl', 'ear', 'leftover'):
            self.assertIsNone(name_side(name), name);self.assertEqual(swap_name(name), name)
        self.assertEqual([swap_name(n) for n in ('eyeBlinkLeft', 'blink_L', 'eye-white-right', 'JAW_LEFT')],
                         ['eyeBlinkRight', 'blink_R', 'eye-white-left', 'JAW_RIGHT'])


class FittingSideTests(SideCase):
    def test_asymmetric_character_keeps_its_sides_from_template_to_export(self):
        rig = self.character()
        self.assertEqual((rig.skeleton['side_convention'], rig.skeleton['version']), ('character', '2.0.0'))
        mutate(rig.root, 'weights', dict(method='rigid'));rig = load_rig(rig.root)
        self.assertGreater(evaluate_fk(rig.skeleton)['hand.left'][0, 3], 0)
        def owners(value, mesh):
            skin = value.weights[mesh];index = {b['id']: b['role'] for b in value.skeleton['bones']}
            return {index[skin.joints[j]].rpartition('.')[2] for j in np.unique(skin.indices[skin.weights > 0])}
        self.assertEqual((owners(rig, 'big-hand'), owners(rig, 'small-hand')), ({'left'}, {'right'}))
        report = side_report(rig)
        self.assertEqual(report['agree'], ['face::eyeblinkleft', 'face::eyeblinkright', 'face::jawleft'])
        check = next(c for c in validate_rig(rig)['checks'] if c['name'] == 'side-names')
        self.assertEqual((check['status'], check['value']), ('passed', 0))
        for suffix in ('.glb', '.gltf'):
            export_gltf(rig, self.root/('out'+suffix));loaded = load_character_model(self.root/('out'+suffix))
            self.assertEqual((loaded.skeleton['side_convention'], loaded.skeleton['version']), ('character', '2.0.0'))
            self.assertEqual((owners(loaded, 'big-hand'), owners(loaded, 'small-hand')), ({'left'}, {'right'}))
        document = json.loads((self.root/'out.gltf').read_text('utf-8'))
        joint = next(n for n in document['nodes'] if n['name'] == 'hand.left')
        del joint['extras']['hatchBone']['side_convention']
        (self.root/'out.gltf').write_text(json.dumps(document), encoding='utf-8')
        self.refused('RIG_SIDES', load_character_model, self.root/'out.gltf')
        joint['extras']['hatchBone']['side_convention'] = ['character']
        (self.root/'out.gltf').write_text(json.dumps(document), encoding='utf-8')
        self.refused('RIG_SIDES', load_character_model, self.root/'out.gltf')

    def test_first_template_still_fits_and_reports_an_imported_face_that_disagrees(self):
        rig = self.character(template=OLD/'humanoid.json')
        self.assertNotIn('side_convention', rig.skeleton);self.assertEqual(rig.skeleton['version'], '1.0.0')
        self.assertLess(evaluate_fk(rig.skeleton)['eye.left'][0, 3], 0)
        mutate(rig.root, 'weights', dict(method='rigid'));rig = load_rig(rig.root)
        report = validate_rig(rig);check = next(c for c in report['checks'] if c['name'] == 'side-names')
        self.assertTrue(report['ok']);self.assertEqual((check['status'], check['value']), ('warning', 3))
        self.assertIn('face::eyeblinkleft', check['message'])
        self.assertEqual(self.cli('facial-controls', rig)['side_names'], side_report(rig))
        self.assertIsNone(self.cli('inspect', rig)['side_convention'])

    def test_replacing_an_older_skeleton_starts_a_new_major_version_and_keeps_eyelids(self):
        rig = self.character(template=OLD/'humanoid.json')
        lid = dict(eye='eye.right', mesh='face', morph='eyeblinkleft', up_weight=0., down_weight=.5, up_radians=.3, down_radians=.3)
        rig, _ = apply_rig_corrections(rig, correction(rig, dict(operation='facial', target='face', value=dict(
            rig.manifest['facial'], eyes=['eye.right'], eyelids=[lid]))))
        place = {b['id']: b['head'] for b in rig.skeleton['bones']}
        fixed = correction(rig, dict(operation='template', target='skeleton', value=dict(template='humanoid')))
        by_correction, _ = apply_rig_corrections(rig, fixed, persist=False)
        self.assertEqual(by_correction.manifest['facial']['eyes'], ['eye.left'])
        by_auto = self.character(replace=True)
        for new in (by_correction, by_auto):
            self.assertEqual((new.skeleton['side_convention'], new.skeleton['version']), ('character', '2.0.0'))
            self.assertEqual(new.manifest['facial']['eyelids'][0]['eye'], 'eye.left')
            head = next(b['head'] for b in new.skeleton['bones'] if b['id'] == 'eye.left')
            np.testing.assert_allclose(head, place['eye.right'], atol=1e-9)
        again = self.character(replace=True, template=OLD/'humanoid.json')
        self.assertEqual((again.skeleton['version'], again.manifest['facial']['eyelids'][0]['eye']), ('3.0.0', 'eye.right'))

    def test_landmarks_made_for_the_first_template_are_refused_or_swapped_when_they_say_so(self):
        rig = self.character();sha = rig.manifest['source']['sha256']
        def mark(name, x, **extra):
            return dict(source_sha256=sha, landmarks={name: dict(head=[x, .98, 0], tail=[x*1.1, .9, 0], approved=True)}, **extra)
        def fit(marks):return self.character(replace=True, landmarks=marks)
        # One marked hand is enough: the other joints would land on the correct side.
        for x in (-.72, -.60):
            report = self.refused('RIG_SIDES', fit, mark('hand.left', x));self.assertEqual(report['observed'], ['hand.left'])
        fitted = fit(mark('hand.left', -.72, side_convention='viewer'))
        index = {b['id']: b for b in fitted.skeleton['bones']}
        self.assertEqual(index['hand.right']['head'], [-.72, .98, 0]);self.assertGreater(index['hand.left']['head'][0], 0)
        index = {b['id']: b for b in fit(mark('hand.left', .72)).skeleton['bones']}
        self.assertEqual(index['hand.left']['head'], [.72, .98, 0])
        crossed = {b['id']: b for b in fit(mark('hand.left', -.1, side_convention='character')).skeleton['bones']}
        self.assertEqual(crossed['hand.left']['head'][0], -.1)
        self.refused('RIG_LANDMARK', fit, mark('hand.left', .72, side_convention='mine'))
        value = dict(template='humanoid', landmarks=mark('hand.left', -.72)['landmarks'])
        rig = load_rig(rig.root)
        self.refused('RIG_SIDES', apply_rig_corrections, rig,
                     correction(rig, dict(operation='template', target='skeleton', value=value)), persist=False)
        result, _ = apply_rig_corrections(rig, correction(rig, dict(operation='template', target='skeleton',
            value=dict(value, side_convention='viewer'))), persist=False)
        self.assertEqual(next(b['head'][0] for b in result.skeleton['bones'] if b['id'] == 'hand.right'), -.72)

    def test_named_parts_and_regions_of_an_older_file_never_cross_the_body(self):
        old = load_character_model(EXAMPLES/'demo-humanoid-input.glb').geometry
        self.assertIn('hand.left', self.refused('RIG_SIDES', generate_skeleton, old, 'humanoid')['observed'])
        self.assertLess(evaluate_fk(generate_skeleton(old, OLD/'humanoid.json')['skeleton'])['hand.left'][0, 3], 0)
        geometry, template, landmarks, regions = make_geometry('humanoid')
        skeleton = generate_skeleton(geometry, template, landmarks=landmarks)['skeleton']
        self.assertEqual(set(generate_skin_weights(geometry, skeleton, regions=regions, method='rigid')), set(geometry.by_id()))
        stale = read_json(EXAMPLES/'humanoid/source/weight-regions.json')
        for mesh in old.meshes:mesh.region = ''
        self.refused('RIG_SIDES', generate_skin_weights, old, skeleton, regions=stale, method='rigid')

    def test_skeletal_edits_keep_the_record_and_the_sides(self):
        rig = self.character()
        edit = lambda x: dict(operation='bone-update', target='eye.left', value=dict(head=[x, 1.79, .2], tail=[x, 1.79, .3]))
        changed, _ = apply_rig_corrections(rig, correction(rig, edit(.12)), persist=False)
        self.assertEqual((changed.skeleton['side_convention'], changed.skeleton['version']), ('character', '2.0.1'))
        self.refused('RIG_SIDES', apply_rig_corrections, rig, correction(rig, edit(-.12)), persist=False)
        old = load_rig(EXAMPLES/'humanoid')
        changed, _ = apply_rig_corrections(old, correction(old, edit(-.12)), persist=False)
        self.assertNotIn('side_convention', changed.skeleton);self.assertTrue(changed.skeleton['version'].startswith('1.'))


class SavedFileSideTests(SideCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory();cls.addClassCleanup(temporary.cleanup)
        cls.humanoid, cls.report = create_demo(Path(temporary.name).resolve()/'humanoid', 'humanoid')

    def test_older_examples_keep_their_names_places_and_wing_motion(self):
        for name in (*SIDED, 'robotic', 'humanoid-retarget', 'quadruped-retarget'):
            rig = load_rig(EXAMPLES/name)
            self.assertNotIn('side_convention', rig.skeleton)
            for clip in rig.clips.values():validate_animation(rig, clip)
            if name != 'robotic':
                self.assertTrue(all(middle(left)[0] < 0 for left, _ in pairs(rig.skeleton['bones'])))
        old = load_rig(EXAMPLES/'winged-creature')
        geometry, template, landmarks, _ = make_geometry('winged-creature')
        new = deepcopy(old);new.manifest['skeleton'] = generate_skeleton(geometry, template, landmarks=landmarks)['skeleton']
        for controls in (dict(wing_flap=.6, time=.2), dict(wing_fold=.4), dict(wing_twist=.5)):
            before, after = (evaluate_fk(r.skeleton, appendage_controls(r, neutral_pose(r.skeleton), **controls)) for r in (old, new))
            for bone in before:
                if bone.startswith('wing-'):np.testing.assert_allclose(before[bone], after[swapped(bone)], atol=1e-9)
        one = appendage_controls(new, neutral_pose(new.skeleton), wing_flap=.6, time=.2, wing_side='left')
        self.assertGreater(evaluate_fk(new.skeleton, one)['wing-tip.left'][1, 3], evaluate_fk(new.skeleton)['wing-tip.left'][1, 3])

    def test_demo_motions_use_the_characters_own_limbs(self):
        for name, clips in (('humanoid', ('walk', 'wave', 'reach')), ('winged-creature', ('combined',))):
            old = load_rig(EXAMPLES/name)
            new, report = (self.humanoid, self.report) if name == 'humanoid' else create_demo(self.root/name, name)
            self.assertTrue(report['ok'])
            for clip in clips:
                for time in (.3, .9, 1.4):
                    a, b = (evaluate_fk(r.skeleton, evaluate_animation(r, clip, time)['pose']) for r in (old, new))
                    # Tail, gaze and finger spread do not mirror, and only the raised paw is a side here.
                    bones = ['paw.middle.right'] if clip == 'combined' else [
                        bone for bone in a if not bone.startswith(('thumb', 'index', 'middle', 'ring', 'pinky'))]
                    for bone in bones:
                        np.testing.assert_allclose(a[bone][:3, 3]*[-1, 1, 1], b[bone][:3, 3], atol=1e-4, err_msg=clip+' '+bone)

    def test_older_clips_and_poses_never_play_on_a_new_rig(self):
        old = load_rig(EXAMPLES/'humanoid');new = self.humanoid
        self.assertEqual(old.manifest['id'], new.manifest['id'])
        self.refused('RIG_CLIP_VERSION', validate_animation, new, old.clips['wave'])
        pose = evaluate_animation(old, 'wave', 1.)['pose']
        self.refused('RIG_POSE_VERSION', pose_operation, new, dict(pose=pose))
        profile = build_retarget_profile(old, old)
        self.refused('RIG_RETARGET_VERSION', retarget_pose, old, new, pose, profile)
        value = self.cli('animation-import', new, '--source', str(EXAMPLES/'humanoid/exports/character.glb'))
        self.assertEqual(value['error']['code'], 'RIG_SIDES')
        self.assertEqual(rig_signature(load_rig(new.root).manifest), rig_signature(new.manifest))

    def test_reimported_exports_keep_the_two_meanings_apart(self):
        old = load_character_model(EXAMPLES/'humanoid/exports/character.glb')
        self.assertNotIn('side_convention', old.skeleton)
        self.assertEqual({c['skeleton_version'] for c in old.clips.values()}, {'1.0.0'})
        new = self.humanoid
        model = load_character_model(new.root/'exports/character.glb')
        self.assertEqual(sorted(model.clips), sorted(old.clips))
        self.assertEqual({c['skeleton_version'] for c in model.clips.values()}, {'2.0.0'})
        run = create_run(new.root/'exports/character.glb', self.root/'again', identifier=new.manifest['id'])
        self.assertEqual(run.skeleton['version'], '2.0.0')
        self.refused('RIG_CLIP_VERSION', validate_animation, run, load_rig(EXAMPLES/'humanoid').clips['wave'])

    def test_retargeting_keeps_motion_contacts_events_and_lids_on_the_same_side(self):
        old = load_rig(EXAMPLES/'humanoid');new = self.humanoid
        for source, target, clips in ((old, new, ('walk',)), (new, old, ('wave',))):
            for clip in clips:
                result = retarget_animation(source, target, clip);value = result['clip']
                self.assertEqual(result['profile']['mapping']['hand.left'], 'hand.right')
                for time in (.4, 1.):
                    a = evaluate_fk(source.skeleton, evaluate_animation(source, clip, time)['pose'])
                    b = evaluate_fk(target.skeleton, evaluate_animation(target, value, time)['pose'])
                    for bone in ('hand.left', 'hand.right', 'foot.left', 'foot.right'):
                        np.testing.assert_allclose(a[bone][:3, 3], b[swapped(bone)][:3, 3], atol=2e-3, err_msg=clip+' '+bone)
                before = source.clips[clip]
                self.assertEqual([swapped(e['target']) for e in before['events']], [e['target'] for e in value['events']])
                self.assertEqual([swapped(c['chain']) for c in before['contacts']], [c['chain'] for c in value['contacts']])
        wink = neutral_pose(old.skeleton);wink['morphs'] = {'eye-white-left': {'blink': 1.}, 'pupil-left': {'blink': 1.}}
        moved = retarget_pose(old, new, wink, build_retarget_profile(old, new))
        self.assertEqual(moved['morphs'], {'eye-white-right': {'blink': 1.}, 'pupil-right': {'blink': 1.}})
        self.assertEqual(build_retarget_profile(old, old)['morph_mapping'], {})
        self.assertEqual(build_retarget_profile(new, new)['mapping']['hand.left'], 'hand.left')

    def test_side_named_shapes_follow_the_side_they_move(self):
        old = self.character('older', OLD/'humanoid.json');new = self.character()
        names = build_retarget_profile(old, new)['morph_mapping']
        self.assertEqual(names, {'face::'+n: 'face::'+n for n in ('eyeblinkleft', 'eyeblinkright', 'jawleft')})
        mesh = new.geometry.by_id()['face'];mesh.morphs['eyeblinkleft'], mesh.morphs['eyeblinkright'] = (
            mesh.morphs['eyeblinkright'], mesh.morphs['eyeblinkleft'])
        self.assertEqual(build_retarget_profile(old, new)['morph_mapping']['face::eyeblinkleft'], 'face::eyeblinkright')
        mesh.morphs['eyeblinkright'] = deepcopy(mesh.morphs['eyeblinkleft'])
        self.refused('RIG_RETARGET_MORPH', build_retarget_profile, old, new)
        mesh.id = 'head';self.refused('RIG_RETARGET_MORPH', build_retarget_profile, old, new);mesh.id = 'face'
        given = {'face::eyeblinkleft': 'face::eyeblinkleft'}
        self.assertEqual(build_retarget_profile(old, new, morph_mapping=given)['morph_mapping']['face::eyeblinkleft'], 'face::eyeblinkleft')

    def test_a_rig_whose_joints_contradict_its_record_is_not_matched_by_guess(self):
        old = load_rig(EXAMPLES/'humanoid');new = self.humanoid
        unsure = deepcopy(new);del unsure.skeleton['side_convention'];unsure.skeleton['version'] = '1.0.0'
        self.refused('RIG_SIDES', build_retarget_profile, unsure, new)
        self.assertEqual(build_retarget_profile(old, unsure)['mapping']['hand.left'], 'hand.left')
        unsure = deepcopy(new);unsure.skeleton['version'] = '1.0.0'
        self.refused('RIG_SIDES', validate_skeleton, unsure.skeleton)


class ImportedCharacterSideTests(SideCase):
    def imported(self):
        """A skinned glTF as other tools write it: LeftEye at +X, no Hatch extras."""
        rig = self.character();mutate(rig.root, 'weights', dict(method='rigid'));path = self.root/'other.gltf'
        export_gltf(load_rig(rig.root), path);document = json.loads(path.read_text('utf-8'))
        del document['asset']['extras']
        for node in document['nodes']:
            node.pop('extras', None);base, dot, side = node.get('name', '').rpartition('.')
            if side in ('left', 'right'):node['name'] = side.capitalize()+base.title().replace('-', '').replace('.', '')
        path.write_text(json.dumps(document), encoding='utf-8')
        return create_run(path, self.root/'imported', identifier='imported-person')

    def test_first_side_roles_on_an_imported_rig_are_its_own_sides(self):
        rig = self.imported()
        self.assertNotIn('side_convention', rig.skeleton);self.assertEqual(rig.skeleton['version'], '1.0.0')
        self.assertIsNone(side_report(rig)['convention'])
        joints = {b['id'].partition('-')[2].partition('-')[2]: b for b in rig.skeleton['bones']}
        self.assertGreater(joints['lefteye']['head'][0], 0)
        role = lambda name, side: dict(operation='bone-update', target=joints[name]['id'], value=dict(role='eye.'+side))
        named, _ = apply_rig_corrections(rig, correction(rig, role('lefteye', 'left'), role('righteye', 'right')), persist=False)
        self.assertEqual((named.skeleton['side_convention'], named.skeleton['version']), ('character', '2.0.0'))
        self.assertEqual(side_report(named)['opposite'], []);self.assertIn('face::eyeblinkleft', side_report(named)['agree'])
        self.refused('RIG_SIDES', apply_rig_corrections, rig,
                     correction(rig, role('lefteye', 'right'), role('righteye', 'left')), persist=False)

    def test_imported_face_and_fitted_template_agree(self):
        rig = self.imported();mutate(rig.root, 'auto', dict(template='humanoid', replace=True))
        mutate(rig.root, 'weights', dict(method='rigid'));rig = load_rig(rig.root)
        self.assertEqual(rig.skeleton['version'], '2.0.0')
        mesh = next(m for m in rig.geometry.meshes if m.morphs)
        pose = neutral_pose(rig.skeleton);pose['morphs'] = {mesh.id: {'eyeblinkleft': 1.}}
        moved = np.linalg.norm(evaluate_deformation(rig, pose)[mesh.id]['positions']-mesh.positions, axis=1) > 1e-6
        eyes = {b['id']: b['head'][0] for b in rig.skeleton['bones'] if b['id'].startswith('eye.')}
        center = mesh.positions[moved, 0].mean()
        self.assertLess(abs(center-eyes['eye.left']), abs(center-eyes['eye.right']))
        self.assertEqual(side_report(rig)['opposite'], [])


if __name__ == '__main__':unittest.main()
