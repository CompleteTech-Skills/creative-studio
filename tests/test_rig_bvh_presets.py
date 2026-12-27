import json
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_bvh_presets import PRESETS, normalize_name, resolve_bones


class PresetTests(unittest.TestCase):
    def test_cmu_limb_aliases_and_collisions(self):
        limbs = {'clavicle': 'clavicle', 'humerus': 'upper-arm', 'radius': 'forearm',
                 'hand': 'hand', 'femur': 'thigh', 'tibia': 'shin',
                 'foot': 'foot', 'toes': 'toe'}
        for side, prefix in (('left', 'l'), ('right', 'r')):
            for bone, role in limbs.items():
                with self.subTest(side=side, bone=bone):
                    short, long = prefix + bone, side.title() + bone.title()
                    expected = role + '.' + side
                    for name in (short, long):
                        self.assertEqual(resolve_bones([name], 'cmu_mocap')['mapping'], {name: expected})
                    result = resolve_bones([short, long], 'cmu_mocap')
                    self.assertEqual(result['mapping'], {})
                    self.assertEqual(result['ambiguous_roles'], {expected: [short, long]})
                    self.assertIn(expected, result['missing_roles'])
        for preset in ('mixamo', 'rokoko'):
            self.assertEqual(resolve_bones(['lfemur'], preset)['unmapped'], ['lfemur'])

    def test_names_and_sides(self):
        cases = {
            'mixamo': (['mixamorig:Hips', 'MIXAMORIG:LeftUpLeg', 'mixamorigRightUpLeg', 'mixamorig:LeftArm', 'mixamorig:RightArm'], ['pelvis', 'thigh.left', 'thigh.right', 'upper-arm.left', 'upper-arm.right']),
            'cmu_mocap': (['Hips', 'LHipJoint', 'LeftFemur', 'RightFemur', 'LeftTibia', 'RightTibia'], ['pelvis', None, 'thigh.left', 'thigh.right', 'shin.left', 'shin.right']),
            'rokoko': (['Hips', 'LeftUpperLeg', 'RightUpperLeg', 'LeftLowerArm', 'RightLowerArm'], ['pelvis', 'thigh.left', 'thigh.right', 'forearm.left', 'forearm.right']),
            'rig_humanoid': (['ROOT', 'Pelvis', 'upper-arm.left', 'upper-arm.right'], ['root', 'pelvis', 'upper-arm.left', 'upper-arm.right']),
        }
        for preset, (names, roles) in cases.items():
            with self.subTest(preset=preset):
                result = resolve_bones(names, preset)
                self.assertEqual(result['mapping'], {name: role for name, role in zip(names, roles) if role})
                self.assertIn('hand.left', result['missing_roles'])
        self.assertEqual(normalize_name('mixamorig:LeftArm'), normalize_name('MIXAMORIGLeftArm'))
        self.assertNotEqual(normalize_name('LeftArm'), normalize_name('RightArm'))

    def test_ambiguities_and_unmapped(self):
        names = ['mixamorig:Hips', 'HIPS', 'LeftArm', 'mixamorig:LEFTARM', 'Helper']
        result = resolve_bones(names, 'mixamo')
        self.assertEqual(result['mapping'], {})
        self.assertEqual(result['ambiguous_roles']['pelvis'], names[:2])
        self.assertEqual(result['ambiguous_roles']['upper-arm.left'], names[2:4])
        self.assertEqual(result['unmapped'], ['Helper'])
        self.assertIn('pelvis', result['missing_roles'])
        reversed_result = resolve_bones(list(reversed(names)), 'mixamo')
        self.assertEqual(reversed_result['mapping'], {})
        self.assertEqual(set(reversed_result['ambiguous_roles']['pelvis']), set(names[:2]))

    def test_installed_roles_and_invalid_preset(self):
        roles = set()
        for template in ('custom', 'humanoid'):
            data = json.loads((ROOT / 'rig-templates' / (template + '.json')).read_text())
            roles.update(b['role'] for b in data['bones'])
        for table in PRESETS.values():
            self.assertLessEqual(set(table.values()), roles)
        with self.assertRaises(ValueError):
            resolve_bones([], 'unknown')

    def test_native_pairs_feed_retarget_profile(self):
        from rig_models import load_rig
        from rig_retarget import build_retarget_profile
        rig = load_rig(ROOT / 'examples/rig-3d/humanoid')
        names = [bone['id'] for bone in rig.skeleton['bones']]
        resolved = resolve_bones(names, 'rig_humanoid')
        self.assertFalse(resolved['ambiguous_roles'])
        profile = build_retarget_profile(rig, rig)
        self.assertEqual(profile['mapping'], {name: name for name in resolved['mapping']})
        for preset, names in (
            ('mixamo', ['mixamorig:Hips', 'mixamorig:LeftArm', 'mixamorig:RightUpLeg']),
            ('cmu_mocap', ['Hips', 'lhumerus', 'rfemur']),
        ):
            with self.subTest(preset=preset):
                source = deepcopy(rig)
                pairs = resolve_bones(names, preset)['mapping']
                self.assertEqual(len(pairs), len(names))
                renames = {role: name for name, role in pairs.items()}
                for bone in source.skeleton['bones']:
                    bone['id'] = renames.get(bone['id'], bone['id'])
                    bone['parent'] = renames.get(bone['parent'], bone['parent'])
                    if bone['id'] in pairs:
                        bone['role'] = pairs[bone['id']]
                profile = build_retarget_profile(source, rig)
                for name, role in pairs.items():
                    self.assertEqual(profile['mapping'][name], role)


if __name__ == '__main__':
    unittest.main()
