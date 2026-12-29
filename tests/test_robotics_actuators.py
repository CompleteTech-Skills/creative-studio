import copy
from decimal import Decimal
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import robotics_actuators


def profile(mode='position'):
    return {'schema_version': 1, 'kind': 'actuator-dynamics-profile', 'joints': [
        dict(joint_id='hinge', control_mode=mode, max_torque_nm=12,
             max_velocity_rad_s=3, kp=80, kv=20, damping=2, armature=0.5,
             gear_ratio=4, friction_loss=0.3)]}


def tree():
    return ET.ElementTree(ET.fromstring('''<mujoco><compiler angle="radian"/><worldbody><body>
        <joint name="hinge" type="hinge" range="-0.5 1.25"/>
        <joint name="other" type="hinge"/>
        </body></worldbody></mujoco>'''))


class ActuatorsTest(unittest.TestCase):
    def test_actuator_gravity_compensation_requires_matching_joint_clamp(self):
        cases = [
            (None, None, 'true', False),
            ('false', '-12 12', 'true', False),
            ('true', '-20 20', 'true', False),
            ('auto', '-12 20', 'true', False),
            ('true', '-20 12', 'true', False),
            ('true', '-11 12', 'true', False),
            ('auto', '-12 12', 'false', False),
            ('auto', '-12 12', 'true', True),
            ('true', '-12 12', 'false', True),
        ]
        for mode in ('position', 'velocity', 'torque'):
            for limited, bounds, autolimits, accepted in cases:
                with self.subTest(mode=mode, limited=limited, bounds=bounds, autolimits=autolimits):
                    t = tree()
                    t.find('compiler').set('autolimits', autolimits)
                    joint = t.find('.//joint')
                    joint.set('limited', 'true')
                    joint.set('actuatorgravcomp', 'true')
                    if limited is not None:
                        joint.set('actuatorfrclimited', limited)
                    if bounds is not None:
                        joint.set('actuatorfrcrange', bounds)
                    before = ET.tostring(t.getroot())
                    if accepted:
                        robotics_actuators.attach_actuators(t, profile(mode))
                    else:
                        with self.assertRaises(ValueError):
                            robotics_actuators.attach_actuators(t, profile(mode))
                    self.assertEqual(ET.tostring(t.getroot()), before)

    def test_gravity_compensation_checks_actual_float_clamp(self):
        for mode in ('position', 'velocity', 'torque'):
            for torque, bounds in [(Decimal('0.1'), '-0.1 0.1'),
                                   (Decimal('12'), '-12 12.000000000000002')]:
                with self.subTest(mode=mode, torque=torque, bounds=bounds):
                    t = tree()
                    joint = t.find('.//joint')
                    joint.set('actuatorgravcomp', 'true')
                    joint.set('actuatorfrcrange', bounds)
                    p = profile(mode)
                    p['joints'][0]['max_torque_nm'] = torque
                    before = ET.tostring(t.getroot())
                    with self.assertRaises(ValueError):
                        robotics_actuators.attach_actuators(t, p)
                    self.assertEqual(ET.tostring(t.getroot()), before)

    def test_joint_actuator_force_clamps(self):
        cases = [
            ('true', '15 20', 'true', False),
            ('true', '-11 20', 'true', False),
            ('true', '-20 11', 'true', False),
            ('true', '-12 12', 'false', True),
            ('true', '-20 20', 'true', True),
            ('auto', '15 20', 'true', False),
            (None, '15 20', 'true', False),
            ('auto', '-12 12', 'true', True),
            ('false', '15 20', 'true', True),
            ('auto', '15 20', 'false', False),
            ('auto', None, 'false', True),
            ('true', None, 'true', False),
            ('true', 'nan 20', 'true', False),
            ('true', '20 -20', 'true', False),
            ('invalid', '-20 20', 'true', False),
        ]
        for mode in ('position', 'velocity', 'torque'):
            for limited, bounds, autolimits, accepted in cases:
                with self.subTest(mode=mode, limited=limited, bounds=bounds, autolimits=autolimits):
                    t = tree()
                    t.find('compiler').set('autolimits', autolimits)
                    joint = t.find('.//joint')
                    joint.set('limited', 'true')
                    if limited is not None:
                        joint.set('actuatorfrclimited', limited)
                    if bounds is not None:
                        joint.set('actuatorfrcrange', bounds)
                    before = ET.tostring(t.getroot())
                    if accepted:
                        result = robotics_actuators.attach_actuators(t, profile(mode))
                        self.assertEqual(result.find('.//joint').get('actuatorfrcrange'), bounds)
                    else:
                        with self.assertRaises(ValueError):
                            robotics_actuators.attach_actuators(t, profile(mode))
                    self.assertEqual(ET.tostring(t.getroot()), before)

    def test_joint_force_clamps_preserve_precise_torque(self):
        for mode in ('position', 'velocity', 'torque'):
            p = profile(mode)
            p['joints'][0].update(gear_ratio=1e-160, max_torque_nm=Decimal('7e-324'),
                                  kp=0, kv=0)
            t = tree()
            joint = t.find('.//joint')
            joint.set('actuatorfrcrange', '-1e-323 1e-323')
            result = robotics_actuators.attach_actuators(t, p)
            force = float(result.find('actuator/*').get('forcerange').split()[1])
            self.assertAlmostEqual(force, 7e-164, delta=1e-177)

            # The requested torque and the narrower bound round to the same float.
            for limited, bounds in [('auto', '-5e-324 1e-323'), ('true', '-1e-323 5e-324')]:
                with self.subTest(mode=mode, bounds=bounds):
                    joint.set('actuatorfrclimited', limited)
                    joint.set('actuatorfrcrange', bounds)
                    before = ET.tostring(t.getroot())
                    with self.assertRaisesRegex(ValueError, 'actuatorfrcrange'):
                        robotics_actuators.attach_actuators(t, p)
                    self.assertEqual(ET.tostring(t.getroot()), before)

    def test_actuation_flag_follows_document_order(self):
        t = tree()
        root = t.getroot()
        # Even an unbounded position controller needs actuation.
        del t.find('.//joint').attrib['range']
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', actuation='enable')
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', actuation='disable')
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', clampctrl='enable')
        before = ET.tostring(root)
        for mode in ('position', 'velocity', 'torque'):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, 'actuation'):
                    robotics_actuators.attach_actuators(t, profile(mode))
                self.assertEqual(ET.tostring(root), before)

        ET.SubElement(ET.SubElement(root, 'option'), 'flag', actuation='enable')
        result = robotics_actuators.attach_actuators(t, profile())
        self.assertEqual(result.find('actuator/position').get('ctrllimited'), 'false')

    def test_passive_dynamics_require_enabled_effects(self):
        for flag, field, attribute in [('damper', 'damping', 'damping'),
                                       ('frictionloss', 'friction_loss', 'frictionloss'),
                                       ('constraint', 'friction_loss', 'frictionloss')]:
            for mode in ('position', 'velocity', 'torque'):
                with self.subTest(flag=flag, mode=mode):
                    t = tree()
                    root = t.getroot()
                    option = ET.SubElement(root, 'option')
                    ET.SubElement(option, 'flag', {flag: 'enable'})
                    ET.SubElement(option, 'flag', {flag: 'disable'})
                    ET.SubElement(ET.SubElement(root, 'option'), 'flag', contact='disable')
                    before = ET.tostring(root)
                    p = profile(mode)
                    with self.assertRaisesRegex(ValueError, attribute):
                        robotics_actuators.attach_actuators(t, p)
                    self.assertEqual(ET.tostring(root), before)

                    p['joints'][0][field] = 0
                    result = robotics_actuators.attach_actuators(t, p)
                    self.assertEqual(result.find('.//joint').get(attribute), '0')
                    ET.SubElement(ET.SubElement(root, 'option'), 'flag', {flag: 'enable'})
                    result = robotics_actuators.attach_actuators(t, profile(mode))
                    self.assertGreater(float(result.find('.//joint').get(attribute)), 0)

    def test_global_flags_determine_effective_position_limits(self):
        for flag in ('limit', 'constraint'):
            with self.subTest(flag=flag):
                t = tree()
                root = t.getroot()
                p = profile()
                p['joints'][0]['friction_loss'] = 0
                ET.SubElement(ET.SubElement(root, 'option'), 'flag', {flag: 'enable'})
                ET.SubElement(ET.SubElement(root, 'option'), 'flag', {flag: 'disable'})
                option = ET.SubElement(root, 'option')
                for clamp in ('enable', 'disable'):
                    ET.SubElement(option, 'flag', clampctrl=clamp)
                    position = robotics_actuators.attach_actuators(t, p).find('actuator/position')
                    self.assertEqual(position.get('ctrllimited'), 'false')
                    self.assertIsNone(position.get('ctrlrange'))

                for mode in ('velocity', 'torque'):
                    p['joints'][0]['control_mode'] = mode
                    with self.assertRaisesRegex(ValueError, 'clampctrl'):
                        robotics_actuators.attach_actuators(t, p)
                ET.SubElement(option, 'flag', {flag: 'enable'})
                with self.assertRaisesRegex(ValueError, 'clampctrl'):
                    robotics_actuators.attach_actuators(t, profile())
                ET.SubElement(option, 'flag', clampctrl='enable')
                position = robotics_actuators.attach_actuators(t, profile()).find('actuator/position')
                self.assertEqual(position.get('ctrlrange'), '-2 5')

    def test_actuation_group_disables_follow_document_order(self):
        for groups in ('0', '2  00  3'):
            t = tree()
            root = t.getroot()
            ET.SubElement(ET.SubElement(root, 'actuator'), 'motor', joint='other', group='1')
            ET.SubElement(root, 'option', actuatorgroupdisable='2')
            ET.SubElement(root, 'option', actuatorgroupdisable=groups)
            ET.SubElement(ET.SubElement(root, 'option'), 'flag', actuation='enable')
            before = ET.tostring(root)
            for mode in ('position', 'velocity', 'torque'):
                with self.subTest(groups=groups, mode=mode):
                    with self.assertRaisesRegex(ValueError, 'group 0'):
                        robotics_actuators.attach_actuators(t, profile(mode))
                    self.assertEqual(ET.tostring(root), before)

            ET.SubElement(root, 'option', actuatorgroupdisable='2 10')
            result = robotics_actuators.attach_actuators(t, profile('velocity'))
            self.assertEqual(result.find('actuator/velocity').get('joint'), 'hinge')
            self.assertEqual(result.find('actuator/motor').get('group'), '1')

    def test_bounded_controls_require_effective_clamping(self):
        t = tree()
        root = t.getroot()
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', clampctrl='enable')
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', clampctrl='disable')
        ET.SubElement(ET.SubElement(root, 'option'), 'flag', contact='disable')
        before = ET.tostring(root)
        for mode in ('velocity', 'position', 'torque'):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, 'clampctrl'):
                    robotics_actuators.attach_actuators(t, profile(mode))
                self.assertEqual(ET.tostring(t.getroot()), before)

        p = profile()
        p['joints'][0]['joint_id'] = 'other'
        result = robotics_actuators.attach_actuators(t, p)
        self.assertEqual(result.find('actuator/position').get('ctrllimited'), 'false')
        p['joints'].extend(profile('velocity')['joints'])
        with self.assertRaisesRegex(ValueError, 'clampctrl'):
            robotics_actuators.attach_actuators(t, p)
        self.assertEqual(ET.tostring(t.getroot()), before)

        ET.SubElement(ET.SubElement(root, 'option'), 'flag', clampctrl='enable')
        result = robotics_actuators.attach_actuators(t, profile('velocity'))
        self.assertEqual(result.find('actuator/velocity').get('ctrlrange'), '-12 12')

    def test_replicated_targets_require_expansion(self):
        t = tree()
        body = t.getroot().find('worldbody/body')
        replicate = ET.SubElement(body, 'replicate', count='2')
        frame = ET.SubElement(replicate, 'frame')
        ET.SubElement(ET.SubElement(frame, 'body'), 'joint', name='copy')
        before = ET.tostring(t.getroot())
        for mode in ('position', 'velocity', 'torque'):
            with self.subTest(mode=mode):
                p = profile(mode)
                robotics_actuators.attach_actuators(t, p)
                p['joints'].append(dict(p['joints'][0], joint_id='copy'))
                with self.assertRaisesRegex(ValueError, 'replicate'):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_compiler_settings_follow_document_order(self):
        for first, second in [
                (dict(autolimits='true'), dict(angle='radian')),
                (dict(angle='degree', autolimits='false'),
                 dict(angle='radian', autolimits='true'))]:
            with self.subTest(first=first, second=second):
                t = tree()
                t.getroot().find('compiler').attrib = first
                ET.SubElement(t.getroot(), 'compiler', second)
                actuator = robotics_actuators.attach_actuators(t, profile()).find('actuator/position')
                self.assertEqual(actuator.get('ctrlrange'), '-2 5')
                self.assertEqual(actuator.get('ctrllimited'), 'true')

        t = tree()
        ET.SubElement(t.getroot(), 'compiler', autolimits='false')
        joint = t.find('.//joint')
        for limited in (None, 'auto'):
            if limited is not None:
                joint.set('limited', limited)
            before = ET.tostring(t.getroot())
            for mode in ('position', 'velocity', 'torque'):
                with self.subTest(limited=limited, mode=mode):
                    with self.assertRaisesRegex(ValueError, 'autolimits'):
                        robotics_actuators.attach_actuators(t, profile(mode))
                    self.assertEqual(ET.tostring(t.getroot()), before)

        for limited, expected in [('false', None), ('true', '-2 5')]:
            with self.subTest(limited=limited):
                joint.set('limited', limited)
                actuator = robotics_actuators.attach_actuators(t, profile()).find('actuator/position')
                self.assertEqual(actuator.get('ctrllimited'), limited)
                self.assertEqual(actuator.get('ctrlrange'), expected)

    def test_disabled_autolimits_without_a_joint_range(self):
        t = tree()
        t.find('compiler').set('autolimits', 'false')
        ET.SubElement(t.getroot(), 'compiler', angle='degree')
        joint = t.find('.//joint')
        del joint.attrib['range']
        actuator = robotics_actuators.attach_actuators(t, profile()).find('actuator/position')
        self.assertEqual(actuator.get('ctrllimited'), 'false')
        self.assertIsNone(actuator.get('ctrlrange'))
        joint.set('range', '-90 45')
        with self.assertRaisesRegex(ValueError, 'autolimits'):
            robotics_actuators.attach_actuators(t, profile())

    def test_invalid_target_joint_limits_are_rejected_in_all_modes(self):
        for limited in ('true', 'invalid'):
            t = tree()
            joint = t.find('.//joint')
            joint.set('limited', limited)
            del joint.attrib['range']
            for mode in ('position', 'velocity', 'torque'):
                with self.subTest(limited=limited, mode=mode):
                    with self.assertRaisesRegex(ValueError, 'limited'):
                        robotics_actuators.attach_actuators(t, profile(mode))

    def test_springdamper_conflicts_are_rejected(self):
        for mode in ('position', 'velocity', 'torque'):
            with self.subTest(mode=mode):
                t = tree()
                t.getroot().find('.//joint').set('springdamper', '0.1 1')
                before = ET.tostring(t.getroot())
                with self.assertRaisesRegex(ValueError, 'springdamper'):
                    robotics_actuators.attach_actuators(t, profile(mode))
                self.assertEqual(ET.tostring(t.getroot()), before)
        t.getroot().find('.//joint').set('springdamper', '0 0')
        robotics_actuators.attach_actuators(t, profile())

    def test_unrepresentable_scaled_position_ranges_are_rejected(self):
        for bounds, gear in [('-1e-30 1e-30', 1e-300),
                             ('1e-30 1', 1e-300),
                             ('1e308 1.1e308', 4)]:
            with self.subTest(bounds=bounds):
                t = tree()
                t.getroot().find('.//joint').set('range', bounds)
                p = profile()
                p['joints'][0].update(gear_ratio=gear, max_torque_nm=1,
                                      max_velocity_rad_s=1, kp=0, kv=0)
                before = ET.tostring(t.getroot())
                with self.assertRaises(ValueError):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_material_rounding_of_joint_bounds_before_gearing_is_rejected(self):
        p = profile()
        p['joints'][0].update(gear_ratio=1e12, kp=0, kv=0)
        for angle, bounds in [('radian', '-7e-324 0'), ('radian', '0 3e-324'),
                              ('degree', '0 4e-322')]:
            with self.subTest(angle=angle, bounds=bounds):
                t = tree()
                t.find('compiler').set('angle', angle)
                t.find('.//joint').set('range', bounds)
                before = ET.tostring(t.getroot())
                with self.assertRaisesRegex(ValueError, 'unrepresentable joint range'):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_degree_range_collapsing_before_gearing_is_rejected(self):
        t = tree()
        t.getroot().find('compiler').set('angle', 'degree')
        # These bounds coincide in radians but remain distinct when geared directly.
        t.getroot().find('.//joint').set('range', '30.000000000000007 30.00000000000001')
        p = profile()
        p['joints'][0]['gear_ratio'] = 3
        before = ET.tostring(t.getroot())
        with self.assertRaisesRegex(ValueError, 'range'):
            robotics_actuators.attach_actuators(t, p)
        self.assertEqual(ET.tostring(t.getroot()), before)

    def test_main_actuator_defaults_are_rejected(self):
        for mode, tag, attrs in [
                ('position', 'pid', dict(inheritrange='1')),
                ('position', 'orientation', dict(group='2')),
                ('position', 'position', dict(inheritrange='1')),
                ('position', 'position', dict(timeconst='0.1')),
                ('velocity', 'general', dict(group='2')),
                ('torque', 'velocity', dict(group='2'))]:
            with self.subTest(mode=mode, tag=tag, attrs=attrs):
                t = tree()
                root = t.getroot()
                defaults = ET.SubElement(root, 'default')
                ET.SubElement(defaults, tag, attrs)
                if 'timeconst' in attrs:
                    ET.SubElement(ET.SubElement(root, 'actuator'), 'position', joint='other')
                    ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', act='0.5')
                before = ET.tostring(root)
                with self.assertRaisesRegex(ValueError, 'actuator defaults'):
                    robotics_actuators.attach_actuators(t, profile(mode))
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_named_actuator_defaults_do_not_affect_new_controllers(self):
        t = tree()
        root = t.getroot()
        defaults = ET.SubElement(root, 'default')
        ET.SubElement(defaults, 'geom', density='1000')
        for tag in ('pid', 'orientation'):
            ET.SubElement(ET.SubElement(defaults, 'default', {'class': tag}), tag)
        named = ET.SubElement(defaults, 'default', {'class': 'filtered'})
        ET.SubElement(named, 'position', timeconst='0.1')
        ET.SubElement(ET.SubElement(root, 'actuator'), 'position',
                      {'class': 'filtered', 'joint': 'other'})
        ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', act='0.5')
        result = robotics_actuators.attach_actuators(t, profile()).getroot()
        self.assertEqual(result.find('keyframe/key').get('act'), '0.5')
        self.assertEqual(result.find("actuator/position[@joint='hinge']").get('ctrlrange'), '-2 5')

    def test_explicit_keyframe_controls_are_rejected(self):
        t = tree()
        a = ET.SubElement(t.getroot(), 'actuator')
        ET.SubElement(a, 'motor', joint='other')
        keys = ET.SubElement(t.getroot(), 'keyframe')
        ET.SubElement(keys, 'key', ctrl='0.5')
        before = ET.tostring(t.getroot())
        with self.assertRaisesRegex(ValueError, 'keyframe.*ctrl'):
            robotics_actuators.attach_actuators(t, profile())
        self.assertEqual(ET.tostring(t.getroot()), before)
        keys[0].attrib.pop('ctrl')
        self.assertEqual(len(robotics_actuators.attach_actuators(t, profile()).getroot().find('actuator')), 2)

    def test_unrepresentable_positive_gains_and_passive_values_are_rejected(self):
        for mode, field in [('position', 'kp'), ('position', 'kv'), ('velocity', 'kv'),
                            ('torque', 'damping'), ('torque', 'armature'), ('torque', 'friction_loss')]:
            with self.subTest(mode=mode, field=field):
                p = profile(mode)
                p['joints'][0].update(gear_ratio=1e-170, max_torque_nm=1,
                                      max_velocity_rad_s=1, kp=0, kv=0)
                p['joints'][0][field] = Decimal('1e-700')
                t = tree()
                before = ET.tostring(t.getroot())
                with self.assertRaises(ValueError):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)
        p = profile()
        p['joints'][0].update(gear_ratio=1e100, kp=1e-300)
        with self.assertRaises(ValueError):
            robotics_actuators.attach_actuators(tree(), p)

    def test_unused_gains_do_not_block_other_modes(self):
        for mode, field in [('velocity', 'kp'), ('torque', 'kp'), ('torque', 'kv')]:
            with self.subTest(mode=mode, field=field):
                p = profile(mode)
                p['joints'][0][field] = Decimal('1e-340')
                robotics_actuators.attach_actuators(tree(), p)

    def test_rounding_cannot_raise_joint_torque_limit(self):
        for mode in ('position', 'velocity', 'torque'):
            with self.subTest(mode=mode):
                t = tree()
                p = profile(mode)
                p['joints'][0].update(gear_ratio=1e12, max_torque_nm=Decimal('3e-312'))
                before = ET.tostring(t.getroot())
                original = copy.deepcopy(p)
                with self.assertRaisesRegex(ValueError, 'unrepresentable'):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)
                self.assertEqual(p, original)

        # The smallest float is safe when the requested limit matches it.
        p = profile('torque')
        p['joints'][0].update(gear_ratio=1e12, max_torque_nm=Decimal('4.9406564584124654e-312'))
        motor = robotics_actuators.attach_actuators(tree(), p).find('actuator/motor')
        self.assertEqual(float(motor.get('forcerange').split()[1]), 5e-324)
        self.assertEqual(motor.get('ctrlrange'), motor.get('forcerange'))

    def test_rounding_cannot_expand_other_control_bounds(self):
        for mode in ('position', 'velocity'):
            with self.subTest(mode=mode):
                t = tree()
                p = profile(mode)
                p['joints'][0].update(gear_ratio=0.1, max_velocity_rad_s=Decimal('3e-323'))
                t.find('.//joint').set('range', '-3e-323 3e-323')
                before = ET.tostring(t.getroot())
                with self.assertRaisesRegex(ValueError, 'unrepresentable'):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_material_rounding_of_other_actuator_values_is_rejected(self):
        for field in ('gear_ratio', 'kp', 'kv', 'damping', 'armature', 'friction_loss'):
            with self.subTest(field=field):
                p = profile()
                p['joints'][0].update(gear_ratio=1, max_torque_nm=1e-300, kp=0, kv=0)
                p['joints'][0][field] = Decimal('3e-324')
                t = tree()
                del t.find('.//joint').attrib['range']
                with self.assertRaisesRegex(ValueError, 'unrepresentable'):
                    robotics_actuators.attach_actuators(t, p)

    def test_precise_values_are_scaled_before_float_conversion(self):
        for mode, field in [('position', 'kp'), ('position', 'kv'), ('velocity', 'kv')]:
            with self.subTest(mode=mode, field=field):
                p = profile(mode)
                p['joints'][0].update(gear_ratio=1e-160, max_torque_nm=1e-160,
                                      kp=0, kv=0)
                p['joints'][0][field] = Decimal('3e-324')
                actuator = robotics_actuators.attach_actuators(tree(), p).getroot().find('actuator/' + mode)
                self.assertAlmostEqual(float(actuator.get(field)), 0.0003, delta=1e-18)
        p = profile('torque')
        p['joints'][0].update(gear_ratio=1e-160, max_torque_nm=Decimal('3e-324'))
        actuator = robotics_actuators.attach_actuators(tree(), p).getroot().find('actuator/motor')
        self.assertAlmostEqual(float(actuator.get('forcerange').split()[1]), 3e-164, delta=1e-178)
        self.assertEqual(actuator.get('forcerange'), actuator.get('ctrlrange'))
        t = tree()
        # Both joint bounds survive float conversion within tolerance. Gearing
        # the rounded upper bound would still lose digits in the control range.
        t.find('.//joint').set('range', '-4.9406564584124654e-324 4.940656458414e-312')
        p = profile()
        p['joints'][0].update(gear_ratio=1e12, kp=0, kv=0)
        actuator = robotics_actuators.attach_actuators(t, p).getroot().find('actuator/position')
        self.assertEqual(list(map(float, actuator.get('ctrlrange').split())),
                         [-4.9406564584124654e-312, 4.940656458414e-300])

    def test_unused_unrepresentable_speed_does_not_block_attachment(self):
        for mode in ('position', 'torque', 'velocity'):
            with self.subTest(mode=mode):
                p = profile(mode)
                p['joints'][0]['max_velocity_rad_s'] = Decimal('1e-340')
                t = tree()
                before = ET.tostring(t.getroot())
                if mode == 'velocity':
                    with self.assertRaises(ValueError):
                        robotics_actuators.attach_actuators(t, p)
                else:
                    actuator = robotics_actuators.attach_actuators(t, p).getroot().find('actuator/' + ('motor' if mode == 'torque' else mode))
                    self.assertEqual(actuator.get('forcerange'), '-3 3')
                    if mode == 'torque':
                        self.assertEqual(actuator.get('ctrlrange'), '-3 3')
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_modes_and_units(self):
        for mode, tag in [('position', 'position'), ('velocity', 'velocity'), ('torque', 'motor')]:
            with self.subTest(mode=mode):
                original = tree()
                before = ET.tostring(original.getroot())
                result = robotics_actuators.attach_actuators(original, profile(mode))
                self.assertEqual(ET.tostring(original.getroot()), before)
                root = ET.fromstring(ET.tostring(result.getroot()))
                joint = root.find('.//joint[@name="hinge"]')
                for key, expected in [('damping', 2), ('armature', .5), ('frictionloss', .3)]:
                    self.assertEqual(float(joint.get(key)), expected)
                actuator = root.find('./actuator/' + tag)
                self.assertIsNotNone(actuator)
                self.assertEqual(actuator.get('joint'), 'hinge')
                self.assertEqual(float(actuator.get('gear')), 4)
                self.assertEqual(list(map(float, actuator.get('forcerange').split())), [-3, 3])
                self.assertEqual(actuator.get('forcelimited'), 'true')
                self.assertEqual(actuator.get('ctrllimited'), 'true')
                expected = {'position': [-2, 5], 'velocity': [-12, 12], 'torque': [-3, 3]}
                self.assertEqual(list(map(float, actuator.get('ctrlrange').split())), expected[mode])
                if mode == 'position':
                    self.assertEqual(float(actuator.get('kp')), 5)
                    self.assertEqual(float(actuator.get('kv')), 1.25)
                elif mode == 'velocity':
                    self.assertEqual(float(actuator.get('kv')), 1.25)
                    self.assertIsNone(actuator.get('kp'))
                else:
                    self.assertIsNone(actuator.get('kp'))
                    self.assertIsNone(actuator.get('kv'))

    def test_rejections_leave_input_unchanged(self):
        cases = []
        p = profile(); p['joints'].append(copy.deepcopy(p['joints'][0])); cases.append((tree(), p))
        p = profile(); p['joints'][0]['kp'] = -1; cases.append((tree(), p))
        p = profile(); p['joints'][0]['kv'] = float('nan'); cases.append((tree(), p))
        p = profile(); p['joints'][0]['joint_id'] = 'missing'; cases.append((tree(), p))
        t = tree(); ET.SubElement(t.getroot().find('.//body'), 'joint', name='hinge'); cases.append((t, profile()))
        t = tree(); t.getroot().find('.//joint').set('type', 'slide'); cases.append((t, profile()))
        t = tree(); a = ET.SubElement(t.getroot(), 'actuator'); ET.SubElement(a, 'motor', joint='hinge'); cases.append((t, profile()))
        t = tree(); a = ET.SubElement(t.getroot(), 'actuator'); ET.SubElement(a, 'general', jointinparent='hinge'); cases.append((t, profile()))
        t = tree(); a = ET.SubElement(t.getroot(), 'actuator'); ET.SubElement(a, 'motor', tendon='cable'); cases.append((t, profile()))
        t = tree(); d = ET.SubElement(t.getroot(), 'default'); ET.SubElement(d, 'joint', type='slide'); cases.append((t, profile()))
        t = tree(); ET.SubElement(t.getroot().find('.//body'), 'freejoint', name='hinge'); cases.append((t, profile()))
        p = profile(); p['joints'].append(dict(p['joints'][0], joint_id='missing')); cases.append((tree(), p))
        for t, p in cases:
            with self.subTest(xml=ET.tostring(t.getroot()), profile=p):
                before = ET.tostring(t.getroot())
                with self.assertRaises(ValueError):
                    robotics_actuators.attach_actuators(t, p)
                self.assertEqual(ET.tostring(t.getroot()), before)

    def test_degree_ranges_and_disabled_limits(self):
        t = tree()
        t.getroot().find('compiler').set('angle', 'degree')
        t.getroot().find('.//joint').set('range', '-90 45')
        a = robotics_actuators.attach_actuators(t, profile()).getroot().find('./actuator/position')
        import math
        lo, hi = map(float, a.get('ctrlrange').split())
        self.assertAlmostEqual(lo, -2 * math.pi)
        self.assertAlmostEqual(hi, math.pi)
        t.getroot().find('.//joint').set('limited', 'false')
        a = robotics_actuators.attach_actuators(t, profile()).getroot().find('./actuator/position')
        self.assertEqual(a.get('ctrllimited'), 'false')

    def test_unlimited_position_and_existing_unrelated_actuator(self):
        t = tree(); t.getroot().find('.//joint').attrib.pop('range')
        a = ET.SubElement(t.getroot(), 'actuator'); ET.SubElement(a, 'motor', joint='other')
        result = robotics_actuators.attach_actuators(t, profile())
        position = result.getroot().find('./actuator/position')
        self.assertEqual(position.get('ctrllimited'), 'false')
        self.assertIsNone(position.get('ctrlrange'))
        self.assertIsNotNone(result.getroot().find('./actuator/motor'))


if __name__ == '__main__':
    unittest.main()
