import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import robotics_sim_contracts as contracts


def actuator():
    joint = dict(joint_id='shoulder', control_mode='position', max_torque_nm=2,
                 max_velocity_rad_s=3, kp=4, kv=1, damping=0, armature=0,
                 gear_ratio=1, friction_loss=0)
    return dict(schema_version=1, kind='actuator-dynamics-profile', joints=[joint,
                dict(joint, joint_id='elbow', control_mode='torque')])


def dataset():
    return dict(schema_version=1, kind='synthetic-dataset-spec', coordinate_units='meter',
                camera=dict(intrinsics=dict(width=640, height=480, fx=500, fy=500, cx=320, cy=240),
                            extrinsics=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
                modalities=['rgb', 'depth_m_f32', 'coco_bbox_2d'],
                randomization={'lighting': [0, 1], 'camera_distance_m': [1, 2]})


class ContractsTest(unittest.TestCase):
    def test_numeric_schema_equality_and_integer_dimensions(self):
        cli = [sys.executable, str(ROOT / 'scripts' / 'robotics_sim.py'), 'validate', '--file']
        cases = []
        for value, valid in [(1, True), (1.0, True), (True, False), (1.5, False)]:
            for factory in (dataset, actuator):
                record = factory(); record['schema_version'] = value
                cases.append((record, valid))
        for field in ('width', 'height'):
            for value, valid in [(640, True), (640.0, True), (True, False),
                                 (640.5, False), (float('inf'), False)]:
                record = dataset(); record['camera']['intrinsics'][field] = value
                cases.append((record, valid))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            for record, valid in cases:
                with self.subTest(record=record):
                    if valid:
                        contracts.validate(record)
                    else:
                        with self.assertRaises(ValueError):
                            contracts.validate(record)
                    path.write_text(json.dumps(record), encoding='utf-8')
                    result = subprocess.run(cli + [str(path)], capture_output=True)
                    self.assertEqual(result.returncode == 0, valid, result.stderr)

    def test_valid(self):
        for spec in (actuator(), dataset()):
            contracts.validate(spec)

    def test_invalid(self):
        cases = []
        a = actuator(); a['joints'][1]['joint_id'] = 'shoulder'; cases.append(a)
        for field, value in [('control_mode', 'bad'), ('max_torque_nm', 0),
                             ('max_velocity_rad_s', -1), ('damping', -1), ('armature', -1)]:
            a = actuator(); a['joints'][0][field] = value; cases.append(a)
        d = dataset(); del d['coordinate_units']; cases.append(d)
        for field in ('fx', 'fy'):
            d = dataset(); d['camera']['intrinsics'][field] = 0; cases.append(d)
        d = dataset(); d['camera']['extrinsics'][0][0] = -1; cases.append(d)
        d = dataset(); d['randomization']['lighting'] = [2, 1]; cases.append(d)
        d = dataset(); d['modalities'] = ['unknown']; cases.append(d)
        d = dataset(); d['extra'] = 1; cases.append(d)
        d = dataset(); d['camera']['extrinsics'][0][1] = 0.5; cases.append(d)
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                contracts.validate(case)

    def test_cli(self):
        cli = [sys.executable, str(ROOT / 'scripts' / 'robotics_sim.py')]
        cap = subprocess.run(cli + ['capabilities'], capture_output=True, text=True, check=True)
        self.assertIn('synthetic-dataset-spec', cap.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spec.json'
            path.write_text(json.dumps(dataset()), encoding='utf-8')
            self.assertEqual(subprocess.run(cli + ['validate', '--file', str(path)], capture_output=True).returncode, 0)
            path.write_text('{bad', encoding='utf-8')
            self.assertNotEqual(subprocess.run(cli + ['validate', '--file', str(path)], capture_output=True).returncode, 0)
            path.write_bytes(b' ' * (contracts.MAX_FILE_BYTES + 1))
            self.assertNotEqual(subprocess.run(cli + ['validate', '--file', str(path)], capture_output=True).returncode, 0)

    def test_no_site_packages(self):
        result = subprocess.run([sys.executable, '-S', str(ROOT / 'scripts' / 'robotics_sim.py'), 'capabilities'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
