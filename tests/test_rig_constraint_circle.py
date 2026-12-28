import math
import tempfile
import unittest

from rig_animation import clip_from_poses, evaluate_animation
from rig_constraints import apply_constraints, constraint_order
from rig_errors import RigError
from rig_math import axis_angle, qangle, qmul
from rig_skeleton import neutral_pose
from rig_test_helpers import fixture


class CircularJointLimitsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.bone = next(b for b in self.rig.skeleton['bones'] if b['id'] == 'b1')
        self.rest = axis_angle([0, 0, 1], .7)
        self.bone['rest']['rotation'] = self.rest.tolist()
        self.axis = [1, 0, 0]

    def constraint(self, kind, lower, upper):
        return dict(schema_version=1, id='limit', bone='b1', type=kind, axis=self.axis,
                    minimum=math.radians(lower), maximum=math.radians(upper))

    def pose(self, degrees):
        pose = neutral_pose(self.rig.skeleton)
        pose['bones']['b1'] = {'rotation': qmul(self.rest, axis_angle(self.axis, math.radians(degrees))).tolist()}
        return pose

    def assert_rotation(self, actual, degrees):
        expected = qmul(self.rest, axis_angle(self.axis, math.radians(degrees)))
        self.assertLess(qangle(actual['bones']['b1']['rotation'], expected), 1e-8)

    def test_limits_and_tie_behavior(self):
        cases = [(0, 150, 170, 150), (0, 150, 180, 150), (0, 150, 190, 150),
                 (0, 180, 180, 180), (0, 180, 190, 180), (-180, 0, 172, -180),
                 (0, 150, 60, 60), (-90, 90, 120, 90), (-90, 90, -120, -90),
                 (-90, 90, 180, -90), (0, 0, 180, 0), (-180, 180, 180, 180)]
        for kind in ('hinge', 'swing-twist'):
            for lo, hi, angle, expected in cases:
                with self.subTest(kind=kind, limits=(lo, hi), angle=angle):
                    pose, _ = apply_constraints(self.rig.skeleton, self.pose(angle), [self.constraint(kind, lo, hi)])
                    self.assert_rotation(pose, expected)

    def test_half_turn_tie_with_turned_rest_and_small_twist_projection(self):
        from rig_math import qinverse, signed_twist

        self.rest = [0., 0., .6, .8]
        self.bone['rest']['rotation'] = self.rest
        # The middle key is orthogonal to rest. A single step in its scalar
        # moves the twist off the tie, amplified by the small X projection.
        for kind in ('hinge', 'swing-twist'):
            self.rig.manifest['controllers']['constraints'] = [self.constraint(kind, -90, 90)]
            for sign in (1, -1):
                for w, expected in ((math.nextafter(.6, 0.), -90), (.6, -90), (math.nextafter(.6, 1.), 90)):
                    with self.subTest(kind=kind, sign=sign, w=w):
                        pose = neutral_pose(self.rig.skeleton)
                        pose['bones']['b1'] = {'rotation': [sign * x for x in (.0001, 0., -.8, w)]}
                        clip = clip_from_poses(self.rig, 'held', [0., 1., 2.], [pose] * 3)
                        track = clip['tracks'][0]
                        for mode in ('LINEAR', 'CUBICSPLINE'):
                            track['interpolation'] = mode
                            if mode == 'CUBICSPLINE':
                                track.update(in_tangents=[[0.] * 4] * 3, out_tangents=[[0.] * 4] * 3)
                            for time in (0., .5, 1., 1.5, 2.):
                                with self.subTest(mode=mode, time=time):
                                    result = evaluate_animation(self.rig, clip, time)
                                    rotation = result['pose']['bones']['b1']['rotation']
                                    twist = signed_twist(qmul(qinverse(self.rest), rotation), self.axis)
                                    self.assertAlmostEqual(twist, math.radians(expected), delta=1e-8)

    def test_clip_crosses_half_turn_with_turned_rest(self):
        for kind in ('hinge', 'swing-twist'):
            for lo, hi, start, end, expected in [(0, 150, 170, 190, 150),
                                                  (0, 180, 180, 190, 180),
                                                  (-180, 0, 172, 178, -180)]:
                with self.subTest(kind=kind, limits=(lo, hi)):
                    self.rig.manifest['controllers']['constraints'] = [self.constraint(kind, lo, hi)]
                    clip = clip_from_poses(self.rig, 'sweep', [0., 1.], [self.pose(start), self.pose(end)])
                    for t in (0., 1/3, .5, 2/3, 1.):
                        result = evaluate_animation(self.rig, clip, t)
                        self.assert_rotation(result['pose'], expected)
                        if (lo, hi) != (0, 180) or t > 0:
                            self.assertEqual(result['constraints_applied'][0]['constraint'], 'limit')

    def test_reject_out_of_range_angular_limits(self):
        for kind in ('hinge', 'swing-twist'):
            for lower, upper in ((0, 270), (-270, 0), (181, 181)):
                with self.subTest(kind=kind, limits=(lower, upper)):
                    with self.assertRaises(RigError) as error:
                        constraint_order(self.rig.skeleton, [self.constraint(kind, lower, upper)])
                    self.assertEqual(error.exception.report['code'], 'RIG_CONSTRAINT_RANGE')

    def test_swing_is_preserved_and_quaternion_sign_does_not_change_limit(self):
        swing = axis_angle([0, 1, 0], .3)
        twist = axis_angle(self.axis, math.radians(190))
        expected = qmul(self.rest, qmul(swing, axis_angle(self.axis, math.radians(150))))
        rotation = qmul(self.rest, qmul(swing, twist))
        for sign in (1, -1):
            pose = neutral_pose(self.rig.skeleton)
            pose['bones']['b1'] = {'rotation': (sign * rotation).tolist()}
            result, _ = apply_constraints(self.rig.skeleton, pose, [self.constraint('swing-twist', 0, 150)])
            self.assertLess(qangle(result['bones']['b1']['rotation'], expected), 1e-8)

    def test_tie_is_independent_of_quaternion_sign_at_seam_and_elsewhere(self):
        self.bone['rest']['rotation'] = [0, 0, 0, 1]
        for kind in ('hinge', 'swing-twist'):
            for rotation, lo, hi, expected in [([1, 0, 0, 2e-16], -90, 90, None),
                    ([1, 0, 0, 0], -90, 90, -90),
                    ([-0.9920049496797153, 0, 0, 0.12619896913582748], 0, 29, 0)]:
                results = []
                for sign in (1, -1):
                    with self.subTest(kind=kind, rotation=rotation, sign=sign):
                        pose = neutral_pose(self.rig.skeleton)
                        pose['bones']['b1'] = {'rotation': [sign*x for x in rotation]}
                        result, _ = apply_constraints(self.rig.skeleton, pose, [self.constraint(kind, lo, hi)])
                        actual = result['bones']['b1']['rotation']
                        results.append(actual)
                        if expected is not None:
                            self.assertLess(qangle(actual, axis_angle(self.axis, math.radians(expected))), 1e-8)
                self.assertLess(qangle(*results), 1e-8)

    def test_bake_rejects_forbidden_interpolation_and_export_does_too(self):
        from pathlib import Path
        from rig_animation import bake_clip
        from rig_gltf import export_gltf
        self.rest = [0, 0, 0, 1]
        self.bone['rest']['rotation'] = self.rest
        for kind in ('hinge', 'swing-twist'):
            with self.subTest(kind=kind):
                self.rig.manifest['controllers']['constraints'] = [self.constraint(kind, -100, 150)]
                clip = clip_from_poses(self.rig, 'jump', [0., 1.], [self.pose(-156), self.pose(-154)], fps=1)
                for action in (lambda: bake_clip(self.rig, clip),
                               lambda: export_gltf(self.rig, Path(self.temp.name) / 'jump.glb')):
                    self.rig.clips = {'jump': clip}
                    with self.assertRaises(RigError) as error:
                        action()
                    self.assertEqual(error.exception.report['code'], 'RIG_BAKE_TWIST')
                safe = clip_from_poses(self.rig, 'safe', [0., 1.], [self.pose(-80), self.pose(80)], fps=1)
                baked = bake_clip(self.rig, safe)
                middle = evaluate_animation(self.rig, baked, .5, constraints=False)['pose']
                self.assert_rotation(middle, 0)

    def test_export_allows_float32_rounding_at_twist_limits(self):
        from pathlib import Path
        from rig_gltf import export_gltf, read_gltf
        from rig_math import qinverse, signed_twist
        from rig_skinning import generate_skin_weights

        for rest in ([0, 0, 0, 1], axis_angle([0, 1, 0], .7).tolist()):
            self.rest = rest
            self.bone["rest"]["rotation"] = rest
            self.rig.weights = generate_skin_weights(self.rig.geometry, self.rig.skeleton)
            for kind, limit in (("hinge", 1.), ("swing-twist", math.pi / 6)):
                degrees = math.degrees(limit)
                self.rig.manifest["controllers"]["constraints"] = [self.constraint(kind, -degrees, degrees)]
                for name, angles in (("held", [degrees, degrees]), ("clamped", [-90, 90])):
                    clip = clip_from_poses(self.rig, name, [0., 1.], [self.pose(a) for a in angles], fps=1)
                    self.rig.clips = {name: clip}
                    for ext in ("glb", "gltf"):
                        with self.subTest(rest=rest, kind=kind, clip=name, format=ext):
                            path = Path(self.temp.name) / f"{name}-{kind}-{rest[1]}.{ext}"
                            export_gltf(self.rig, path)
                            doc = read_gltf(path)
                            anim = doc.json["animations"][0]
                            channel = next(c for c in anim["channels"] if c["target"]["path"] == "rotation"
                                           and doc.json["nodes"][c["target"]["node"]]["name"] == "b1")
                            keys = doc.accessor(anim["samplers"][channel["sampler"]]["output"]).astype(float)
                            for key, angle in zip((keys[0], keys[-1]), angles):
                                twist = signed_twist(qmul(qinverse(rest), key), self.axis)
                                self.assertAlmostEqual(twist, math.copysign(limit, angle), delta=1e-6)

    def test_export_checks_serialized_rotation_path(self):
        import numpy as np
        from pathlib import Path
        from rig_animation import bake_clip
        from rig_gltf import export_gltf, read_gltf
        from rig_math import signed_twist, slerp

        self.rest = [0, 0, 0, 1]
        self.bone['rest']['rotation'] = self.rest
        self.axis = [1, 1, 0]
        self.rig.manifest['controllers']['constraints'] = [self.constraint('hinge', -100, 100)]
        clip = clip_from_poses(self.rig, 'edge', [0., 1.],
                               [self.pose(-89.9999999), self.pose(89.9999999)], fps=1)
        self.rig.clips = {'edge': clip}
        bake_clip(self.rig, clip)  # Native double-precision path is safe.
        for ext in ('glb', 'gltf'):
            with self.subTest(format=ext):
                path = Path(self.temp.name) / ('edge.' + ext)
                # Unbaked export exposes the serialized path for this regression.
                export_gltf(self.rig, path, bake=False)
                doc = read_gltf(path)
                animation = doc.json['animations'][0]
                channel = next(c for c in animation['channels'] if c['target']['path'] == 'rotation'
                               and doc.json['nodes'][c['target']['node']]['name'] == 'b1')
                keys = doc.accessor(animation['samplers'][channel['sampler']]['output']).astype(float)
                self.assertLess(np.dot(keys[0], keys[1]), 0)
                midpoint = slerp(keys[0], keys[1], .5)
                self.assertGreater(abs(signed_twist(midpoint, self.axis)), math.radians(100))
                path.unlink()
                with self.assertRaises(RigError) as error:
                    export_gltf(self.rig, path)
                self.assertEqual(error.exception.report['code'], 'RIG_BAKE_TWIST')
                self.assertFalse(path.exists())

    def test_stationary_near_half_turn_bakes_and_exports(self):
        self.assert_held_swing(axis_angle([0, 1, 0], math.radians(179.99999995)).tolist())

    def test_stationary_singular_swing_bakes_and_exports(self):
        self.assert_held_swing([0., 1., 0., 0.])

    def test_stationary_tiny_projection_uses_identity_twist(self):
        self.assert_held_swing([5e-11, 1., 0., 0.])

    def test_stationary_singular_swing_requires_allowed_identity_twist(self):
        from rig_animation import bake_clip

        self.bone["rest"]["rotation"] = [0, 0, 0, 1]
        self.rig.manifest["controllers"]["constraints"] = [self.constraint("swing-twist", 10, 30)]
        pose = neutral_pose(self.rig.skeleton)
        pose["bones"]["b1"] = {"rotation": [0, 1, 0, 0]}
        clip = clip_from_poses(self.rig, "held", [0., 1.], [pose, pose], fps=1)
        with self.assertRaises(RigError) as error:
            bake_clip(self.rig, clip)
        self.assertEqual(error.exception.report["code"], "RIG_BAKE_TWIST")

    def assert_held_swing(self, rotation):
        from pathlib import Path
        from rig_animation import bake_clip
        from rig_gltf import export_gltf, read_gltf
        from rig_math import slerp

        self.rest = [0, 0, 0, 1]
        self.bone['rest']['rotation'] = self.rest
        self.rig.manifest['controllers']['constraints'] = [self.constraint('swing-twist', -30, 30)]
        pose = neutral_pose(self.rig.skeleton)
        pose['bones']['b1'] = {'rotation': rotation}
        clip = clip_from_poses(self.rig, 'held', [0., 1.], [pose, pose], fps=1)
        self.rig.clips = {'held': clip}
        for fps in (1, 24):
            baked = bake_clip(self.rig, clip, fps=fps)
            middle = evaluate_animation(self.rig, baked, .5, constraints=False)['pose']
            self.assertLess(qangle(middle['bones']['b1']['rotation'], rotation), 1e-8)
        for ext in ('glb', 'gltf'):
            path = Path(self.temp.name) / ('held.' + ext)
            export_gltf(self.rig, path)
            doc = read_gltf(path)
            anim = doc.json['animations'][0]
            channel = next(c for c in anim['channels'] if c['target']['path'] == 'rotation'
                           and doc.json['nodes'][c['target']['node']]['name'] == 'b1')
            keys = doc.accessor(anim['samplers'][channel['sampler']]['output']).astype(float)
            for key in (keys[0], keys[-1], slerp(keys[0], keys[-1], .5)):
                self.assertLess(qangle(key, rotation), 1e-8)

    def test_circle_suite_is_in_animation_gate(self):
        from test_rig_gate import GROUPS
        self.assertIn('test_rig_constraint_circle.py', GROUPS['animation-ik'])

    def test_browser_hinge_matches_native_circular_limits(self):
        import json
        import shutil
        import subprocess
        from pathlib import Path
        from playwright._impl._driver import compute_driver_executable

        root = Path(__file__).resolve().parents[1]
        temp = Path(self.temp.name)
        build = root / 'assets/rig-viewer/vendor/build'
        for name in ('three.module.min.js', 'three.core.min.js'):
            shutil.copy(build / name, temp / name)
        (temp / 'package.json').write_text('{"type":"module"}')
        source = (root / 'assets/rig-viewer/viewer-ik.js').read_text().replace("from 'three'", "from './three.module.min.js'")
        (temp / 'viewer-ik.js').write_text(source)
        script = '''import * as THREE from './three.module.min.js';
import {clampLocal} from './viewer-ik.js';
let data=''; for await (const chunk of process.stdin) data+=chunk;
const cases=JSON.parse(data), out=[];
for(const c of cases){const node=new THREE.Object3D();node.quaternion.fromArray(c.rotation);
  clampLocal(node,c.bone,[c.constraint]);out.push(node.quaternion.toArray());}
console.log(JSON.stringify(out));'''
        (temp / 'test.mjs').write_text(script)
        self.bone['rest']['rotation'] = [0, 0, 0, 1]
        cases = []
        for rotation, lo, hi in [(axis_angle(self.axis, math.radians(-170)).tolist(), 0, 150),
                                 ([1, 0, 0, 2e-16], -90, 90),
                                 ([-0.9920049496797153, 0, 0, 0.12619896913582748], 0, 29)]:
            for sign in (1, -1):
                cases.append(dict(rotation=[sign*x for x in rotation], bone=self.bone,
                                  constraint=self.constraint('hinge', lo, hi)))
        node, _ = compute_driver_executable()
        result = subprocess.run([str(node), str(temp / 'test.mjs')], input=json.dumps(cases), text=True,
                                capture_output=True, check=True, cwd=temp)
        for case, actual in zip(cases, json.loads(result.stdout)):
            pose = neutral_pose(self.rig.skeleton)
            pose['bones']['b1'] = {'rotation': case['rotation']}
            expected, _ = apply_constraints(self.rig.skeleton, pose, [case['constraint']])
            self.assertLess(qangle(actual, expected['bones']['b1']['rotation']), 1e-8)
