from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from lookdev_styles import look_state, shot_state
from lookdev_tracks import evaluate_track,evaluate_state,validate_track
from lookdev_color import configuration,validate_configuration
from lookdev_contracts import content_hash
from rig_errors import RigError


def track(a,b,kind='scalar',mode='linear'):
    return {'property':kind,'interpolation':mode,'keys':[{'frame':0,'value':a},{'frame':10,'value':b}]}

class TrackTests(unittest.TestCase):
    def test_random_access_colors_and_native_quaternion_shortest_arc(self):
        t=track([.1,.2,.3],[.5,1.,1.5],'color');copy=deepcopy(t)
        self.assertEqual(evaluate_track(t,10),[.5,1.,1.5])
        for actual,expected in zip(evaluate_track(t,5),[.3,.6,.9]):self.assertAlmostEqual(actual,expected)
        self.assertEqual(t,copy)
        self.assertEqual(evaluate_track(track([0,0,0,1],[0,0,0,-1],'quaternion'),5),[0.,0.,0.,1.])

    def test_cubic_quaternion_preserves_authored_signs(self):
        t=track([0,0,0,1],[0,0,-.6,-.8],'quaternion','cubic')
        for key in t['keys']:key.update(in_tangent=[0]*4,out_tangent=[0]*4)
        for actual,expected in zip(evaluate_track(t,5),[0,0,-3,1],strict=True):
            self.assertAlmostEqual(actual,expected/10**.5)

    def test_step_events_easing_and_resume_are_authored(self):
        switch=track(False,True,'discrete','step')
        self.assertFalse(evaluate_track(switch,9));self.assertTrue(evaluate_track(switch,10))
        self.assertAlmostEqual(evaluate_track(track(0.,1.,mode='smooth'),2),.104)
        self.assertEqual(evaluate_track(track(3.,5.),50),5.)
        for bad in [track(False,True,'discrete'),track(True,1),track([1,0,0,0],[0,0,0,2],'quaternion')]:
            with self.assertRaises(RigError):validate_track(bad)
        for frame in [True,-1,1.5,10_000_001]:
            with self.assertRaises(RigError):evaluate_track(track(0,1),frame)

    def test_native_cubic_derivatives_and_boundary_validation(self):
        t=track(0.,1.,mode='cubic')
        for key in t['keys']:key.update(in_tangent=0.,out_tangent=0.)
        t['keys'][0]['out_tangent']=.4
        self.assertAlmostEqual(evaluate_track(t,5),1.)
        self.assertEqual(evaluate_track(t,10),1.)
        t['keys'][0]['out_tangent']=[.4]
        with self.assertRaises(RigError):evaluate_track(t,5)

    def test_cubic_rejects_invalid_color_overshoot_without_clamping(self):
        t=track([.1,.1,.1,1.],[.1,.1,.1,1.],'color','cubic')
        for key in t['keys']:key.update(in_tangent=[1.,1.,1.,0.],out_tangent=[-1.,-1.,-1.,0.])
        with self.assertRaises(RigError):evaluate_track(t,5)
        t['keys'][0]['out_tangent']=[0.,0.,0.,1.]
        t['keys'][1]['in_tangent']=[0.,0.,0.,-1.]
        with self.assertRaises(RigError):evaluate_track(t,5)

    def test_state_isolation_continuity_and_conflicting_bindings(self):
        base={'color':{'exposure':0},'material':{'variant':'dry'}};copy=deepcopy(base)
        tracks=[{'path':['color','exposure'],'track':track(0,2)}]
        self.assertEqual(evaluate_state(base,tracks,5)['color']['exposure'],1.)
        self.assertEqual(base,copy)
        hashed=deepcopy(base);hashed['sha256']=content_hash(hashed)
        changed=evaluate_state(hashed,tracks,5)
        self.assertNotEqual(changed['sha256'],hashed['sha256'])
        self.assertEqual(changed['sha256'],content_hash({k:v for k,v in changed.items() if k!='sha256'}))
        with self.assertRaises(RigError):evaluate_state(base,tracks,5,locks=[['color']])
        with self.assertRaises(RigError):evaluate_state(base,tracks+tracks,5)
        with self.assertRaises(RigError):evaluate_state(base,[{'path':['missing'],'track':track(0,1)}],5)

    def test_state_rejects_incompatible_leaves_and_reserved_root_fields(self):
        base = look_state(
            materials={'body': {'variant': 'dry', 'roughness': .5, 'tint': [.2, .3, .4]}},
            lighting={'enabled': True, 'power': 0, 'position': (0, 1, 2),
                      'labels': ['key', 'fill'], 'optional': None},
            environment={}, color={},
        )
        original = deepcopy(base)
        valid = {'path': ['lighting', 'power'], 'track': track(0, 2)}
        for path, incompatible in (
            (['lighting', 'enabled'], track(0, 1)),
            (['environment'], track(0, 1)),
            (['materials', 'body', 'variant'], track(0, 1)),
            (['materials', 'body', 'roughness'], track('dry', 'wet', 'discrete', 'step')),
            (['materials', 'body', 'tint'], track([0, 0, 0, 1], [1, 1, 1, 1], 'color')),
            (['lighting', 'position'], track([0, 0], [1, 1], 'vector')),
            (['lighting', 'position'], track([0, 0, 0, 1], [1, 0, 0, 0], 'quaternion')),
            (['lighting', 'labels'], track([0, 0], [1, 1], 'vector')),
            (['lighting', 'optional'], track(0, 1)),
            (['schema_version'], track(1, 2)),
            (['schema_version'], track(1, 1)),
            (['sha256'], track(base['sha256'], 'b' * 64, 'discrete', 'step')),
            (['sha256'], track(base['sha256'], base['sha256'], 'discrete', 'step')),
        ):
            with self.subTest(path=path, kind=incompatible['property']):
                with self.assertRaises(RigError) as error:
                    evaluate_state(base, [valid, {'path': path, 'track': incompatible}], 5)
                self.assertEqual(error.exception.report['code'], 'LOOKDEV_TRACK')
                self.assertEqual(base, original)

    def test_early_seek_rejects_later_discrete_keys_with_wrong_authored_type(self):
        base = {'lighting': {'enabled': False, 'power': 0}, 'environment': {'mode': 'day'}}
        original = deepcopy(base)
        valid = {'path': ['lighting', 'power'], 'track': track(1, 2)}
        for path, first, last in (
            (['lighting', 'enabled'], False, 'on'),
            (['environment', 'mode'], 'day', True),
        ):
            binding = {'path': path, 'track': track(first, last, 'discrete', 'step')}
            with self.subTest(path=path):
                with self.assertRaises(RigError) as error:
                    evaluate_state(base, [valid, binding], 0)
                self.assertEqual(error.exception.report['code'], 'LOOKDEV_TRACK')
                self.assertEqual(base, original)

    def test_compatible_bindings_seek_in_any_order(self):
        base = look_state(
            materials={'body': {'roughness': .5}},
            lighting={'enabled': False, 'power': 0, 'position': (0, 2), 'tint': [.2, .4, .6]},
            environment={'mode': 'day'}, color={},
        )
        original = deepcopy(base)
        bindings = [
            {'path': ['materials', 'body', 'roughness'], 'track': track(0, 1)},
            {'path': ['lighting', 'power'], 'track': track(.5, 2.5)},
            {'path': ['lighting', 'position'], 'track': track([0, 2], [2, 4], 'vector')},
            {'path': ['lighting', 'tint'], 'track': track([0, 0, 0], [1, 2, 3], 'color')},
            {'path': ['lighting', 'enabled'], 'track': track(False, True, 'discrete', 'step')},
            {'path': ['environment', 'mode'], 'track': track('day', 'night', 'discrete', 'step')},
        ]
        ascending = {frame: evaluate_state(base, bindings, frame) for frame in (0, 5, 10)}
        descending = {frame: evaluate_state(base, bindings, frame) for frame in (10, 5, 0)}
        self.assertEqual(ascending, descending)
        midpoint = ascending[5]
        self.assertEqual(midpoint['materials']['body']['roughness'], .5)
        self.assertEqual(midpoint['lighting']['power'], 1.5)
        self.assertEqual(midpoint['lighting']['position'], (1, 3))
        self.assertEqual(midpoint['lighting']['tint'], [.5, 1, 1.5])
        self.assertIs(midpoint['lighting']['enabled'], False)
        self.assertEqual(midpoint['environment']['mode'], 'day')
        self.assertIs(ascending[10]['lighting']['enabled'], True)
        self.assertEqual(ascending[10]['environment']['mode'], 'night')
        self.assertEqual(midpoint['sha256'], content_hash({k: v for k, v in midpoint.items() if k != 'sha256'}))
        self.assertEqual(base, original)

    def test_track_locks_require_existing_paths_and_protect_against_parent_replacement(self):
        base = {'color': {'exposure': 0}}
        for lock in ([], ['colour'], ['color', 'missing']):
            with self.subTest(lock=lock), self.assertRaises(RigError):
                evaluate_state(base, [], 0, locks=[lock])
        with self.assertRaises(RigError) as error:
            evaluate_state(base, [{'path': ['color'], 'track': track(0, 1)}], 5, locks=[['color', 'exposure']])
        self.assertEqual(error.exception.report['code'], 'LOOKDEV_CONTINUITY_LOCK')

    def test_malformed_frames_and_dimensions_fail_before_evaluation(self):
        for key,value in [('keys',[]),('keys',[{'frame':0,'value':1},{'frame':0,'value':2}]),
                          ('keys',[{'frame':0,'value':[1,2]},{'frame':1,'value':[1,2,3]}])]:
            t=track([0,0],[1,1],'vector');t[key]=value
            with self.assertRaises(RigError):evaluate_track(t,0)

class ColorTests(unittest.TestCase):
    def test_hash_invalidation_and_explicit_output_semantics(self):
        a=configuration();b=configuration(exposure=1)
        self.assertNotEqual(a['sha256'],b['sha256'])
        self.assertEqual(validate_configuration(configuration(output='scene-linear-exr'))['working_space'],'linear-srgb')
        a['exposure_stops']=1
        with self.assertRaises(RigError):validate_configuration(a)

    def test_unimplemented_transforms_and_physical_bounds_reject(self):
        for args in [{'view':'ACES'},{'output':'jpeg'},{'exposure':True},{'temperature_kelvin':100},{'tint':501}]:
            with self.assertRaises(RigError):configuration(**args)
        value=configuration();value['extra']=0;value['sha256']=content_hash({k:v for k,v in value.items() if k!='sha256'})
        with self.assertRaises(RigError):validate_configuration(value)


class AuthoredStateTests(unittest.TestCase):
    def setUp(self):
        shared = {'roughness': .5, 'sha256': 'a' * 64}
        self.base = look_state(materials={'body': shared, 'trim': shared},
                               lighting={'enabled': True, 'power': 0}, environment={}, color=configuration())

    def test_locked_json_types_and_no_ops(self):
        for key, value, kind in [('enabled', 1, 'scalar'), ('power', False, 'discrete'), ('power', 0., 'scalar')]:
            path = ['lighting', key]
            with self.subTest(key=key, value=value, api='shot'), self.assertRaises(RigError):
                shot_state(self.base, {'lighting': {key: value}}, locks=['.'.join(path)])
            binding = {'path': path, 'track': track(value, value, kind, 'step')}
            with self.subTest(key=key, value=value, api='track'), self.assertRaises(RigError):
                evaluate_state(self.base, [binding], 0, locks=[path])
        self.assertEqual(shot_state(self.base, {'lighting': {'enabled': True}}, locks=['lighting']), self.base)
        same = {'path': ['lighting', 'power'], 'track': track(0, 1)}
        self.assertEqual(evaluate_state(self.base, [same], 0, locks=[same['path']]), self.base)

    def test_locked_no_op_keeps_original_representation(self):
        base = look_state(materials={}, lighting={"position": (1, 2)}, environment={}, color={})
        path = ["lighting", "position"]
        shot = shot_state(base, {"lighting": {"position": [1, 2]}}, locks=["lighting.position"])
        binding = {"path": path, "track": track([1, 2], [3, 4], "vector")}
        animated = evaluate_state(base, [binding], 0, locks=[path])
        for result in (shot, animated):
            self.assertEqual(result["lighting"]["position"], (1, 2))

    def test_shot_isolates_shared_namespaces(self):
        shared = {"power": 1}
        base = {"lighting": shared, "environment": shared}
        base["sha256"] = content_hash(base)
        shot = shot_state(base, {"lighting": {"power": 2}}, locks=["environment"])
        self.assertEqual(shot["environment"]["power"], 1)
        self.assertEqual(shot["lighting"]["power"], 2)

    def test_shared_material_track_preserves_locked_slot(self):
        binding = {'path': ['materials', 'trim', 'roughness'], 'track': track(.5, .9)}
        result = evaluate_state(self.base, [binding], 10, locks=[['materials', 'body']])
        self.assertEqual(result['materials']['body']['roughness'], .5)
        self.assertEqual(result['materials']['trim']['roughness'], .9)
        self.assertEqual(self.base['materials']['trim']['roughness'], .5)

    def test_empty_tracks_obey_frame_bounds(self):
        for frame in [True, -1, .5, 10_000_001]:
            with self.subTest(frame=frame), self.assertRaises(RigError):
                evaluate_state({}, [], frame)
        for frame in (0, 10_000_000):
            self.assertEqual(evaluate_state({}, [], frame), {})

    def test_color_edits_validate_and_refresh_both_hashes(self):
        for edit in (lambda base, key, value: shot_state(base, {'color': {key: value}}),
                     lambda base, key, value: evaluate_state(base, [
                         {'path': ['color', key], 'track': track(value, value,
                          'discrete' if isinstance(value, str) else 'scalar', 'step')}], 0)):
            with self.subTest(api=edit):
                result = edit(self.base, 'exposure_stops', 1)
                self.assertEqual(validate_configuration(result['color']), configuration(exposure=1))
                self.assertEqual(shot_state(result, {}), result)
                self.assertEqual(result['materials'], self.base['materials'])
                self.assertEqual(self.base['color'], configuration())
                for key, value in [('exposure_stops', 33), ('sha256', 'b' * 64), ('schema_version', 2)]:
                    with self.assertRaises(RigError):
                        edit(self.base, key, value)
                stale = deepcopy(self.base)
                stale['color']['tint'] = 20
                stale.pop('sha256')
                stale['sha256'] = content_hash(stale)
                with self.assertRaises(RigError):
                    edit(stale, 'exposure_stops', 1)

    def test_derived_digest_locks(self):
        with self.assertRaises(RigError):
            shot_state(self.base, {'color': {'tint': 20}}, locks=['color.sha256'])
        for lock in (['color', 'sha256'], ['sha256']):
            with self.subTest(lock=lock), self.assertRaises(RigError):
                evaluate_state(self.base, [{'path': ['color', 'tint'], 'track': track(10, 20)}], 10, locks=[lock])
