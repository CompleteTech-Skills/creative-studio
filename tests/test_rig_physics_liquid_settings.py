from copy import deepcopy
import math
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_liquid_example import build_liquid_inputs
from physics_liquid_settings import admit,validate_settings,schemas


class LiquidSettingsTests(unittest.TestCase):
    def test_two_frame_example_is_admitted(self):
        world,_,settings=build_liquid_inputs(frames=2)
        _,checked=admit(world,settings)
        self.assertEqual(checked['render_frames'],[0,1])

    def test_static_and_authored_obstacle_reuse_real_native_source_owner(self):
        for moving in [False,True]:
            world,payloads,settings=build_liquid_inputs(moving=moving)
            before=deepcopy(world);checked,options=admit(world,settings)
            self.assertEqual(world,before)
            with tempfile.TemporaryDirectory() as folder:
                root=Path(folder)
                for path,payload in payloads.items():core._write(root/path,payload)
                bundle,meshes,v,t=core._source_admission(root,checked,'project.json')
                self.assertEqual(len(meshes),7 if moving else 6)
                self.assertEqual(v,len(meshes)*8);self.assertEqual(t,len(meshes)*12)
                if moving:self.assertEqual(meshes['paddle']['motion']['keys'][0]['value'],[-.5,.45,0])
                self.assertEqual(set(bundle['inventory']),set(payloads))

    def test_obstacle_materials_require_zero_collision_margin(self):
        world,_,settings=build_liquid_inputs()
        world['materials'][0]['collision_margin']=.05
        with self.assertRaisesRegex(core.BackendError,'collision margin'):
            admit(world,settings)

        world,_,settings=build_liquid_inputs(moving=True)
        world['materials'].append(dict(world['materials'][0],id='coated',collision_margin=.001))
        bodies={body['id']:body for body in world['bodies']}
        bodies['inlet']['colliders'][0]['material']='coated'
        admit(world,settings)  # The inlet is not an obstacle.
        bodies['paddle']['colliders'][0]['material']='coated'
        with self.assertRaisesRegex(core.BackendError,'collision margin'):
            admit(world,settings)

    def test_obstacle_material_coefficients_are_fixed_for_kinematic_bodies(self):
        world,_,settings=build_liquid_inputs(moving=True)
        bodies={body['id']:body for body in world['bodies']}
        world['materials'].append(dict(world['materials'][0],id='custom',restitution=.1))
        bodies['inlet']['colliders'][0]['material']='custom'
        admit(world,settings)
        bodies['paddle']['colliders'][0]['material']='custom'
        for field,value in [('static_friction',.6),('dynamic_friction',.4),('restitution',.1),
                            ('linear_damping',.1),('angular_damping',.1),('density',900)]:
            with self.subTest(field=field):
                world['materials'][1]=dict(world['materials'][0],id='custom',**{field:value})
                with self.assertRaises(core.BackendError) as error:
                    admit(world,settings)
                self.assertEqual(error.exception.report['code'],'PHYSICS_MATERIAL_UNSUPPORTED')

    def test_step_budget_covers_every_baked_frame_at_maximum_substeps(self):
        world,_,settings=build_liquid_inputs()
        for minimum,maximum in [(1,4),(4,4),(2,7)]:
            settings.update(minimum_substeps=minimum,maximum_substeps=maximum)
            for steps in (48,48*maximum-1):
                world['budgets']['steps']=steps
                with self.subTest(minimum=minimum,maximum=maximum,steps=steps):
                    with self.assertRaises(core.BackendError) as error:
                        admit(world,settings)
                    self.assertEqual(error.exception.report['code'],'PHYSICS_RESOURCE_LIMIT')
            world['budgets']['steps']=48*maximum
            admit(world,settings)

    def test_render_timing_and_allocation_settings_fail_closed(self):
        _,_,base=build_liquid_inputs()
        for key,value in [('render_frames',[0,48]),('render_frames',[0,0]),('render_size',True),('mesh_scale',3),
            ('initial_velocity',[float('nan'),0,0]),('initial_velocity',[21,0,0]),('boundaries',{'top':True}),
            ('maximum_substeps',False),('flow_behavior','SCRIPT')]:
            with self.subTest(key=key,value=value),self.assertRaises((core.BackendError,ValueError)):
                validate_settings({**base,key:value},48)
        with self.assertRaises(core.BackendError):validate_settings({**base,'unrecognized':1},48)

    def test_unimplemented_physical_requests_are_not_ignored(self):
        world,_,settings=build_liquid_inputs()
        changes=[lambda w:w['components'][0].update(max_secondary_particles=1),
            lambda w:w['components'][0].update(density=500),lambda w:w['solver'].update(iterations=20),
            lambda w:w['components'][0].update(resolution=[24,12,24]),
            lambda w:w['components'][0].update(viscosity=2)]
        for change in changes:
            w=deepcopy(world);change(w)
            with self.assertRaises(core.BackendError):admit(w,settings)

    def test_positive_viscosity_must_not_underflow_float32(self):
        world,_,settings=build_liquid_inputs()
        for value in (1e-50, 1e-46, 2**-150, math.nextafter(0.0, 1.0)):
            with self.subTest(rejected=value):
                w=deepcopy(world)
                w['components'][0]['viscosity']=value
                with self.assertRaises(core.BackendError) as error:
                    admit(w,settings)
                self.assertEqual(error.exception.report['code'],'PHYSICS_LIQUID_UNSUPPORTED')
        for value in (0, 0.0, math.nextafter(2**-150, 1.0), 2**-149, 5e-7, 1.0):
            with self.subTest(accepted=value):
                w=deepcopy(world)
                w['components'][0]['viscosity']=value
                admitted,_=admit(w,settings)
                self.assertEqual(admitted['components'][0]['viscosity'],value)

    def test_generated_schema_has_exact_fields_and_matches_validated_settings(self):
        import jsonschema
        world,_,settings=build_liquid_inputs()
        schema=schemas()['physics-liquid-settings.schema.json']
        path=Path(core.__file__).parents[1]/'profiles'/'physics-liquid-settings.schema.json'
        self.assertEqual(core.parse(path.read_bytes()),schema)
        jsonschema.Draft202012Validator(schema).validate(settings)
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual(set(schema['required']),set(settings))
        self.assertEqual(admit(world,settings)[1],settings)

    def test_emission_end_frame_depends_on_flow_behavior(self):
        import jsonschema
        _,_,base=build_liquid_inputs()
        validator=jsonschema.Draft202012Validator(schemas()['physics-liquid-settings.schema.json'])
        for behavior in ('INFLOW','GEOMETRY'):
            for end in (1,2,12,47):
                settings=dict(base,flow_behavior=behavior,emission_end_frame=end)
                valid=behavior=='INFLOW' or end==1
                with self.subTest(behavior=behavior,end=end,check='schema'):
                    self.assertEqual(validator.is_valid(settings),valid)
                with self.subTest(behavior=behavior,end=end,check='runtime'):
                    if valid:
                        self.assertEqual(validate_settings(settings,48),settings)
                    else:
                        with self.assertRaisesRegex(core.BackendError,'emission_end_frame'):
                            validate_settings(settings,48)
        with self.assertRaisesRegex(core.BackendError,'emission_end_frame'):
            validate_settings(dict(base,emission_end_frame=48),48)

    def test_integral_float_resolution_canonicalized_and_bounds_enforced(self):
        world,_,settings=build_liquid_inputs()
        integral=deepcopy(world)
        integral['components'][0]['resolution']=[24.0,24.0,24.0]
        integral['components'][0]['max_secondary_particles']=0.0
        admitted,_=admit(integral,settings)
        self.assertTrue(all(type(v) is int for v in admitted['components'][0]['resolution']))
        self.assertIs(type(admitted['components'][0]['max_secondary_particles']),int)
        self.assertIs(type(integral['components'][0]['resolution'][0]),float)
        invalid_changes=[
            lambda w:w['solver'].update(adapter_version='2.0.0'),
            lambda w:w['solver'].update(reproducibility='pinned-numerical'),
            lambda w:w['solver'].update(reproducibility='approximate'),
            lambda w:w.update(fps=dict(numerator=241,denominator=1)) or w['solver'].update(fixed_step=dict(numerator=1,denominator=241)),
            lambda w:w['budgets'].update(memory_bytes=64*1024**2),
            lambda w:w['budgets'].update(liquid_cells=100),
            lambda w:w['budgets'].update(output_frames=10),
            lambda w:w['budgets'].update(bodies=1),
            lambda w:w['components'][0].update(id='d'*64),
            lambda w:w['components'][0].update(id='inlet'),
            lambda w:w['components'][0].update(resolution=[24.5,24.5,24.5]),
        ]
        for change in invalid_changes:
            w=deepcopy(world);change(w)
            with self.assertRaises(core.BackendError):admit(w,settings)
