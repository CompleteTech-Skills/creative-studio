import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import cad_kinematics_contracts as cad
from rig_contracts import COORDINATES
from rig_errors import RigError


def assembly():
    evidence = {'source': 'procedural-fixture', 'reference': 'fixture', 'confidence': 1.0}
    def link(name):
        return {'id': name, 'name': name, 'part_id': name, 'source': {'format': 'STEP', 'sha256': 'a' * 64},
                'mass_kg': 1, 'center_of_mass_m': [0, 0, 0]}
    def joint(name, parent, child, kind, limits):
        return {'schema_version': 1, 'kind': 'cad-joint', 'id': name, 'type': kind,
                'parent': parent, 'child': child, 'origin_m': [0, 0, 0], 'axis': [0, 0, 1],
                'limits': limits, 'evidence': evidence}
    return {'schema_version': 1, 'kind': 'cad-assembly', 'id': 'machine', 'name': 'Machine',
            'coordinate_system': COORDINATES, 'links': [link(x) for x in ('base', 'gear1', 'gear2', 'slide')],
            'joints': [joint('hinge1', 'base', 'gear1', 'revolute', {'angular_rad': [-1, 1]}),
                       joint('hinge2', 'base', 'gear2', 'revolute', {'angular_rad': [-2, 2]}),
                       joint('slider', 'gear1', 'slide', 'prismatic', {'linear_m': [0, 2]})],
            'couplers': [{'schema_version': 1, 'kind': 'cad-coupler', 'id': 'gears', 'type': 'gear',
                          'driver': 'hinge1', 'driven': 'hinge2', 'ratio': -2, 'evidence': evidence}],
            'review': {'status': 'pending', 'evidence': [], 'uncertainties': ['fixture only']}}


class CadContractsTests(unittest.TestCase):
    def test_schema_documents_and_valid_assembly(self):
        import jsonschema
        schemas = cad.schemas()
        self.assertEqual(set(schemas), {'cad-assembly.schema.json', 'cad-joint.schema.json', 'cad-coupler.schema.json'})
        for schema in schemas.values():
            jsonschema.Draft202012Validator.check_schema(schema)
        value = assembly()
        self.assertIs(cad.validate_contract(value, 'cad-assembly'), value)
        cad.validate_contract(value['joints'][0], 'cad-joint')
        cad.validate_contract(value['couplers'][0], 'cad-coupler')

    def test_bad_graphs_and_values(self):
        def mutate(fn):
            value = copy.deepcopy(assembly()); fn(value); return value
        edits = [
            lambda a: a['joints'][0].update(parent='missing'),
            lambda a: a['joints'][1].update(child='gear1'),
            lambda a: a['joints'][0].update(parent='slide'),
            lambda a: a['joints'][0].update(axis=[0, 0, 0]),
            lambda a: a['joints'][0].update(axis=[0, 0, 2]),
            lambda a: a['joints'][0].update(origin_m=[float('nan'), 0, 0]),
            lambda a: a['joints'][0]['limits'].update(angular_rad=[2, -2]),
            lambda a: a['couplers'][0].update(ratio=0),
            lambda a: a['couplers'][0].update(ratio=float('inf')),
            lambda a: a['couplers'][0].update(driver='missing'),
            lambda a: a['couplers'][0].update(driven='hinge1'),
            lambda a: a['links'].append(copy.deepcopy(a['links'][0])),
            lambda a: a['joints'][1].update(id='hinge1'),
            lambda a: a['couplers'].append(copy.deepcopy(a['couplers'][0])),
            lambda a: a['joints'][2]['limits'].update(linear_m=[4, 1]),
            lambda a: a['joints'][2].update(limits={'angular_rad': [0, 1]}),
            lambda a: a['links'].append({'id': 'orphan', 'name': 'orphan', 'part_id': 'orphan', 'source': {'format': 'GLB', 'sha256': 'a'*64}, 'mass_kg': 1, 'center_of_mass_m': [0, 0, 0]}),
        ]
        for i, edit in enumerate(edits):
            with self.subTest(i=i), self.assertRaises(RigError):
                cad.validate_contract(mutate(edit), 'cad-assembly')

    def test_joint_types_and_couplers(self):
        a = assembly(); j = a['joints'][0]
        for kind, axis, limits in [('cylindrical', [1, 0, 0], {'angular_rad': [-1, 1], 'linear_m': [0, 1]}),
                                   ('fixed', None, {}), ('ball', None, {})]:
            with self.subTest(kind=kind):
                cad.validate_contract(dict(j, type=kind, axis=axis, limits=limits), 'cad-joint')
        c = a['couplers'][0]
        cad.validate_contract(dict(c, type='belt'), 'cad-coupler')
        piston = dict(c, type='piston-aim'); del piston['ratio']
        cad.validate_contract(piston, 'cad-coupler')

    def test_coupler_motion_requirements(self):
        joint_types = {
            'revolute': ([0, 0, 1], {'angular_rad': [-1, 1]}),
            'prismatic': ([0, 0, 1], {'linear_m': [-1, 1]}),
            'cylindrical': ([0, 0, 1], {'angular_rad': [-1, 1], 'linear_m': [-1, 1]}),
            'ball': (None, {}),
            'fixed': (None, {}),
        }
        # Piston aim maps a linear driver to an angular driven joint.
        allowed = {'gear': ({'revolute', 'cylindrical'}, {'revolute', 'cylindrical'}),
                   'belt': ({'revolute', 'cylindrical'}, {'revolute', 'cylindrical'}),
                   'piston-aim': ({'prismatic', 'cylindrical'}, {'revolute', 'cylindrical'})}
        for coupler_type, (drivers, driven) in allowed.items():
            for driver_type, (driver_axis, driver_limits) in joint_types.items():
                for driven_type, (driven_axis, driven_limits) in joint_types.items():
                    with self.subTest(coupler=coupler_type, driver=driver_type, driven=driven_type):
                        value = copy.deepcopy(assembly())
                        value['joints'][0].update(type=driver_type, axis=driver_axis, limits=driver_limits)
                        value['joints'][1].update(type=driven_type, axis=driven_axis, limits=driven_limits)
                        value['couplers'][0]['type'] = coupler_type
                        if coupler_type == 'piston-aim':
                            del value['couplers'][0]['ratio']
                        if driver_type in drivers and driven_type in driven:
                            cad.validate_contract(value, 'cad-assembly')
                        else:
                            with self.assertRaises(RigError):
                                cad.validate_contract(value, 'cad-assembly')

    def test_definitions_load_without_numeric_or_cad_engines(self):
        code = """import sys, json
sys.path.insert(0, 'scripts')
import cad_kinematics_contracts as c
json.dumps(c.schemas())
assert not any(n.split('.')[0] in {'numpy', 'scipy', 'bpy', 'FreeCAD', 'OCP', 'jsonschema'} for n in sys.modules)
"""
        subprocess.run([sys.executable, '-S', '-c', code], cwd=Path(__file__).resolve().parents[1], check=True)


if __name__ == '__main__':
    unittest.main()
