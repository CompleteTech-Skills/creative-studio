"""OpenUSD/VRM interchange contracts, optional-runtime isolation and CLI reports."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import interop
from interop_contracts import (HUMAN_BONE_PARENTS, HUMAN_BONES, KINDS, REQUIRED_HUMAN_BONES, schemas, validate_document)
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/interop'


def example(kind):
    return json.loads((EXAMPLES / (kind + '.json')).read_text(encoding='utf-8'))


def run_cli(*arguments, isolated=False, **environment):
    """Run the real command; ``isolated`` removes every installed package and tool."""
    env = {key: value for key, value in os.environ.items() if key not in ('PYTHONPATH', 'HATCH_BLENDER')}
    if isolated:
        env['PATH'] = ''
    env.update(environment, PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, *(['-S'] if isolated else []), str(ROOT / 'scripts/interop.py'), *arguments],
                          capture_output=True, text=True, env=env, timeout=60)


class ContractCase(unittest.TestCase):
    def rejects(self, value, code, fragment=''):
        with self.assertRaises(RigError) as caught:
            validate_document(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        self.assertIn(fragment, str(caught.exception))


class SchemaTests(ContractCase):
    def test_examples_validate_against_runtime_and_generated_schemas(self):
        import jsonschema
        self.assertEqual({path.stem for path in EXAMPLES.glob('*.json')}, set(KINDS))
        for kind in KINDS:
            with self.subTest(kind):
                stored = json.loads((ROOT / 'profiles' / (kind + '.schema.json')).read_text(encoding='utf-8'))
                self.assertEqual(stored, schemas()[kind + '.schema.json'])
                jsonschema.Draft202012Validator.check_schema(stored)
                jsonschema.Draft202012Validator(stored).validate(example(kind))
                self.assertEqual(validate_document(example(kind), kind), example(kind))

    def test_every_field_is_closed_versioned_and_typed(self):
        for kind in KINDS:
            with self.subTest(kind):
                for change in ({'extra': 1}, {'schema_version': 2}, {'schema_version': 1.0},
                               {'schema_version': True}, {'id': '../escape'}, {'id': 'line\n'}, {'version': '1.0'}, {'version': 'v1.0.0'}):
                    self.rejects({**example(kind), **change}, 'INTEROP_SCHEMA')
                for name in set(example(kind)) - {'kind', 'lookAt', 'firstPerson'}:
                    value = example(kind); del value[name]
                    self.rejects(value, 'INTEROP_SCHEMA', name)

    def test_malformed_documents_fail_with_a_structured_error(self):
        for value in (None, [], 'usd-export-spec'):
            self.rejects(value, 'INTEROP_SCHEMA')
        for kind in (None, [], {}, 'usd', 'rig'):
            self.rejects(dict(kind=kind), 'INTEROP_KIND')
        self.rejects({**example('usd-export-spec'), 'metersPerUnit': float('nan')}, 'RIG_NONFINITE')
        value = example('vrm-manifest'); value['meta']['name'] = '\ud800'
        self.rejects(value, 'INTEROP_UNICODE')
        with self.assertRaises(RigError) as caught:
            validate_document(example('vrm-manifest'), 'vrm-springbone')
        self.assertEqual(caught.exception.report['code'], 'INTEROP_KIND')


class UsdSpecTests(ContractCase):
    def test_stage_conventions_are_fixed(self):
        for change in ({'upAxis': 'Z'}, {'metersPerUnit': 0.01}, {'materialMode': 'MaterialX'}, {'format': 'usd'},
                       {'include': {'UsdSkel': True}}, {'include': dict(UsdSkel=1, UsdGeomCamera=False, UsdLux=False)}):
            self.rejects({**example('usd-export-spec'), **change}, 'INTEROP_SCHEMA')
        for name in ('usda', 'usdc', 'usdz'):
            validate_document({**example('usd-export-spec'), 'format': name})


class VrmManifestTests(ContractCase):
    def test_humanoid_table_matches_vrm_1_0(self):
        self.assertEqual(len(HUMAN_BONES), 55)
        self.assertEqual(len(set(HUMAN_BONES)), 55)
        self.assertEqual(set(REQUIRED_HUMAN_BONES), {
            'hips', 'spine', 'head', 'leftUpperArm', 'leftLowerArm', 'leftHand', 'rightUpperArm', 'rightLowerArm',
            'rightHand', 'leftUpperLeg', 'leftLowerLeg', 'leftFoot', 'rightUpperLeg', 'rightLowerLeg', 'rightFoot'})
        self.assertEqual(HUMAN_BONE_PARENTS['upperChest'], 'chest')
        self.assertEqual(HUMAN_BONE_PARENTS['leftThumbProximal'], 'leftThumbMetacarpal')
        self.assertEqual(HUMAN_BONE_PARENTS['rightLittleDistal'], 'rightLittleIntermediate')
        self.assertEqual(len(HUMAN_BONE_PARENTS), 21)

    def test_example_maps_the_native_humanoid_template(self):
        template = json.loads((ROOT / 'rig-templates/humanoid.json').read_text(encoding='utf-8'))
        mapped = example('vrm-manifest')['humanoid']['humanBones']
        self.assertLessEqual(set(mapped.values()), {bone['id'] for bone in template['bones']})

    def test_only_required_bones_are_mandatory(self):
        value = example('vrm-manifest'); del value['lookAt'], value['firstPerson']
        full = value['humanoid']['humanBones']
        minimal = value['humanoid']['humanBones'] = {name: full[name] for name in REQUIRED_HUMAN_BONES}
        validate_document(value)
        for name in REQUIRED_HUMAN_BONES:
            broken = deepcopy(value); del broken['humanoid']['humanBones'][name]
            self.rejects(broken, 'INTEROP_SCHEMA', name)
        for child, parent in HUMAN_BONE_PARENTS.items():
            value['humanoid']['humanBones'] = {**minimal, child: 'child-bone'}
            self.rejects(value, 'INTEROP_BONE_PARENT', parent)

    def test_bone_mapping_is_known_and_one_to_one(self):
        value = example('vrm-manifest'); value['humanoid']['humanBones']['tail'] = 'tail'
        self.rejects(value, 'INTEROP_SCHEMA', 'tail')
        value = example('vrm-manifest'); value['humanoid']['humanBones']['leftHand'] = 'hand.right'
        self.rejects(value, 'INTEROP_BONE_REUSED', 'hand.right')

    def test_metadata_requires_authorship_license_and_usage_terms(self):
        for name in ('name', 'version', 'authors', 'licenseUrl', 'avatarPermission', 'commercialUsage'):
            value = example('vrm-manifest'); del value['meta'][name]
            self.rejects(value, 'INTEROP_SCHEMA', name)
        for change in ({'authors': []}, {'references': []}, {'licenseUrl': 'https://example.com/license'}, {'avatarPermission': 'anyone'},
                       {'otherLicenseUrl': 'file:///license'}, {'allowRedistribution': 'no'}):
            value = example('vrm-manifest'); value['meta'].update(change)
            self.rejects(value, 'INTEROP_SCHEMA')
        value = example('vrm-manifest'); value['meta'].update(otherLicenseUrl='https://example.com/license', references=['Original'])
        validate_document(value)

    def test_look_at_and_first_person_rules(self):
        value = example('vrm-manifest'); del value['humanoid']['humanBones']['rightEye']
        self.rejects(value, 'INTEROP_LOOK_AT', 'rightEye')
        value['lookAt']['type'] = 'expression'
        validate_document(value)
        value['lookAt']['rangeMapVerticalUp']['inputMaxValue'] = 181
        self.rejects(value, 'INTEROP_SCHEMA')
        value = example('vrm-manifest'); value['firstPerson']['meshAnnotations'][1]['mesh'] = 'body'
        self.rejects(value, 'INTEROP_DUPLICATE', 'body')
        value['firstPerson']['meshAnnotations'] = []
        self.rejects(value, 'INTEROP_SCHEMA')


class SpringBoneTests(ContractCase):
    def change(self, edit):
        value = example('vrm-springbone'); edit(value); return value

    def test_numeric_ranges_and_shapes(self):
        def joint(**fields):
            return self.change(lambda v: v['springs'][0]['joints'][0].update(fields))
        for fields in (dict(dragForce=1.1), dict(stiffness=-1), dict(hitRadius=-0.1), dict(gravityPower='1')):
            self.rejects(joint(**fields), 'INTEROP_SCHEMA')
        for direction in ([0, 0, 0], [0, -2, 0], [1e9, 1e9, 1e9]):
            self.rejects(joint(gravityDir=direction), 'INTEROP_GRAVITY_DIRECTION')
        sphere = dict(offset=[0, 0, 0], radius=1)
        for shape in ({}, dict(sphere=sphere, capsule=dict(**sphere, tail=[0, 1, 0])), dict(capsule=sphere)):
            self.rejects(self.change(lambda v: v['colliders'][0].update(shape=shape)), 'INTEROP_SCHEMA')
        self.rejects(self.change(lambda v: v['springs'][0].update(joints=v['springs'][0]['joints'][:1])), 'INTEROP_SCHEMA')

    def test_only_the_tail_joint_may_omit_parameters(self):
        self.rejects(self.change(lambda v: v['springs'][0]['joints'][1].pop('stiffness')), 'INTEROP_JOINT_PARAMETERS', 'stiffness')
        validate_document(self.change(lambda v: v['springs'][0]['joints'].pop()))

    def test_references_and_identities_resolve(self):
        self.rejects(self.change(lambda v: v['colliderGroups'][0]['colliders'].append('absent')), 'INTEROP_REFERENCE', 'absent')
        self.rejects(self.change(lambda v: v['springs'][0]['colliderGroups'].append('absent')), 'INTEROP_REFERENCE', 'absent')
        for name in ('colliders', 'colliderGroups', 'springs'):
            self.rejects(self.change(lambda v: v[name].append(deepcopy(v[name][0]))), 'INTEROP_DUPLICATE')

    def test_a_bone_has_one_spring_position_and_center_precedes_the_chain(self):
        def second(joints, **fields):
            return self.change(lambda v: v['springs'].append(
                dict(id='second', colliderGroups=[], joints=[dict(v['springs'][0]['joints'][0], bone=name) for name in joints], **fields)))
        validate_document(second(['a', 'b'], center='a'))
        self.rejects(second(['a', 'ear.left.2']), 'INTEROP_JOINT_REUSED', 'ear.left.2')
        self.rejects(second(['a', 'a']), 'INTEROP_JOINT_REUSED')
        for center in ('b', 'ear.left.1'):
            self.rejects(second(['a', 'b'], center=center), 'INTEROP_CENTER')


class LossReportTests(ContractCase):
    def test_losses_need_a_reason(self):
        for index, code in ((0, None), (1, 'INTEROP_SCHEMA'), (2, 'INTEROP_SCHEMA')):
            value = example('interop-loss-report'); value['features'][index].pop('reason', None)
            if code:
                self.rejects(value, code, 'reason')
            else:
                validate_document(value)
        for change in ({'features': []}, {'direction': 'both'}, {'source': dict(path='a.json', sha256='0')}):
            self.rejects({**example('interop-loss-report'), **change}, 'INTEROP_SCHEMA')

    def test_a_feature_can_have_several_outcomes_but_each_only_once(self):
        value = example('interop-loss-report')
        value['features'] = [dict(feature='material.opacity', disposition='preserved', count=3),
                             dict(feature='material.opacity', disposition='approximated', count=1, reason='Rounded.')]
        validate_document(value)
        value['features'].append(dict(feature='material.opacity', disposition='preserved', count=2))
        self.rejects(value, 'INTEROP_DUPLICATE', 'material.opacity as preserved')

    def test_paths_are_portable(self):
        reference = dict(path='../secret.usda', sha256='0' * 64)
        for name in ('source', 'target'):
            self.rejects({**example('interop-loss-report'), name: reference}, 'RIG_PATH')


class RuntimeIsolationTests(unittest.TestCase):
    def test_capabilities_work_with_no_packages_or_tools_installed(self):
        result = run_cli('capabilities', isolated=True)
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        report = json.loads(result.stdout)
        self.assertIs(report['network_calls'], False)
        self.assertEqual(report['missing'], ['blender', 'jsonschema', 'pygltflib', 'usd-core', 'usdchecker'])
        self.assertTrue(all(tool['installed'] is False for tool in report['tools'].values()))

    def test_validation_without_jsonschema_names_the_optional_requirement(self):
        result = run_cli('validate', '--file', str(EXAMPLES / 'usd-export-spec.json'), isolated=True)
        self.assertEqual((result.returncode, result.stdout), (2, ''))
        error = json.loads(result.stderr)['error']
        self.assertEqual(error['code'], 'INTEROP_DEPENDENCY')
        self.assertIn('requirements-rig.txt', error['message'])

    def test_installed_packages_are_located_but_never_imported(self):
        with tempfile.TemporaryDirectory() as folder:
            for module in ('pxr', 'pygltflib', 'jsonschema'):
                (Path(folder) / module).mkdir()
                (Path(folder) / module / '__init__.py').write_text("raise SystemExit('imported')\n", encoding='utf-8')
            result = run_cli('capabilities', isolated=True, PYTHONPATH=folder)
        self.assertEqual((result.returncode, result.stderr), (0, ''))
        report = json.loads(result.stdout)
        self.assertEqual(report['tools']['usd-core'], dict(installed=True, version=None))
        self.assertEqual(report['missing'], ['blender', 'usdchecker'])

    def test_leftover_package_directories_are_not_installed(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'pxr/__pycache__').mkdir(parents=True)
            result = run_cli('capabilities', isolated=True, PYTHONPATH=folder)
        self.assertEqual(json.loads(result.stdout)['tools']['usd-core'], dict(installed=False, version=None))

    def test_blender_is_started_only_on_request(self):
        def completed(stdout='', code=0):
            return subprocess.CompletedProcess([], code, stdout, '')
        with patch.dict(os.environ, HATCH_BLENDER=sys.executable), patch.object(interop.subprocess, 'run') as run:
            report = interop.capabilities()
            self.assertEqual(report['tools']['blender'], dict(installed=True, usd_support='untested'))
            self.assertTrue(report['discovery_only'])
            run.assert_not_called()
            for outcome, expected in ((completed('Blender 4.5\nHATCH_INTEROP_USD=1\n'), 'available'),
                                      (completed('HATCH_INTEROP_USD=0\n'), 'unavailable'),
                                      (completed('HATCH_INTEROP_USD=1\n', 1), 'probe-failed'),
                                      (completed('no answer\n'), 'probe-failed'),
                                      (subprocess.TimeoutExpired('blender', 1), 'probe-failed'),
                                      (OSError('not executable'), 'probe-failed')):
                run.side_effect = [outcome]
                report = interop.capabilities(probe_blender=True)
                self.assertEqual(report['tools']['blender']['usd_support'], expected)
            self.assertFalse(report['discovery_only'])
        with patch.dict(os.environ, HATCH_BLENDER=str(ROOT / 'absent')):
            self.assertEqual(interop.capabilities(probe_blender=True)['tools']['blender'],
                             dict(installed=False, usd_support='unavailable'))


class CliTests(unittest.TestCase):
    def test_validate_reports_scope_and_structured_failures(self):
        for kind in KINDS:
            result = run_cli('validate', '--file', str(EXAMPLES / (kind + '.json')))
            self.assertEqual((result.returncode, result.stderr), (0, ''))
            report = json.loads(result.stdout)
            self.assertEqual({name: report[name] for name in ('ok', 'kind', 'id', 'version', 'contract_valid', 'payloads_verified')},
                             dict(ok=True, kind=kind, id=example(kind)['id'], version='1.0.0',
                                  contract_valid=True, payloads_verified=False))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.json'
            for payload, code in ((b'{"kind":1,"kind":2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'), (b'{}', 'INTEROP_KIND')):
                path.write_bytes(payload)
                result = run_cli('validate', '--file', str(path))
                self.assertEqual((result.returncode, result.stdout), (2, ''))
                report = json.loads(result.stderr)
                self.assertEqual((report['ok'], report['error']['code']), (False, code))
            result = run_cli('validate', '--file', str(Path(folder) / 'absent.json'))
            self.assertEqual((result.returncode, json.loads(result.stderr)['error']['code']), (2, 'INTEROP_IO'))


if __name__ == '__main__':
    unittest.main()
