"""Independent Editor3D contract, admission, and coordinate regression checks.

The retained examples are engineering bindings. These tests never promote a
valid binding or a parsed native manifest into scene execution or art approval.
"""
from contextlib import redirect_stderr
from copy import deepcopy
import errno
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator, FormatChecker

import editor3d_contracts
from editor3d_contracts import (MAX_DOCUMENT_BYTES, READ_OPERATIONS,
    WRITE_OPERATIONS, contract_hash, generated_files, load_document, migrate_document, schemas,
    validate_contract, validate_project_bundle, validate_runtime_state)
from editor3d_adapters import (euler_to_quaternion, frame_time,
    quaternion_to_euler, transform_to_blender, validate_api_request,
    verify_native_reference)
from rig_errors import RigError
import editor3d_selection

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'examples/editor3d-contracts'
TOKEN = 'editor-regression-token-0123456789'
ORIGIN = 'http://127.0.0.1:8765'


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text())


def rehash_bundle(project, scenes, nodes, assets, animations):
    """Rebind edited fixtures so semantic probes do not stop at stale hashes."""
    for scene in scenes:
        scene['nodes'] = [dict(id=n['id'], sha256=canonical_hash(n))
            for n in nodes if n['scene_id'] == scene['id']]
    for field, resources in [('scenes', scenes), ('shared_assets', assets),
                             ('animation_clips', animations)]:
        project[field] = [dict(id=x['id'], sha256=canonical_hash(x)) for x in resources]
    return project, scenes, nodes, assets, animations


class EditorContractTests(unittest.TestCase):
    def test_all_eleven_documents_roundtrip_without_mutating(self):
        values = [example(k) for k in ('project', 'scene', 'node', 'asset', 'animation',
            'command', 'revision', 'session', 'derived', 'request', 'response')]
        schema = schemas()['editor3d.schema.json']
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema, format_checker=FormatChecker())
        for value in values:
            with self.subTest(kind=value['kind']):
                original = deepcopy(value)
                validator.validate(value)
                validate_contract(value)
                self.assertEqual(value, original)
                self.assertEqual(contract_hash(value), canonical_hash(value))
                migrated = migrate_document(value)
                self.assertEqual(migrated, original)
                self.assertIsNot(migrated, value)
                self.assertEqual(contract_hash(json.loads(json.dumps(value))), canonical_hash(value))

    def test_generated_json_schema_and_typescript_match_authority(self):
        for path, content in generated_files().items():
            self.assertEqual(path.read_text(), content, str(path))
        typescript = (ROOT / 'assets/editor3d/contracts.ts').read_text()
        for kind in ('project', 'scene', 'node', 'asset', 'animation', 'command',
                     'revision', 'session', 'derived', 'request', 'response'):
            self.assertIn('export type ' + kind + ' = ', typescript)
        self.assertIn('runtime admission is still required', typescript)

    def test_every_document_is_closed_versioned_and_required(self):
        for path in EXAMPLES.glob('*.json'):
            original = json.loads(path.read_text())
            if not original.get('kind', '').startswith('editor3d-'):
                continue
            for mutation in ('extra', 'version', 'required'):
                with self.subTest(kind=original['kind'], mutation=mutation):
                    value = deepcopy(original)
                    if mutation == 'extra':
                        value['unexpected'] = 'rejected'
                    elif mutation == 'version':
                        value['schema_version'] = 2
                    else:
                        del value['kind']
                    with self.assertRaises(RigError):
                        validate_contract(value)

    def test_schema_exports_cannot_mutate_later_validation(self):
        exported = schemas()
        exported['editor3d.schema.json']['$defs']['project']['additionalProperties'] = True
        value = example('project'); value['hidden_session'] = {}
        with self.assertRaises(RigError):
            validate_contract(value)

    def test_nested_unknown_and_nonfinite_values_are_rejected(self):
        values = []
        value = example('project'); value['provenance']['fixture'] = 'true'; values.append(value)
        value = example('node'); value['native']['execute'] = 'untrusted.py'; values.append(value)
        for bad in (math.nan, math.inf, -math.inf):
            value = example('session'); value['viewport']['translation'][0] = bad; values.append(value)
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(RigError):
                    validate_contract(value)

    def test_persistent_session_and_derived_state_are_separate(self):
        for kind, field, value in [('project', 'selection', ['node']),
            ('scene', 'playhead', 3), ('node', 'world_matrix', [1] * 16),
            ('session', 'nodes', []), ('derived', 'unsaved_command_ids', [])]:
            doc = example(kind); doc[field] = value
            with self.subTest(kind=kind, field=field), self.assertRaises(RigError):
                validate_contract(doc)

    def test_local_semantics_reject_wrong_clock_provenance_and_quaternion(self):
        mutations = []
        value = example('project'); value['updated_at'] = '2026-10-24T23:59:59Z'; mutations.append(value)
        value = example('project'); value['provenance']['fixture'] = False; mutations.append(value)
        value = example('asset'); value['provenance']['fixture'] = False; mutations.append(value)
        value = example('session'); value['viewport']['rotation'] = [0, 0, 0, 2]; mutations.append(value)
        value = example('animation'); value['interval']['end'] = 0; mutations.append(value)
        value = example('animation'); value['frame_rate'] = {'numerator': 48, 'denominator': 2}; mutations.append(value)
        value = example('node'); value['node_type'] = 'bone'; mutations.append(value)
        for value in mutations:
            with self.subTest(kind=value['kind']), self.assertRaises(RigError):
                validate_contract(value)

    def test_native_file_paths_reject_nonportable_and_remote_inputs(self):
        for path in ('../outside.json', '/tmp/outside.json', 'C:/outside.json',
                     'https://example.com/a.json', 'a\\b.json', 'a/../b.json'):
            value = example('asset'); value['native']['file']['path'] = path
            with self.subTest(path=path), self.assertRaises(RigError):
                validate_contract(value)

    def test_native_consuming_roles_reject_a_real_valid_model_manifest(self):
        model = example('asset')['native']
        self.assertEqual(verify_native_reference(model, ROOT)['status'], 'valid-native-contract')
        schema = Draft202012Validator(schemas()['editor3d.schema.json'])
        for field in ('animation', 'shots', 'color_management', 'render_presets'):
            doc = example('animation' if field == 'animation' else 'project')
            if field == 'animation':
                doc['native'] = deepcopy(model)
            else:
                doc[field] = deepcopy(model) if field == 'color_management' else [deepcopy(model)]
            original = deepcopy(doc)
            with self.subTest(field=field):
                self.assertFalse(schema.is_valid(doc))
                with self.assertRaises(RigError):
                    validate_contract(doc)
                self.assertEqual(doc, original)

    def test_native_consuming_roles_admit_exact_current_owner_manifests(self):
        cases = [('animation', 'scene3d', 'examples/scene3d-contracts/example-animation.json'),
                 ('shots', 'scene3d', 'examples/scene3d-contracts/example-shot.json'),
                 ('color_management', 'lookdev', 'examples/lookdev-contracts/ceramic-look.json'),
                 ('render_presets', 'lookdev', 'examples/lookdev-contracts/draft.json'),
                 ('render_presets', 'scene3d', 'examples/scene3d-contracts/example-render.json'),
                 ('render_presets', 'camera3d', 'examples/camera3d/render.json')]
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        for field, owner, name in cases:
            payload = (ROOT / name).read_bytes(); native = json.loads(payload)
            reference = dict(owner=owner, id=native['id'], version=native['version'],
                native_kind=native['kind'], file=dict(path=name,
                    sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), media_type='application/json'))
            with self.subTest(field=field, name=name):
                self.assertEqual(verify_native_reference(reference, ROOT)['status'], 'valid-native-contract')
                doc = example('animation' if field == 'animation' else 'project')
                if field == 'animation': doc['native'] = reference
                else: doc[field] = reference if field == 'color_management' else [reference]
                validator.validate(doc)
                validate_contract(doc)
                # Pairing only the kind with a different admitted owner must fail.
                wrong = deepcopy(doc)
                bound = wrong['native'] if field == 'animation' else wrong[field] if field == 'color_management' else wrong[field][0]
                bound['owner'] = 'model3d'
                self.assertFalse(validator.is_valid(wrong))
                with self.assertRaises(RigError): validate_contract(wrong)

    def test_asset_discriminators_reject_valid_manifests_of_the_wrong_role(self):
        model = example('asset')['native']
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        for asset_type in ('rig', 'image2d', 'reference2d', 'material', 'texture', 'camera', 'animation'):
            doc = example('asset'); doc['asset_type'] = asset_type
            original = deepcopy(doc)
            with self.subTest(asset_type=asset_type):
                self.assertFalse(validator.is_valid(doc))
                with self.assertRaises(RigError): validate_contract(doc)
                self.assertEqual(doc, original)
        # A valid material/texture/camera/clip is not a model either.
        for name, owner in [('examples/lookdev-contracts/ceramic.json', 'lookdev'),
                            ('examples/lookdev-contracts/albedo.json', 'lookdev'),
                            ('examples/camera3d/main-camera.json', 'camera3d'),
                            ('examples/scene3d-contracts/example-animation.json', 'scene3d')]:
            payload = (ROOT / name).read_bytes(); native = json.loads(payload)
            doc = example('asset')
            doc['native'] = dict(owner=owner, id=native['id'], version=native['version'],
                native_kind=native['kind'], file=dict(path=name, sha256=hashlib.sha256(payload).hexdigest(),
                    bytes=len(payload), media_type='application/json'))
            with self.subTest(wrong_model=name):
                self.assertEqual(verify_native_reference(doc['native'], ROOT)['status'], 'valid-native-contract')
                self.assertFalse(validator.is_valid(doc))
                with self.assertRaises(RigError): validate_contract(doc)

    def test_asset_discriminators_admit_actual_current_native_owners(self):
        cases = [('model3d', 'model3d', 'examples/model3d-contracts/robotic.json', None),
                 ('model3d', 'scene3d', 'examples/scene3d-contracts/triangle.json', None),
                 ('rig', 'rig', 'examples/rig-3d/humanoid/rig.json', 'Rig'),
                 ('image2d', 'production2d', 'examples/production-pilot/cast.json', None),
                 ('reference2d', 'production2d', 'examples/production-pilot/cast.json', None),
                 ('material', 'lookdev', 'examples/lookdev-contracts/ceramic.json', None),
                 ('material', 'lookdev', 'examples/lookdev-contracts/blue-coat.json', None),
                 ('material', 'lookdev', 'examples/lookdev-contracts/graph.json', None),
                 ('texture', 'lookdev', 'examples/lookdev-contracts/albedo.json', None),
                 ('camera', 'camera3d', 'examples/camera3d/main-camera.json', None),
                 ('animation', 'scene3d', 'examples/scene3d-contracts/example-animation.json', None)]
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        for asset_type, owner, name, kind_override in cases:
            payload = (ROOT / name).read_bytes(); native = json.loads(payload)
            doc = example('asset'); doc['asset_type'] = asset_type
            doc['native'] = dict(owner=owner, id=native['id'],
                version=native.get('version', str(native['schema_version']) + '.0.0'),
                native_kind=kind_override or native['kind'], file=dict(path=name,
                    sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload), media_type='application/json'))
            with self.subTest(asset_type=asset_type, name=name):
                self.assertEqual(verify_native_reference(doc['native'], ROOT)['status'], 'valid-native-contract')
                original = deepcopy(doc)
                validator.validate(doc); validate_contract(doc)
                self.assertEqual(doc, original)
        # The generated TS keeps the paired discriminator, not independent enums.
        generated = generated_files()[ROOT / 'assets/editor3d/contracts.ts']
        self.assertIn(' & (', generated)
        self.assertIn('"asset_type": "texture"; "native":', generated)

    def test_async_response_identity_and_partial_outputs_are_closed(self):
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        response = example('response'); response.update(status='accepted', diagnostics=[])
        for value in (None, '', '../job', 'a' * 129):
            bad = deepcopy(response); bad['job_id'] = value
            with self.subTest(job_id=value):
                self.assertFalse(validator.is_valid(bad))
                with self.assertRaises(RigError): validate_contract(bad)
        self.assertFalse(validator.is_valid(response))
        response['job_id'] = 'render-job-001'
        validate_contract(response); validator.validate(response)
        output = example('asset')['native']['file']
        for status in ('accepted', 'cancelled', 'rejected', 'unavailable'):
            bad = deepcopy(response); bad.update(status=status, outputs=[output])
            if status in ('rejected', 'unavailable'): bad['diagnostics'] = example('response')['diagnostics']
            with self.subTest(status=status):
                self.assertFalse(validator.is_valid(bad))
                with self.assertRaises(RigError): validate_contract(bad)
        # Synchronous completion and old synchronous responses need no invented job.
        response.update(status='complete', executed=True, outputs=[output])
        del response['job_id']
        validate_contract(response); validator.validate(response)

        generated = generated_files()[ROOT / 'assets/editor3d/contracts.ts']
        declaration = next(line for line in generated.splitlines()
                           if line.startswith('export type response ='))
        self.assertIn('"status": "accepted"; "executed": false; "outputs": []; '
                      '"diagnostics": Array<Diagnostic>; "job_id": string', declaration)
        self.assertIn('"status": "complete"; "executed": true; "outputs": Array<', declaration)
        self.assertIn('"status": "cancelled"; "executed": false; "outputs": []; '
                      '"diagnostics": Array<Diagnostic>', declaration)
        self.assertIn('"status": "rejected" | "unavailable"; "executed": false; '
                      '"outputs": []; "diagnostics": [Diagnostic, ...Array<Diagnostic>]',
                      declaration)

    def test_response_status_execution_and_diagnostics_match_schema(self):
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        example_response = example('response')
        for status in ('accepted', 'complete', 'rejected', 'unavailable', 'cancelled'):
            for executed in (False, True):
                for diagnostics in ([], example_response['diagnostics']):
                    response = dict(example_response, status=status, executed=executed,
                                    diagnostics=diagnostics, job_id='render-job-001')
                    valid = (executed == (status == 'complete') and
                             (status not in ('rejected', 'unavailable') or bool(diagnostics)))
                    with self.subTest(status=status, executed=executed,
                                      diagnostics=bool(diagnostics)):
                        self.assertEqual(validator.is_valid(response), valid)
                        if valid:
                            self.assertEqual(validate_contract(response), response)
                        else:
                            with self.assertRaises(RigError) as raised:
                                validate_contract(response)
                            code = ('EDITOR3D_DIAGNOSTIC' if status in ('rejected', 'unavailable')
                                    and not diagnostics else 'EDITOR3D_STATUS')
                            self.assertEqual(raised.exception.report['code'], code)

    def test_rig_asset_binding_requires_actual_rig_owner(self):
        value = example('asset'); value['asset_type'] = 'rig'
        with self.assertRaises(RigError): validate_contract(value)

    def test_hash_identifiers_and_exact_versions_reject_ambiguous_spellings(self):
        for field, bad in [('id', 'asset\n'), ('version', '01.0.0'),
                           ('version', '1.0.0\n')]:
            value = example('asset'); value['native'][field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(RigError):
                validate_contract(value)
        value = example('asset'); value['native']['file']['sha256'] += '\n'
        with self.assertRaises(RigError):
            validate_contract(value)

    def test_boolean_numeric_values_rejected_but_integral_json_numbers_work(self):
        value = example('project'); value['frame_rate'] = {'numerator': 24.0, 'denominator': 1.0}
        validate_contract(value)
        self.assertEqual(frame_time(720, value['frame_rate']), Fraction(30))
        for kind, field in [('project', 'revision'), ('node', 'sibling_order'),
                            ('session', 'playhead')]:
            value = example(kind); value[field] = True
            with self.subTest(kind=kind), self.assertRaises(RigError):
                validate_contract(value)

    def test_status_does_not_imply_execution_or_visual_approval(self):
        value = example('response')
        for status, executed in [('accepted', True), ('complete', False),
                                 ('rejected', True), ('unavailable', True)]:
            bad = deepcopy(value); bad.update(status=status, executed=executed)
            with self.subTest(status=status), self.assertRaises(RigError):
                validate_contract(bad)
        value['review_status'] = 'approved'
        with self.assertRaises(RigError):
            validate_contract(value)
        for kind in ('project', 'response'):
            value = example(kind); self.assertEqual(value['review_status'], 'unreviewed')
        value = example('derived'); value['status'] = 'verified'
        with self.assertRaises(RigError):
            validate_contract(value)

    def test_all_service_operations_have_closed_admission(self):
        original = example('request')
        global_ops = {'projects.list', 'projects.create', 'render.capabilities', 'recovery.list'}
        project_ops = {'projects.open', 'projects.get', 'projects.validate', 'projects.save',
            'projects.close', 'revisions.create', 'revisions.list', 'scenes.list',
            'scenes.create', 'assets.list', 'assets.import', 'render.create',
            'recovery.inspect', 'recovery.dependencies'}
        argument_ops = {'projects.create', 'projects.save', 'scenes.create', 'scenes.command',
            'assets.import', 'assets.relink', 'render.create', 'render.retry', 'recovery.recover'}
        for operation in READ_OPERATIONS + WRITE_OPERATIONS:
            with self.subTest(operation=operation):
                request = deepcopy(original); request['operation'] = operation
                request['project_id'] = None if operation in global_ops else 'project'
                request['target_id'] = None if operation in global_ops | project_ops else 'resource'
                request['argument'] = original['argument'] if operation in argument_ops else None
                if operation in READ_OPERATIONS or operation == 'projects.create':
                    request.update(expected_revision=None, expected_project_sha256=None)
                if operation in READ_OPERATIONS:
                    request['idempotency_key'] = None
                validate_contract(request)
        original['operation'] = 'shell.execute'
        with self.assertRaises(RigError):
            validate_contract(original)

    def test_mutations_require_explicit_idempotency_and_revision(self):
        for field in ('project_id', 'expected_revision', 'expected_project_sha256', 'idempotency_key'):
            value = example('request'); value[field] = None
            with self.subTest(field=field), self.assertRaises(RigError):
                validate_contract(value)
        value = example('request'); value['operation'] = 'projects.create'
        with self.assertRaises(RigError):
            validate_contract(value)

    def bundle(self):
        return example('project'), [example('scene')], [example('node')], [example('asset')], []

    def test_binding_closure_reports_only_binding_acceptance(self):
        bundle = self.bundle(); original = deepcopy(bundle)
        result = validate_project_bundle(*bundle)
        self.assertEqual(result['status'], 'valid-bindings')
        self.assertFalse(result['native_resources_verified'])
        self.assertEqual(result['review_status'], 'unreviewed')
        self.assertEqual(bundle, original)

    def test_bundle_rejects_missing_extra_duplicate_and_stale_bindings(self):
        bundle = self.bundle(); bundle[1].clear()
        with self.assertRaises(RigError): validate_project_bundle(*bundle)
        bundle = self.bundle(); bundle[2].append(deepcopy(bundle[2][0]))
        with self.assertRaises(RigError): validate_project_bundle(*bundle)
        bundle = self.bundle(); bundle[3][0]['original_filename'] = 'changed.json'
        with self.assertRaises(RigError): validate_project_bundle(*bundle)
        bundle = self.bundle(); bundle[0]['scenes'].append(deepcopy(bundle[0]['scenes'][0]))
        with self.assertRaises(RigError): validate_project_bundle(*bundle)

    def test_bundle_rejects_dangling_parent_camera_asset_rig_and_collection(self):
        cases = [('parent', 'unknown'), ('asset_id', 'unknown'), ('rig_id', 'asset'),
                 ('collections', ['unknown'])]
        for field, value in cases:
            bundle = self.bundle(); bundle[2][0][field] = value
            with self.subTest(field=field), self.assertRaises(RigError):
                validate_project_bundle(*rehash_bundle(*bundle))
        bundle = self.bundle(); bundle[1][0]['default_camera'] = 'node'
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))
        bundle = self.bundle(); bundle[1][0]['animations'] = ['missing']
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))

    def test_bundle_rejects_parent_cycle_and_ambiguous_sibling_order(self):
        bundle = self.bundle(); bundle[2][0]['parent'] = 'node'
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))
        bundle = self.bundle(); duplicate = deepcopy(bundle[2][0]); duplicate['id'] = 'second'
        duplicate['native_node_id'] = 'native-second'; bundle[2].append(duplicate)
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))

    def test_bundle_rejects_global_collisions_and_cross_scene_parents(self):
        bundle = self.bundle(); bundle[3][0]['id'] = 'node'
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))
        bundle = self.bundle(); second = deepcopy(bundle[1][0]); second['id'] = 'second-scene'
        bundle[1].append(second); node = deepcopy(bundle[2][0]); node['id'] = 'second-node'
        node['scene_id'] = 'second-scene'; node['parent'] = 'node'; bundle[2].append(node)
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))

    def test_animation_targets_must_exist(self):
        bundle = self.bundle(); animation = example('animation'); animation['targets'] = ['missing']
        bundle[4].append(animation); bundle[1][0]['animations'] = ['animation']
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))


    def test_animation_clock_and_scene_interval_must_agree(self):
        for mutation in ('rate', 'interval', 'outside-scene'):
            bundle = self.bundle(); animation = example('animation')
            if mutation == 'rate': animation['frame_rate']['numerator'] = 30
            elif mutation == 'interval': animation['interval']['end'] = 721
            else:
                second = deepcopy(bundle[1][0]); second['id'] = 'second-scene'
                bundle[1].append(second)
                bundle[2][0]['scene_id'] = 'second-scene'
            bundle[4].append(animation); bundle[1][0]['animations'] = ['animation']
            with self.subTest(mutation=mutation), self.assertRaises(RigError):
                validate_project_bundle(*rehash_bundle(*bundle))

    def test_duplicate_native_node_binding_cannot_alias_another_editor_node(self):
        bundle = self.bundle(); second = deepcopy(bundle[2][0])
        second.update(id='second-node', sibling_order=1)
        bundle[2].append(second)
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))

    def test_orphaned_ancestor_reports_typed_error_before_any_write(self):
        bundle = self.bundle(); first = bundle[2][0]; first['parent'] = 'second-node'
        second = deepcopy(first); second.update(id='second-node', parent='missing',
            native_node_id='second-native', sibling_order=1)
        bundle[2].append(second)
        original = deepcopy(bundle)
        with self.assertRaises(RigError): validate_project_bundle(*rehash_bundle(*bundle))
        self.assertEqual(bundle[2], original[2])

    def test_session_selection_playhead_and_saved_snapshot_are_bound(self):
        project, scenes, nodes, _, _ = self.bundle()
        session = example('session')
        validate_runtime_state(session, project, scenes, nodes)
        for field, value in [('base_revision', 1), ('base_project_sha256', 'f' * 64),
            ('project_id', 'other-project'), ('active_scene', 'missing'),
            ('selection', ['missing']), ('playhead', 721)]:
            bad = deepcopy(session); bad[field] = value
            with self.subTest(field=field), self.assertRaises(RigError):
                validate_runtime_state(bad, project, scenes, nodes)
        session['playhead'] = 720
        validate_runtime_state(session, project, scenes, nodes)
        session['active_scene'] = None
        with self.assertRaises(RigError): validate_runtime_state(session, project, scenes, nodes)

    def test_runtime_state_rejects_nodes_outside_saved_scene_context(self):
        project, scenes, nodes, _, _ = self.bundle()
        extra = deepcopy(nodes[0]); extra.update(id='orphan', scene_id='absent-scene')
        nodes.append(extra)
        for kind in ('session', 'derived'):
            with self.subTest(kind=kind), self.assertRaises(RigError):
                validate_runtime_state(example(kind), project, scenes, nodes)

    def test_derived_clock_and_frame_are_bound_to_saved_project(self):
        project, scenes, nodes, _, _ = self.bundle()
        state = example('derived'); state['frame'] = 720
        validate_runtime_state(state, project, scenes, nodes)
        for field, value in [('frame', 721), ('frame_rate', {'numerator': 30, 'denominator': 1})]:
            bad = deepcopy(state); bad[field] = value
            with self.subTest(field=field), self.assertRaises(RigError):
                validate_runtime_state(bad, project, scenes, nodes)

    def test_derived_and_session_context_reject_stale_or_absent_nodes(self):
        for kind in ('derived', 'session'):
            project, scenes, nodes, _, _ = self.bundle()
            state = example(kind)
            validate_runtime_state(state, project, scenes, nodes)
            with self.subTest(kind=kind, mutation='missing-node'), self.assertRaises(RigError):
                validate_runtime_state(state, project, scenes, [])
            nodes[0]['locked'] = True
            with self.subTest(kind=kind, mutation='stale-node'), self.assertRaises(RigError):
                validate_runtime_state(state, project, scenes, nodes)


class EditorAdapterTests(unittest.TestCase):
    def api(self, value=None, **changes):
        value = example('request') if value is None else value
        payload = json.dumps(value).encode()
        arguments = dict(authorization='Bearer ' + TOKEN, token=TOKEN, origin=ORIGIN,
            server_origin=ORIGIN, content_length=len(payload), current_revision=0,
            current_project_sha256=example('request')['expected_project_sha256'])
        arguments.update(changes)
        return validate_api_request(payload, **arguments)

    def test_authenticated_admission_is_read_only_and_revision_bound(self):
        value = example('request'); original = deepcopy(value)
        result = self.api(value)
        self.assertEqual(result['status'], 'admitted')
        self.assertFalse(result['executed'])
        self.assertEqual(value, original)
        for changes in ({'current_revision': 1}, {'current_project_sha256': 'f' * 64},
                        {'current_revision': None}):
            with self.subTest(changes=changes), self.assertRaises(RigError): self.api(**changes)

    def test_authentication_origin_content_type_and_length_rejections(self):
        for changes in ({'authorization': None}, {'authorization': 'Bearer wrong'},
            {'token': 'short'}, {'origin': 'http://evil.invalid'},
            {'server_origin': 'http://0.0.0.0:8765'}, {'server_origin': 'http://localhost'},
            {'server_origin': 'http://user@localhost:8765'},
            {'server_origin': 'https://localhost:8765'}, {'content_type': 'text/plain'},
            {'content_length': 1}, {'content_length': True}, {'content_length': MAX_DOCUMENT_BYTES + 1}):
            with self.subTest(changes=changes), self.assertRaises(RigError): self.api(**changes)
        self.assertFalse(self.api(origin=None)['executed'])

    def test_duplicate_keys_invalid_utf8_and_nonfinite_json_rejected(self):
        payloads = [b'{"kind":"editor3d-request","kind":"editor3d-project"}',
                    b'{"x":"\xff"}', b'{"x":NaN}', b'{"x":Infinity}']
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(RigError):
                validate_api_request(payload, authorization='Bearer ' + TOKEN, token=TOKEN,
                    origin=ORIGIN, server_origin=ORIGIN, content_length=len(payload))

    def test_exact_half_open_clock_and_ntsc_boundaries(self):
        self.assertEqual(frame_time(0, {'numerator': 24, 'denominator': 1}), 0)
        self.assertEqual(frame_time(719, {'numerator': 24, 'denominator': 1}), Fraction(719, 24))
        self.assertEqual(frame_time(720, {'numerator': 24, 'denominator': 1}), 30)
        self.assertEqual(frame_time(720.0, {'numerator': 24.0, 'denominator': 1.0}), 30)
        self.assertEqual(frame_time(30000, {'numerator': 30000, 'denominator': 1001}), 1001)
        for frame, fps in [(-1, {'numerator': 24, 'denominator': 1}),
            (True, {'numerator': 24, 'denominator': 1}),
            (1, {'numerator': 48, 'denominator': 2}),
            (1, {'numerator': 24, 'denominator': 0}),
            (1, {'numerator': True, 'denominator': 1})]:
            with self.subTest(frame=frame, fps=fps), self.assertRaises(RigError): frame_time(frame, fps)

    def test_actual_native_manifest_hash_identity_and_version(self):
        reference = example('asset')['native']
        report = verify_native_reference(reference, ROOT)
        self.assertEqual(report['status'], 'valid-native-contract')
        self.assertFalse(report['transitive_resources_verified'])
        self.assertEqual(report['review_status'], 'unreviewed')
        for field, value in [('id', 'other'), ('version', '9.9.9'), ('native_kind', 'model3d-job')]:
            altered = deepcopy(reference); altered[field] = value
            with self.subTest(field=field), self.assertRaises(RigError): verify_native_reference(altered, ROOT)
        for field, value in [('sha256', '0' * 64), ('bytes', reference['file']['bytes'] + 1),
                             ('media_type', 'application/octet-stream')]:
            altered = deepcopy(reference); altered['file'][field] = value
            with self.subTest(field=field), self.assertRaises(RigError): verify_native_reference(altered, ROOT)

    def test_unintegrated_owner_is_explicitly_unavailable(self):
        reference = example('scene')['native']
        reference['owner'] = 'animation3d'
        with self.assertRaises(RigError) as raised:
            verify_native_reference(reference, ROOT)
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_UNAVAILABLE')

    def test_unversioned_production_shots_use_explicit_format_version(self):
        from production_contracts import load_project
        from production_fixture import build_fixture_project
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            scene=load_project(build_fixture_project(root))['scenes'][0]
            shot=scene['shots'][0]
            self.assertNotIn('version',shot)
            self.assertNotIn('schema_version',shot)
            path=root/'shot.json';payload=json.dumps(shot).encode();path.write_bytes(payload)
            reference=dict(owner='production2d',id=shot['id'],version='1.0.0',native_kind='shot',
                file=dict(path=path.name,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),media_type='application/json'))
            report=verify_native_reference(reference,root)
            self.assertEqual(report['status'],'valid-native-contract')
            self.assertFalse(report['transitive_resources_verified'])
            for field,bad in (('version','2.0.0'),('id','other-shot')):
                candidate=deepcopy(reference);candidate[field]=bad
                with self.subTest(field=field),self.assertRaises(RigError):
                    verify_native_reference(candidate,root)
            reference['file']['sha256']='0'*64
            with self.assertRaises(RigError):verify_native_reference(reference,root)

    def test_native_paths_reject_symlinks_without_reading_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); path = root / 'manifest.json'
            try:
                path.symlink_to(ROOT / 'examples/model3d-contracts/robotic.json')
            except (OSError, NotImplementedError) as exc:
                self.skipTest('Symlink creation unavailable: ' + str(exc))
            reference = example('asset')['native']; reference['file']['path'] = path.name
            with self.assertRaises(RigError): verify_native_reference(reference, root)

    def test_coordinate_basis_maps_y_up_and_preserves_input(self):
        value = {'translation': [1, 2, 3], 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}
        original = deepcopy(value); matrix = transform_to_blender(value)
        self.assertEqual([row[3] for row in matrix[:3]], [1, -3, 2])
        self.assertEqual(value, original)
        self.assertEqual(matrix[3], [0, 0, 0, 1])
        value['rotation'] = [0, 0, 0, 2]
        with self.assertRaises(RigError): transform_to_blender(value)

    def test_euler_quaternion_roundtrip_including_gimbal_lock(self):
        for angles in ([0, 0, 0], [.2, -.4, 1.0], [.4, math.pi / 2, -.6],
                       [.4, -math.pi / 2, -.6]):
            with self.subTest(angles=angles):
                q = euler_to_quaternion(angles)
                result = quaternion_to_euler(q)
                recovered = euler_to_quaternion(result['euler'])
                self.assertAlmostEqual(abs(sum(a * b for a, b in zip(q, recovered))), 1, places=10)
                self.assertEqual(result['convention'], 'extrinsic-XYZ-radians')
                if abs(angles[1]) == math.pi / 2:
                    self.assertTrue(result['gimbal_lock'])
        q = euler_to_quaternion([math.pi / 2, 0, 0])
        self.assertAlmostEqual(q[0], math.sqrt(.5))
        self.assertAlmostEqual(q[3], math.sqrt(.5))

    def test_document_reader_rejects_real_file_growth_after_metadata_check(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'input.json'
            path.write_text('{}')
            real_fstat = os.fstat
            def grow_after_stat(fd):
                initial = real_fstat(fd)
                with path.open('ab') as output:
                    output.write(b' ' * (MAX_DOCUMENT_BYTES + 1))
                return initial
            with patch('editor3d_contracts.os.fstat', side_effect=grow_after_stat):
                with self.assertRaises(RigError) as raised:
                    load_document(path)
            self.assertIn(raised.exception.report['code'], ('EDITOR3D_LIMIT', 'EDITOR3D_FILE'))

    def test_cli_accepts_normal_document_and_rejects_fifo_without_blocking(self):
        result = subprocess.run([sys.executable, 'scripts/editor3d_contracts.py', '--validate',
            str(EXAMPLES / 'project.json')], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(json.loads(result.stdout)['native_resources_verified'])
        if not hasattr(os, 'mkfifo'):
            self.skipTest('Named pipes are unavailable on this platform.')
        with tempfile.TemporaryDirectory() as td:
            fifo = Path(td) / 'input.json'; os.mkfifo(fifo)
            result = subprocess.run([sys.executable, 'scripts/editor3d_contracts.py', '--validate',
                str(fifo)], cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            diagnostic = json.loads(result.stdout)
            self.assertTrue(diagnostic['code'].startswith('EDITOR3D_'))
            self.assertNotIn('Traceback', result.stderr)

    def test_timestamp_validation_requires_no_optional_formatter(self):
        code = """import importlib.abc,json,sys
sys.path.insert(0, 'scripts')
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] == 'rfc3339_validator':
   raise ImportError('Optional formatter intentionally absent')
sys.meta_path.insert(0,Block())
from editor3d_contracts import validate_contract
from rig_errors import RigError
for name,fields in [('project',('created_at','updated_at')),('revision',('created_at',))]:
 path='examples/editor3d-contracts/'+name+'.json'
 original=json.load(open(path))
 validate_contract(original)
 for field in fields:
  for timestamp in ('invalid','2026-10-25','2026-10-25T00:00:00','2026-13-25T00:00:00Z',
                    '2026-10-25T25:00:00Z','2026-10-25T00:00:00+24:00',
                    '2026-10-25T00:00:00+01:99','2026-10-25T00:00:00+00:60'):
   value=json.load(open(path));value[field]=timestamp
   try: validate_contract(value)
   except RigError as error:
    assert error.report['code'].startswith('EDITOR3D_'),error.report
   else: raise AssertionError((name,field,timestamp))
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
            text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_schema_and_admission_import_without_optional_graphics_dependencies(self):
        code = """import importlib.abc,sys
sys.path.insert(0, 'scripts')
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in ('numpy','bpy','pygltflib','playwright'):
   raise ImportError('Forbidden optional import: '+fullname)
sys.meta_path.insert(0,Block())
import editor3d_contracts,editor3d_adapters
assert len(editor3d_contracts.schemas()['editor3d.schema.json']['oneOf']) == 11
assert editor3d_adapters.frame_time(720,{'numerator':24,'denominator':1}) == 30
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()

class ReviewAdmissionRegressions(unittest.TestCase):
    def test_utf16_and_utf32_requests_are_not_utf8(self):
        request=example('request');raw=json.dumps(request)
        for encoding in ('utf-16','utf-32'):
            payload=raw.encode(encoding)
            with self.subTest(encoding=encoding),self.assertRaises(RigError) as caught:
                validate_api_request(payload,authorization='Bearer '+TOKEN,token=TOKEN,origin=ORIGIN,server_origin=ORIGIN,content_length=len(payload))
            self.assertEqual(caught.exception.report['code'],'EDITOR3D_BODY')

    def test_native_os_errors_are_structured(self):
        reference=example('asset')['native']
        with patch('editor3d_adapters.os.open',side_effect=PermissionError('denied')):
            with self.assertRaises(RigError) as caught:verify_native_reference(reference,ROOT)
        self.assertEqual(caught.exception.report['code'],'EDITOR3D_FILE')

    def assert_document_failure(self, path, name, *, reason=None, **options):
        """The file cannot be opened, and nothing raised shows its folder."""
        with self.assertRaises(RigError) as caught:load_document(path, **options)
        error=caught.exception
        self.assertEqual((error.report['code'],error.report['stage'],error.report['asset']),('EDITOR3D_FILE','editor3d',name))
        self.assertTrue(str(error).startswith('Cannot open editor document: '))
        if reason is not None:self.assertEqual(str(error),'Cannot open editor document: '+reason)
        self.assertIsNone(error.__cause__);self.assertIsNone(error.__context__)
        for text in (str(error),repr(error),json.dumps(error.report),''.join(traceback.format_exception(error))):
            self.assertNotIn('private-folder',text)

    def test_missing_document_reports_reason_without_folder(self):
        self.assert_document_failure('/nonexistent/private-folder/doc.json','doc.json',reason=os.strerror(errno.ENOENT))

    def test_unusable_document_locations_do_not_show_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'private-folder';root.mkdir()
            (root/'folder').mkdir();(root/'file.json').write_text('{}')
            for path,name in ((root/'missing'/'doc.json','doc.json'),(root/'folder','folder'),(root/'file.json'/'doc.json','doc.json')):
                with self.subTest(name=name):
                    self.assert_document_failure(path,name);self.assert_document_failure(str(path),name)

    def test_document_system_failures_keep_reason_without_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'private-folder';root.mkdir();path=root/'doc.json';path.write_text('{}')
            for number in (errno.EACCES,errno.ELOOP,errno.ENOSPC,errno.EIO,errno.EMFILE):
                for call in ('open','fstat'):
                    failure=OSError(number,os.strerror(number),str(path))
                    with self.subTest(errno=errno.errorcode[number],call=call),patch('editor3d_contracts.os.'+call,side_effect=failure):
                        self.assert_document_failure(path,'doc.json',reason=os.strerror(number))
            with patch('editor3d_contracts.os.open',side_effect=PermissionError('denied: '+str(path))):
                self.assert_document_failure(path,'doc.json',reason='PermissionError')

    def test_unrepresentable_document_paths_are_structured(self):
        # A raw UnicodeEncodeError would carry the whole path in its arguments.
        self.assert_document_failure('/private-folder/null\0byte.json','null\0byte.json',reason='Invalid file path')
        failure=UnicodeEncodeError('utf-8','/private-folder/\ud800.json',16,17,'surrogates not allowed')
        with patch('editor3d_contracts.os.open',side_effect=failure):
            self.assert_document_failure('/private-folder/\ud800.json','\ud800.json',reason='Invalid file path')

    def test_foreign_document_path_separators_do_not_show_folder(self):
        for path in (r'Q:\private-folder\doc.json', r'\\private-folder\share\doc.json'):
            with self.subTest(path=path), \
                 patch('editor3d_contracts.Path.is_symlink', return_value=False) as is_symlink, \
                 patch('editor3d_contracts.os.open',
                       side_effect=FileNotFoundError(errno.ENOENT, 'missing', path)) as open_file:
                self.assert_document_failure(path, 'doc.json', reason=os.strerror(errno.ENOENT))
                is_symlink.assert_called_once_with()
                open_file.assert_called_once()

    @unittest.skipIf(os.name == 'nt', 'exercise foreign mixed-separator paths on a POSIX host')
    def test_document_auto_path_style_strips_mixed_separator_directories(self):
        with patch('editor3d_contracts.Path.is_symlink', return_value=False), \
             patch('editor3d_contracts.os.open', side_effect=FileNotFoundError(errno.ENOENT, 'missing')):
            for raw, name in ((r'assets/private-folder\doc.json', 'doc.json'),
                              (r'/assets/private-folder\doc.json', 'doc.json'),
                              (r'assets/private-folder\.', '')):
                for path in (raw, Path(raw)):
                    with self.subTest(path=path):
                        self.assert_document_failure(path, name, reason=os.strerror(errno.ENOENT))

        path = 'assets/private-folder\\doc\0name.json'
        self.assert_document_failure(path, 'doc\0name.json', reason='Invalid file path')

    @unittest.skipIf(os.name == 'nt', 'exercise Windows diagnostics on a POSIX host')
    def test_document_windows_name_must_end_posix_filename(self):
        cases = ((r'C:/private-folder/\.', ''), (r'assets/private-folder/\.', ''),
                 ('C:doc.json', 'doc.json'), (r'C:/private-folder\doc.json', 'doc.json'))
        with tempfile.TemporaryDirectory() as directory:
            for style in ('auto', 'windows'):
                for raw, name in cases:
                    for path in (raw, Path(raw)):
                        with self.subTest(style=style, path=path), \
                             patch('editor3d_contracts.Path.is_symlink', return_value=False), \
                             patch('editor3d_contracts.os.open', side_effect=FileNotFoundError):
                            self.assert_document_failure(path, name, path_style=style)
                    with self.subTest(style=style, cli=raw):
                        self.assert_document_cli_failure(directory, raw, name, '--path-style', style)

    @unittest.skipIf(os.name == 'nt', 'double slash is a UNC path on Windows')
    def test_double_slash_posix_document_keeps_basename(self):
        with patch('editor3d_contracts.os.open', side_effect=OSError(errno.ENOENT, 'missing')):
            for path in ('//private-folder/doc.json', Path('//private-folder/doc.json')):
                with self.subTest(path=path):
                    self.assert_document_failure(path, 'doc.json', reason=os.strerror(errno.ENOENT))

    @unittest.skipIf(os.name == 'nt', 'backslash is a path separator on Windows')
    def test_posix_document_keeps_backslash_in_basename(self):
        with patch('editor3d_contracts.os.open', side_effect=OSError(errno.ENOENT, 'missing')):
            for raw in (r'/private-folder/report\2026.json',
                        r'//private-folder/report\2026.json',
                        r'private-folder/report\2026.json'):
                for path in (raw, Path(raw)):
                    with self.subTest(path=path):
                        self.assert_document_failure(path, r'report\2026.json', reason=os.strerror(errno.ENOENT),
                                                     path_style='posix')

    @unittest.skipIf(os.name == 'nt', 'backslash is a path separator on Windows')
    def test_document_path_style_overrides_posix_diagnostics(self):
        with patch('editor3d_contracts.Path.is_symlink', return_value=False), \
             patch('editor3d_contracts.os.open', side_effect=OSError(errno.ENOENT, 'missing')):
            path = r'//server/share/report\2026.json'
            self.assert_document_failure(path, r'report\2026.json', path_style='posix')
            self.assert_document_failure(path, '2026.json', path_style='windows')

    def test_document_posix_override_still_strips_windows_directories(self):
        # Emulate Windows path diagnostics while keeping pathlib on the test host.
        with patch('editor3d_contracts.os', wraps=os) as host, \
             patch('editor3d_contracts.Path.is_symlink', return_value=False):
            host.name = 'nt'
            host.open.side_effect = OSError(errno.ENOENT, 'missing')
            for path in (r'Q:\private-folder\doc.json', r'private-folder\doc.json',
                         r'//server/share/private-folder\doc.json'):
                with self.subTest(path=path, entry='Python'):
                    self.assert_document_failure(path, 'doc.json', path_style='posix')
                with self.subTest(path=path, entry='CLI'):
                    with self.assertRaises(RigError) as caught:
                        editor3d_contracts.main(['--validate', path, '--path-style', 'posix'])
                    self.assertEqual(caught.exception.report['code'], 'EDITOR3D_FILE')
                    self.assertEqual(caught.exception.report['asset'], 'doc.json')

    def test_document_admission_errors_keep_their_own_diagnosis(self):
        # RigError also derives from ValueError and must retain its diagnosis.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'doc.json'
            for payload in (b'', b' ' * (MAX_DOCUMENT_BYTES + 1)):
                with self.subTest(size=len(payload)):
                    path.write_bytes(payload)
                    with self.assertRaises(RigError) as caught:
                        load_document(path)
                    self.assertEqual(caught.exception.report['code'], 'EDITOR3D_LIMIT')
            path.write_bytes(b'{}')
            for target, value, message in (
                ('editor3d_contracts.Path.is_symlink', True, 'Editor document input must not be a symbolic link.'),
                ('editor3d_contracts.stat.S_ISREG', False, 'Editor documents must be regular files.'),
            ):
                with self.subTest(target=target), patch(target, return_value=value):
                    with self.assertRaises(RigError) as caught:
                        load_document(path)
                    self.assertEqual((caught.exception.report['code'], str(caught.exception)), ('EDITOR3D_FILE', message))

    def test_undecodable_document_bytes_do_not_show_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'private-folder';root.mkdir();path=root/'doc.json'
            for payload in (b'{"id":"\xff"}',b'{"id":'):
                with self.subTest(payload=payload):
                    path.write_bytes(payload)
                    with self.assertRaises(RigError) as caught:load_document(path)
                    self.assertEqual(caught.exception.report['code'],'RIG_JSON')
                    self.assertNotIn('private-folder',json.dumps(caught.exception.report)+''.join(traceback.format_exception(caught.exception)))

    def test_document_cli_failure_does_not_show_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'private-folder'/'doc.json'
            result=subprocess.run([sys.executable,'scripts/editor3d_contracts.py','--validate',str(path)],cwd=ROOT,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,1);self.assertEqual(result.stderr,'')
        self.assertNotIn('private-folder',result.stdout);self.assertNotIn(Path(directory).name,result.stdout)
        report=json.loads(result.stdout);self.assertEqual((report['code'],report['asset']),('EDITOR3D_FILE','doc.json'))

    def assert_document_cli_failure(self, directory, path, name, *options):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/editor3d_contracts.py'),
                                 '--validate', path, *options], cwd=directory,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(result.stderr, '')
        report = json.loads(result.stdout)
        self.assertEqual((report['code'], report['asset']), ('EDITOR3D_FILE', name))

    @unittest.skipIf(os.name == 'nt', 'exercise foreign UNC paths on a POSIX host')
    def test_document_cli_mixed_unc_path_does_not_show_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            for path in (r'//server/share/private-folder\doc.json',
                         r'//server/share\private-folder\doc.json',
                         r'//server\share\private-folder\doc.json',
                         r'/\server/share/private-folder\doc.json'):
                with self.subTest(path=path):
                    self.assert_document_cli_failure(directory, path, 'doc.json')

    def test_document_cli_auto_path_style_strips_mixed_separator_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            child = Path(directory) / 'child'
            child.mkdir()
            for path in (r'assets/private-folder\doc.json', r'./private-folder\doc.json',
                         r'../private-folder\doc.json'):
                with self.subTest(path=path):
                    self.assert_document_cli_failure(child, path, 'doc.json')

    @unittest.skipIf(os.name == 'nt', 'backslash is a path separator on Windows')
    def test_document_cli_preserves_posix_relative_basename(self):
        with tempfile.TemporaryDirectory() as directory:
            child = Path(directory) / 'child'
            child.mkdir()
            for path in (r'./report\2026.json', r'../report\2026.json'):
                with self.subTest(path=path):
                    self.assert_document_cli_failure(child, path, r'report\2026.json', '--path-style', 'posix')

    @unittest.skipIf(os.name == 'nt', 'exercise ambiguous paths on a POSIX host')
    def test_document_cli_accepts_explicit_path_styles(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assert_document_cli_failure(directory, r'//server/share/report\2026.json',
                                             r'report\2026.json', '--path-style', 'posix')
            self.assert_document_cli_failure(directory, r'private-folder/report\2026.json',
                                             '2026.json', '--path-style', 'windows')

    def test_document_cli_requires_validate_for_path_style(self):
        for style in ('auto', 'posix', 'windows'):
            for mode in ([], ['--check']):
                stderr = io.StringIO()
                with self.subTest(style=style, mode=mode), redirect_stderr(stderr), \
                     patch('editor3d_contracts.generated_files', return_value={}) as generate:
                    with self.assertRaises(SystemExit) as caught:
                        editor3d_contracts.main([*mode, '--path-style', style])
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn('--path-style requires --validate FILE', stderr.getvalue())
                    generate.assert_not_called()

    def test_invalid_production_structure_is_structured(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);payload=b'{"id":"broken"}';(root/'shot.json').write_bytes(payload)
            reference=dict(owner='production2d',native_kind='shot',id='broken',version='1.0.0',file=dict(path='shot.json',media_type='application/json',bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
            with self.assertRaises(RigError) as caught:verify_native_reference(reference,root)
            self.assertEqual(caught.exception.report['code'],'EDITOR3D_KIND')

    def test_missing_schema_dependency_has_structured_diagnostic(self):
        script='''
import builtins
from editor3d_contracts import validate_contract
from editor3d_adapters import frame_time
from rig_errors import RigError
original=builtins.__import__
def blocked(name,*args,**kwargs):
    if name=='jsonschema':raise ImportError('blocked')
    return original(name,*args,**kwargs)
builtins.__import__=blocked
for call in (lambda:validate_contract({'kind':'editor3d-request'}),lambda:frame_time(1,{'numerator':24,'denominator':1})):
    try:call()
    except RigError as exc:assert exc.report['code']=='EDITOR3D_DEPENDENCY',exc.report
    else:raise AssertionError('missing dependency accepted')
'''
        result=subprocess.run([sys.executable,'-c',script],capture_output=True,text=True,
            env={**os.environ,'PYTHONPATH':str(ROOT/'scripts')})
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


class MergedNativeOwnerRegressions(unittest.TestCase):
    def reference(self, owner, relative):
        payload = (ROOT / relative).read_bytes()
        value = json.loads(payload)
        return dict(owner=owner, id=value['id'], version=value['version'],
            native_kind=value['kind'], file=dict(path=relative,
            sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
            media_type='application/json'))

    def test_render_presets_reject_a_real_camera_manifest(self):
        reference = self.reference('camera3d', 'examples/camera3d/main-camera.json')
        self.assertEqual(verify_native_reference(reference, ROOT)['status'], 'valid-native-contract')
        project = example('project')
        project['render_presets'] = [reference]
        validator = Draft202012Validator(schemas()['editor3d.schema.json'])
        self.assertFalse(validator.is_valid(project))
        with self.assertRaises(RigError):
            validate_contract(project)

    def test_merged_owners_validate_real_retained_manifests(self):
        for owner, path in (
            ('scene3d', 'examples/scene3d-contracts/example-scene.json'),
            ('camera3d', 'examples/camera3d/main-camera.json'),
            ('lookdev', 'examples/lookdev-contracts/ceramic.json')):
            reference = self.reference(owner, path)
            with self.subTest(owner=owner):
                result = verify_native_reference(reference, ROOT)
                self.assertEqual(result['status'], 'valid-native-contract')
                self.assertFalse(result['transitive_resources_verified'])
                self.assertEqual(result['review_status'], 'unreviewed')
                for field, changed in (('id', 'different-id'), ('version', '99.0.0'),
                                       ('native_kind', 'different-kind')):
                    altered = deepcopy(reference); altered[field] = changed
                    with self.assertRaises(RigError):
                        verify_native_reference(altered, ROOT)

    def test_native_semantic_failures_are_rejected_after_rebinding_bytes(self):
        cases = (
            ('scene3d', 'examples/scene3d-contracts/example-scene.json',
             lambda value: value['nodes'][0]['transform'].update(rotation=[0, 0, 0, 2])),
            ('camera3d', 'examples/camera3d/main-camera.json',
             lambda value: value['transform'].update(rotation=[0, 0, 0, 2])),
            ('lookdev', 'examples/lookdev-contracts/ceramic.json',
             lambda value: value['surface'].update(roughness=-1)),
        )
        for owner, relative, mutate in cases:
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as directory:
                value = json.loads((ROOT / relative).read_bytes()); mutate(value)
                payload = json.dumps(value).encode(); root = Path(directory)
                (root / 'native.json').write_bytes(payload)
                reference = dict(owner=owner, id=value['id'], version=value['version'],
                    native_kind=value['kind'], file=dict(path='native.json',
                    sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                    media_type='application/json'))
                with self.assertRaises(RigError):
                    verify_native_reference(reference, root)


class EditorSelectionTests(unittest.TestCase):
    def state(self):
        project, scenes, nodes, _, _ = EditorContractTests().bundle()
        session = example('session')
        return project, scenes, nodes, session

    def node(self, ident, parent=None, order=0, *, selectable=True, locked=False,
             collections=()):
        value = example('node')
        value.update(id=ident, native_node_id='native-' + ident, parent=parent,
            sibling_order=order, selectable=selectable, locked=locked,
            collections=list(collections))
        return value

    def apply(self, operation, ids=(), collection_id=None):
        project, scenes, nodes, session = self.state()
        nodes[:] = [self.node('root', order=0), self.node('left', 'root', 0,
            collections=['shared']), self.node('right', 'root', 1,
            collections=['shared']), self.node('locked', 'root', 2, locked=True),
            self.node('hidden', 'root', 3, selectable=False)]
        scenes[0]['collections'] = ['default', 'shared']
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        session['base_project_sha256'] = contract_hash(project)
        session['selection'] = ['left']
        result = editor3d_selection.select(project, scenes, nodes, session,
            operation, node_ids=ids, collection_id=collection_id)
        return result, session

    def test_replace_add_toggle_clear_and_repeated_clicks_are_deterministic(self):
        result, original = self.apply('replace', ['right', 'left'])
        self.assertEqual(result['selection'], ['left', 'right'])
        self.assertEqual(original['selection'], ['left'])
        result, _ = self.apply('add', ['right', 'left'])
        self.assertEqual(result['selection'], ['left', 'right'])
        result, _ = self.apply('toggle', ['left'])
        self.assertEqual(result['selection'], [])
        result, _ = self.apply('toggle', ['right'])
        self.assertEqual(result['selection'], ['left', 'right'])
        project, scenes, nodes, _session = self.state()
        nodes[:] = [self.node('root', order=0), self.node('left', 'root', 0,
            collections=['shared']), self.node('right', 'root', 1,
            collections=['shared']), self.node('locked', 'root', 2, locked=True),
            self.node('hidden', 'root', 3, selectable=False)]
        scenes[0]['collections'] = ['default', 'shared']
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        result = editor3d_selection.select(project, scenes, nodes, result,
            'toggle', node_ids=['right'])
        self.assertEqual(result['selection'], ['left'])
        result, _ = self.apply('clear')
        self.assertEqual(result['selection'], [])

    def test_collection_selects_all_selectable_members_across_shared_collection(self):
        result, _ = self.apply('collection', collection_id='shared')
        self.assertEqual(result['selection'], ['left', 'right'])

    def test_add_and_toggle_preserve_existing_nonselectable_selection(self):
        project, scenes, nodes, session = self.state()
        nodes[:] = [self.node('root'), self.node('left', 'root', 0),
                    self.node('hidden', 'root', 1, selectable=False)]
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        session['base_project_sha256'] = contract_hash(project)
        session['selection'] = ['hidden']
        added = editor3d_selection.select(project, scenes, nodes, session,
            'add', node_ids=['left'])
        self.assertEqual(added['selection'], ['left', 'hidden'])
        toggled = editor3d_selection.select(project, scenes, nodes, session,
            'toggle', node_ids=['left'])
        self.assertEqual(toggled['selection'], ['left', 'hidden'])

    def test_locked_nodes_remain_selectable_and_nonselectable_nodes_do_not(self):
        result, _ = self.apply('replace', ['locked'])
        self.assertEqual(result['selection'], ['locked'])
        with self.assertRaises(RigError):
            self.apply('replace', ['hidden'])

    def test_foreign_ids_reject_atomically_and_empty_scene_clears(self):
        project, scenes, nodes, session = self.state()
        session['selection'] = []
        original = deepcopy(session)
        with self.assertRaises(RigError):
            editor3d_selection.select(project, scenes, nodes, session,
                'add', node_ids=['node', 'foreign'])
        self.assertEqual(session, original)
        scenes[0]['nodes'] = []
        nodes.clear()
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        session['base_project_sha256'] = contract_hash(project)
        self.assertEqual(editor3d_selection.select(project, scenes, nodes, session,
            'clear')['selection'], [])
        self.assertIsNone(editor3d_selection.hierarchy_neighbor(
            project, scenes, nodes, session, 'next'))

    def test_stale_session_and_scene_switch_are_checked(self):
        project, scenes, nodes, session = self.state()
        stale = deepcopy(session); stale['base_revision'] += 1
        with self.assertRaises(RigError):
            editor3d_selection.select(project, scenes, nodes, stale, 'clear')
        second = deepcopy(scenes[0]); second['id'] = 'second-scene'
        scenes.append(second)
        foreign = self.node('other-scene'); foreign['scene_id'] = 'second-scene'
        nodes.append(foreign)
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        session['base_project_sha256'] = contract_hash(project)
        with self.assertRaises(RigError):
            editor3d_selection.select(project, scenes, nodes, session,
                'replace', node_ids=['other-scene'])

    def test_hierarchy_next_previous_uses_sibling_order_and_stable_ids(self):
        project, scenes, nodes, session = self.state()
        nodes[:] = [self.node('root'), self.node('z-child', 'root', 1),
                    self.node('a-child', 'root', 1)]
        project, scenes, nodes, _, _ = rehash_bundle(project, scenes, nodes, [], [])
        session['base_project_sha256'] = contract_hash(project)
        session['selection'] = ['a-child']
        self.assertEqual(editor3d_selection.hierarchy_neighbor(
            project, scenes, nodes, session, 'next'), 'z-child')
        session['selection'] = ['z-child']
        self.assertEqual(editor3d_selection.hierarchy_neighbor(
            project, scenes, nodes, session, 'previous'), 'a-child')
