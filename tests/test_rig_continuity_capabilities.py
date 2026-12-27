"""Offline continuity capability and fallback contracts."""
import copy
from datetime import datetime, timezone, timedelta
import hashlib
import http.client
import json
import os
import socket
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from continuity_capabilities import Admission, CapabilityRefusal, Policy, ReferencePass, MATRIX, schemas, validate, discover
from continuity_capability_owners import RigOwner, ImageMastersOwner, pointer
from continuity_contracts import VERSION, canonical_bytes, digest, verify_references
from rig_errors import RigError
from rig_http import RigServer, RigHandler

REPO = Path(__file__).resolve().parents[1]


def probe_failure(returncode, stderr):
    """Describe a failed probe without copying arbitrary child output."""
    last = stderr.strip().rpartition('\n')[2]
    match = re.match(r'^([A-Za-z][A-Za-z0-9_]*)(?::|$)', last)
    known = {'AssertionError', 'ImportError', 'ModuleNotFoundError', 'OSError',
             'RuntimeError', 'SyntaxError', 'TypeError', 'ValueError', 'RigError'}
    error = match.group(1) if match and match.group(1) in known else 'Probe failed'
    return f'{error} (exit status {returncode})'


class CapabilityTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/'evidence').mkdir()
        (self.root/'project.json').write_bytes(b'{"fixture":true}\n')
        self.project = pointer(self.root, self.root/'project.json', kind='project-revision')
        self.hold_measured_peak()

    def hold_measured_peak(self):
        # A process peak never goes down, so the files that ran before this one would decide these tests.
        # The real peak is measured in continuity_memory_probe.py, which has a process of its own.
        peak = patch('continuity_capabilities._peak_memory_bytes', lambda: 64*1024*1024)
        peak.start()
        self.addCleanup(peak.stop)

    def tearDown(self): self.temp.cleanup()

    def request(self, *caps):
        return dict(schema_version=VERSION, kind='continuity-capability-request', request_id='fixture-request',
            project_revision=self.project, checks=[dict(id='check-'+str(i), capability=cap, schema_version=VERSION,
                inputs=[], input_types=[], output_types=[], resources=dict(memory_bytes=256*1024*1024,
                disk_bytes=8*1024*1024, cpu_seconds=30, gpu_bytes=0, concurrency=1), required_fields=[],
                allow_fallback=True, gpu_required=False, needs_visual_approval=False) for i,cap in enumerate(caps)])

    def rig(self, cap):
        if not (self.root/'rig').exists(): shutil.copytree(REPO/'examples/rig-3d/robotic', self.root/'rig')
        return RigOwner(self.root, 'rig/rig.json', 'evidence', cap)

    def engine(self, *owners, **policy):
        return Admission(self.root, policy=Policy(allowed_owners=frozenset(['hatch-rig','hatch-image-masters']),
            asset_rights=True, max_cpu_seconds=4096, max_disk_bytes=2**32, **policy), owners=owners)

    def bound(self, cap):
        owner = self.rig(cap); request = self.request(cap)
        request['checks'][0].update(inputs=[owner.bound], input_types=['hatch-3d-rig'], output_types=['native-inspection'])
        return owner, request

    def test_loopback_discovery_and_owner_admission(self):
        owner, request = self.bound('geometry-inspection')
        with RigServer(self.root, self.root) as unconfigured:
            self.assertIsNone(unconfigured.continuity)
        with RigServer(self.root, self.root, continuity=self.engine(owner)) as server:
            thread = threading.Thread(target=server.serve_forever,
                                      kwargs={'poll_interval': 0.01}, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            headers = {'Authorization': 'Bearer ' + server.token,
                       'Origin': f'http://127.0.0.1:{server.server_port}'}
            capabilities = '/v1/continuity/capabilities'
            try:
                for supplied, status, error in (
                        ({}, 401, 'RIG_API_AUTH'),
                        ({**headers, 'Origin': 'http://untrusted.invalid'}, 403, 'RIG_API_ORIGIN')):
                    with self.subTest(error=error):
                        connection.request('GET', capabilities, headers=supplied)
                        response = connection.getresponse()
                        self.assertEqual(json.loads(response.read())['error']['code'], error)
                        self.assertEqual(response.status, status)

                connection.request('GET', capabilities, headers=headers)
                response = connection.getresponse()
                discovery = json.loads(response.read())
                self.assertEqual(response.status, 200, discovery)
                self.assertEqual(discovery['kind'], 'continuity-capability-discovery')
                self.assertEqual(len(discovery['capabilities']), len(MATRIX))
                self.assertTrue(all(row['status'] == 'untested' for row in discovery['capabilities']))

                headers['Content-Type'] = 'application/json'
                connection.request('POST', '/v1/continuity/admit', json.dumps(request), headers)
                response = connection.getresponse()
                result = json.loads(response.read())
                self.assertEqual(response.status, 200, result)
                self.assertEqual(result['integrity'], 'verified')
                self.assertEqual(result['outcome'], 'partial')
                self.assertGreater(result['checks'][0]['measurements']['geometry']['vertices'], 0)
                self.assertFalse(result['visual_approval'])

                server.continuity = None
                connection.request('GET', capabilities, headers=headers)
                response = connection.getresponse()
                self.assertEqual(json.loads(response.read())['error']['code'], 'RIG_API_CONTINUITY_UNAVAILABLE')
                self.assertEqual(response.status, 400)
            finally:
                connection.close()
                server.shutdown()
                thread.join(timeout=2)

    def test_malformed_absolute_target_returns_json_400(self):
        with RigServer(self.root, self.root) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                with socket.create_connection(('127.0.0.1', server.server_port), timeout=10) as sock:
                    sock.sendall((f'GET http://[invalid/v1/continuity/admit HTTP/1.0\r\n'
                                  f'Authorization: Bearer {server.token}\r\n\r\n').encode())
                    response = http.client.HTTPResponse(sock)
                    response.begin()
                    self.assertEqual(response.status, 400)
                    self.assertEqual(json.loads(response.read())['error']['code'], 'RIG_API_INPUT')
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_malformed_http_admission_bodies_return_fixed_json_diagnostics(self):
        admission = self.engine()
        with patch.object(admission, 'run', wraps=admission.run) as run, RigServer(
                self.root, self.root, continuity=admission) as server:
            thread = threading.Thread(target=server.serve_forever,
                                      kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=10)
            headers = {'Authorization': 'Bearer ' + server.token, 'Content-Type': 'application/json'}
            try:
                for body, code in (
                        (b'{"\\ud800": 1, "\\ud800": 2}', 'RIG_JSON_DUPLICATE'),
                        (b'{"untrusted-key": 1, "untrusted-key": 2}', 'RIG_JSON_DUPLICATE'),
                        (b'{', 'RIG_JSON'),
                        (b'[]', 'RIG_API_BODY')):
                    with self.subTest(body=body):
                        connection.request('POST', '/v1/continuity/admit', body, headers)
                        response = connection.getresponse()
                        result = json.loads(response.read())
                        self.assertEqual(response.status, 400, result)
                        self.assertEqual(response.getheader('Content-Type'), 'application/json')
                        self.assertEqual(result['error']['code'], code)
                        self.assertEqual(result['error']['message'], 'Invalid continuity admission request.')
                run.assert_not_called()
            finally:
                connection.close()
                server.shutdown()
                thread.join(timeout=2)

    def test_http_admission_uses_measured_utf8_report_bytes(self):
        owner, request = self.bound('geometry-inspection')
        request['checks'] = [dict(copy.deepcopy(request['checks'][0]), id=f'check-{i}') for i in range(4)]
        execute = owner.execute
        def large_result(check):
            result = execute(check)
            result['measurements']['unicode'] = 'é' * (350 * 1024)
            return result
        with patch.object(owner, 'execute', side_effect=large_result), RigServer(
                self.root, self.root, continuity=self.engine(owner)) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=30)
                connection.request('POST', '/v1/continuity/admit', json.dumps(request),
                    {'Authorization': 'Bearer ' + server.token, 'Content-Type': 'application/json'})
                response = connection.getresponse()
                data = response.read()
                result = json.loads(data)
                self.assertEqual(response.status, 200, result)
                self.assertEqual(result['outcome'], 'partial')
                self.assertTrue(all(c['measurements']['unicode'] == 'é' * (350 * 1024) for c in result['checks']))
                self.assertEqual(data, canonical_bytes(result))
                self.assertEqual(int(response.getheader('Content-Length')), len(data))
                self.assertLess(len(data), 4 * 1024 * 1024)
                self.assertTrue(all(len(canonical_bytes(c)) < 1024 * 1024 for c in result['checks']))
                connection.close()
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_reference_reparse_components_refused_including_cached_checks(self):
        root = self.root.resolve()
        folder = root / 'folder'
        folder.mkdir()
        item = folder / 'item.json'
        item.write_text('{}')
        ref = pointer(root, item)
        cached = ReferencePass(root)
        cached.verify([ref])
        original = Path.lstat
        def reparse(path):
            info = original(path)
            if path == folder:
                return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
            return info
        with patch.object(Path, 'lstat', reparse):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                verify_references(root, {'refs': [ref]})
            with self.assertRaisesRegex(CapabilityRefusal, 'CONTINUITY_PATH'):
                cached.verify([ref])

    @unittest.skipUnless(os.name == 'nt', 'native Windows junction required')
    def test_native_junction_refused_for_references_and_cached_checks(self):
        with tempfile.TemporaryDirectory() as outside:
            folder = self.root / 'folder'
            folder.mkdir()
            item = folder / 'item.json'
            item.write_text('{}')
            ref = pointer(self.root, item)
            cached = ReferencePass(self.root)
            cached.verify([ref])
            shutil.copy2(item, Path(outside) / item.name)
            item.unlink()
            folder.rmdir()
            subprocess.run(['cmd', '/c', 'mklink', '/J', str(folder), outside], check=True, capture_output=True)
            try:
                with self.assertRaisesRegex(ValueError, 'reparse'):
                    verify_references(self.root, {'refs': [ref]})
                with self.assertRaisesRegex(CapabilityRefusal, 'CONTINUITY_PATH'):
                    cached.verify([ref])
            finally:
                folder.rmdir()

    def test_schema_stops_at_first_error_but_evidence_errors_take_priority(self):
        import jsonschema
        error = jsonschema.ValidationError('bad')
        def errors(*args):
            yield error
            self.fail('request validation continued after its first error')
        with patch.object(jsonschema, 'Draft202012Validator') as mocked:
            mocked.return_value.iter_errors.side_effect = errors
            with self.assertRaises(ValueError):
                validate(self.request('geometry-inspection'), 'request')
        result = dict(outcome='bad', evidence=['bad'], measurements={}, verified_fields=[], limitations=[])
        with self.assertRaises(CapabilityRefusal) as refusal:
            validate(result, 'execution-result')
        self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_EVIDENCE')
        evidence_error = jsonschema.ValidationError('bad evidence', path=['evidence', 0])
        with patch.object(jsonschema, 'Draft202012Validator') as mocked:
            mocked.return_value.iter_errors.return_value = iter([error, evidence_error])
            with self.assertRaises(CapabilityRefusal) as refusal:
                validate(result, 'execution-result')
        self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_EVIDENCE')

    def test_http_framing_recovery_root_and_host_errors(self):
        owner, request = self.bound('geometry-inspection')
        admission = self.engine(owner)
        with RigServer(self.root, self.root, continuity=admission) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 2)
            self.addCleanup(server.shutdown)
            def raw(headers, body=b'', shutdown=True):
                with socket.create_connection(('127.0.0.1', server.server_port), timeout=10) as sock:
                    sock.sendall((f'POST /v1/continuity/admit HTTP/1.0\r\nAuthorization: Bearer {server.token}\r\n'
                                  f'Content-Type: application/json\r\n{headers}\r\n').encode() + body)
                    if shutdown: sock.shutdown(socket.SHUT_WR)
                    response = bytearray()
                    while True:
                        part = sock.recv(65536)
                        if not part: break
                        response.extend(part)
                    head, data = bytes(response).split(b'\r\n\r\n', 1)
                    return int(head.split()[1]), json.loads(data)
            with patch.object(admission, 'run', wraps=admission.run) as run:
                for headers, body in (('Content-Length: 20\r\n', b'{}'),
                                      ('Content-Length: 2\r\nContent-Length: 2\r\n', b'{}'),
                                      ('Content-Length: 2\r\nTransfer-Encoding: chunked\r\n', b'{}'),
                                      ('Content-Length: 2\r\nContent-Encoding: gzip\r\n', b'{}'),
                                      ('Content-Length: 262145\r\n', b'')):
                    with self.subTest(headers=headers):
                        self.assertEqual(raw(headers, body)[0], 400)
                run.assert_not_called()
            invalid = copy.deepcopy(request)
            invalid['checks'][0]['inputs'] = [42] * 10000
            payload = json.dumps(invalid).encode()
            self.assertLess(len(payload), 256*1024)
            self.assertEqual(raw(f'Content-Length: {len(payload)}\r\n', payload)[0], 400)
            payload = json.dumps(request).encode()
            status, result = raw(f'Content-Length: {len(payload)}\r\n', payload)
            self.assertEqual(status, 200, result)
            self.assertEqual(result['outcome'], 'partial')
            with patch.object(Path, 'is_dir', side_effect=PermissionError(str(self.root))):
                status, result = raw(f'Content-Length: {len(payload)}\r\n', payload)
            self.assertEqual(status, 500)
            self.assertEqual(result['error']['code'], 'RIG_API_HOST')
            self.assertNotIn(str(self.root), json.dumps(result))
            with patch.object(admission, 'run', side_effect=ValueError(str(self.root))):
                status, result = raw(f'Content-Length: {len(payload)}\r\n', payload)
            self.assertEqual(status, 500)
            self.assertNotIn(str(self.root), json.dumps(result))

    def test_http_rechecks_root_after_upload(self):
        project = self.root / 'project'
        project.mkdir()
        admission = Admission(project, policy=Policy())
        started = threading.Event()
        original_body = RigHandler._body
        def wait_for_body(handler, *args, **kwargs):
            started.set()
            return original_body(handler, *args, **kwargs)
        with patch.object(RigHandler, '_body', wait_for_body), RigServer(self.root, self.root, continuity=admission) as server:
            thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
            thread.start()
            try:
                with socket.create_connection(('127.0.0.1', server.server_port), timeout=10) as sock:
                    sock.sendall((f'POST /v1/continuity/admit HTTP/1.0\r\nAuthorization: Bearer {server.token}\r\n'
                                  'Content-Type: application/json\r\nContent-Length: 2\r\n\r\n').encode())
                    # Synchronize with the blocking body read before replacing the root.
                    self.assertTrue(started.wait(5))
                    with patch.object(admission, 'run', wraps=admission.run) as run:
                        moved = self.root / 'moved'
                        project.rename(moved)
                        try:
                            project.symlink_to(moved, target_is_directory=True)
                        except (OSError, NotImplementedError):
                            self.skipTest('directory symlinks unavailable')
                        sock.sendall(b'{}')
                        sock.shutdown(socket.SHUT_WR)
                        response = bytearray()
                        while True:
                            part = sock.recv(65536)
                            if not part: break
                            response.extend(part)
                        self.assertIn(b'RIG_API_CONTINUITY_ROOT', response)
                        run.assert_not_called()
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_discovery_is_not_execution_or_approval(self):
        result = discover()
        self.assertEqual(len(result['capabilities']), 13)
        self.assertTrue(all(v['status']=='untested' for v in result['capabilities']))
        result = self.engine().run(self.request(*MATRIX))
        self.assertEqual(result['outcome'],'blocked_missing_capability')
        self.assertFalse(result['visual_approval'])
        self.assertEqual(len(result['checks']),13)

    def test_actual_rig_geometry_probe_and_source_preservation(self):
        owner, request = self.bound('geometry-inspection')
        before={p.relative_to(self.root/'rig').as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (self.root/'rig').rglob('*') if p.is_file()}
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'partial')
        self.assertIn('source-hierarchy',result['checks'][0]['missing_fields'])
        report=result['checks'][0]['measurements']['geometry']
        self.assertGreater(report['vertices'],0)
        self.assertGreater(report['triangles'],0)
        after={p.relative_to(self.root/'rig').as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (self.root/'rig').rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_actual_pose_bind_and_skin_data(self):
        for cap in ('scene-animation-evaluation','rig-compatibility'):
            owner, request=self.bound(cap)
            result=self.engine(owner).run(request)
            self.assertEqual(result['outcome'],'partial',result)
            m=result['checks'][0]['measurements']
            self.assertTrue(m['world_matrices']);self.assertTrue(m['deformation']);self.assertTrue(m['skin_bindings'])

    def test_actual_cpu_reference_does_not_grant_visual_approval(self):
        owner, request=self.bound('visual-reference')
        request['checks'][0]['needs_visual_approval']=True
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'needs_visual_review')
        self.assertIn('visual-approval',result['checks'][0]['missing_fields'])
        from PIL import Image
        image=next(x for x in result['checks'][0]['evidence'] if x['path'].endswith('.png'))
        with Image.open(self.root/image['path']) as pic:
            self.assertEqual(pic.size,(64,64));self.assertGreater(len(set(pic.getdata())),10)
        self.assertFalse(result['visual_approval'])

    def test_gpu_required_cannot_fallback_to_cpu(self):
        owner, request=self.bound('gpu-rendering');request['checks'][0]['gpu_required']=True
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'failed');self.assertIn('gpu-required',result['checks'][0]['unsatisfied_gates'])

    def test_gpu_cpu_fallback_is_actual_cpu(self):
        owner, request=self.bound('gpu-rendering')
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'supported_fallback')
        self.assertEqual(result['checks'][0]['measurements']['device'],'cpu')

    def test_cpu_renderer_fallback_requires_cpu_device(self):
        owner, request = self.bound('gpu-rendering')
        execute = owner.execute
        for device in ('gpu', None):
            def execute_with_device(check):
                result = execute(check)
                result['measurements']['device'] = device
                return result

            with self.subTest(device=device), patch.object(owner, 'execute', side_effect=execute_with_device):
                result = self.engine(owner).run(request)
                self.assertEqual(result['outcome'], 'failed')
                self.assertEqual(result['checks'][0]['unsatisfied_gates'], ['execution'])
                self.assertTrue(result['checks'][0]['error'].startswith('CONTINUITY_CAPABILITY_DEVICE:'))

    def test_missing_backend_does_not_suppress_independent_geometry(self):
        owner, request=self.bound('geometry-inspection')
        request['checks']+=self.request('blender-native-inspection','physics-continuation','graphical-editor')['checks']
        for i,c in enumerate(request['checks']):c['id']='check-'+str(i)
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'partial')
        self.assertEqual(result['checks'][0]['outcome'],'partial')
        self.assertTrue(all(x['outcome']=='blocked_missing_capability' for x in result['checks'][1:]))

    def test_missing_encoder_preserves_actual_masters_not_fake_video(self):
        from PIL import Image
        Image.new('RGB',(8,8),'red').save(self.root/'one.png')
        before=(self.root/'one.png').read_bytes()
        owner=ImageMastersOwner(self.root,['one.png'],'evidence')
        request=self.request('video-encoding');request['checks'][0].update(inputs=owner.images,
            input_types=['image-master'],output_types=['verified-image-masters'],required_fields=['silent-video-export'])
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'partial')
        self.assertIn('silent-video-export',result['checks'][0]['missing_fields'])
        self.assertFalse(result['checks'][0]['measurements']['video_exported'])
        self.assertEqual((self.root/'one.png').read_bytes(),before)
        self.assertFalse(list(self.root.glob('*.mp4')))

    def test_superseded_project_revision_fails_integrity(self):
        request = self.request('historical-media', 'visual-reference')
        (self.root / 'project.json').write_bytes(b'{"fixture":true,"revision":2}\n')
        result = self.engine().run(request)
        self.assertEqual(result['outcome'], 'failed')
        self.assertEqual(result['integrity'], 'failed')
        self.assertEqual([item['unsatisfied_gates'] for item in result['checks']],
                         [['integrity'], ['integrity']])

    def test_cancellation_remains_explicit(self):
        result=self.engine().run(self.request('physics-continuation'),canceled=lambda:True)
        self.assertEqual(result['outcome'],'canceled')

    def test_late_cancellation_preserves_asserted_failures_and_aggregate(self):
        owner, request = self.image_owner_and_request()
        request['checks'][0]['resources']['cpu_seconds'] = 1
        request['checks'].append(self.request('physics-continuation')['checks'][0])
        request['checks'][1]['id'] = 'check-1'

        for owner_outcome, wall, cpu, expected, gate in (
            ('partial', 2, 0, 'failed', 'resource-cpu_seconds'),
            ('partial', 0, 2, 'failed', 'resource-cpu_seconds'),
            ('failed', 0, 0, 'failed', None),
            ('partial', 0, 0, 'canceled', 'cancellation'),
        ):
            finished = False

            def execute(check):
                nonlocal finished
                finished = True
                return dict(outcome=owner_outcome, evidence=[], measurements={},
                            verified_fields=[], limitations=['Fixture owner result'])

            timers = SimpleNamespace(monotonic=lambda: wall if finished else 0,
                                     process_time=lambda: cpu if finished else 0)
            with self.subTest(owner_outcome=owner_outcome, wall=wall, cpu=cpu), patch.object(
                owner, 'execute', side_effect=execute,
            ), patch('continuity_capabilities.time', timers):
                result = self.engine(owner).run(request, canceled=lambda: finished)
                first, second = result['checks']
                self.assertTrue(finished)
                self.assertEqual(result['outcome'], expected)
                self.assertEqual(first['outcome'], expected)
                self.assertEqual(first['unsatisfied_gates'], [gate] if gate else [])
                self.assertIn('Fixture owner result', first['limitations'])
                self.assertEqual(second['outcome'], 'canceled')
                self.assertEqual(second['unsatisfied_gates'], ['cancellation'])
                if gate == 'resource-cpu_seconds':
                    self.assertTrue(first['error'].startswith('CONTINUITY_CAPABILITY_LIMIT:'))
                    measured = first['measurements']['admission_resources']
                    self.assertEqual((measured['wall_seconds'], measured['process_cpu_seconds']), (wall, cpu))

    def test_fallback_disallowed_blocks(self):
        owner, request=self.bound('geometry-inspection');request['checks'][0]['allow_fallback']=False
        self.assertEqual(self.engine(owner).run(request)['outcome'],'blocked_missing_capability')

    def test_permissions_and_resource_policy_not_request_authority(self):
        owner, request=self.bound('geometry-inspection')
        for policy,gate in ((Policy(),'permission'),(Policy(asset_rights=True,allowed_owners=frozenset(['hatch-rig']),
                max_memory_bytes=1),'resource-memory_bytes')):
            result=Admission(self.root,policy=policy,owners=[owner]).run(request)
            self.assertEqual(result['outcome'],'failed');self.assertIn(gate,result['checks'][0]['unsatisfied_gates'])

    def test_schema_or_type_mismatch_never_admitted(self):
        owner, request=self.bound('geometry-inspection')
        for k,v in (('schema_version','99.0.0'),('input_types',['painted-2d-image']),('output_types',['approved-artwork'])):
            altered=copy.deepcopy(request);altered['checks'][0][k]=v
            self.assertEqual(self.engine(owner).run(altered)['outcome'],'blocked_missing_capability')

    def test_expired_probe_is_not_current_capability(self):
        owner, request=self.bound('geometry-inspection')
        future=datetime.now(timezone.utc)+timedelta(days=1)
        self.assertEqual(self.engine(owner).run(request,now=future)['outcome'],'blocked_missing_capability')

    def test_integer_float_parity_copy_and_boundaries(self):
        request=self.request('geometry-inspection');original=copy.deepcopy(request)
        for k in request['checks'][0]['resources']:request['checks'][0]['resources'][k]=float(request['checks'][0]['resources'][k])
        normalized=validate(request,'request')
        self.assertTrue(all(type(v) is int for v in normalized['checks'][0]['resources'].values()))
        self.assertTrue(all(type(v) is float for v in request['checks'][0]['resources'].values()))
        for invalid in (True,.25,float('inf'),float('nan'),2**54,-1):
            altered=copy.deepcopy(original);altered['checks'][0]['resources']['concurrency']=invalid
            with self.assertRaises((ValueError,RigError)):validate(altered,'request')

    def test_schemas_match_runtime(self):
        from jsonschema import Draft202012Validator
        value=self.request(*MATRIX)
        Draft202012Validator(schemas()['request']).validate(value)
        self.assertEqual(validate(value,'request'),value)
        result=self.engine().run(value)
        Draft202012Validator(schemas()['result']).validate(result)
        self.assertEqual(result['report_sha256'],digest({k:v for k,v in result.items() if k!='report_sha256'}))

    def test_schema_files_are_current(self):
        for kind,schema in schemas().items():
            actual=json.loads((REPO/'profiles'/('continuity-capability-'+kind+'.schema.json')).read_text())
            self.assertEqual(schema,actual)

    def test_actual_owner_disk_budget_cannot_be_waived(self):
        owner, request=self.bound('visual-reference')
        request['checks'][0]['resources']['disk_bytes']=1
        before=set((self.root/'evidence').iterdir())
        result=self.engine(owner).run(request)
        self.assertEqual(result['outcome'],'failed')
        self.assertIn('disk reservation',result['checks'][0]['error'])
        self.assertEqual(before,set((self.root/'evidence').iterdir()))

    def test_measured_peak_admits_native_work_and_refuses_waste(self):
        # On Linux a child starts with the peak of the process that started it. The first process here is
        # as large as a full test run, and the second one is small, so the probe starts clean.
        relay = 'import subprocess, sys; raise SystemExit(subprocess.call(sys.argv[1:]))'
        python = [sys.executable, '-I', '-S', '-c']
        child = subprocess.run([*python, "b'x' * (300*1024*1024); " + relay, *python, relay,
                                sys.executable, str(REPO/'tests/continuity_memory_probe.py')],
                               capture_output=True, text=True, check=False)
        self.assertEqual(child.returncode, 0, probe_failure(child.returncode, child.stderr))
        report = json.loads(child.stdout)
        reservation = 256*1024*1024
        self.assertEqual([(row['capability'], row['outcome'], row['error']) for row in report['native']],
            [('geometry-inspection', 'partial', None), ('scene-animation-evaluation', 'partial', None),
             ('rig-compatibility', 'partial', None), ('visual-reference', 'supported_fallback', None),
             ('gpu-rendering', 'supported_fallback', None), ('video-encoding', 'partial', None)])
        for row in report['native']:
            self.assertGreater(row['peak'], 0)
            self.assertLessEqual(row['peak'], reservation)
        self.assertEqual([row['outcome'] for row in report['repeated']], ['failed', 'partial', 'partial'] * 20)
        self.assertTrue(all(row['gates'] == ['integrity'] for row in report['repeated'][::3]))
        for row in report['repeated']:
            if row['outcome'] != 'failed':
                self.assertGreater(row['peak'], 0)
                self.assertLessEqual(row['peak'], reservation)
        during, after = report['waste_during_work'], report['work_after_waste']
        self.assertEqual((during['outcome'], during['gates'], during['executed']),
                         ('failed', ['resource-memory_bytes'], True))
        self.assertGreater(during['peak'], reservation)
        self.assertEqual((after['outcome'], after['gates'], after['executed']),
                         ('failed', ['resource-memory_bytes'], False))
        self.assertRegex(after['error'], r'process peak memory \d+ bytes exceeds reservation 268435456 bytes')
        self.assertTrue(report['other_tests_unaffected'])

    def test_probe_failure_does_not_expose_child_output(self):
        for stderr, expected in [
            ('/private/python: cannot open file /private/probe', 'Probe failed'),
            ('C:\\private\\python.exe: cannot open file', 'Probe failed'),
            ('Traceback\nValueError: /private/file', 'ValueError'),
            ('RigError: details\n/private/file', 'Probe failed'),
            ('SyntaxError: /private/file', 'SyntaxError'),
            ('', 'Probe failed'),
        ]:
            with self.subTest(stderr=stderr):
                self.assertEqual(probe_failure(2, stderr), f'{expected} (exit status 2)')

    def test_visual_comparison_cannot_clear_visual_gate_by_omission(self):
        request=self.request('visual-comparison')
        result=self.engine().run(request)
        self.assertIn('visual-approval',result['checks'][0]['missing_fields'])

    def test_used_snapshot_and_trusted_policy_are_retained(self):
        owner,request=self.bound('geometry-inspection')
        result=self.engine(owner).run(request)
        record=result['checks'][0]
        self.assertEqual(digest(record['snapshot']),record['snapshot_sha256'])
        self.assertEqual(record['snapshot']['expires_at'],owner.snapshot()['expires_at'])
        self.assertEqual(result['host_policy']['allowed_owners'],['hatch-image-masters','hatch-rig'])

    def test_imports_do_not_import_optional_engines(self):
        # Import at module scope is stdlib + shared JSON safety only. Static
        # AST validates this boundary without spawning while native slot held.
        import ast
        for name in ('continuity_capabilities.py','continuity_capability_owners.py'):
            tree=ast.parse((REPO/'scripts'/name).read_text())
            top=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
            imports=[n.module if isinstance(n,ast.ImportFrom) else a.name for n in top
                     for a in (n.names if isinstance(n,ast.Import) else [None])]
            self.assertFalse(any(x in ('numpy','PIL','rig_models','rig_api') for x in imports))


    def test_native_load_uses_bound_manifest_digest_under_owner_lock(self):
        from contextlib import contextmanager
        from rig_errors import job_lock
        from rig_models import load_rig

        owner, request = self.bound('geometry-inspection')
        lock_held = False

        @contextmanager
        def track_lock(root):
            nonlocal lock_held
            with job_lock(root):
                lock_held = True
                try:
                    yield
                finally:
                    lock_held = False

        def assert_bound_load(root, *, limits, expected_manifest_sha256):
            self.assertTrue(lock_held)
            self.assertEqual(root, self.root / 'rig')
            self.assertEqual(expected_manifest_sha256, owner.bound['sha256'])
            return load_rig(root, limits=limits, expected_manifest_sha256=expected_manifest_sha256)

        with patch('rig_errors.job_lock', side_effect=track_lock), patch(
            'rig_models.load_rig', side_effect=assert_bound_load,
        ) as native_load:
            result = self.engine(owner).run(request)
        self.assertEqual(result['outcome'], 'partial', result)
        self.assertEqual(native_load.call_count, 2)


    def image_owner_and_request(self):
        from PIL import Image

        Image.new('RGB', (8, 8), 'red').save(self.root / 'master.png')
        owner = ImageMastersOwner(self.root, ['master.png'], 'evidence')
        request = self.request('video-encoding')
        request['checks'][0].update(inputs=owner.images, input_types=['image-master'],
                                    output_types=['verified-image-masters'])
        return owner, request

    def test_exposed_owner_bindings_are_read_only_copies(self):
        from PIL import Image

        rig, rig_request = self.bound('geometry-inspection')
        baseline = rig.bound
        alternate = self.root / 'other-rig.json'
        shutil.copyfile(self.root / rig.rig_path, alternate)
        rig_request['checks'][0]['inputs'][0].update(pointer(self.root, alternate, kind='hatch-3d-rig'))
        self.assertEqual(rig.bound, baseline)
        self.assertEqual(self.engine(rig).run(rig_request)['checks'][0]['unsatisfied_gates'],
                         ['canonical-reference'])
        for field in ('bound', 'root', 'rig_path', 'capability'):
            with self.subTest(field=field), self.assertRaises(AttributeError):
                setattr(rig, field, 'replacement')
        images, request = self.image_owner_and_request()
        alternate = self.root / 'other-master.png'
        Image.new('RGB', (8, 8), 'blue').save(alternate)
        request['checks'][0]['inputs'][0].update(pointer(self.root, alternate, kind='image-master'))
        self.assertNotEqual(images.images, request['checks'][0]['inputs'])
        self.assertEqual(self.engine(images).run(request)['checks'][0]['unsatisfied_gates'],
                         ['canonical-reference'])
        exposed = images.images
        exposed.clear()
        self.assertEqual(len(images.images), 1)
        for field in ('images', 'root'):
            with self.subTest(field=field), self.assertRaises(AttributeError):
                setattr(images, field, 'replacement')

    def test_native_refusal_codes_keep_their_gates_with_redacted_messages(self):
        owner, request = self.bound('geometry-inspection')
        for code, gate, integrity in (
            ('RIG_BUSY', 'ownership', 'verified'),
            ('RIG_LIMIT_MEMORY', 'resource-memory_bytes', 'verified'),
            ('RIG_HASH', 'integrity', 'failed'),
            ('RIG_SOURCE_CHANGED', 'integrity', 'failed'),
            ('RIG_PAYLOAD_IO', 'integrity', 'failed'),
            ('RIG_PAYLOAD_TYPE', 'integrity', 'failed'),
            ('RIG_PAYLOAD_PATH', 'integrity', 'failed'),
            ('RIG_DIRECTORY_CLOSED', 'integrity', 'failed'),
            ('RIG_DIRECTORY_CHANGED', 'integrity', 'failed'),
            ('RIG_DIRECTORY_FD', 'integrity', 'failed'),
            ('RIG_DIRECTORY_PATH', 'integrity', 'failed'),
            ('RIG_DIRECTORY_UNAVAILABLE', 'integrity', 'failed'),
        ):
            with self.subTest(code=code), patch(
                'rig_models.load_rig', side_effect=RigError(code, f'Native input at {self.root}'),
            ):
                result = self.engine(owner).run(request)
                self.assertEqual(result['integrity'], integrity)
                self.assertEqual(result['checks'][0]['unsatisfied_gates'], [gate])
                self.assertTrue(result['checks'][0]['error'].startswith(code + ':'))
                self.assertNotIn(str(self.root), json.dumps(result))

    def test_native_input_io_failure_is_redacted_and_fails_integrity(self):
        owner, request = self.bound('geometry-inspection')
        error = PermissionError(f'Cannot read source at {self.root}')
        with patch('rig_models.load_rig', side_effect=error):
            result = self.engine(owner).run(request)
        row = result['checks'][0]
        self.assertEqual(result['integrity'], 'failed')
        self.assertEqual(row['unsatisfied_gates'], ['integrity'])
        self.assertTrue(row['error'].startswith('RIG_PAYLOAD_IO:'))
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_backend_payload_error_does_not_claim_native_dependency_drift(self):
        owner, request = self.bound('geometry-inspection')
        for error in (RigError('RIG_PAYLOAD_IO', f'Backend output at {self.root}'),
                      PermissionError(f'Cannot write output at {self.root}')):
            with self.subTest(error_type=type(error)), patch.object(owner, 'execute', side_effect=error):
                result = self.engine(owner).run(request)
                row = result['checks'][0]
                self.assertEqual(result['integrity'], 'verified')
                self.assertEqual(row['outcome'], 'failed')
                self.assertEqual(row['unsatisfied_gates'], ['execution'])
                self.assertTrue(row['error'].startswith('CONTINUITY_CAPABILITY_EXECUTION:'))
                self.assertNotIn(str(self.root), json.dumps(result))

    def test_missing_native_dependency_fails_report_integrity(self):
        owner, request = self.bound('geometry-inspection')
        (self.root / 'rig/source/demo-robotic-input.glb').unlink()
        result = self.engine(owner).run(request)
        self.assertEqual(result['integrity'], 'failed')
        self.assertEqual(result['checks'][0]['unsatisfied_gates'], ['integrity'])
        self.assertTrue(result['checks'][0]['error'].startswith('RIG_MISSING_ASSET:'))
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_unverified_execution_artifacts_fail_integrity(self):
        owner, request = self.image_owner_and_request()
        report_path = self.root / 'reported.json'
        report_path.write_text('{"frame": 1}')
        stale_pointer = pointer(self.root, report_path)
        report_path.write_text('{"frame": 2}')
        for evidence, code in (([stale_pointer], 'CONTINUITY_HASH'),
                               (['invalid pointer'], 'CONTINUITY_CAPABILITY_EVIDENCE')):
            with self.subTest(code=code), patch.object(owner, 'execute', return_value=dict(
                outcome='partial', evidence=evidence, measurements={},
                verified_fields=['image-masters'], limitations=[],
            )):
                result = self.engine(owner).run(request)
                self.assertEqual(result['integrity'], 'failed')
                self.assertEqual(result['checks'][0]['unsatisfied_gates'], ['integrity'])
                self.assertTrue(result['checks'][0]['error'].startswith(code + ':'))

    def test_partial_and_visual_review_require_evidence_for_verified_fields(self):
        owner, request = self.image_owner_and_request()
        request['checks'][0]['required_fields'] = ['image-masters']
        for outcome in ('partial', 'needs_visual_review'):
            for fields in ([], ['image-masters']):
                with self.subTest(outcome=outcome, fields=fields), patch.object(
                    owner, 'execute', return_value=dict(outcome=outcome, evidence=[],
                                                       measurements={}, verified_fields=fields, limitations=[]),
                ):
                    result = self.engine(owner).run(request)
                    row = result['checks'][0]
                    self.assertIn('image-masters', row['missing_fields'])
                    if fields:
                        self.assertEqual(result['outcome'], 'failed')
                        self.assertEqual(result['integrity'], 'failed')
                        self.assertEqual(row['unsatisfied_gates'], ['integrity'])
                        self.assertTrue(row['error'].startswith('CONTINUITY_CAPABILITY_EVIDENCE:'))
                    else:
                        self.assertEqual(result['outcome'], outcome)
                        self.assertEqual(result['integrity'], 'verified')

    def test_image_master_preflight_refuses_count_and_size_before_reading(self):
        first = self.root / 'small-master.png'
        first.write_bytes(b'placeholder')
        oversized = self.root / 'oversized-master.png'
        with oversized.open('wb') as stream:
            stream.truncate(8 * 1024 * 1024 + 1)

        with patch('continuity_capability_owners._read_regular_bytes') as read:
            for paths in ([first.name] * 129, [first.name, oversized.name]):
                with self.subTest(count=len(paths)), self.assertRaises(CapabilityRefusal) as refusal:
                    ImageMastersOwner(self.root, paths, 'evidence')
                self.assertEqual(refusal.exception.gate, 'resource-admission')
            read.assert_not_called()

    def test_aggregate_report_limit_includes_failure_rows(self):
        request = self.request('physics-continuation', 'graphical-editor', 'historical-media')
        self.engine().run(request)
        with patch('continuity_capabilities.MAX_REPORT_BYTES', 768):
            with self.assertRaises(CapabilityRefusal) as refusal:
                self.engine().run(request)
        self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_REPORT_LIMIT')

    def test_final_integrity_failure_cannot_make_a_check_exceed_its_cap(self):
        owner, request = self.image_owner_and_request()
        baseline = self.engine(owner).run(request)
        check_limit = len(canonical_bytes(baseline['checks'][0])) + 40
        late_failure = CapabilityRefusal(
            'CONTINUITY_HASH', 'integrity',
            'The exact reference verified before execution no longer matches the bound bytes during final verification',
        )
        with patch('continuity_capabilities.MAX_CHECK_BYTES', check_limit), patch(
            'continuity_capabilities.ReferencePass.final', side_effect=late_failure,
        ), self.assertRaises(CapabilityRefusal) as refusal:
            self.engine(owner).run(request)
        self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_REPORT_LIMIT')
        self.assertIn('one MiB check limit', refusal.exception.message)

    def test_cli_and_discovery_omit_private_paths(self):
        with patch('continuity_capabilities.shutil.which', return_value=str(self.root / 'private/tool')):
            result = discover()
        self.assertNotIn(str(self.root), json.dumps(result))
        self.assertIn('blender', [row['tool_name'] for row in result['capabilities']])
        command = [sys.executable, str(REPO / 'scripts/continuity_capabilities.py'),
                   'admit', '--root', str(self.root), '--request', str(self.root / 'missing.json')]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(json.loads(completed.stdout)['code'], 'CONTINUITY_REFERENCE_MISSING')
        self.assertNotIn(str(self.root), completed.stdout + completed.stderr)
