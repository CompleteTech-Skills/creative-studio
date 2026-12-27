"""Sidecars describe the actual exported GLB without changing the inputs."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest

from rig_test_helpers import fixture
from rig_gltf import export_gltf, read_gltf, GltfBuilder
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_jobs import save_rig
from rig_skinning import generate_skin_weights
from rig_validation import validate_rig


class GameSidecarTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root)
        for bone, role in zip(self.rig.skeleton['bones'], ('hips', 'spine', 'head')):
            bone['role'] = role
        self.rig.geometry.materials.append(deepcopy(self.rig.geometry.materials[0]))
        self.rig.geometry.materials[1]['name'] = 'Second material'
        mesh = deepcopy(self.rig.geometry.meshes[0])
        mesh.id = 'second'; mesh.material = 1
        self.rig.geometry.meshes.append(mesh)
        self.rig.weights = generate_skin_weights(self.rig.geometry, self.rig.skeleton)
        self.rig.clips['neutral']['root_motion'] = 'in-place'
        save_rig(self.rig, operation='game-sidecar-fixture')
        self.assertTrue(validate_rig(self.rig)['ok'])
        self.glb = self.root / 'character.glb'
        export_gltf(self.rig, self.glb)

    def test_targets_actual_indices_and_read_only(self):
        from export_game_3d import generate_sidecar
        before = {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file()}
        raw = self.glb.read_bytes()
        doc = read_gltf(self.glb).json
        for target in ('godot4', 'unity', 'unreal'):
            result = generate_sidecar(self.rig, self.glb, target)
            self.assertEqual(result, generate_sidecar(self.rig, self.glb, target))
            self.assertEqual(result['target'], target)
            self.assertEqual(result['source']['glb_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result['coordinates']['units'], 'meters')
            self.assertEqual({x['root_motion'] for x in result['clips']}, {'embedded', 'in-place'})
            for clip in result['clips']:
                self.assertEqual(doc['animations'][clip['animation']]['name'], clip['id'])
            for mapping in result['roles']:
                self.assertEqual(mapping['status'], 'mapped')
                for joint in mapping['joints']:
                    node = doc['nodes'][joint['node']]
                    self.assertEqual(node['extras']['hatchBone']['role'], mapping['role'])
                    for ref in joint['skins']:
                        self.assertEqual(doc['skins'][ref['skin']]['joints'][ref['joint']], joint['node'])
            self.assertEqual({slot['material'] for slot in result['material_slots']}, {0, 1})
            for slot in result['material_slots']:
                self.assertEqual(doc['meshes'][slot['mesh']]['primitives'][slot['primitive']]['material'], slot['material'])
                self.assertEqual(doc['nodes'][slot['node']]['mesh'], slot['mesh'])
        self.assertEqual(self.glb.read_bytes(), raw)
        self.assertEqual(before, {p: p.read_bytes() for p in self.rig.root.rglob('*') if p.is_file()})

    def test_missing_and_ambiguous_metadata_remains_explicit(self):
        from export_game_3d import generate_sidecar
        doc = read_gltf(self.glb)
        builder = GltfBuilder(); builder.json = doc.json; builder.binary = bytearray(doc.buffers[0])
        # Duplicate a tagged node and remove a different tag; retain provenance.
        builder.json['nodes'].append(deepcopy(builder.json['nodes'][0]))
        del builder.json['nodes'][1]['extras']['hatchBone']
        altered = self.root / 'ambiguous.glb'; builder.write(altered)
        result = generate_sidecar(self.rig, altered, 'unity')
        by_role = {r['role']: r for r in result['roles']}
        self.assertEqual(by_role['hips']['status'], 'ambiguous')
        self.assertEqual(by_role['spine']['status'], 'unresolved')
        self.assertEqual(by_role['spine']['joints'], [])

    def test_cli_determinism_and_input_protection(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'export_game_3d.py'
        output = self.root / 'sidecar.json'
        args = [sys.executable, str(script), '--run-dir', str(self.rig.root), '--glb', str(self.glb), '--target', 'godot4', '--output']
        original = self.glb.read_bytes()
        subprocess.run(args + [str(output)], check=True, capture_output=True)
        first = output.read_bytes(); json.loads(first)
        subprocess.run(args + [str(output)], check=True, capture_output=True)
        self.assertEqual(first, output.read_bytes())
        self.assertNotEqual(subprocess.run(args + [str(self.glb)], capture_output=True).returncode, 0)
        self.assertNotEqual(subprocess.run(args + [str(self.rig.root / 'rig.json')], capture_output=True).returncode, 0)
        self.assertEqual(original, self.glb.read_bytes())

    def test_large_glb_source_limit_can_be_raised(self):
        from export_game_3d import generate_sidecar
        captured = read_gltf(self.glb)
        doc = captured.json
        # Extend the native binary buffer with sparse zero-filled texture-sized data.
        binary_size = DEFAULT_LIMITS['source_bytes'] + 4
        doc['buffers'][0]['byteLength'] = binary_size
        chunk = json.dumps(doc, separators=(',', ':')).encode()
        chunk += b' ' * (-len(chunk) % 4)
        total = 12 + 8 + len(chunk) + 8 + binary_size
        with self.glb.open('wb') as out:
            out.write(struct.pack('<4sII', b'glTF', 2, total))
            out.write(struct.pack('<II', len(chunk), 0x4E4F534A) + chunk)
            out.write(struct.pack('<II', binary_size, 0x004E4942))
            out.write(captured.buffers[0])
            out.seek(total - 1)
            out.write(b'\0')
        with self.assertRaises(RigError) as default_error:
            generate_sidecar(self.rig, self.glb, 'unity')
        self.assertEqual(default_error.exception.report['code'], 'RIG_LIMIT_SOURCE')
        with self.assertRaises(RigError) as small_error:
            generate_sidecar(self.rig, self.glb, 'unity', source_bytes=total - 1)
        self.assertEqual(small_error.exception.report['code'], 'RIG_LIMIT_SOURCE')
        result = generate_sidecar(self.rig, self.glb, 'unity', source_bytes=total)
        digest = hashlib.sha256()
        with self.glb.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        self.assertEqual(result['source']['glb_sha256'], digest.hexdigest())
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'export_game_3d.py'
        output = self.root / 'large-sidecar.json'
        args = [sys.executable, str(script), '--run-dir', str(self.rig.root), '--glb', str(self.glb),
                '--target', 'unity', '--output', str(output), '--source-bytes', str(total)]
        subprocess.run(args, check=True, capture_output=True)
        self.assertEqual(json.loads(output.read_text()), result)
        self.assertEqual(self.glb.stat().st_size, total)

    def test_source_limit_must_be_a_positive_integer(self):
        from export_game_3d import generate_sidecar
        for value in (0, -1, True, 1.5, '100', 2**32):
            with self.subTest(value=value), self.assertRaises(ValueError):
                generate_sidecar(self.rig, self.glb, 'unity', source_bytes=value)
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'export_game_3d.py'
        for value in ('0', '-1', '1.5', str(2**32)):
            result = subprocess.run([sys.executable, str(script), '--run-dir', str(self.rig.root),
                                     '--glb', str(self.glb), '--target', 'unity', '--output',
                                     str(self.root / 'out.json'), '--source-bytes', value], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_unsaved_clip_changes_are_rejected(self):
        from export_game_3d import generate_sidecar
        saved = self.rig.clips
        for change in ('delete', 'add', 'root_motion', 'fps'):
            with self.subTest(change=change):
                clips = self.rig.clips = deepcopy(saved)
                if change == 'delete':
                    del clips['bend']
                elif change == 'add':
                    clips['extra'] = dict(clips['bend'], id='extra')
                elif change == 'root_motion':
                    clips['bend']['root_motion'] = 'in-place'
                else:
                    clips['bend']['fps'] = 24
                self.assertTrue(validate_rig(self.rig)['ok'])
                with self.assertRaisesRegex(ValueError, 'saved clips'):
                    generate_sidecar(self.rig, self.glb, 'unity')

    def test_saved_clip_digest_is_verified(self):
        from export_game_3d import generate_sidecar
        path = self.rig.root / self.rig.manifest['animations'][0]['path']
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaises(RigError) as error:
            generate_sidecar(self.rig, self.glb, 'unity')
        self.assertEqual(error.exception.report['code'], 'RIG_HASH')

    def test_wrong_rig_provenance_is_rejected(self):
        from export_game_3d import generate_sidecar
        other = fixture(self.root, name='other')
        with self.assertRaises(ValueError):
            generate_sidecar(other, self.glb, 'unity')

    def test_cli_rejects_external_buffer_and_image_without_overwriting(self):
        from export_game_3d import generate_sidecar
        captured = read_gltf(self.glb)
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'export_game_3d.py'
        for kind in ('buffer', 'image'):
            with self.subTest(kind=kind):
                dependency = self.root / (kind + '.bin')
                payload = captured.buffers[0] if kind == 'buffer' else b'image bytes'
                dependency.write_bytes(payload)
                doc = deepcopy(captured.json)
                if kind == 'buffer':
                    doc['buffers'][0]['uri'] = dependency.name
                else:
                    doc['images'] = [{'uri': dependency.name}]
                chunk = json.dumps(doc, separators=(',', ':')).encode()
                chunk += b' ' * (-len(chunk) % 4)
                binary = captured.buffers[0] + b'\0' * (-len(captured.buffers[0]) % 4)
                chunks = (struct.pack('<II', len(chunk), 0x4E4F534A) + chunk
                          + struct.pack('<II', len(binary), 0x004E4942) + binary)
                glb = self.root / (kind + '.glb')
                glb.write_bytes(struct.pack('<4sII', b'glTF', 2, len(chunks) + 12) + chunks)
                original_glb = glb.read_bytes()
                with self.assertRaisesRegex(ValueError, 'external'):
                    generate_sidecar(self.rig, glb, 'unity')
                result = subprocess.run([sys.executable, str(script), '--run-dir', str(self.rig.root),
                                         '--glb', str(glb), '--target', 'unity', '--output', str(dependency)],
                                        capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'external', result.stderr)
                self.assertEqual(dependency.read_bytes(), payload)
                self.assertEqual(glb.read_bytes(), original_glb)
