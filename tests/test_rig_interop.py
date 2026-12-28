from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
from rig_test_helpers import fixture, single_bone_fixture
from rig_errors import RigError,atomic_bytes,atomic_json,sha256
from rig_gltf import export_gltf,export_geometry,read_gltf,GltfBuilder
from rig_import import load_character_model
from rig_interop import compare_imported,validate_gltf
from rig_models import TextureImage, RigAsset
from rig_jobs import create_run, save_rig
from rig_contracts import DEFAULT_LIMITS
from rig_skinning import generate_skin_weights, evaluate_deformation
from rig_skeleton import neutral_pose
from test_rig_math import chain_skeleton
from test_rig_skinning import pruning_fixture
from symlink_fixtures import symlink_or_skip


class RigInterchangeTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    def test_glb_and_gltf_preserve_actual_skin_morph_material_animation(self):
        for extension in ('glb','gltf'):
            output=Path(self.temp.name)/('out.'+extension);export_gltf(self.rig,output)
            imported=load_character_model(output)
            self.assertIsNotNone(imported.skeleton);self.assertEqual(set(imported.clips),set(self.rig.clips))
            self.assertEqual(len(imported.geometry.materials),len(self.rig.geometry.materials));self.assertIn('blink',imported.geometry.meshes[0].morphs)
            self.assertTrue(compare_imported(self.rig,imported)['ok'])
            doc=read_gltf(output).json;attrs=doc['meshes'][0]['primitives'][0]['attributes']
            self.assertIn('JOINTS_0',attrs);self.assertIn('WEIGHTS_0',attrs);self.assertIn('inverseBindMatrices',doc['skins'][0])
            self.assertGreater(len(doc['animations'][0]['channels']),0)
    def test_cubic_rotation_import_and_export_match_signed_gltf_playback(self):
        from rig_animation import evaluate_track
        clip = next(iter(self.rig.clips.values()))
        target = self.rig.skeleton['root']
        track = dict(schema_version=1, target=target, path='rotation', interpolation='CUBICSPLINE',
                     times=[0., .5, 1.], values=[[0, 0, 0, 1], [0, 0, -.6, -.8], [0, 0, .8, .6]],
                     in_tangents=[[0]*4, [.1, 0, .2, .3], [0, .1, .2, 0]],
                     out_tangents=[[0]*4, [.2, .1, 0, .1], [0]*4])
        clip['tracks'] = [track]
        clip['contacts'] = []
        def gltf_sample(doc, sampler, segment):
            triples = doc.accessor(sampler['output']).reshape(-1, 3, 4)
            a, m0 = triples[segment, 1], triples[segment, 2]
            b, m1 = triples[segment+1, 1], triples[segment+1, 0]
            result = .5*a + .125*.5*m0 + .5*b - .125*.5*m1
            return result/np.linalg.norm(result)
        for authored in (True, False):
            if authored:track['rotation_signs'] = 'authored'
            else:track.pop('rotation_signs', None)
            saved = deepcopy(track)
            output = Path(self.temp.name)/('signed-%s.glb' % authored)
            export_gltf(self.rig, output, bake=False)
            self.assertEqual(track, saved)
            doc = read_gltf(output);sampler = doc.json['animations'][0]['samplers'][0]
            imported = next(iter(load_character_model(output).clips.values()))['tracks'][0]
            self.assertEqual(imported['rotation_signs'], 'authored')
            for segment in (0, 1):
                expected = gltf_sample(doc, sampler, segment)
                for actual in (evaluate_track(track, .25 + segment*.5),
                               evaluate_track(imported, .25 + segment*.5)):
                    self.assertAlmostEqual(abs(np.dot(actual, expected)), 1., places=6)
            if authored:
                self.assertLess(gltf_sample(doc, sampler, 0)[2], -.9)

    def test_saved_legacy_import_preserves_authored_playback_and_export(self):
        self._check_legacy_import('Imported existing glTF animation')

    def test_saved_scene3d_import_preserves_authored_playback_and_export(self):
        self._check_legacy_import('Native scene import; original clip walk')

    def test_approved_legacy_native_cubic_keeps_reviewed_motion(self):
        self._check_legacy_import('native edit')

    def test_sidecar_accepts_legacy_cubic_rotation_after_load(self):
        from export_game_3d import generate_sidecar
        track = self._antipodal_track([0., 1.], [0.]*4)
        track['values'][1] = [0, 0, -.6, -.8]
        clip = next(iter(self.rig.clips.values()))
        reopened, signature = self._reload_approved_legacy(clip)
        output = Path(self.temp.name) / 'legacy.glb'
        export_gltf(reopened, output)

        sidecar = generate_sidecar(reopened, output, 'unity')
        self.assertEqual(sidecar['source']['rig_sha256'], signature)
        mapped = next(c for c in sidecar['clips'] if c['id'] == clip['id'])
        self.assertEqual((mapped['status'], mapped['root_motion']), ('mapped', clip['root_motion']))
        reopened.clips[clip['id']]['tracks'][0]['rotation_signs'] = 'aligned'
        with self.assertRaisesRegex(ValueError, 'Clip contents differ'):
            generate_sidecar(reopened, output, 'unity')

    def test_sidecar_accepts_integer_key_times_before_reload(self):
        from export_game_3d import generate_sidecar
        from rig_models import load_rig

        self.rig.clips['neutral']['tracks'][0]['times'] = [0, 1]
        save_rig(self.rig)
        output = Path(self.temp.name) / 'integer-times.glb'
        export_gltf(self.rig, output)
        sidecar = generate_sidecar(self.rig, output, 'unity')
        self.assertEqual(sidecar, generate_sidecar(load_rig(self.rig.root), output, 'unity'))

    def test_sidecar_accepts_native_cubic_rotation_before_reload(self):
        from export_game_3d import generate_sidecar
        from rig_models import load_rig
        track = self._antipodal_track([0., 1.], [0.]*4)
        track['values'][1] = [0, 0, -.6, -.8]
        save_rig(self.rig)
        output = Path(self.temp.name) / 'native.glb'
        export_gltf(self.rig, output)

        sidecar = generate_sidecar(self.rig, output, 'unity')
        self.assertNotIn('rotation_signs', track)
        self.assertEqual(sidecar, generate_sidecar(load_rig(self.rig.root), output, 'unity'))
        track['rotation_signs'] = 'authored'
        with self.assertRaisesRegex(ValueError, 'Clip contents differ'):
            generate_sidecar(self.rig, output, 'unity')

    def test_legacy_rotation_load_reports_consumed_paths(self):
        from rig_animation import evaluate_track
        from rig_models import load_rig
        track = self._antipodal_track([0., 1.], [0.]*4)
        track['values'][1] = [0, 0, -.6, -.8]
        clip = next(iter(self.rig.clips.values()))
        reopened, _ = self._reload_approved_legacy(clip)
        consumed = []
        loaded = load_rig(reopened.root, inspect_paths=consumed.append)
        self.assertEqual(len(consumed), 1)
        self.assertIn('animations/legacy.json', consumed[0])
        self.assertIn('review/legacy.json', consumed[0])
        actual = loaded.clips[clip['id']]['tracks'][0]
        self.assertEqual(actual['rotation_signs'], 'authored')
        np.testing.assert_allclose(evaluate_track(actual, .5), np.array([0, 0, -3, 1])/np.sqrt(10))

    def _check_legacy_import(self, operation):
        from rig_animation import evaluate_track
        from rig_models import load_rig
        clip = next(iter(self.rig.clips.values()))
        clip['tracks'] = [dict(schema_version=1, target=self.rig.skeleton['root'], path='rotation',
            interpolation='CUBICSPLINE', times=[0., 1.],
            values=[[0, 0, 0, 1], [0, 0, -.6, -.8]],
            in_tangents=[[0]*4, [0]*4], out_tangents=[[0]*4, [0]*4])]
        clip['contacts'] = []
        clip['provenance']['operation'] = operation
        reopened, signature = self._reload_approved_legacy(clip)
        track = reopened.clips[clip['id']]['tracks'][0]
        expected = np.array([0., 0., -3., 1.]) / np.sqrt(10.)
        np.testing.assert_allclose(evaluate_track(track, .5), expected)
        output = Path(self.temp.name) / 'legacy.glb'
        export_gltf(reopened, output)
        metadata = read_gltf(output).json['asset']['extras']['hatchRig']
        self.assertEqual((metadata['sha256'], metadata['review_status']), (signature, 'approved'))
        imported = load_character_model(output).clips[clip['id']]['tracks'][0]
        np.testing.assert_allclose(evaluate_track(imported, .5), expected, atol=1e-6)
        # Native clips with no import provenance still align.
        clip['provenance']['operation'] = 'native edit'
        save_rig(self.rig)
        native = load_rig(self.rig.root).clips[clip['id']]['tracks'][0]
        self.assertEqual(native['rotation_signs'], 'aligned')
        self.assertGreater(evaluate_track(native, .5)[2], 0)

    def test_animate_file_preserves_legacy_cubic_signs(self):
        from rig import dispatch, parser
        from rig_animation import evaluate_track
        from rig_models import load_rig
        track = self._antipodal_track([0., 1.], [0.]*4)
        track['values'][1] = [0, 0, -.6, -.8]
        clip = next(iter(self.rig.clips.values()))
        reopened, _ = self._reload_approved_legacy(clip)
        descriptor = next(d for d in reopened.manifest['animations'] if d['id'] == clip['id'])
        root = reopened.root

        def animate(path):
            dispatch(parser().parse_args(['animate', '--run-dir', str(root), '--file', str(path)]))
            return load_rig(root).clips[clip['id']]['tracks'][0]

        restored = animate(root / descriptor['path'])
        self.assertEqual(restored['rotation_signs'], 'authored')
        np.testing.assert_allclose(evaluate_track(restored, .5), np.array([0, 0, -3, 1])/np.sqrt(10))
        # A new unmarked document can reuse the same clip ID.
        track['times'] = [0, 1]
        path = Path(self.temp.name) / 'new.json'
        atomic_json(path, clip)
        new = animate(path)
        self.assertEqual(new['rotation_signs'], 'aligned')
        np.testing.assert_allclose(evaluate_track(new, .5), np.array([0, 0, 1, 3])/np.sqrt(10))

    def test_approved_legacy_cubic_cancelling_tangents(self):
        from rig_animation import evaluate_track
        track = self._antipodal_track([0., 3.], [1e-8, 0., 0., 1e8])
        track['values'][1] = [0, 0, 0, 1]
        track['in_tangents'][1] = [0., 0., 0., 50000002.25]
        clip = next(iter(self.rig.clips.values()))
        reopened, _ = self._reload_approved_legacy(clip)
        # Reproduce the reviewed power basis with the platform's rounding.
        u = 2. / 3.
        outgoing = (u**3 - 2*u**2 + u)*3.
        incoming = (u**3 - u**2)*3.
        w = (2*u**3 - 3*u**2 + 1) + outgoing*1e8 + (-2*u**3 + 3*u**2) + incoming*50000002.25
        expected = np.array([outgoing*1e-8, 0., 0., w])
        actual = evaluate_track(reopened.clips[clip['id']]['tracks'][0], 2.)
        np.testing.assert_allclose(actual, expected / np.linalg.norm(expected))

    def _reload_approved_legacy(self, clip):
        from rig_errors import timestamp
        from rig_models import rig_signature
        from rig_validation import REVIEW_DIMENSIONS
        from rig_models import load_rig
        save_rig(self.rig)
        descriptor = next(d for d in self.rig.manifest['animations'] if d['id'] == clip['id'])
        # Reconstruct the pre-policy snapshot independently of today's writer.
        root, manifest = self.rig.root, self.rig.manifest
        legacy = deepcopy(clip)
        legacy['tracks'][0].pop('rotation_signs', None)
        path = 'animations/legacy.json'
        atomic_json(root / path, legacy)
        descriptor.update(path=path, sha256=sha256(root / path))
        signature = rig_signature(manifest)
        receipt = dict(schema_version=1, kind='hatch-3d-rig-review', rig_id=manifest['id'],
            rig_version=manifest['version'], expected_sha256=signature, author='test fixture',
            reviewer_kind='human', created_at=timestamp(), fixture=True,
            evidence=[dict(path=path, sha256=descriptor['sha256'])],
            dimensions={k:dict(verdict='approved', note='Synthetic test only') for k in REVIEW_DIMENSIONS})
        atomic_json(root / 'review/legacy.json', receipt)
        manifest['review'] = dict(status='approved', receipts=[
            dict(path='review/legacy.json', sha256=sha256(root / 'review/legacy.json'))])
        atomic_json(root / 'rig.json', manifest)
        stored = (root / path).read_bytes()
        reopened = load_rig(self.rig.root)
        track = reopened.clips[clip['id']]['tracks'][0]
        self.assertEqual(track['rotation_signs'], 'authored')
        self.assertEqual((self.rig.root / descriptor['path']).read_bytes(), stored)
        return reopened, signature

    def _antipodal_track(self, times, tangent):
        clip = next(iter(self.rig.clips.values()))
        track = dict(schema_version=1, target=self.rig.skeleton['root'], path='rotation',
            interpolation='CUBICSPLINE', times=times,
            values=[[0, 0, 0, 1], [0, 0, 0, -1]],
            out_tangents=[tangent, [0]*4], in_tangents=[[0]*4, tangent])
        clip.update(tracks=[track], duration=times[-1], contacts=[])
        return track

    def test_cubic_float32_sample_time_matches_signed_export(self):
        from rig_animation import evaluate_track
        track = self._antipodal_track([0., 5.], [2e6, 0., 0., 0.])
        track['in_tangents'][1] = [-3e6, 0., 0., 0.]
        output = Path(self.temp.name) / 'signed-cancellation.glb'
        export_gltf(self.rig, output, bake=False)
        imported = next(iter(load_character_model(output).clips.values()))['tracks'][0]
        # After signing, the tangent contributions cancel exactly at two seconds.
        expected = evaluate_track(imported, 2.)
        np.testing.assert_allclose(expected, [0., 0., 0., 1.], atol=1e-8)
        for time in (2., np.float32(2.)):
            with self.subTest(sample_type=type(time)):
                np.testing.assert_allclose(evaluate_track(track, time), expected, atol=1e-8)

    def test_large_cubic_tangents_sample_and_round_trip(self):
        from rig_animation import evaluate_track
        track = self._antipodal_track([0., 10.], [1e9, 0, 0, 0])
        expected = [1., 0., 0., 4e-10]
        np.testing.assert_allclose(evaluate_track(track, 5.), expected)
        output = Path(self.temp.name) / 'large.glb'
        export_gltf(self.rig, output, bake=False)
        imported = next(iter(load_character_model(output).clips.values()))['tracks'][0]
        np.testing.assert_allclose(evaluate_track(imported, 5.), expected)

    def test_export_refuses_cubic_viewer_endpoint_cancellation(self):
        from rig_animation import evaluate_track, signed_cubic_rotation
        track = self._antipodal_track([0., 100.], [-1000., 0., 0., -1e9])
        track['out_tangents'][0] = [0.]*4
        signed = signed_cubic_rotation(track)
        time = 99.999999999
        # GLTFLoader uses the difference of rounded powers for the incoming basis.
        p = time / 100.
        viewer = np.array([0., 0., 0., 1.]) + (p*p*p - p*p)*(
            100.*np.array(signed['in_tangents'][1]))
        viewer /= np.linalg.norm(viewer)
        self.assertLess(abs(np.dot(viewer, evaluate_track(track, time))), .4)
        output = Path(self.temp.name) / 'cancellation.glb'
        with self.assertRaises(RigError) as error:
            export_gltf(self.rig, output)
        self.assertEqual(error.exception.report['code'], 'RIG_GLTF_CUBIC_ROTATION')
        self.assertFalse(output.exists())

    def test_export_refuses_float32_rotation_drift(self):
        from rig_animation import evaluate_track
        track = self._antipodal_track([0., 1.], [4e-8, 0, 0, -3.99999992])
        np.testing.assert_allclose(evaluate_track(track, .5), np.array([1, 0, 0, 2])/np.sqrt(5))
        rounded = deepcopy(track)
        for field in ('in_tangents', 'out_tangents'):
            rounded[field] = np.asarray(track[field], dtype=np.float32).tolist()
        np.testing.assert_allclose(evaluate_track(rounded, .5), [1, 0, 0, 0])
        output = Path(self.temp.name) / 'drift.glb'
        for times, tangent in (([0., 1.], [4e-8, 0, 0, -3.99999992]),
                               ([1.00000005, 2.], [1e8, 0, 0, 0])):
            with self.subTest(times=times):
                self._antipodal_track(times, tangent)
                with self.assertRaises(RigError) as error:
                    export_gltf(self.rig, output, bake=False)
                self.assertEqual(error.exception.report['code'], 'RIG_GLTF_CUBIC_ROTATION')
                self.assertFalse(output.exists())

    def test_export_refuses_float32_degenerate_cubic_rotation(self):
        from rig_animation import evaluate_track
        clip = next(iter(self.rig.clips.values()))
        track = dict(schema_version=1, target=self.rig.skeleton['root'], path='rotation',
            interpolation='CUBICSPLINE', times=[0., 1.],
            values=[[0, 0, 0, 1], [0, 0, 0, -1]],
            out_tangents=[[1, 0, 0, -3.99999992], [0]*4],
            in_tangents=[[0]*4, [-1, 0, 0, -3.99999992]])
        clip['tracks'] = [track];clip['contacts'] = []
        self.assertTrue(np.all(np.isfinite(evaluate_track(track, .5))))
        output = Path(self.temp.name) / 'unsafe.glb'
        output.write_bytes(b'previous')
        with self.assertRaises(RigError) as error:
            export_gltf(self.rig, output, bake=False)
        self.assertEqual(error.exception.report['code'], 'RIG_GLTF_CUBIC_ROTATION')
        self.assertEqual(output.read_bytes(), b'previous')
        # A representable neighbouring curve exports and samples successfully.
        track['out_tangents'][0][3] = -3.99
        track['in_tangents'][1][3] = -3.99
        export_gltf(self.rig, output, bake=False)
        imported = load_character_model(output).clips[clip['id']]['tracks'][0]
        np.testing.assert_allclose(evaluate_track(imported, .5), evaluate_track(track, .5), atol=1e-5)

    def test_embedded_texture_bytes_and_uv_preserved(self):
        geometry=deepcopy(self.rig.geometry);buffer=io.BytesIO();Image.new('RGBA',(2,2),(255,30,50,255)).save(buffer,format='PNG')
        geometry.images=[TextureImage('fixture.png','image/png',buffer.getvalue())];geometry.textures=[dict(source=0)]
        geometry.meshes[0].attributes['TEXCOORD_0']=np.array([[0,0],[1,0],[0,1],[1,1]],float)
        geometry.materials[0]['pbrMetallicRoughness']={'baseColorTexture':{'index':0}}
        path=Path(self.temp.name)/'textured.glb';export_geometry(geometry,path);result=load_character_model(path)
        self.assertEqual(result.geometry.images[0].data,buffer.getvalue());np.testing.assert_array_equal(result.geometry.meshes[0].attributes['TEXCOORD_0'],geometry.meshes[0].attributes['TEXCOORD_0'])
    def test_truncated_container_and_external_path_escape_fail(self):
        bad=Path(self.temp.name)/'bad.glb';bad.write_bytes(b'glTF'+b'\0'*20)
        with self.assertRaises(RigError):load_character_model(bad)
        path=Path(self.temp.name)/'bad.gltf';atomic_json(path,{'asset':{'version':'2.0'},'buffers':[{'uri':'../escape.bin','byteLength':4}]})
        with self.assertRaises(RigError):read_gltf(path)
    def test_required_extension_and_encoded_budget_fail(self):
        path=Path(self.temp.name)/'bad.gltf';atomic_json(path,{'asset':{'version':'2.0'},'extensionsRequired':['KHR_draco_mesh_compression']})
        with self.assertRaises(RigError):read_gltf(path)
        from rig_contracts import DEFAULT_LIMITS
        with self.assertRaises(RigError):load_character_model(self.rig.root/self.rig.manifest['source']['path'],limits={**DEFAULT_LIMITS,'source_bytes':8})
    @staticmethod
    def padded_png(size):
        """A valid 1x1 PNG of exactly this many bytes; an ancillary chunk holds the padding."""
        import zlib
        chunk=lambda kind,data:struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))
        head=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,2,0,0,0))
        tail=chunk(b'IDAT',zlib.compress(b'\0\x10\x20\x30'))+chunk(b'IEND',b'')
        return head+chunk(b'paDd',bytes(size-len(head)-len(tail)-12))+tail
    def gltf_of_size(self,export,model,count,size):
        """Give the model images that make its .gltf exactly this long, and return that export call."""
        geometry=model.geometry if isinstance(model,RigAsset) else model
        geometry.meshes[0].name='visage-\u00e9';geometry.textures=[dict(source=0)]
        path=Path(self.temp.name)/'measure.gltf'
        def images(total):
            sizes=[total//count//4*4]*count;sizes[0]+=(total-sum(sizes))//4*4
            geometry.images=[TextureImage(f'image{i}.png','image/png',self.padded_png(n)) for i,n in enumerate(sizes)]
        images(1000*count);export(model,path);images(1000*count+(size-path.stat().st_size)*3//4-120)
        export(model,path)
        # Only plain ASCII is added, one byte of JSON for each character.
        geometry.images[0].name='x'*(size-path.stat().st_size)+geometry.images[0].name
        path.unlink();return lambda destination:export(model,destination)
    def test_embedded_gltf_is_written_up_to_the_json_limit_and_refused_above_it(self):
        from rig_errors import MAX_JSON_BYTES
        for export,model,count in ((export_geometry,self.rig.geometry,1),(export_geometry,self.rig.geometry,14),
                                   (export_gltf,self.rig,1),(export_gltf,self.rig,14)):
            with self.subTest(export=export.__name__,images=count):
                geometry=getattr(model,'geometry',model);path=Path(self.temp.name)/'limit.gltf'
                write=self.gltf_of_size(export,model,count,MAX_JSON_BYTES);write(path)
                self.assertEqual(path.stat().st_size,MAX_JSON_BYTES)
                imported=load_character_model(path)
                self.assertEqual(len(imported.geometry.images),count)
                self.assertTrue(all(a.data==b.data for a,b in zip(imported.geometry.images,geometry.images)))
                before=sha256(path);geometry.images[0].name+='x'
                with self.assertRaises(RigError) as caught:write(path)
                report=caught.exception.report
                self.assertEqual((report['code'],report['asset'],report['expected'],report['observed']),
                                 ('RIG_LIMIT_JSON','limit.gltf',MAX_JSON_BYTES,MAX_JSON_BYTES+1))
                for text in (str(MAX_JSON_BYTES),str(MAX_JSON_BYTES+1),'.glb'):self.assertIn(text,report['message'])
                self.assertIn('.glb',report['correction'])
                self.assertEqual(sha256(path),before)
                glb=path.with_suffix('.glb');write(glb)
                self.assertEqual(load_character_model(glb).geometry.images[0].data,geometry.images[0].data)
    def test_refused_embedded_gltf_leaves_no_files_and_costs_no_encoding(self):
        import tracemalloc
        from rig_errors import MAX_JSON_BYTES
        builder=GltfBuilder();builder.view(bytes(MAX_JSON_BYTES));parent=Path(self.temp.name)/'exports'
        tracemalloc.start();self.addCleanup(tracemalloc.stop)
        with self.assertRaises(RigError) as caught:builder.write(parent/'large.gltf')
        self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_JSON')
        self.assertLess(tracemalloc.get_traced_memory()[1],1024*1024)
        self.assertFalse(parent.exists())
        builder.write(parent/'large.glb');self.assertEqual(len(read_gltf(parent/'large.glb').buffers[0]),MAX_JSON_BYTES)
    def test_gltf_refusal_advice_matches_glb_reader_size_limits(self):
        # Exercise padding in both chunks and JSON escaping without huge fixtures.
        for binary_length in range(49,53):
            for name_length in range(4):
                builder=GltfBuilder();builder.view(bytes(binary_length))
                builder.json['asset']['generator']='é"'+('x'*name_length)
                glb=Path(self.temp.name)/'advice.glb';builder.write(glb)
                raw=glb.read_bytes();json_size=struct.unpack_from('<I',raw,12)[0];file_size=len(raw)
                for json_limit,source_limit,accepted in ((json_size,file_size,True),
                        (json_size-1,file_size,False),(json_size,file_size-1,False)):
                    with self.subTest(binary=binary_length,name=name_length,json_limit=json_limit,source_limit=source_limit):
                        with patch('rig_gltf.MAX_JSON_BYTES',json_limit), patch('rig_errors.MAX_JSON_BYTES',json_limit), \
                             patch.dict(DEFAULT_LIMITS,source_bytes=source_limit):
                            if accepted:
                                read_gltf(glb)
                            else:
                                with self.assertRaises(RigError):read_gltf(glb)
                            with self.assertRaises(RigError) as caught:builder.write(glb.with_suffix('.gltf'))
                            report=caught.exception.report
                            self.assertEqual(report['code'],'RIG_LIMIT_JSON')
                            for field in ('message','correction'):
                                if accepted:self.assertIn('.glb',report[field])
                                else:
                                    self.assertNotIn('.glb',report[field])
                                    self.assertIn('split',report[field])
                                    self.assertIn('image',report[field])
    def test_gltf_fallback_advice_matches_native_glb_receipt(self):
        glb = Path(self.temp.name)/'fallback.GLB'
        for export, model in ((export_geometry, self.rig.geometry), (export_gltf, self.rig)):
            export(model, glb)
            raw = glb.read_bytes()
            size = len(raw)
            chunk = struct.unpack_from('<I', raw, 12)[0]
            for limit, maximum, codes in (
                (size, chunk, []),
                (size-1, chunk, ['RIG_LIMIT_SOURCE']),
                (size, chunk-1, ['RIG_LIMIT_JSON']),
                (size-1, chunk-1, ['RIG_LIMIT_SOURCE', 'RIG_LIMIT_JSON']),
            ):
                with (self.subTest(export=export.__name__, codes=codes),
                      patch.dict(DEFAULT_LIMITS, source_bytes=limit),
                      patch('rig_gltf.MAX_JSON_BYTES', maximum)):
                    with self.assertRaises(RigError) as caught:
                        export(model, glb.with_suffix('.GLTF'))
                    report = caught.exception.report
                    self.assertEqual(report['code'], 'RIG_LIMIT_JSON')
                    self.assertEqual('.glb' in report['correction'], not codes)
                    receipt = export(model, glb)
                    self.assertEqual([w['code'] for w in receipt.get('warnings', [])], codes)
                    self.assertEqual(receipt['sha256'], hashlib.sha256(raw).hexdigest())
    def test_sparse_accessor_and_interleaved_stride(self):
        builder=GltfBuilder();view=builder.view(np.array([[1,2,3,99],[4,5,6,99]],dtype='<f4').tobytes());builder.json['bufferViews'][view]['byteStride']=16
        builder.json['accessors']=[dict(bufferView=view,componentType=5126,count=2,type='VEC3')]
        output=Path(self.temp.name)/'stride.glb';builder.write(output);np.testing.assert_array_equal(read_gltf(output).accessor(0),[[1,2,3],[4,5,6]])
        builder=GltfBuilder();indices=builder.view(bytes([1]));values=builder.view(np.array([[.2,.4,.6]],dtype='<f4').tobytes())
        builder.json['accessors']=[dict(componentType=5126,count=3,type='VEC3',sparse=dict(count=1,indices=dict(bufferView=indices,componentType=5121),values=dict(bufferView=values)))]
        builder.write(output);np.testing.assert_allclose(read_gltf(output).accessor(0),[[0,0,0],[.2,.4,.6],[0,0,0]])
    def test_concave_obj_negative_indices_and_mtl(self):
        parent=Path(self.temp.name);(parent/'model.mtl').write_text('newmtl copper\nKd 0.8 0.3 0.1\n')
        model=parent/'model.obj';model.write_text('mtllib model.mtl\nv 0 0 0\nv 2 0 0\nv 2 2 0\nv 1 1 0\nv 0 2 0\nusemtl copper\nf -5 -4 -3 -2 -1\n')
        result=load_character_model(model);mesh=result.geometry.meshes[0];points=mesh.positions[mesh.triangles]
        area=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1).sum()/2
        self.assertAlmostEqual(area,3);self.assertEqual(len(mesh.triangles),3);self.assertEqual(len(result.source_files),2)
    def test_self_intersecting_obj_and_symlink_inputs_fail(self):
        path=Path(self.temp.name)/'cross.obj';path.write_text('v 0 0 0\nv 2 2 0\nv 0 2 0\nv 2 0 0\nf 1 2 3 4\n')
        with self.assertRaises(RigError):load_character_model(path)
        link=Path(self.temp.name)/'alias.glb';symlink_or_skip(self,link,self.rig.root/self.rig.manifest['source']['path'])
        with self.assertRaises(RigError):read_gltf(link)
    def assert_refused(self,call,code,path,maximum,observed):
        with self.assertRaises(RigError) as caught:call()
        report=caught.exception.report
        self.assertEqual((report['code'],report['asset'],report['expected'],report['observed']),(code,path.name,maximum,observed))
        self.assertIn(str(maximum),report['message']);self.assertIn(str(observed),report['message'])
    def test_glb_receipt_warns_exactly_when_default_import_refuses_its_size(self):
        exporters=dict(geometry=lambda path:export_geometry(self.rig.geometry,path),rig=lambda path:export_gltf(self.rig,path))
        for name,export in exporters.items():
            path=Path(self.temp.name)/(name+'.glb');self.assertNotIn('warnings',export(path))
            payload=path.read_bytes();size=len(payload)
            with self.subTest(exporter=name,limit='at'),patch.dict(DEFAULT_LIMITS,source_bytes=size):
                self.assertNotIn('warnings',export(path));load_character_model(path)
            with self.subTest(exporter=name,limit='over'),patch.dict(DEFAULT_LIMITS,source_bytes=size-1):
                receipt=export(path);warning,=receipt['warnings']
                self.assertEqual((warning['code'],warning['expected'],warning['observed']),('RIG_LIMIT_SOURCE',size-1,size))
                self.assertIn(str(size-1),warning['message']);self.assertIn(str(size),warning['message'])
                # The file is complete, and import takes it once a caller raises the limit.
                self.assertEqual((path.read_bytes(),receipt['sha256']),(payload,sha256(path)))
                self.assert_refused(lambda:load_character_model(path),'RIG_LIMIT_SOURCE',path,size-1,size)
                self.assert_refused(lambda:create_run(path,Path(self.temp.name)/(name+'-run')),'RIG_LIMIT_SOURCE',path,size-1,size)
                load_character_model(path,limits={**DEFAULT_LIMITS,'source_bytes':size})
                self.assertNotIn('warnings',export(path.with_suffix('.gltf')))
    def test_glb_receipt_warns_when_import_refuses_its_json(self):
        path=Path(self.temp.name)/'names.glb';geometry=deepcopy(self.rig.geometry)
        geometry.materials[0]['name']='x'*200_000
        export_geometry(geometry,path);size=struct.unpack_from('<I',path.read_bytes(),12)[0]
        for maximum in (size,size-1):
            with self.subTest(maximum=maximum),patch('rig_gltf.MAX_JSON_BYTES',maximum),patch('rig_errors.MAX_JSON_BYTES',maximum):
                receipt=export_geometry(geometry,path)
                if maximum==size:
                    self.assertNotIn('warnings',receipt);load_character_model(path);continue
                warning,=receipt['warnings']
                self.assertEqual((warning['code'],warning['expected'],warning['observed']),('RIG_LIMIT_JSON',maximum,size))
                with self.assertRaises(RigError) as caught:load_character_model(path)
                self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_JSON')
    def test_native_export_receipt_describes_its_own_publication_after_replacement(self):
        from rig_errors import MAX_JSON_BYTES
        exporters = {'geometry': lambda path: export_geometry(self.rig.geometry, path),
                     'rig': lambda path: export_gltf(self.rig, path)}
        for extension in ('.GLB', '.gltf'):
            replacement = Path(self.temp.name)/('replacement'+extension)
            export_geometry(self.rig.geometry, replacement)
            smaller = replacement.read_bytes()
            json_limit = struct.unpack_from('<I', smaller, 12)[0] if extension == '.GLB' else MAX_JSON_BYTES

            def publish_then_replace(path, payload):
                atomic_bytes(path, payload)
                atomic_bytes(path, smaller)

            for name, export in exporters.items():
                with self.subTest(exporter=name, extension=extension):
                    path = Path(self.temp.name)/(name+extension)
                    with (patch.dict(self.rig.geometry.materials[0], name='x'*8193),
                          patch.dict(DEFAULT_LIMITS, source_bytes=len(smaller)),
                          patch('rig_gltf.MAX_JSON_BYTES', json_limit),
                          patch('rig_gltf.atomic_bytes', side_effect=publish_then_replace) as publish):
                        receipt = export(path)
                    publish.assert_called_once()
                    published = publish.call_args.args[1]
                    self.assertEqual(path.read_bytes(), smaller)
                    self.assertNotEqual(published, smaller)
                    self.assertEqual(receipt['sha256'], hashlib.sha256(published).hexdigest())
                    if extension == '.GLB':
                        json_size = struct.unpack_from('<I', published, 12)[0]
                        self.assertEqual(
                            [(warning['code'], warning['expected'], warning['observed'])
                             for warning in receipt['warnings']],
                            [('RIG_LIMIT_SOURCE', len(smaller), len(published)),
                             ('RIG_LIMIT_JSON', json_limit, json_size)],
                        )
                    else:
                        self.assertNotIn('warnings', receipt)
    def test_export_command_prints_the_size_warning(self):
        import rig
        path=Path(self.temp.name)/'command.glb'
        with patch('rig_gltf.DEFAULT_LIMITS',{**DEFAULT_LIMITS,'source_bytes':1000}),patch('sys.stdout',new_callable=io.StringIO) as output:
            self.assertEqual(rig.main(['export','--run-dir',str(self.rig.root),'--destination',str(path)]),0)
        warning,=json.loads(output.getvalue())['warnings']
        self.assertEqual((warning['code'],warning['expected'],warning['observed']),('RIG_LIMIT_SOURCE',1000,path.stat().st_size))
    def test_oversized_dependency_error_names_the_file_and_sizes(self):
        path=Path(self.temp.name)/'model.gltf';target=path.with_name('data.bin');target.write_bytes(bytes(5000))
        atomic_json(path,{'asset':{'version':'2.0'},'buffers':[{'uri':'data.bin','byteLength':5000}]})
        document=read_gltf(path)
        self.assert_refused(lambda:document.uri('data.bin',4999),'RIG_LIMIT_SOURCE',target,4999,5000)
    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST')=='1','Enable HATCH_RIG_INTEROP_TEST=1 for independent optional validators.')
    def test_khronos_and_independent_pygltflib_read_actual_skin(self):
        from pygltflib import GLTF2
        path=Path(self.temp.name)/'independent.glb';export_gltf(self.rig,path);report=validate_gltf(path)
        self.assertTrue(report['ok']);self.assertEqual(report['issues']['numErrors'],0)
        self.assertIs(report['issues']['truncated'], False)
        self.assertEqual(report['asset_sha256'], sha256(path))
        gltf=GLTF2().load(str(path));self.assertGreater(len(gltf.skins[0].joints),0);self.assertGreater(len(gltf.animations[0].channels),0)

    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST')=='1','Enable HATCH_RIG_INTEROP_TEST=1 for the Node.js viewer test.')
    def test_rig_viewer_frees_every_comparison_model(self):
        """Needs Node.js, which this gate installs. A missing one is a failure, not a skip."""
        from rig_viewer import create_review_ui
        image = io.BytesIO();Image.new('RGB', (2, 2), (200, 90, 40)).save(image, format='PNG')
        geometry = self.rig.geometry
        geometry.images = [TextureImage('fixture.png', 'image/png', image.getvalue())];geometry.textures = [dict(source=0)]
        geometry.meshes[0].attributes['TEXCOORD_0'] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        geometry.materials[0].update(pbrMetallicRoughness={'baseColorTexture': {'index': 0}}, normalTexture={'index': 0})
        # Keep the last pose distinct from the first to exercise the non-looping endpoint.
        self.rig.clips['bend']['loop'] = False
        for track in self.rig.clips['bend']['tracks']:
            track['values'][-1] = track['values'][1][:]
        model, bundle = Path(self.temp.name)/'comparison.glb', Path(self.temp.name)/'viewer'
        export_gltf(self.rig, model);create_review_ui(self.rig, bundle)
        # The page finds three.js through its import map. Node.js looks for a package.
        package = bundle/'node_modules/three';package.mkdir(parents=True)
        (package/'package.json').write_text('{"name": "three", "type": "module", "main": "index.js"}')
        (package/'index.js').write_text("export * from '../../vendor/build/three.module.min.js';\n")
        (bundle/'package.json').write_text('{"type": "module"}')
        script = Path(__file__).with_name('rig_viewer_comparison.mjs')
        run = subprocess.run(['node', str(script), str(bundle), str(model)], capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        self.assertEqual(json.loads(run.stdout)['tests'], 10)


    def eight_influence_rig(self):
        geometry, skeleton = pruning_fixture()
        parent = Path(self.temp.name)
        source = parent/'eight-source.glb'
        export_geometry(geometry, source, provenance={'fixture': True})
        rig = create_run(source, parent/'eight-fixture', identifier='eight-fixture',
                         fixture=True, limits={**DEFAULT_LIMITS, 'influences': 8})
        rig.manifest['skeleton'] = skeleton
        rig.weights = generate_skin_weights(rig.geometry, skeleton, method='distance',
                                             limits=rig.manifest['limits'])
        save_rig(rig, operation='eight-influence-test-fixture')
        return rig

    def test_eight_influence_sets_roundtrip_with_actual_second_set_deformation(self):
        rig = self.eight_influence_rig()
        source = rig.root/rig.manifest['source']['path']
        source_hash = sha256(source)
        expected_indices = [1, 4, 8, 0, 2, 3, 5, 6]
        expected_weights = np.array([2, 2, 2, 1, 1, 1, 1, 1])/11
        for extension in ('glb', 'gltf'):
            with self.subTest(format=extension):
                path = Path(self.temp.name)/('eight.'+extension)
                export_gltf(rig, path)
                document = read_gltf(path)
                attributes = document.json['meshes'][0]['primitives'][0]['attributes']
                self.assertTrue({'JOINTS_0', 'WEIGHTS_0', 'JOINTS_1', 'WEIGHTS_1'} <= set(attributes))
                for influence_set in (0, 1):
                    start = 4*influence_set
                    np.testing.assert_array_equal(
                        document.accessor(attributes['JOINTS_'+str(influence_set)]),
                        np.tile(expected_indices[start:start+4], (3, 1)))
                    np.testing.assert_allclose(
                        document.accessor(attributes['WEIGHTS_'+str(influence_set)]),
                        np.tile(expected_weights[start:start+4], (3, 1)), atol=1e-7)
                # The ordinary four-influence consumer profile must reject extra sets.
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_INFLUENCE_PROFILE')
                imported = load_character_model(path, limits=rig.manifest['limits'])
                skin = imported.weights['pruning']
                np.testing.assert_array_equal(skin.indices, np.tile(expected_indices, (3, 1)))
                np.testing.assert_allclose(skin.weights, np.tile(expected_weights, (3, 1)), atol=1e-7)
                rebound = RigAsset({'skeleton': imported.skeleton}, imported.geometry, imported.weights)
                np.testing.assert_allclose(evaluate_deformation(rebound)['pruning']['positions'],
                                           rig.geometry.meshes[0].positions, atol=1e-7)
                pose = neutral_pose(imported.skeleton)
                translation = next(b['rest']['translation'] for b in imported.skeleton['bones'] if b['id'] == 'j6')
                pose['bones']['j6'] = {'translation': [translation[0]+11, translation[1], translation[2]]}
                # j6 is the LAST slot in WEIGHTS_1 and contributes 1/11.
                np.testing.assert_allclose(evaluate_deformation(rebound, pose)['pruning']['positions'],
                                           rig.geometry.meshes[0].positions+[1, 0, 0], atol=1e-6)
                if extension == 'glb':
                    # Decode actual exported bytes independently of the native accessor reader.
                    payload = path.read_bytes()
                    self.assertEqual(payload[:4], b'glTF')
                    json_length, json_kind = struct.unpack_from('<II', payload, 12)
                    self.assertEqual(json_kind, 0x4e4f534a)
                    raw = json.loads(payload[20:20+json_length])
                    binary_start = 20+json_length+8
                    for semantic, expected, format_code in (
                        ('JOINTS_1', expected_indices[4:], 'H'),
                        ('WEIGHTS_1', expected_weights[4:], 'f'),
                    ):
                        accessor = raw['accessors'][attributes[semantic]]
                        view = raw['bufferViews'][accessor['bufferView']]
                        offset = binary_start+view.get('byteOffset', 0)+accessor.get('byteOffset', 0)
                        actual = struct.unpack_from('<'+format_code*12, payload, offset)
                        np.testing.assert_allclose(np.array(actual).reshape(3, 4),
                                                   np.tile(expected, (3, 1)), atol=1e-7)
        self.assertEqual(sha256(source), source_hash)
        invalid = deepcopy(rig)
        invalid.manifest['limits']['influences'] = 4
        with self.assertRaises(RigError) as caught:
            export_gltf(invalid, Path(self.temp.name)/'four-profile.glb')
        self.assertEqual(caught.exception.report['code'], 'RIG_SKIN_SHAPE')

    @unittest.skipUnless(os.environ.get('HATCH_RIG_INTEROP_TEST')=='1',
                         'Enable HATCH_RIG_INTEROP_TEST=1 for independent optional validators.')
    def test_khronos_and_pygltflib_accept_eight_influence_export(self):
        from pygltflib import GLTF2
        rig = self.eight_influence_rig()
        path = Path(self.temp.name)/'eight-independent.glb'
        export_gltf(rig, path)
        report = validate_gltf(path)
        self.assertTrue(report['ok'])
        self.assertEqual(report['issues']['numErrors'], 0)
        self.assertIs(report['issues']['truncated'], False)
        self.assertEqual(report['asset_sha256'], sha256(path))
        gltf = GLTF2().load(str(path))
        attributes = gltf.meshes[0].primitives[0].attributes
        self.assertIsNotNone(attributes.JOINTS_1)
        self.assertIsNotNone(attributes.WEIGHTS_1)
        self.assertEqual(len(gltf.skins[0].joints), 10)


class KhronosReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'model.gltf'
        self.path.write_text('{"asset":{"version":"2.0"}}', encoding='utf-8')
        self.issues = {'truncated': False, 'numErrors': 0, 'numWarnings': 0}

    def validate_report(self, report, *, returncode=0):
        result = subprocess.CompletedProcess([], returncode, json.dumps(report), '')
        with patch('rig_interop.shutil.which', return_value='node'), patch(
            'rig_interop.subprocess.run', return_value=result
        ):
            return validate_gltf(self.path)

    def test_complete_report_preserves_details_and_exact_hash(self):
        report = {
            'validator': 'synthetic',
            'issues': {**self.issues, 'numWarnings': 1, 'messages': [{'severity': 1}]},
            'info': {'version': '2.0'},
        }
        self.assertEqual(
            self.validate_report(report),
            {**report, 'ok': True, 'asset_sha256': sha256(self.path)},
        )

    def test_incomplete_or_malformed_reports_fail_closed(self):
        cases = []
        for field, invalid_values in (
            ('truncated', (True, None, 0, 'false')),
            ('numErrors', (False, None, -1, '0', 0.0)),
            ('numWarnings', (False, None, -1, '0', 0.0)),
        ):
            cases.append({'issues': {key: value for key, value in self.issues.items() if key != field}})
            cases.extend({'issues': {**self.issues, field: value}} for value in invalid_values)
        for report in cases:
            with self.subTest(report=report):
                self.assertIs(self.validate_report({**report, 'ok': True})['ok'], False)

    def test_report_with_errors_or_unsuccessful_exit_does_not_pass(self):
        self.assertIs(self.validate_report({'issues': {**self.issues, 'numErrors': 1}})['ok'], False)
        self.assertIs(self.validate_report({'issues': self.issues}, returncode=1)['ok'], False)

    def test_invalid_report_structure_raises_structured_error(self):
        for report in ([], {}, {'issues': None}, {'issues': []}):
            with self.subTest(report=report):
                with self.assertRaises(RigError) as caught:
                    self.validate_report(report)
                self.assertEqual(caught.exception.report['code'], 'RIG_VALIDATOR_REPORT')


class BrowserBoneSelectionTests(unittest.TestCase):
    """Run verify_browser without Chromium; the scripted page is not rendering evidence."""

    _TRUTHFUL = object()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self._viewer_count = 0

    def verify_with_scripted_page(self, rig, *, viewer_options=None, apply_reduced=True,
                                  reduced_reply=_TRUTHFUL, rest_reply=_TRUTHFUL):
        from rig_animation import evaluate_animation
        from rig_browser import verify_browser
        from rig_viewer import create_review_ui
        viewer = self.root/f'viewer-{self._viewer_count}'
        self._viewer_count += 1
        create_review_ui(rig, viewer, **(viewer_options or {}))
        review = json.loads((viewer/'review.json').read_text(encoding='utf-8'))
        reduced_target = review.get('reduced_motion_clip')
        initial_clip = reduced_target or next(iter(rig.clips), '')
        state = {'time': 0., 'clip': initial_clip, 'displayed_clip': initial_clip, 'displayed_time': 0., 'reduced': False, 'expression': ''}
        page = MagicMock()

        def select_option(selector, value):
            if selector == '#expression':
                state['expression'] = value
            if selector == '#clip':
                state['clip'] = value
                state['displayed_clip'] = value
                state['time'] = 0.
                state['displayed_time'] = 0.

        def click(selector):
            if selector in ('#play', '#step'):
                state['time'] += .1
                state['displayed_time'] = state['time']

        def check(selector):
            if selector == '#reduced':
                state['reduced'] = True
                state['clip'] = reduced_target or ''
                if apply_reduced:
                    state['displayed_clip'] = state['clip']
                    state['time'] = 0.
                    state['displayed_time'] = 0.

        def evaluate(script, argument=None):
            if 'morphTargetInfluences' in script:
                return [1. if state['expression'] else 0.]
            if 'hatchReview.ikTarget' in script:
                return [0., 0., 0.]
            if 'hatchReview.solveIK' in script:
                return {'residual_m': 0.}
            if 'hatchReview.sample' in script:
                name, seconds, indices = argument
                pose = evaluate_animation(rig, rig.clips[name], seconds)['pose']
                native = evaluate_deformation(rig, pose)
                return {'meshes': {mesh: native[mesh]['positions'][rows].tolist()
                                   for mesh, rows in indices.items()}}
            if 'hatchReview.evaluate' in script:
                if isinstance(argument, (int, float)):
                    state['time'] = float(argument)
                    state['displayed_time'] = float(argument)
                return None
            if 'hatchReview.scene.traverse' in script and 'getVertexPosition' in script:
                reply = reduced_reply if state['reduced'] else rest_reply
                if reply is not self._TRUTHFUL:
                    return reply
                displayed = state['displayed_clip']
                pose = (evaluate_animation(rig, rig.clips[displayed], state['displayed_time'])['pose']
                        if displayed in rig.clips else neutral_pose(rig.skeleton))
                native = evaluate_deformation(rig, pose)
                return {mesh: native[mesh]['positions'][rows].tolist()
                        for mesh, rows in argument.items() if mesh in native}
            return state['time'] if script == 'window.hatchReview.time' else None

        page.select_option.side_effect = select_option
        page.click.side_effect = click
        page.check.side_effect = check
        page.input_value.side_effect = lambda selector: state['clip'] if selector == '#clip' else ''
        page.evaluate.side_effect = evaluate
        api = ModuleType('playwright.sync_api')
        api.sync_playwright = MagicMock()
        browser = api.sync_playwright.return_value.__enter__.return_value.chromium.launch.return_value
        browser.new_page.return_value = page
        browser.version = 'scripted'
        with patch.dict(sys.modules, {'playwright': ModuleType('playwright'), 'playwright.sync_api': api}):
            report = verify_browser(rig, viewer)
        if not rig.clips:
            self.assertFalse(any(call.args[0] == '#clip' for call in page.select_option.call_args_list))
            self.assertFalse(any(call.args[0] in ('#play', '#step') for call in page.click.call_args_list))
        selected = [call.args[1] for call in page.select_option.call_args_list if call.args[0] == '#bone']
        return report, selected

    def test_clipless_rest_samples_are_compared_and_controls_are_unexercised(self):
        rig = fixture(self.root, animated=False)
        report, _ = self.verify_with_scripted_page(rig)
        self.assertTrue(report['ok'])
        self.assertGreater(report['compared_vertices'], 0)
        self.assertEqual(report['clips'], [])
        self.assertFalse(report['ui_playback'])
        self.assertFalse(report['ui_frame_step'])
        self.assertTrue(report['ui_reduced_motion'])
        native = evaluate_deformation(rig, neutral_pose(rig.skeleton))
        displaced = {mesh.id: (native[mesh.id]['positions'] + [0.02, 0, 0]).tolist()
                     for mesh in rig.geometry.meshes}
        report, _ = self.verify_with_scripted_page(rig, rest_reply=displaced)
        self.assertFalse(report['ok'])
        self.assertGreater(report['max_vertex_error_m'], .01)

    def test_clipless_persistent_displacement_reports_both_errors(self):
        rig = fixture(self.root, animated=False)
        native = evaluate_deformation(rig, neutral_pose(rig.skeleton))
        displaced = {mesh.id: (native[mesh.id]['positions'] + [0.02, 0, 0]).tolist()
                     for mesh in rig.geometry.meshes}
        report, _ = self.verify_with_scripted_page(
            rig, rest_reply=displaced, reduced_reply=displaced)
        self.assertFalse(report['ok'])
        self.assertFalse(report['ui_reduced_motion'])
        self.assertAlmostEqual(report['max_vertex_error_m'], .02)
        self.assertAlmostEqual(report['reduced_motion_max_vertex_error_m'], .02)

    def test_clipless_reduced_displacement_fails_report(self):
        rig = fixture(self.root, animated=False)
        native = evaluate_deformation(rig, neutral_pose(rig.skeleton))
        displaced = {mesh.id: (native[mesh.id]['positions'] + [0.02, 0, 0]).tolist()
                     for mesh in rig.geometry.meshes}
        report, _ = self.verify_with_scripted_page(rig, reduced_reply=displaced)
        self.assertFalse(report['ok'])
        self.assertFalse(report['ui_reduced_motion'])
        self.assertEqual(report['max_vertex_error_m'], 0.)
        self.assertAlmostEqual(report['reduced_motion_max_vertex_error_m'], .02)

    def test_clipless_missing_or_invalid_rest_samples_fail_closed(self):
        rig = fixture(self.root, animated=False)
        mesh = rig.geometry.meshes[0]
        count = min(16, len(mesh.positions))
        for reply in (None, {}, {mesh.id: []}, {mesh.id: [[0, 0]] * count},
                      {mesh.id: [[float('nan'), 0, 0]] * count},
                      {mesh.id: [[True, 0, 0]] * count}):
            with self.subTest(reply=reply):
                with self.assertRaises(RigError) as caught:
                    self.verify_with_scripted_page(rig, rest_reply=reply)
                self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_REST')

    def test_single_bone_morph_rig_completes_with_its_only_bone_selected(self):
        rig = single_bone_fixture(self.root)
        self.assertEqual([bone['id'] for bone in rig.skeleton['bones']], ['b0'])
        self.assertEqual({track['path'] for track in rig.clips['billow']['tracks']}, {'weights'})
        report, selected = self.verify_with_scripted_page(rig)
        self.assertTrue(report['ok'])
        self.assertEqual(report['reduced_motion_mode'], 'rest')
        self.assertEqual(report['reduced_motion_max_vertex_error_m'], 0.)
        self.assertGreater(report['compared_vertices'], 0)
        self.assertEqual(selected, ['b0'])

    def test_missing_or_malformed_reduced_motion_samples_fail_closed(self):
        rig = single_bone_fixture(self.root)
        malformed = [
            None,
            [],
            'unexpected',
            {},
            {'strip': None},
            {'strip': 'bad'},
            {'strip': [[0., 0.]] * 4},
            {'strip': [[0., 0., 0.], [0., 0.]]},
            {'strip': [['x', 0., 0.]] * 4},
            {'strip': [[True, False, 0.]] * 4},
            {'strip': [[float('nan'), 0., 0.]] * 4},
        ]
        for reply in malformed:
            with self.subTest(reply=reply):
                with self.assertRaises(RigError) as caught:
                    self.verify_with_scripted_page(rig, reduced_reply=reply)
                self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_REDUCED')

    def test_reduced_motion_checks_actual_displayed_pose_for_rest_and_clip_modes(self):
        rig = single_bone_fixture(self.root)
        for mode, options in (('rest', None), ('clip', {'reduced_motion_clip': 'billow'})):
            with self.subTest(mode=mode):
                report, _ = self.verify_with_scripted_page(rig, viewer_options=options)
                self.assertEqual(report['reduced_motion_mode'], mode)
                self.assertLessEqual(report['reduced_motion_max_vertex_error_m'], .01)
                with self.assertRaises(RigError) as caught:
                    self.verify_with_scripted_page(rig, viewer_options=options, apply_reduced=False)
                self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_REDUCED')

    def test_longer_skeletons_keep_selecting_the_second_bone_and_empty_ones_fail(self):
        from rig_browser import inspected_bone
        for count in (2, 3):
            with self.subTest(bones=count):
                self.assertEqual(inspected_bone(chain_skeleton(count)), 'b1')
        with self.assertRaises(RigError) as caught:
            inspected_bone({'bones': []})
        self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_BONES')


class RigExternalIntegrationTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST')=='1','Enable HATCH_RIG_BLENDER_TEST=1 for pinned Blender integration.')
    def test_blender_inspection_uses_mesh_id_and_object_name_fallback(self):
        from rig_blender import find_blender
        worker = Path(__file__).resolve().parents[1] / 'scripts' / 'rig_blender_worker.py'
        script = Path(self.temp.name) / 'inspect_mesh.py'
        script.write_text('''import bpy, importlib.util, sys
spec = importlib.util.spec_from_file_location("worker", sys.argv[-1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
for name, mesh_id, x in [("renamed", "stable", 2), ("fallback", None, 4)]:
    mesh = bpy.data.meshes.new(name + "Data")
    mesh.from_pydata([(1, 2, 3)], [], [])
    if mesh_id is not None: mesh["hatchMeshId"] = mesh_id
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location.x = x
report = worker.inspect_scene({"samples": [{"clip": "none", "time": 0, "vertices": {"stable": [0], "fallback": [0]}}]})
assert report["samples"][0]["meshes"] == {"stable": [[3., 3., -2.]], "fallback": [[5., 3., -2.]]}, report
''', encoding='utf-8')
        result = subprocess.run([find_blender(), '--background', '--factory-startup', '--python-exit-code', '1',
                                 '--python', str(script), '--', str(worker)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST')=='1','Enable HATCH_RIG_BLENDER_TEST=1 for pinned Blender integration.')
    def test_blender_verified_morph_only_zero_hold(self):
        from rig_animation import clip_from_poses
        from rig_blender import export_blender
        mesh = self.rig.geometry.meshes[0]
        mesh.morph_defaults = {'blink': .5}
        mesh.morphs['blink']['POSITION'] *= .01
        pose = neutral_pose(self.rig.skeleton)
        pose['morphs'] = {mesh.id: {'blink': 0.}}
        clip = clip_from_poses(self.rig, 'held', [0., 1.], [pose, pose])
        self.rig.clips = {'held': clip}
        report = export_blender(self.rig, Path(self.temp.name)/'morph.blend')
        self.assertTrue(report['ok'])
        self.assertTrue(report['reopened'])
        self.assertEqual(report['compared_vertices'], 3 * len(mesh.positions))
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST')=='1','Enable HATCH_RIG_BLENDER_TEST=1 for pinned Blender integration.')
    def test_blender_reopen_has_actual_armature_and_deformation(self):
        from rig_blender import export_blender
        report=export_blender(self.rig,Path(self.temp.name)/'editable.blend');self.assertTrue(report['ok']);self.assertTrue(report['reopened'])
        self.assertLess(report['max_vertex_error_m'],.01);self.assertGreater(report['compared_vertices'],0)
        self.assertEqual(report['schema_version'],1);self.assertEqual(report['format'],'blend')
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST')=='1','Enable HATCH_RIG_BLENDER_TEST=1 for pinned Blender integration.')
    def test_blender_creation_receipt_does_not_claim_reopen(self):
        from rig_blender import export_blender
        report=export_blender(self.rig,Path(self.temp.name)/'created.blend',verify=False)
        self.assertTrue(report['ok']);self.assertFalse(report['reopened'])
        self.assertEqual(report['schema_version'],1);self.assertEqual(report['format'],'blend')
        self.assertNotIn('roundtrip_sha256',report);self.assertNotIn('compared_vertices',report)
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BLENDER_TEST')=='1','Enable HATCH_RIG_BLENDER_TEST=1 for actual Blender CPU rendering.')
    def test_blender_cpu_preview_renders_distinct_transparent_poses(self):
        from rig_blender import render_blender_preview
        from PIL import Image
        report=render_blender_preview(self.rig,Path(self.temp.name)/'rendered',clip='bend',times=[0.,.5],width=96,height=96)
        self.assertEqual(len(report['frames']),2);self.assertEqual(report['engine'],'Cycles CPU')
        images=[np.asarray(Image.open(frame['path']).convert('RGBA')) for frame in report['frames']]
        self.assertGreater(np.count_nonzero(images[0][:,:,3]),10);self.assertGreater(np.count_nonzero(images[0][:,:,3]==0),10)
        self.assertGreater(np.count_nonzero(images[0]!=images[1]),10)
    @unittest.skipUnless(os.environ.get('HATCH_RIG_BROWSER_TEST')=='1','Enable HATCH_RIG_BROWSER_TEST=1 for independent Three.js browser integration.')
    def test_browser_actual_vertices_and_ui_controls(self):
        from rig_viewer import create_review_ui
        from rig_browser import verify_browser
        path=Path(self.temp.name)/'viewer';create_review_ui(self.rig,path);report=verify_browser(self.rig,path)
        self.assertTrue(report['ok']);self.assertTrue(report['ui_playback']);self.assertTrue(report['ui_weights'])

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BROWSER_TEST')=='1','Enable HATCH_RIG_BROWSER_TEST=1 for independent Three.js browser integration.')
    def test_browser_clipless_rest_geometry_and_controls(self):
        from rig_viewer import create_review_ui
        from rig_browser import verify_browser
        rig = fixture(self.temp.name, name='clipless', animated=False)
        path = Path(self.temp.name)/'clipless-viewer'
        create_review_ui(rig, path)
        report = verify_browser(rig, path)
        self.assertTrue(report['ok'])
        self.assertGreater(report['compared_vertices'], 0)
        self.assertLessEqual(report['max_vertex_error_m'], .01)
        self.assertEqual(report['clips'], [])
        self.assertFalse(report['ui_playback'])
        self.assertFalse(report['ui_frame_step'])
        self.assertTrue(report['ui_reduced_motion'])

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BROWSER_TEST')=='1','Enable HATCH_RIG_BROWSER_TEST=1 for independent Three.js browser integration.')
    def test_browser_retarget_without_neutral_uses_evaluated_rest_pose(self):
        from rig_viewer import create_review_ui
        from rig_browser import verify_browser
        from rig_retarget import retarget_animation
        from rig_jobs import save_rig
        target=fixture(self.temp.name,name='retarget-browser',animated=False)
        result=retarget_animation(self.rig,target,'bend')
        target.clips[result['clip']['id']]=result['clip']
        save_rig(target,operation='retarget-browser-test')
        self.assertNotIn('neutral',target.clips)
        path=Path(self.temp.name)/'retarget-viewer';create_review_ui(target,path)
        report=verify_browser(target,path)
        self.assertTrue(report['ok']);self.assertTrue(report['ui_reduced_motion'])
        self.assertEqual(report['reduced_motion_mode'],'rest')
        self.assertLessEqual(report['reduced_motion_max_vertex_error_m'],.01)
        self.assertEqual({item['clip'] for item in report['clips']},set(target.clips))
        # A selector update alone is insufficient: leave the displayed animated
        # pose unchanged and confirm the independent rest comparison catches it.
        script=path/'viewer.js';original=script.read_text()
        broken=original.replace("$('clip').value=target||'';selectClip(target);", "$('clip').value=target||'';")
        self.assertNotEqual(broken,original);script.write_text(broken)
        with self.assertRaises(RigError) as caught:
            verify_browser(target,path)
        self.assertEqual(caught.exception.report['code'],'RIG_BROWSER_REDUCED')

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BROWSER_TEST')=='1','Enable HATCH_RIG_BROWSER_TEST=1 for independent Three.js browser integration.')
    def test_browser_reduced_motion_uses_configured_clip_geometry(self):
        from rig_viewer import create_review_ui
        from rig_browser import verify_browser
        from rig_animation import clip_from_poses, evaluate_animation
        for index, options in enumerate(({'clip_aliases': {'neutral': 'bend'}}, {'reduced_motion_clip': 'bend'})):
            with self.subTest(options=options):
                rig=fixture(self.temp.name,name='configured-rig-'+str(index))
                bent=evaluate_animation(rig,rig.clips['bend'],.5)['pose']
                rig.clips['bend']=clip_from_poses(rig,'bend',[0.,1.],[bent,bent])
                if index==0:
                    rest=neutral_pose(rig.skeleton)
                    rig.clips['other']=clip_from_poses(rig,'other',[0.,1.],[rest,rest])
                    del rig.clips['neutral']
                save_rig(rig,operation='configured-reduced-test')
                path=Path(self.temp.name)/('configured-'+str(index))
                create_review_ui(rig,path,**options)
                report=verify_browser(rig,path)
                self.assertEqual(report['reduced_motion_mode'],'clip')
                self.assertLessEqual(report['reduced_motion_max_vertex_error_m'],.01)
                script=path/'viewer.js';original=script.read_text()
                broken=original.replace("$('clip').value=target||'';selectClip(target);", "$('clip').value=target||'';")
                self.assertNotEqual(broken,original);script.write_text(broken)
                with self.assertRaises(RigError) as caught:
                    verify_browser(rig,path)
                self.assertEqual(caught.exception.report['code'],'RIG_BROWSER_REDUCED')
