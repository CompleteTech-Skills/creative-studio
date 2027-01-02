"""Real 3D triangle pixels enter the existing reviewed 2D import lifecycle."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
from PIL import Image

import hatch
import rig_2d_bridge as bridge
from fixture_workflow import small_profile
from rig_errors import RigError, sha256
from rig_models import rig_signature
from rig_test_helpers import fixture


class Rig2DBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.home=Path(self.temp.name)
        self.rig=fixture(self.home)
        self.run=self.home/'run2d';self.prepare(self.run)
        self.profile=self.run/'profile.json'

    def prepare(self, root, definition=None):
        profile=self.home/(root.name+'-profile.json');hatch.atomic(profile,definition or small_profile())
        hatch.prepare(root,argparse.Namespace(replace_inputs=False,fixture_mode=True,profile=str(profile),
            pet_name='Native triangle fixture',pet_notes='Synthetic bridge test, not production artwork.',
            reference=[],avoid=[],require=[],brand_source=[]))

    def render(self, name, job='jump', **kwargs):
        options=dict(width=96,height=96);options.update(kwargs)
        return bridge.render_bridge(self.rig.root,self.home/name,profile=self.profile,job=job,clip='bend',
            expected_rig_sha256=rig_signature(self.rig.manifest),**options)

    def base(self):
        result=self.render('base-render',job='base')
        imported=bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],
            note='Synthetic base fixture imported to exercise review gate only.')
        self.assertTrue(imported['visual_review_required'])
        data=hatch.manifest(self.run)
        hatch.record_base_review(self.run,data,'Synthetic gate setup; no production visual approval.',True)

    def test_bridge_deadline_stops_preview_before_encoding(self):
        from rig_skinning import evaluate_deformation
        limit=self.rig.manifest['limits']['timeout_seconds']
        with patch.object(bridge.clock,'monotonic',return_value=0) as now:
            def bounds(*args,**kwargs):
                now.return_value=limit*.9
                return evaluate_deformation(*args,**kwargs)
            def preview(*args,**kwargs):
                now.return_value=limit
                return evaluate_deformation(*args,**kwargs)
            with patch('rig_render.evaluate_deformation',preview), patch('rig_skinning.evaluate_deformation',bounds), \
                    patch.object(Image.Image,'save',side_effect=AssertionError('late frame encoded')), \
                    self.assertRaises(RigError) as error:
                self.render('expired',job='base')
        self.assertEqual(error.exception.report['code'],'RIG_BRIDGE_TIMEOUT')
        self.assertFalse((self.home/'expired').exists())

    def test_bridge_timeout_during_metadata_prevents_publication(self):
        renderer=bridge._renderer
        with patch.object(bridge.clock,'monotonic',return_value=0) as now:
            def slow_renderer_record():
                now.return_value=self.rig.manifest['limits']['timeout_seconds']
                return renderer()
            with patch.object(bridge,'_renderer',slow_renderer_record), self.assertRaises(RigError) as error:
                self.render('late',job='base')
        self.assertEqual(error.exception.report['code'],'RIG_BRIDGE_TIMEOUT')
        self.assertFalse((self.home/'late').exists())

    def test_decoder_change_invalidates_bridge(self):
        result=self.render('decoder',job='base')
        def changed_hash(path):
            return '0'*64 if Path(path).name=='lookdev_textures.py' else sha256(path)
        with patch.object(bridge,'sha256',side_effect=changed_hash), self.assertRaises(RigError) as error:
            bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        self.assertEqual(error.exception.report['code'],'RIG_BRIDGE_STALE')

    def test_textured_bridge_verification_and_import_preserve_renderer_description(self):
        from io import BytesIO
        from rig_models import TextureImage
        from test_rig_skinning import test_geometry

        geometry=test_geometry()
        image=Image.new('RGBA',(1,1),(255,0,0,255));encoded=BytesIO();image.save(encoded,format='PNG')
        geometry.images=[TextureImage('red.png','image/png',encoded.getvalue())]
        geometry.textures=[dict(source=0)]
        geometry.meshes[0].attributes['TEXCOORD_0']=np.zeros((4,2))
        geometry.materials[0]['pbrMetallicRoughness']=dict(baseColorTexture=dict(index=0))
        with patch('rig_test_helpers.test_geometry',return_value=geometry):
            self.rig=fixture(self.home,name='textured')
        result=self.render('textured-bridge',job='base',camera='front')
        info=bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        for module in ('rig_import.py','rig_load_limits.py'):
            with self.subTest(module=module):
                def changed_hash(path):
                    return '0'*64 if Path(path).name==module else sha256(path)
                with patch.object(bridge,'sha256',side_effect=changed_hash), self.assertRaises(RigError) as error:
                    bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
                self.assertEqual(error.exception.report['code'],'RIG_BRIDGE_STALE')
        self.assertIn('TEXCOORD_0',info['renderer']['materials'])
        self.assertIn('nearest',info['renderer']['materials'])
        with Image.open(Path(result['path'])/info['frames'][0]['path']) as frame:
            pixels=np.asarray(frame)
            self.assertTrue(np.any((pixels[:,:,0]>100)&(pixels[:,:,1]==0)&(pixels[:,:,3]==255)))
        bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='Textured fixture.')
        receipt=hatch.job_for(hatch.manifest(self.run),'base')['import_receipt']
        self.assertEqual(receipt['rig_2d_bridge']['manifest']['renderer'],info['renderer'])

    def test_base_import_uses_admitted_descriptor_and_verified_inputs(self):
        import source_interface

        result=self.render('base-snapshot',job='base')
        read_input_at=source_interface.read_input_at

        def replace_after_read(path,label):
            snapshot=read_input_at(path,label)
            Path(path).write_bytes(b'{}')
            return snapshot

        with patch.object(source_interface,'read_input_at',side_effect=replace_after_read) as read, \
             patch.object(source_interface,'import_source',wraps=source_interface.import_source) as handoff, \
             patch.object(hatch,'select_base',wraps=hatch.select_base) as select, \
             patch.object(hatch,'inputs',wraps=hatch.inputs) as inputs:
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],
                                 note='Synthetic base snapshot test.')
        read.assert_called_once()
        for call in (select.call_args,inputs.call_args):
            self.assertIs(call.kwargs['profile'],handoff.call_args.kwargs['verified_profile'])
            self.assertIs(call.kwargs['request'],handoff.call_args.kwargs['verified_request'])
        receipt=hatch.job_for(hatch.manifest(self.run),'base')['import_receipt']
        self.assertEqual(receipt['descriptor_sha256'],result['manifest']['descriptor_sha256'])

    def test_real_triangle_frames_import_with_exact_timing_and_portable_lineage(self):
        self.base();result=self.render('motion-render')
        info=result['manifest']
        self.assertEqual([f['time'] for f in info['frames']],[[0,1],[1,25],[11,100]])
        self.assertEqual([f['duration_ms'] for f in info['frames']],[40,70,90])
        self.assertEqual(info['visual_review'],'pending')
        frames=[]
        for record in info['frames']:
            with Image.open(Path(result['path'])/record['path']) as image:frames.append(np.asarray(image).copy())
        self.assertTrue(any(np.any(frame[:,:,3]) for frame in frames))
        self.assertTrue(np.any(frames[0]!=frames[-1]),'native joint motion must move rendered pixels')
        imported=bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],
            note='Synthetic geometry sequence; requires separate visual review.')
        self.assertFalse(imported['imagegen_output']);self.assertEqual(imported['review_status'],'pending')
        data=hatch.manifest(self.run);job=hatch.job_for(data,'jump')
        self.assertNotIn('generation_receipt',job)
        self.assertEqual(job['import_receipt']['rig_2d_bridge']['manifest'],info)
        self.assertEqual(job['import_receipt']['rig_2d_bridge']['target_constraints']['request_sha256'],
                         sha256(self.run/'pet_request.json'))
        self.assertNotIn('.rig-2d-import-',json.dumps(job['import_receipt']))
        with Image.open(self.run/job['output_path']) as strip:
            np.testing.assert_array_equal(np.asarray(strip),np.concatenate(frames,axis=1))
        self.assertFalse(hatch.status(self.run,data)['reviewed'])
        self.assertEqual(sha256(self.profile),info['profile_sha256'])
        from portable_runs import archive_run,restore_run
        archive=self.home/'portable.zip';archive_run(self.run,data,archive)
        restored=self.home/'restored';restore_run(archive,restored)
        restored_job=hatch.job_for(hatch.manifest(restored),'jump')
        self.assertEqual(restored_job['import_receipt']['rig_2d_bridge'],job['import_receipt']['rig_2d_bridge'])
        with Image.open(restored/restored_job['output_path']) as image:
            np.testing.assert_array_equal(np.asarray(image),np.concatenate(frames,axis=1))

    def test_textured_bridge_preserves_materials_in_import_receipt(self):
        from test_rig_render import card_rig, texture
        card=card_rig((0,texture([(255,0,0,128)]),dict(alphaMode='BLEND')))
        with patch('rig_test_helpers.test_geometry',return_value=card.geometry):
            self.rig=fixture(self.home,name='textured')
        result=self.render('textured-base',job='base')
        info=result['manifest']
        with Image.open(Path(result['path'])/info['frames'][0]['path']) as image:
            self.assertTrue(np.any(np.asarray(image)[:,:,3]==128))
        self.assertIn('baseColorTexture',info['renderer']['materials'])
        bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],
                             note='Synthetic textured card for lineage testing.')
        job=hatch.job_for(hatch.manifest(self.run),'base')
        self.assertEqual(job['import_receipt']['rig_2d_bridge']['manifest']['renderer'],info['renderer'])

    def test_textured_multi_frame_bridge_decodes_textures_once(self):
        import rig_render
        from test_rig_render import card_rig, texture
        card=card_rig((0,texture([(255,0,0,128)]),dict(alphaMode='BLEND')))
        with patch('rig_test_helpers.test_geometry',return_value=card.geometry):
            self.rig=fixture(self.home,name='textured')
        with patch.object(rig_render,'_decode_rgba',wraps=rig_render._decode_rgba) as decode:
            result=self.render('textured-jump',job='jump')
        self.assertEqual(decode.call_count,1)
        info=result['manifest']
        self.assertEqual(len(info['frames']),3)
        for frame in info['frames']:
            with Image.open(Path(result['path'])/frame['path']) as image:
                self.assertTrue(np.any(np.asarray(image)[:,:,3]==128))
        bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])

    def test_textured_bridge_deadline_includes_texture_decoding(self):
        import rig_render
        from test_rig_render import BLUE, GREEN, RED, card_rig, texture
        original_decode=rig_render._decode_rgba
        for case,colors,step,expected_decodes in (
            ('between-images',(RED,GREEN,BLUE),.6,2),
            ('after-last-image',(RED,),2.,1),
        ):
            with self.subTest(case=case):
                card=card_rig(*[(i*.1,texture([color]),{}) for i,color in enumerate(colors)])
                with patch('rig_test_helpers.test_geometry',return_value=card.geometry):
                    self.rig=fixture(self.home,name=f'timeout-{case}')
                self.rig.manifest['limits']['timeout_seconds']=1
                hatch.atomic(self.rig.root/'rig.json',self.rig.manifest)
                now=[0.]
                def slow_decode(data,size):
                    result=original_decode(data,size)
                    now[0]+=step
                    return result
                output=self.home/f'bridge-timeout-{case}'
                with patch.object(bridge.clock,'monotonic',side_effect=lambda:now[0]), \
                        patch.object(rig_render,'_decode_rgba',side_effect=slow_decode) as decode, \
                        patch.object(rig_render,'_frame_bounds',side_effect=AssertionError('bounds ran after timeout')):
                    with self.assertRaises(RigError) as caught:
                        bridge.render_bridge(self.rig.root,output,profile=self.profile,job='base',clip='bend',
                                             expected_rig_sha256=rig_signature(self.rig.manifest),width=64,height=64)
                self.assertEqual(caught.exception.report['code'],'RIG_BRIDGE_TIMEOUT')
                self.assertEqual(decode.call_count,expected_decodes)
                self.assertFalse(output.exists())
                self.assertFalse(list(self.home.glob('.rig-2d-*')))

    def test_bridge_releases_bounds_positions_before_next_deformation(self):
        import rig_render
        import rig_skinning
        class TrackedArray(np.ndarray):
            pass
        original=rig_skinning.evaluate_deformation
        pending=[];calls=0
        def tracked(rig,pose=None,*,normals=False):
            nonlocal calls
            calls+=1
            self.assertTrue(all(ref() is None for ref in pending),
                            'Previous bounds positions remained alive during next deformation.')
            pending.clear()
            result=original(rig,pose,normals=normals)
            if not normals:
                for record in result.values():
                    positions=record['positions'].view(TrackedArray)
                    record['positions']=positions
                    pending.append(weakref.ref(positions))
            return result
        with patch.object(rig_skinning,'evaluate_deformation',side_effect=tracked), \
                patch.object(rig_render,'evaluate_deformation',side_effect=tracked):
            result=self.render('bounds-release',job='jump')
        self.assertEqual(calls,2*len(result['manifest']['frames']))

    def test_state_import_requires_existing_base_review(self):
        result=self.render('unreviewed-state');before=(self.run/'imagegen-jobs.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'base-review'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)

    def test_frame_tampering_and_changed_rig_fail_before_import(self):
        result=self.render('tamper')
        frame=Path(result['path'])/result['manifest']['frames'][0]['path'];frame.write_bytes(b'changed')
        with self.assertRaises(RigError):bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        result=self.render('stale')
        original=(self.rig.root/'rig.json').read_bytes()
        manifest=json.loads(original);manifest['version']='1.0.99'
        (self.rig.root/'rig.json').write_text(json.dumps(manifest))
        with self.assertRaises(RigError):bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        (self.rig.root/'rig.json').write_bytes(original)

    def test_json_snapshot_accepts_a_canonical_root_reached_by_alias(self):
        root=self.home/'json-root';root.mkdir();payload=root/'value.json'
        payload.write_text('{"fixture": true}')
        alias=self.home/'json-alias'
        try:
            alias.symlink_to(root,target_is_directory=True)
        except OSError as error:
            if os.name=='nt' and getattr(error,'winerror',None)==1314:
                self.skipTest('Windows symlink creation privilege is unavailable: '+str(error))
            raise
        value,digest=bridge._captured_json(alias,'value.json',sha256(payload))
        self.assertEqual(value,{'fixture':True});self.assertEqual(digest,sha256(payload))

    def test_verification_decodes_the_same_manifest_bytes_it_authenticates(self):
        result=self.render('manifest-race');path=Path(result['path'])/'bridge.json'
        original=bridge.decode_json;changed=deepcopy(result['manifest']);changed['camera']='back'
        def replace_after_capture(payload):
            if json.loads(payload).get('kind')=='hatch-rig-2d-bridge':
                path.write_text(json.dumps(changed))
            return original(payload)
        with patch.object(bridge,'decode_json',side_effect=replace_after_capture):
            verified=bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        self.assertEqual(verified['camera'],'three-quarter')
        self.assertNotEqual(sha256(path),result['sha256'])
        with self.assertRaises(RigError):
            bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])

    def test_profile_duration_budget_and_stale_revision_are_rejected(self):
        with self.assertRaises(RigError):self.render('oversized',width=2048,height=2048)
        with self.assertRaises(RigError):self.render('short-clip',start_time='9/10')
        with self.assertRaises(RigError):bridge.render_bridge(self.rig.root,self.home/'stale-render',
            profile=self.profile,job='jump',clip='bend',expected_rig_sha256='0'*64)
        result=self.render('other-profile');other=self.home/'other-run'
        definition=small_profile();definition['states'][0]['durations']=[50,70,90];self.prepare(other,definition)
        with self.assertRaisesRegex(RigError,'different exact profile'):
            bridge.import_bridge(self.rig.root,result['path'],other,expected_sha256=result['sha256'],note='test')

    def change_rig(self):
        path=self.rig.root/'rig.json'
        manifest=json.loads(path.read_bytes())
        manifest['version']='1.0.99'
        hatch.atomic(path,manifest)

    def test_rig_change_during_staging_prevents_import(self):
        result=self.render('staging',job='base')
        before=(self.run/'imagegen-jobs.json').read_bytes()
        authenticate=bridge._authenticated
        def swap(root,name,*args):
            payload=authenticate(root,name,*args)
            if name=='frame-0000.png' and list(self.home.glob('.rig-2d-import-*')):
                self.change_rig()
            return payload
        with patch.object(bridge,'_authenticated',side_effect=swap), self.assertRaises(RigError):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)

    def test_native_lock_covers_generated_save(self):
        from rig_errors import job_lock
        result=self.render('locked',job='base')
        save=hatch.save
        def check_lock(root,data):
            if hatch.job_for(data,'base')['status']=='generated':
                with self.assertRaises(RigError) as busy, job_lock(self.rig.root):
                    self.fail('native writer acquired lock during import')
                self.assertEqual(busy.exception.report['code'],'RIG_BUSY')
            save(root,data)
        with patch.object(hatch,'save',side_effect=check_lock):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')

    def test_unlocked_rig_edit_before_generated_save_prevents_commit(self):
        result=self.render('late',job='base')
        inputs=hatch.inputs
        def swap(root,job,**kwargs):
            hashes=inputs(root,job,**kwargs)
            if job.get('import_receipt'):
                self.change_rig()
            return hashes
        with patch.object(hatch,'inputs',side_effect=swap), self.assertRaises(RigError):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertNotEqual(hatch.job_for(hatch.manifest(self.run),'base')['status'],'generated')

    def test_request_swap_at_import_handoff_prevents_mutation(self):
        import source_interface
        result=self.render('handoff',job='base')
        before=(self.run/'imagegen-jobs.json').read_bytes()
        request=self.run/'pet_request.json'
        importer=source_interface.import_source
        def swap(*args,**kwargs):
            hatch.atomic(request,dict(hatch.read(request),pet_notes='Changed notes'))
            return importer(*args,**kwargs)
        with patch.object(source_interface,'import_source',side_effect=swap), self.assertRaisesRegex(ValueError,'request'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)
        self.assertFalse((self.run/'references/canonical-base.png').exists())

    def test_transient_request_swap_during_hashing_prevents_commit(self):
        result=self.render('transient',job='base')
        request=self.run/'pet_request.json'
        original=request.read_bytes()
        inputs=hatch.inputs
        def swap(root,job,**kwargs):
            if not job.get('import_receipt'):
                return inputs(root,job,**kwargs)
            hatch.atomic(request,dict(json.loads(original),pet_notes='Changed notes'))
            try:
                return inputs(root,job,**kwargs)
            finally:
                request.write_bytes(original)
        with patch.object(hatch,'inputs',side_effect=swap), self.assertRaisesRegex(ValueError,'request'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertNotEqual(hatch.job_for(hatch.manifest(self.run),'base')['status'],'generated')

    def test_profile_swap_during_staging_prevents_import(self):
        self.base()
        result=self.render('staging')
        before=(self.run/'imagegen-jobs.json').read_bytes()
        changed=small_profile()
        changed['states'][1]['durations']=[50,70,90]
        authenticate=bridge._authenticated
        def swap(root,name,*args):
            payload=authenticate(root,name,*args)
            if name=='frame-0000.png' and list(self.home.glob('.rig-2d-import-*')):
                hatch.atomic(self.profile,changed)
            return payload
        with patch.object(bridge,'_authenticated',side_effect=swap), self.assertRaisesRegex(ValueError,'profile'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertNotEqual(sha256(self.profile),result['manifest']['profile_sha256'])
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)
        self.assertFalse((self.run/hatch.job_for(hatch.manifest(self.run),'jump')['output_path']).exists())

    def test_profile_swap_before_generated_save_prevents_commit(self):
        self.base()
        result=self.render('late')
        changed=small_profile()
        changed['states'][1]['durations']=[50,70,90]
        inputs=hatch.inputs
        def swap(root,job,**kwargs):
            hashes=inputs(root,job,**kwargs)
            if job['id']=='jump':
                hatch.atomic(self.profile,changed)
            return hashes
        with patch.object(hatch,'inputs',side_effect=swap), self.assertRaisesRegex(ValueError,'profile'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertNotEqual(sha256(self.profile),result['manifest']['profile_sha256'])
        job=hatch.job_for(hatch.manifest(self.run),'jump')
        self.assertNotEqual(job['status'],'generated')
        self.assertNotIn('import_receipt',job)

    def test_invalid_bounds_rejected_before_import(self):
        result=self.render('bounds',job='base')
        path=Path(result['path'])/'bridge.json'
        before=(self.run/'imagegen-jobs.json').read_bytes()
        vector=[0,0,0]
        for bounds in ([0]*100, [vector], [vector,vector,vector], [vector,[1,2]],
                       [vector,[1,2,3,4]], [vector,[1,False,3]], [vector,[1,'2',3]],
                       [vector,[1,2,-1]], [vector,[1,float('inf'),3]]):
            with self.subTest(bounds=bounds):
                path.write_text(json.dumps(dict(result['manifest'],bounds=bounds)))
                with self.assertRaises(RigError):
                    bridge.import_bridge(self.rig.root,path.parent,self.run,expected_sha256=sha256(path),note='test')
                self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)

    def test_start_time_rejects_exponents_before_fraction(self):
        for value in ('1e1000000000','1E-1000000000','0.1e+2'):
            with self.subTest(value=value), patch.object(bridge,'Fraction',return_value=0) as fraction:
                with self.assertRaises(ValueError):
                    bridge._time(value)
                fraction.assert_not_called()
        self.assertEqual(bridge._time('.25'),bridge._time('1/4'))

    def test_publication_preserves_racing_destination(self):
        publish=bridge._rename_no_replace
        def race(stage,destination):
            destination.mkdir();(destination/'keep').write_bytes(b'other writer')
            publish(stage,destination)
        with patch.object(bridge,'_rename_no_replace',side_effect=race):
            with self.assertRaises(FileExistsError):self.render('racing')
        self.assertEqual((self.home/'racing/keep').read_bytes(),b'other writer')
        self.assertFalse(list(self.home.glob('.rig-2d-*')))

    def test_import_captures_bytes_before_legacy_importer_reopens_them(self):
        self.base();result=self.render('captured')
        import source_interface
        original=source_interface.import_source
        def race(root,data,job,descriptor,note,**kwargs):
            # The public originals change after capture; private verified bytes
            # are the source actually consumed by the legacy importer.
            for record in result['manifest']['frames']:
                (Path(result['path'])/record['path']).write_bytes(b'changed concurrently')
            return original(root,data,job,descriptor,note,**kwargs)
        with patch.object(source_interface,'import_source',side_effect=race):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        data=hatch.manifest(self.run);job=hatch.job_for(data,'jump')
        with Image.open(self.run/job['output_path']) as image:self.assertEqual(image.size,(288,96))
        self.assertEqual([f['sha256'] for f in job['import_receipt']['files']],
                         [f['sha256'] for f in result['manifest']['frames']])

    def test_malformed_frames_and_unsafe_paths_reject_with_no_2d_mutation(self):
        result=self.render('malformed');path=Path(result['path'])/'bridge.json'
        original=result['manifest'];before=(self.run/'imagegen-jobs.json').read_bytes()
        for mutation in (lambda m:m.update(frames=[None]),
                         lambda m:m['frames'][0].update(path='../escape.png'),
                         lambda m:m.update(width=10**20),
                         lambda m:m['frames'][0].update(time=[-1,1])):
            value=deepcopy(original);mutation(value);path.write_text(json.dumps(value))
            with self.assertRaises(RigError):bridge.verify_bridge(self.rig.root,path.parent,expected_sha256=sha256(path))
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)

    def test_first_generated_save_has_complete_receipt_and_history(self):
        result=self.render('interrupted',job='base')
        save=hatch.save
        def interrupt(root,data):
            save(root,data)
            if hatch.job_for(data,'base')['status']=='generated':
                raise OSError('interrupted after save')
        with patch.object(hatch,'save',side_effect=interrupt), self.assertRaisesRegex(OSError,'interrupted'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        job=hatch.job_for(hatch.manifest(self.run),'base')
        receipt=job['import_receipt']
        self.assertEqual(job['history'][-1]['receipt'],receipt)
        self.assertEqual(receipt['files'][0]['origin_path'],str(Path(result['path']).resolve()/'frame-0000.png'))
        self.assertEqual(receipt['rig_2d_bridge']['manifest'],result['manifest'])

    def test_matching_run_hash_cannot_override_verified_timing(self):
        result=self.render('different-times')
        self.run=self.home/'other'
        definition=small_profile()
        definition['states'][1]['durations']=[50,70,90]
        self.prepare(self.run,definition)
        self.profile=self.run/'profile.json'
        self.base()
        path=Path(result['path'])/'bridge.json'
        result['manifest']['profile_sha256']=sha256(self.profile)
        hatch.atomic(path,result['manifest'])
        before=(self.run/'imagegen-jobs.json').read_bytes()
        with self.assertRaisesRegex(RigError,'different exact profile'):
            bridge.import_bridge(self.rig.root,path.parent,self.run,expected_sha256=sha256(path),note='test')
        self.assertEqual((self.run/'imagegen-jobs.json').read_bytes(),before)

    def test_missing_digest_never_disables_authentication(self):
        result=self.render('unpinned',job='base')
        path=Path(result['path'])/'bridge.json'
        with self.assertRaises(RigError):
            bridge.verify_bridge(self.rig.root,path.parent,expected_sha256=None)
        for key in result['manifest']:
            if key.endswith('_sha256'):
                with self.subTest(key=key):
                    hatch.atomic(path,{**result['manifest'],key:None})
                    with self.assertRaises(RigError):
                        bridge.verify_bridge(self.rig.root,path.parent,expected_sha256=sha256(path))

    def test_verify_decodes_authenticated_frame_after_replacement(self):
        result=self.render('image-race',job='base')
        frame=Path(result['path'])/'frame-0000.png'
        original=frame.read_bytes()
        image_open=Image.open
        def race(source,*args,**kwargs):
            Image.new('RGBA',(96,96),'red').save(frame)
            self.assertEqual(source.read(),original)
            source.seek(0)
            return image_open(source,*args,**kwargs)
        with patch.object(Image,'open',side_effect=race) as opened:
            bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        opened.assert_called_once()
        self.assertNotEqual(frame.read_bytes(),original)

    def test_verify_checks_frame_budget_before_read(self):
        result=self.render('byte-budget',job='base')
        open_payload=bridge.open_payload
        checked=[]
        @contextmanager
        def guard(root,name):
            with open_payload(root,name) as (stream,info):
                if name.endswith('.png'):
                    checked.append(name)
                    with patch.object(stream,'read',side_effect=AssertionError('oversized frame read')):
                        yield stream,info
                else:
                    yield stream,info
        with patch.object(bridge,'MAX_SOURCE_BYTES',1), patch.object(bridge,'open_payload',guard):
            with self.assertRaisesRegex(RigError,'byte budget'):
                bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])
        self.assertEqual(checked,['frame-0000.png'])

    def test_pending_prepare_recovered_before_profile_check(self):
        result=self.render('pending',job='base')
        stage=self.home/'.run2d-prepare-pending'
        backup=self.home/'run2d.previous-pending'
        journal=self.home/'.run2d.prepare.json'
        definition=small_profile()
        definition['states'][0]['durations']=[50,70,90]
        self.prepare(stage,definition)
        previous=sha256(self.run/'imagegen-jobs.json')
        replacement=hatch.manifest(stage)['run_id']
        hatch.atomic(journal,dict(stage=str(stage),backup=str(backup),run_id=replacement,
                                  previous_manifest_hash=previous))
        with self.assertRaisesRegex(RigError,'different exact profile'):
            bridge.import_bridge(self.rig.root,result['path'],self.run,expected_sha256=result['sha256'],note='test')
        self.assertFalse(journal.exists())
        self.assertEqual(hatch.manifest(self.run)['run_id'],replacement)
        self.assertEqual(sha256(backup/'imagegen-jobs.json'),previous)

    def test_render_returns_digest_from_before_publication(self):
        publish=bridge._rename_no_replace
        def race(stage,destination):
            self.staged_digest=sha256(stage/'bridge.json')
            publish(stage,destination)
            path=destination/'bridge.json'
            hatch.atomic(path,{**json.loads(path.read_bytes()),'camera':'back'})
        with patch.object(bridge,'_rename_no_replace',side_effect=race):
            result=self.render('published',job='base')
        self.assertEqual(result['sha256'],self.staged_digest)
        with self.assertRaises(RigError):
            bridge.verify_bridge(self.rig.root,result['path'],expected_sha256=result['sha256'])

    def test_render_null_destination_does_not_create_parents(self):
        for destination in (self.home/'missing'/'out\0tail', self.home/'missing\0tail'/'out'):
            with self.subTest(destination=destination):
                with self.assertRaisesRegex(ValueError,'null byte'):
                    bridge.render_bridge(self.rig.root,destination,profile=self.profile,job='base',clip='bend',
                                         expected_rig_sha256=rig_signature(self.rig.manifest),width=96,height=96)
                self.assertFalse((self.home/'missing').exists())

    def test_skill_links_bridge_guide(self):
        root=Path(__file__).resolve().parents[1]
        skill=(root/'SKILL.md').read_text(encoding='utf-8')
        reference_map=skill.split('## Reference map\n',1)[1].split('\n## ',1)[0]
        for guide in ('references/rig-2d-bridge.md','references/continuity-temporal.md'):
            with self.subTest(guide=guide):
                self.assertTrue((root/guide).is_file())
                self.assertIn(']('+guide+')',reference_map)
