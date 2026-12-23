"""Real pixel/closure archive roundtrip and hostile container tests."""
from pathlib import Path
import sys,json,tempfile,unittest,zipfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'tests')]
from render3d_archive import archive_render,restore_render
from render3d_contracts import Render3DError
from rig_errors import atomic_json,sha256
import test_render3d_verify as fixtures


class DeliveryFixture(unittest.TestCase):
    def delivery(self,root):
        request,result,delivery,snapshot,backend=fixtures.ImageVerification().scene_result(root)
        from render3d_verify import verify_result
        report=verify_result(request,result,delivery,snapshot_root=snapshot,expected_backend=backend)
        atomic_json(delivery/'verification.json',report)
        atomic_json(delivery/'manifest.json',{'images':result['images']})
        def ref(name):
            p=delivery/name;return {'path':name,'sha256':sha256(p),'bytes':p.stat().st_size}
        result['manifest']=ref('manifest.json')
        result['verification']={'status':'passed','verifier':report['verifier'],'evidence':ref('verification.json')}
        atomic_json(delivery/'result.json',result)
        return request,delivery,snapshot


class ArchiveProvenance(DeliveryFixture):
    """Exercise verification metadata and publication without optional pixel decoders."""
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(fixtures.ImageVerification, 'png',
            lambda _, path: path.write_bytes(b'synthetic frame')))
        self.enterContext(patch('render3d_verify._png', return_value={
            'channels': {name: {'minimum': 0, 'maximum': 1} for name in 'RGBA'}}))
        self.request, self.delivery_root, self.snapshot = self.delivery(self.root)
        self.result_path = self.delivery_root/'result.json'
        self.result = json.loads(self.result_path.read_bytes())
        self.evidence = self.delivery_root/'verification.json'
        self.archive = self.root/'film.zip'

    def archive_delivery(self):
        archive_render(self.delivery_root, self.archive, request=self.request, snapshot_root=self.snapshot)

    def test_changed_result_backend_fails_creation_and_restore(self):
        self.result['backend']['device'] = 'different-device'
        atomic_json(self.result_path, self.result)
        with self.assertRaises(Render3DError) as caught:
            self.archive_delivery()
        self.assertEqual(caught.exception.report['category'], 'verification-failed')
        self.assertFalse(self.archive.exists())

        # Model an older writer that only checked the evidence file hash.
        with patch('render3d_archive.verify_delivery'):
            self.archive_delivery()
        destination = self.root/'restored'
        with self.assertRaises(Render3DError) as caught:
            restore_render(self.archive, destination)
        self.assertEqual(caught.exception.report['category'], 'verification-failed')
        self.assertFalse(destination.exists())

    def replace_evidence(self, value):
        atomic_json(self.evidence, value)
        self.result['verification']['evidence'].update(
            sha256=sha256(self.evidence), bytes=self.evidence.stat().st_size)
        atomic_json(self.result_path, self.result)

    def test_evidence_must_retain_exact_bytes(self):
        self.evidence.write_bytes(self.evidence.read_bytes().replace(b'\n', b' '))
        with self.assertRaises(Render3DError) as caught:
            self.archive_delivery()
        self.assertEqual(caught.exception.report['category'], 'corrupt-output')
        self.assertFalse(self.archive.exists())

    def test_rehashed_evidence_must_match_delivery(self):
        original = json.loads(self.evidence.read_bytes())
        for key, value in [('status', 'failed'), ('kind', 'other'), ('schema_version', True),
                           ('request_sha256', '0'*64), ('snapshot_sha256', '0'*64),
                           ('settings_sha256', '0'*64), ('verifier', dict(original['verifier'], platform='other'))]:
            with self.subTest(key=key):
                self.archive = self.root/(key+'.zip')
                self.replace_evidence({**original, key: value})
                with self.assertRaises(Render3DError) as caught:
                    self.archive_delivery()
                self.assertEqual(caught.exception.report['category'], 'verification-failed')
                self.assertFalse(self.archive.exists())

    def test_prior_verifier_is_preserved_across_platforms(self):
        prior = json.loads(self.evidence.read_bytes())
        prior['verifier']['platform'] = 'original-worker'
        self.result['verification']['verifier'] = prior['verifier']
        self.replace_evidence(prior)
        self.archive_delivery()
        destination = self.root/'restored'
        fresh = restore_render(self.archive, destination)
        self.assertNotEqual(fresh['verifier'], prior['verifier'])
        self.assertEqual((destination/'verification.json').read_bytes(), self.evidence.read_bytes())


@unittest.skipUnless(fixtures.DEPENDENCIES,'optional render decoders unavailable')
class Archives(DeliveryFixture):
    def test_roundtrip_preserves_actual_pixels_and_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            report=restore_render(root/'film.zip',root/'restored')
            self.assertEqual(report['decoded_frames'],2)
            self.assertEqual((delivery/'frames/000000.png').read_bytes(),(root/'restored/frames/000000.png').read_bytes())
            self.assertEqual((snapshot/'snapshot.json').read_bytes(),(root/'restored/snapshot/snapshot.json').read_bytes())
            with self.assertRaises(Render3DError):restore_render(root/'film.zip',root/'restored')

    def test_unlisted_traversal_and_tampering_fail_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            with zipfile.ZipFile(root/'film.zip') as original:records=[(i.filename,original.read(i)) for i in original.infolist()]
            for mode in ('traversal','corrupt','alias'):
                path=root/(mode+'.zip')
                with zipfile.ZipFile(path,'w') as archive:
                    for name,data in records:
                        if mode=='corrupt' and name.endswith('000000.png'):data=b'bad'
                        archive.writestr(name,data)
                    if mode=='traversal':archive.writestr('../escape',b'bad')
                    if mode=='alias':archive.writestr('payload/FRAMES/x',b'bad')
                with self.subTest(mode=mode),self.assertRaises(Render3DError):restore_render(path,root/mode)
                self.assertFalse((root/mode).exists())

    def test_racing_restore_destination_survives(self):
        import render3d_archive
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            archive_render(delivery,root/'film.zip',request=request,snapshot_root=snapshot)
            destination=root/'race';rename=render3d_archive._rename_no_replace
            def race(source,target):
                destination.mkdir();(destination/'user').write_text('retain');return rename(source,target)
            with patch('render3d_archive._rename_no_replace',side_effect=race):
                with self.assertRaises(Render3DError):restore_render(root/'film.zip',destination)
            self.assertEqual((destination/'user').read_text(),'retain')

    @unittest.skipUnless(hasattr(__import__('os'),'mkfifo'),'FIFO support required')
    def test_inventoried_file_replaced_with_fifo_rejects_without_blocking(self):
        import os
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'source';source.mkdir()
            item=source/'file';item.write_bytes(b'original')
            inventory=module._inventory(source)
            item.unlink();os.mkfifo(item)
            with self.assertRaises(Render3DError):
                module._copy_file(item,root/'target',inventory[0])

    @unittest.skipUnless(hasattr(__import__('os'),'mkfifo'),'FIFO support required')
    def test_restore_archive_replaced_with_fifo_rejects_without_blocking(self):
        import os
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);request,delivery,snapshot=self.delivery(root)
            path=root/'film.zip';archive_render(delivery,path,request=request,snapshot_root=snapshot)
            original=module._open_archive
            def replace(name):
                path.unlink();os.mkfifo(path);return original(name)
            with patch('render3d_archive._open_archive',side_effect=replace):
                with self.assertRaises(Render3DError):restore_render(path,root/'restored')
            self.assertFalse((root/'restored').exists())

    def test_oversized_central_directory_rejects_before_zipfile_allocation(self):
        import struct
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);path=root/'huge.zip'
            with path.open('wb') as stream:
                stream.seek(1024**3)
                stream.write(struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,65535,65535,1024**3,0,0))
            with patch('render3d_archive.zipfile.ZipFile',side_effect=AssertionError('must not allocate')):
                with self.assertRaises(Render3DError):restore_render(path,root/'restored')

    def test_forged_entry_count_rejected_before_zipfile_allocation(self):
        import struct
        import render3d_archive as module
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'forged.zip'
            header=bytearray(46);header[:4]=b'PK\x01\x02';struct.pack_into('<H',header,28,1)
            central=(bytes(header)+b'x')*10
            path.write_bytes(central+struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,1,1,len(central),0,0))
            with patch('render3d_archive.zipfile.ZipFile',side_effect=AssertionError('must not allocate')):
                with self.assertRaises(Render3DError):restore_render(path,Path(temporary)/'result')
