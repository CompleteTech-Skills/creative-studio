"""Corrupt transport/container failures stay structured without masking bugs."""
from contextlib import redirect_stdout
import hashlib
import errno
import importlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from rig_errors import RigError
from rig_models import load_rig,rig_signature
from rig_package import package_rig,restore_rig
from rig_skinning import evaluate_deformation
from rig_test_helpers import fixture


def corrupt_member(payload, *, codec=None, first_byte=None, member_name='inventory.json', data_offset=0):
    result=bytearray(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        member=archive.getinfo(member_name)
        local=member.header_offset
        name_size,extra_size=struct.unpack_from('<HH',result,local+26)
        data=local+30+name_size+extra_size
        if codec is not None:
            struct.pack_into('<H',result,local+8,codec)
            central=result.index(b'PK\x01\x02')
            struct.pack_into('<H',result,central+10,codec)
        elif first_byte is not None:result[data+data_offset]=first_byte
        else:result[data+data_offset]^=1
    return bytes(result)


def inventory_archive(compression=zipfile.ZIP_STORED):
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w',compression=compression) as archive:
        archive.writestr('inventory.json',json.dumps(dict(schema_version=1,kind='hatch-3d-rig-package',rig_sha256='0'*64,files=[])))
    return stream.getvalue()


def rewrite_zip(payload, method, *, replacements=None):
    replacements = {} if replacements is None else replacements
    output=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(payload)) as source,zipfile.ZipFile(output,'w',compression=method) as target:
        for name in source.namelist():
            data = replacements[name] if name in replacements else source.read(name)
            target.writestr(name, data)
    return output.getvalue()


def native_package(original, method, *, corrupt=None, metadata=None, array=None):
    with zipfile.ZipFile(io.BytesIO(original)) as source:
        payloads={name:source.read(name) for name in source.namelist()}
    manifest=json.loads(payloads['rig.json']);native=manifest['geometry']['data']['path']
    replacements = {} if metadata is None else {'metadata.json': metadata}
    if array is not None:
        with zipfile.ZipFile(io.BytesIO(payloads[native])) as source:
            member = next(name for name in source.namelist() if name.endswith('.npy'))
        replacements[member] = array
    payloads[native] = rewrite_zip(payloads[native], method, replacements=replacements)
    if corrupt is not None:
        if corrupt=='array':
            with zipfile.ZipFile(io.BytesIO(payloads[native])) as source:
                member=next(name for name in source.namelist() if name.endswith('.npy'))
        else:member='metadata.json'
        payloads[native]=corrupt_member(payloads[native],member_name=member,
            first_byte=255 if method==zipfile.ZIP_LZMA else 7,
            data_offset=4 if method==zipfile.ZIP_LZMA else 0)
    manifest['geometry']['data']['sha256']=hashlib.sha256(payloads[native]).hexdigest()
    payloads['rig.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    inventory=json.loads(payloads['inventory.json']);inventory['rig_sha256']=rig_signature(manifest)
    for item in inventory['files']:
        data=payloads[item['path']];item.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
    payloads['inventory.json']=json.dumps(inventory).encode()
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as target:
        for name,data in payloads.items():target.writestr(name,data)
    return output.getvalue()


CODECS=[('bzip2',zipfile.ZIP_BZIP2),('lzma',zipfile.ZIP_LZMA)]
if hasattr(zipfile,'ZIP_ZSTANDARD'):CODECS.append(('zstandard',zipfile.ZIP_ZSTANDARD))


class RestoreErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.rig=fixture(cls.root,name='valid-source')
        cls.valid=cls.root/'valid.zip';package_rig(cls.rig.root,cls.valid)
        cls.original=cls.valid.read_bytes()
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def reject(self,payload,name,code='RIG_ARCHIVE_FORMAT'):
        archive=self.root/(name+'.zip');archive.write_bytes(payload)
        destination=self.root/(name+'-restored')
        staged=set(self.root.glob('.rig-restore-*'))
        with self.assertRaises(RigError) as caught:restore_rig(archive,destination)
        report=caught.exception.report
        self.assertEqual(report['code'],code);self.assertEqual(report['stage'],'restore')
        self.assertEqual(report['preserved'],str(archive));self.assertTrue(report['correction'])
        self.assertEqual(archive.read_bytes(),payload);self.assertFalse(destination.exists())
        self.assertEqual(set(self.root.glob('.rig-restore-*')),staged)
        self.assertEqual(self.valid.read_bytes(),self.original)
        return report

    def test_malformed_and_truncated_outer_containers_are_structured(self):
        self.reject(b'','empty-file')
        self.reject(b'not a zip archive','malformed')
        self.reject(self.original[:-30],'truncated')

    def test_malformed_zip_inside_unrelated_oserror_handler(self):
        try:
            raise OSError(errno.EIO, "unrelated caller error")
        except OSError:
            self.reject(b"not a zip archive", "caller-error")

    def test_empty_zip_reaches_inventory_validation(self):
        archive = self.root / 'empty-archive.zip'
        with zipfile.ZipFile(archive, 'w'):
            pass
        destination = self.root / 'empty-archive-out'
        with self.assertRaises(RigError) as caught:
            restore_rig(archive, destination)
        self.assertEqual(caught.exception.report['code'], 'RIG_ARCHIVE_INVENTORY')

    def test_bad_inventory_crc_and_deflate_stream_are_structured(self):
        crc=self.reject(corrupt_member(inventory_archive()),'bad-crc')
        self.assertEqual(crc['observed']['exception'],'BadZipFile')
        stream=self.reject(corrupt_member(inventory_archive(zipfile.ZIP_DEFLATED),first_byte=7),'bad-deflate')
        self.assertIn(stream['observed']['exception'],('error','BadZipFile'))
    def test_unsupported_zip_extraction_version_is_structured_at_constructor(self):
        data=bytearray(inventory_archive())
        struct.pack_into('<H',data,4,250)
        struct.pack_into('<H',data,data.index(b'PK\x01\x02')+6,250)
        self.reject(bytes(data),'unsupported-version')
    def test_unsupported_zip_member_compression_is_structured(self):
        self.reject(corrupt_member(inventory_archive(),codec=99),'unsupported-codec','RIG_ARCHIVE_CODEC')
    def test_hash_consistent_package_with_invalid_native_bundle_is_structured(self):
        with zipfile.ZipFile(io.BytesIO(self.original)) as archive:
            payloads={name:archive.read(name) for name in archive.namelist()}
        manifest=json.loads(payloads['rig.json']);native=manifest['geometry']['data']['path']
        payloads[native]=b'not a native ZIP bundle'
        manifest['geometry']['data']['sha256']=hashlib.sha256(payloads[native]).hexdigest()
        payloads['rig.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
        inventory=json.loads(payloads['inventory.json']);inventory['rig_sha256']=rig_signature(manifest)
        for item in inventory['files']:
            data=payloads[item['path']];item.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        payloads['inventory.json']=json.dumps(inventory).encode()
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for name,data in payloads.items():archive.writestr(name,data)
        self.reject_native(stream.getvalue(),'invalid-native')
    def reject_native(self, payload, name, code='RIG_BINARY'):
        archive=self.root/(name+'.zip');archive.write_bytes(payload)
        destination=self.root/(name+'-out')
        with self.assertRaises(RigError) as caught:restore_rig(archive,destination)
        self.assertEqual(caught.exception.report['code'], code)
        self.assertEqual(archive.read_bytes(),payload)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_outer_codecs_and_native_policy(self):
        for label,method in CODECS:
            with self.subTest(codec=label):
                archive=self.root/('outer-'+label+'.zip');archive.write_bytes(rewrite_zip(self.original,method))
                self.assertTrue(restore_rig(archive,self.root/('outer-'+label+'-out'))['verified'])
                self.reject_native(native_package(self.original,method),'native-'+label)
                self.reject(corrupt_member(inventory_archive(method),first_byte=255 if label=='lzma' else 7,
                            data_offset=4 if label=='lzma' else 0),'outer-corrupt-'+label)

    def test_corrupt_native_deflate_is_binary(self):
        for member in ('metadata','array'):
            with self.subTest(member=member):
                self.reject_native(native_package(self.original,zipfile.ZIP_DEFLATED,corrupt=member),
                                   'native-deflate-'+member)

    def test_damaged_header_in_deflated_native_array_is_binary(self):
        stream = io.BytesIO()
        np.save(stream, np.zeros(1, dtype='<f4'))
        data = stream.getvalue()
        self.assertIn(b'(1,)', data)
        damaged = data.replace(b'(1,)', b'(\x00,1', 1)
        payload = native_package(self.original, zipfile.ZIP_DEFLATED, array=damaged)
        self.reject_native(payload, 'native-deflate-header')

    def test_native_metadata_errors_keep_specific_codes(self):
        with zipfile.ZipFile(io.BytesIO(self.original)) as package:
            manifest = json.loads(package.read('rig.json'))
            bundle = package.read(manifest['geometry']['data']['path'])
        with zipfile.ZipFile(io.BytesIO(bundle)) as native:
            metadata = json.loads(native.read('metadata.json'))
        wrong_version = json.dumps(dict(metadata, schema_version=999)).encode('utf-8')
        metadata['meshes'][0]['attributes'] = []

        cases = (
            ('malformed', b'{', 'RIG_JSON'),
            ('version', wrong_version, 'RIG_BINARY_VERSION'),
            ('attributes', json.dumps(metadata).encode('utf-8'), 'RIG_BINARY'),
        )
        for name, contents, code in cases:
            with self.subTest(metadata=name):
                payload = native_package(self.original, zipfile.ZIP_STORED, metadata=contents)
                self.reject_native(payload, f'native-metadata-{name}', code)

    def test_head_truncation_is_structured(self):
        self.reject(self.original[100:],'head-truncated')

    def test_unsupported_flags_are_refused(self):
        for flag in (0x20,0x40):
            data=bytearray(inventory_archive())
            struct.pack_into('<H',data,data.index(b'PK\x01\x02')+8,flag)
            source=self.root/('flag-%d.zip'%flag);source.write_bytes(data)
            with self.assertRaises(RigError) as caught:restore_rig(source,self.root/('flag-%d-out'%flag))
            self.assertEqual(caught.exception.report['code'],'RIG_ARCHIVE_TYPE')

    def test_invalid_utf8_name_is_structured(self):
        data=bytearray(inventory_archive())
        central=data.index(b'PK\x01\x02')
        struct.pack_into('<H',data,central+8,0x800)
        data[central+46]=0xff
        self.reject(bytes(data),'invalid-utf8')

    def test_encrypted_entry_admission_keeps_its_existing_error_code(self):
        data=bytearray(inventory_archive())
        struct.pack_into('<H',data,6,1)
        struct.pack_into('<H',data,data.index(b'PK\x01\x02')+8,1)
        source=self.root/'encrypted.zip';source.write_bytes(data)
        target=self.root/'encrypted-out'
        with self.assertRaises(RigError) as caught:restore_rig(source,target)
        self.assertEqual(caught.exception.report['code'],'RIG_ARCHIVE_TYPE')
        self.assertFalse(target.exists());self.assertEqual(source.read_bytes(),data)
        self.assertFalse(list(self.root.glob('.rig-restore-*')))
    def test_optional_codec_absence_is_explicit_and_does_not_break_other_formats(self):
        import rig_zip
        real_import=importlib.import_module
        for name,method in [('bz2',zipfile.ZIP_BZIP2),('lzma',zipfile.ZIP_LZMA)]:
            payload=rewrite_zip(self.original,method)
            def selected_missing(module,package=None):
                if module==name:raise ImportError('optional codec absent')
                return real_import(module,package)
            with self.subTest(codec=name),patch.object(rig_zip.importlib,'import_module',side_effect=selected_missing):
                self.reject(payload,'missing-'+name,'RIG_ARCHIVE_CODEC')
                archive=self.root/('unrelated-'+name+'.zip');archive.write_bytes(self.original)
                self.assertTrue(restore_rig(archive,self.root/('unrelated-'+name+'-restored'))['verified'])
    def test_restore_cli_without_zlib(self):
        # Repack every referenced native bundle, updating its manifest hash and
        # the transport inventory, so a stored-only package is really valid.
        with zipfile.ZipFile(io.BytesIO(self.original)) as archive:
            payloads={name:archive.read(name) for name in archive.namelist()}
        manifest=json.loads(payloads['rig.json'])
        def repack(value):
            if isinstance(value, dict):
                name=value.get('path')
                if isinstance(name,str) and name in payloads and name.endswith('.npz') and 'sha256' in value:
                    payloads[name]=rewrite_zip(payloads[name],zipfile.ZIP_STORED)
                    value['sha256']=hashlib.sha256(payloads[name]).hexdigest()
                for child in value.values():repack(child)
            elif isinstance(value,list):
                for child in value:repack(child)
        repack(manifest)
        payloads['rig.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
        inventory=json.loads(payloads['inventory.json']);inventory['rig_sha256']=rig_signature(manifest)
        for item in inventory['files']:
            data=payloads[item['path']];item.update(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
        payloads['inventory.json']=json.dumps(inventory).encode()
        def archive(method):
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,'w',compression=method) as output:
                for name,data in payloads.items():output.writestr(name,data)
            return stream.getvalue()
        runner = """import builtins, sys
class BlockZlib:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'zlib': raise ModuleNotFoundError('zlib unavailable')
sys.modules.pop('zlib', None)
sys.meta_path.insert(0, BlockZlib())
sys.path.insert(0, sys.argv.pop(1))
original = builtins.__import__
def without_zlib(name, *args, **kwargs):
    if name == 'zlib': raise ImportError('zlib unavailable')
    return original(name, *args, **kwargs)
builtins.__import__ = without_zlib
from rig import main
raise SystemExit(main(sys.argv[1:]))
"""
        stored=archive(zipfile.ZIP_STORED)
        cases=[('stored',stored),('deflated',archive(zipfile.ZIP_DEFLATED)),
               ('native-deflated',rewrite_zip(native_package(stored,zipfile.ZIP_DEFLATED),zipfile.ZIP_STORED))]
        for label,payload in cases:
            with self.subTest(method=label):
                source=self.root/('no-zlib-'+label+'.zip');source.write_bytes(payload)
                target=self.root/('no-zlib-'+label+'-out')
                result=subprocess.run([sys.executable,'-c',runner,str(Path(__file__).resolve().parents[1]/'scripts'),
                                       'restore','--file',str(source),
                                       '--destination',str(target)],capture_output=True,text=True)
                self.assertTrue(result.stdout, result.stderr)
                report=json.loads(result.stdout)
                if label=='stored':
                    self.assertEqual(result.returncode,0,result.stderr);self.assertTrue(report['verified'])
                else:
                    self.assertEqual(result.returncode,1,result.stderr)
                    self.assertEqual(report['error']['code'],
                                     'RIG_BINARY' if label=='native-deflated' else 'RIG_ARCHIVE_CODEC')
                    if label=='native-deflated':self.assertIn('zlib',report['error']['message'])
                    self.assertFalse(target.exists())

    def test_directory_read_errno_is_preserved(self):
        error = OSError(errno.EIO, 'directory read failed')
        destination = self.root / 'directory-io-out'
        with (io.open(self.valid, 'rb') as stream,
              patch.object(stream, 'read', side_effect=error),
              patch.object(io, 'open', return_value=stream)):
            with self.assertRaises(OSError) as caught:
                restore_rig(self.valid, destination)
            self.assertIs(caught.exception, error)
            self.assertTrue(stream.closed)
        self.assertFalse(destination.exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_directory_seek_errno_is_preserved(self):
        destination = self.root / 'directory-seek-out'
        # CPython versions locate the ZIP64 locator with either a relative
        # offset from the end or an absolute offset from the start.
        targets = {
            'size': {(0, os.SEEK_END)},
            'end record': {(-22, os.SEEK_END)},
            'ZIP64 locator': {(-42, os.SEEK_END), (len(self.original) - 42, os.SEEK_SET)},
        }
        for label, offsets in targets.items():
            with self.subTest(seek=label), io.open(self.valid, 'rb') as stream:
                error = OSError(errno.EIO, 'directory seek failed')
                real_seek = stream.seek

                def fail_seek(offset, whence=os.SEEK_SET):
                    if (offset, whence) in offsets:
                        raise error
                    return real_seek(offset, whence)

                with (patch.object(stream, 'seek', side_effect=fail_seek),
                      patch.object(io, 'open', return_value=stream)):
                    with self.assertRaises(OSError) as caught:
                        restore_rig(self.valid, destination)
                self.assertIs(caught.exception, error)
                self.assertTrue(stream.closed)
                self.assertFalse(destination.exists())
                self.assertFalse(list(self.root.glob('.rig-restore-*')))

    def test_errno_bearing_read_errors_and_output_write_errors_remain_distinct(self):
        archive=self.root/'errno-bzip2.zip';archive.write_bytes(rewrite_zip(self.original,zipfile.ZIP_BZIP2))
        io_error=OSError(errno.EIO,'source device read failure')
        with patch.object(zipfile.ZipExtFile,'read',side_effect=io_error):
            with self.assertRaises(OSError) as caught:restore_rig(archive,self.root/'read-io-out')
            self.assertIs(caught.exception,io_error)
        real_open=Path.open;write_error=OSError('unrelated output write failure')
        def fail_output(path,mode='r',*args,**kwargs):
            if mode=='xb':raise write_error
            return real_open(path,mode,*args,**kwargs)
        with patch.object(Path,'open',new=fail_output):
            with self.assertRaises(OSError) as caught:restore_rig(archive,self.root/'write-io-out')
            self.assertIs(caught.exception,write_error)
        self.assertFalse((self.root/'read-io-out').exists());self.assertFalse((self.root/'write-io-out').exists())
        self.assertFalse(list(self.root.glob('.rig-restore-*')))
    def test_cli_emits_machine_readable_error_for_corrupt_container(self):
        from rig import main
        source=self.root/'cli-invalid.zip';source.write_bytes(b'invalid')
        output=io.StringIO()
        with redirect_stdout(output):result=main(['restore','--file',str(source),'--destination',str(self.root/'cli-invalid-out')])
        self.assertEqual(result,1);self.assertEqual(json.loads(output.getvalue())['error']['code'],'RIG_ARCHIVE_FORMAT')
    def test_existing_semantic_errors_and_programming_errors_are_not_reclassified(self):
        for error in (RigError('RIG_PROBE_SEMANTIC','specific rejection'),TypeError('programming defect'),RuntimeError('unexpected defect')):
            target=self.root/('propagate-'+type(error).__name__)
            with self.subTest(error=type(error).__name__),patch('rig_package.load_rig',side_effect=error):
                with self.assertRaises(type(error)) as caught:restore_rig(self.valid,target)
                self.assertIs(caught.exception,error)
                self.assertFalse(target.exists())
            self.assertFalse(list(self.root.glob('.rig-restore-*')))
    def test_valid_archive_still_reopens_and_evaluates_identical_geometry(self):
        destination=self.root/'valid-restored';report=restore_rig(self.valid,destination)
        self.assertTrue(report['verified']);restored=load_rig(destination)
        self.assertEqual(rig_signature(restored.manifest),rig_signature(self.rig.manifest))
        a,b=evaluate_deformation(self.rig),evaluate_deformation(restored)
        for name in a:np.testing.assert_allclose(a[name]['positions'],b[name]['positions'],atol=1e-12)


if __name__=='__main__':unittest.main()
