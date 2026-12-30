"""Real image decoding and source-bound result verification; fixtures are synthetic."""
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import importlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unittest
from unittest import mock
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from render3d_verify import verify_image,verify_result,decode_image
from render3d_pass_consistency import analyze_passes
from render3d_contracts import Render3DError
from render3d_snapshot import Scene3DAdapter,create_snapshot
from rig_errors import object_hash
from scene3d_example import build_example

try:
    import png
    import numpy as np
    import OpenEXR
    DEPENDENCIES=True
except ImportError:
    DEPENDENCIES=False


def output(format='png',depth=8,alpha='straight',passes=None):
    return dict(format=format,bit_depth=depth,alpha=alpha,passes=passes or ['combined'],color_space='srgb' if format=='png' else 'linear')


def _srgb_icc_profile(*, version=(2, 0x10, 0, 0), profile_class=b'mntr', color_space=b'RGB ',
                      pcs=b'XYZ ', signature=b'acsp', intent=0, reserved=b'\x00' * 28,
                      declared_size=None, extra_tags=(), drop_tags=(), dup_tag=False,
                      misalign_first=False, overflow_first=False, trailing=b''):
    """Build a genuine ICC v2/v4 RGB profile (or controlled invalid variant)."""
    def pad4(data):
        return data + b'\x00' * ((-len(data)) % 4)
    def xyz_tag(x, y, z):
        return b'XYZ \x00\x00\x00\x00' + struct.pack('>3i', round(x * 65536), round(y * 65536), round(z * 65536))
    def text_tag(text):
        return b'text\x00\x00\x00\x00' + text.encode('ascii') + b'\x00'
    def desc_tag(text):
        raw = text.encode('ascii') + b'\x00'
        return b'desc\x00\x00\x00\x00' + struct.pack('>I', len(raw)) + raw + struct.pack('>IIHB', 0, 0, 0, 0) + b'\x00' * 67
    shared_trc = pad4(b'curv\x00\x00\x00\x00' + struct.pack('>IH', 1, round(2.2 * 256)))
    entries = [
        (b'desc', desc_tag('sRGB')),
        (b'cprt', text_tag('Public domain')),
        (b'wtpt', xyz_tag(0.9642, 1.0, 0.8249)),
        (b'rXYZ', xyz_tag(0.4361, 0.2225, 0.0139)),
        (b'gXYZ', xyz_tag(0.3851, 0.7169, 0.0971)),
        (b'bXYZ', xyz_tag(0.1431, 0.0606, 0.7141)),
        (b'rTRC', shared_trc),
        (b'gTRC', shared_trc),
        (b'bTRC', shared_trc),
    ]
    entries = [(sig, data) for sig, data in entries if sig not in drop_tags] + list(extra_tags)
    if dup_tag and entries:
        entries.append(entries[0])
    table_end = 132 + len(entries) * 12
    body = bytearray()
    table = bytearray()
    offsets = {}
    for index, (sig, payload) in enumerate(entries):
        if payload not in offsets:
            offsets[payload] = (table_end + len(body), len(payload))
            body.extend(pad4(payload))
        off, sz = offsets[payload]
        if index == 0 and misalign_first:
            off += 1
        if index == 0 and overflow_first:
            sz += 1000
        table.extend(struct.pack('>4sII', sig, off, sz))
    actual_size = table_end + len(body)
    size = actual_size if declared_size is None else declared_size
    header = struct.pack(
        '>I4sBBBB4s4s4s6H4s4sI4s4s8sI3i4s16s28s',
        size, b'\x00' * 4, *version,
        profile_class, color_space, pcs,
        2026, 1, 1, 0, 0, 0,
        signature, b'\x00' * 4, 0, b'\x00' * 4, b'\x00' * 4, b'\x00' * 8,
        intent, 0x0000f6d6, 0x00010000, 0x0000d32d,
        b'\x00' * 4, b'\x00' * 16, reserved,
    )
    return header + struct.pack('>I', len(entries)) + bytes(table) + bytes(body) + trailing


class VerificationIntegration(unittest.TestCase):
    def test_decoder_runner(self):
        workflow = (ROOT / '.github/workflows/render3d-verification.yml').read_text()
        self.assertIn('runs-on: [self-hosted, linux, x64, cs-linux]', workflow)

    def test_verifier_guide_link(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        self.assertLess(len(skill), 15000)
        section = skill.split('## 3D document foundations', 1)[1].split('\n## ', 1)[0]
        self.assertIn('](references/render3d-verification.md)', section)

    def test_all_scope_environment_documents_render3d_decoders(self):
        contributing = (ROOT / 'CONTRIBUTING.md').read_text(encoding='utf-8')
        all_row = next(line for line in contributing.splitlines() if '--test-scope all' in line)
        self.assertIn('requirements-render3d-test.txt', all_row.split('|')[2])
        requirements = (ROOT / 'requirements-render3d-test.txt').read_text(encoding='utf-8')
        self.assertIn('-r requirements-rig-test.txt', requirements)
        self.assertIn('OpenEXR==', requirements)
        self.assertIn('pypng==', requirements)
        setup = (ROOT / 'docs/setup.md').read_text(encoding='utf-8')
        row = next(line for line in setup.splitlines() if line.startswith('|') and 'Render3D' in line.split('|')[1])
        self.assertIn('-r requirements-render3d-test.txt', row.split('|')[2])
        delivery = (ROOT / 'scripts/verify_public_delivery.py').read_text(encoding='utf-8')
        self.assertNotIn('test_render3d_verify', delivery)


class EXREnvelopeAdmission(unittest.TestCase):
    """Header refusals must happen without constructing any native decoder."""

    def reject_before_decoder(self, payload, message, *, resolution=None, **options):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'envelope.exr'
            path.write_bytes(payload)
            decoder=mock.Mock()
            with mock.patch.dict(sys.modules, {'OpenEXR':decoder}):
                for decode in (verify_image,decode_image):
                    with self.subTest(decode=decode.__name__):
                        with self.assertRaisesRegex(Render3DError,message):
                            decode(path,output=output('exr',32),resolution=resolution or [3,2],**options)
                decoder.InputFile.assert_not_called()
                decoder.File.assert_not_called()

    def test_unsafe_metadata_never_reaches_native_reader(self):
        entry = b'\xff\0' + struct.pack('<4i', 2, 0, 1, 1) + b'\0'
        preview = struct.pack('<II4B', 1, 1, 255, 0, 0, 255)
        for name, kind, value, message in (
            (b'channels', b'chlist', entry, 'UTF-8'),
            (b'\xff', b'int', bytes(4), 'UTF-8'),
            (b'x', b'\xff', bytes(4), 'UTF-8'),
            (b'preview', b'preview', preview, 'preview'),
            (b'other', b'preview', preview, 'preview'),
            (b'comments', b'string', b'\xc0', 'UTF-8'),
            (b'views', b'stringvector', struct.pack('<i', 1)+b'\xff', 'UTF-8'),
            (b'views', b'stringvector', struct.pack('<i', -1), 'metadata'),
            (b'views', b'stringvector', b'\xff', 'metadata'),
            (b'x', b'floatvector', bytes(3), 'metadata'),
            (b'x', b'box2f', bytes(15), 'metadata'),
            (b'x', b'chlist', entry, 'unsupported'),
            (b'x', b'unknown', b'', 'unsupported'),
            (b'lineOrder', b'lineOrder', b'\xff', 'metadata'),
            (b'pixelAspectRatio', b'int', bytes(4), 'metadata'),
            (b'x', b'envmap', b'\x02', 'metadata'),
            (b'x', b'compression', b'\xff', 'metadata'),
            (b'x', b'keycode', bytes(28), 'metadata'),
        ):
            with self.subTest(name=name, kind=kind):
                payload = (struct.pack('<II', 20000630, 2) + name + b'\0' + kind +
                           b'\0' + struct.pack('<i', len(value)) + value + b'\0')
                self.reject_before_decoder(payload, message)

    def test_unsupported_flags_and_versions_reject_before_native_constructor(self):
        # Flags from pinned OpenEXR 3.5.4 ImfVersion.h; unknown bits fail closed.
        for flags in (0x200,0x800,0x1000,0x1800,0x600,0x100,0x2000,0x80000000):
            with self.subTest(flags=flags):
                self.reject_before_decoder(struct.pack('<II',20000630,2|flags), 'unsupported flags')
        for version in (0,1,3,255):
            with self.subTest(version=version):
                self.reject_before_decoder(struct.pack('<II',20000630,version), 'format version')
        self.reject_before_decoder(b'notexr!!', 'Not an EXR')
        for size in range(1,8):
            self.reject_before_decoder(struct.pack('<II',20000630,2)[:size], 'Truncated EXR envelope')

    def test_storage_attributes_cannot_bypass_flags(self):
        prefix=struct.pack('<II',20000630,2)
        for storage in (b'deepscanline',b'deeptile',b'tiledimage',b'unknown'):
            attribute=b'type\x00string\x00'+struct.pack('<i',len(storage))+storage+b'\x00'
            self.reject_before_decoder(prefix+attribute, 'Only EXR scanlineimage')
        # Tile level modes: ONE_LEVEL=0, MIPMAP_LEVELS=1, RIPMAP_LEVELS=2.
        # These tiny malformed envelopes deliberately omit the tiled flag.
        for mode in (0,1,2):
            tiles=b'tiles\x00tiledesc\x00'+struct.pack('<iIIB',9,2,2,mode)+b'\x00'
            self.reject_before_decoder(prefix+tiles, 'Tiled and multilevel')

    def test_malformed_and_overbudget_header_rejects_before_native_constructor(self):
        prefix=struct.pack('<II',20000630,2)
        attribute=b'comment\x00string\x00'+struct.pack('<i',1)+b'x'
        cases=(
            (prefix, 'Truncated EXR header'),
            (prefix+b'x'*32+b'\x00', 'name exceeds'),
            (prefix+b'x\x00\x00', 'Empty EXR attribute type'),
            (prefix+b'x\x00string\x00'+struct.pack('<i',-1), 'Invalid EXR attribute size'),
            (prefix+b'x\x00string\x00'+struct.pack('<i',100), 'Invalid EXR attribute size'),
            (prefix+attribute+attribute+b'\x00', 'Duplicate EXR header attribute'),
        )
        for payload,message in cases:
            with self.subTest(message=message):
                self.reject_before_decoder(payload,message)
        self.reject_before_decoder(prefix+attribute+b'\x00', 'EXR header exceeds',memory_bytes=16)
        payload=b'x'*(1024**2)
        self.reject_before_decoder(prefix+b'x\x00string\x00'+struct.pack('<i',len(payload))+payload+b'\x00',
                                   'EXR header exceeds')


    def test_channel_admission_limits_precede_native_constructor(self):
        prefix=struct.pack('<II',20000630,2)
        def entry(name, precision=2, sampling=1):
            return name+b'\x00'+struct.pack('<iB3sii',precision,0,b'\x00'*3,sampling,sampling)
        def envelope(channels):
            return prefix+b'channels\x00chlist\x00'+struct.pack('<i',len(channels))+channels+b'\x00'
        valid=entry(b'R')
        cases=[(b'\x00','Malformed EXR channel list'),
               (valid,'Unterminated EXR channel list'),
               (valid+b'R\x00','Duplicate EXR channel name'),
               (b'R\x00'+b'\x00'*15,'Truncated EXR channel metadata'),
               (entry(b'R',1)+b'\x00','precision or sampling'),
               (entry(b'R',sampling=2)+b'\x00','precision or sampling'),
               (valid+b'\x00extra','Malformed EXR channel list'),
               (b''.join(entry(f'C{n}'.encode()) for n in range(65))+b'\x00','channel count')]
        for channels,message in cases:
            with self.subTest(message=message):
                self.reject_before_decoder(envelope(channels),message)
        # A 64-channel header exceeds a tiny 1500-byte Python header budget before insertion.
        sixty_four = envelope(b''.join(entry(f'C{n}'.encode()) for n in range(64))+b'\x00')
        self.reject_before_decoder(sixty_four, 'EXR header exceeds', memory_bytes=1500)
        # When the bounded header fits in Python memory, declared decoded samples still reject.
        self.reject_before_decoder(sixty_four, 'decoded channels exceed|preview arrays exceed',
                                   resolution=[64, 32], memory_bytes=100000)

    def test_exr_header_attribute_cap_and_incremental_utf8_refusal(self):
        prefix = struct.pack('<II', 20000630, 2)
        many = b''.join(f'a{index:04x}'.encode('ascii') + b'\x00int\x00' + struct.pack('<ii', 4, index)
                        for index in range(1025))
        self.reject_before_decoder(prefix + many + b'\x00', 'attribute count')
        # Invalid UTF-8 across the 4 KiB incremental block boundary and at string end.
        for bad in (b'a' * 4095 + b'\xc3\x28' + b'a' * 100, b'a' * 4095 + b'\xe2\x82'):
            attr = b'comment\x00string\x00' + struct.pack('<i', len(bad)) + bad
            self.reject_before_decoder(prefix + attr + b'\x00', 'UTF-8')
            vec = struct.pack('<i', len(bad)) + bad
            vattr = b'views\x00stringvector\x00' + struct.pack('<i', len(vec)) + vec
            self.reject_before_decoder(prefix + vattr + b'\x00', 'UTF-8')


@unittest.skipUnless(DEPENDENCIES,'optional OpenEXR/pypng decoder packages unavailable')
class ImageVerification(unittest.TestCase):
    def png(self,path,depth=8,alpha=True):
        value=(1<<depth)-1
        writer=png.Writer(3,2,greyscale=False,alpha=alpha,bitdepth=depth)
        row=[value,0,value,value//2] * 3 if alpha else [value,0,value]*3
        with path.open('wb') as stream:writer.write(stream,[row,row])

    def exr(self,path,depth=32,channels=None,header=None):
        dtype=np.float16 if depth==16 else np.float32
        data=np.array([[0,2,10],[.25,.5,1]],dtype=dtype)
        values=channels or dict(R=data,G=data,B=data,A=np.ones((2,3),dtype=dtype))
        with OpenEXR.File(header or {},values) as fixture:
            fixture.write(str(path))

    def consistency_exr(self, path, channels, depth=32):
        """Write a genuine scanline EXR for the numerical pass diagnostic."""
        dtype=np.float16 if depth==16 else np.float32
        values={name:np.asarray(value,dtype=dtype).reshape((2,2)) for name,value in channels.items()}
        with OpenEXR.File({},values) as fixture:
            fixture.write(str(path))

    def consistency_fixture(self, root, *, depth_bits=32, frame='000001.exr'):
        combined=root/frame
        depth=root/'depth'/frame
        normal=root/'normal'/frame
        for path in (depth,normal): path.parent.mkdir(parents=True,exist_ok=True)
        self.consistency_exr(combined,dict(R=[0,1,2,3],G=[0,1,2,3],B=[0,1,2,3],A=[0,.5,1,1]),depth_bits)
        self.consistency_exr(depth,dict(Z=[0,0,0,4]),depth_bits)
        self.consistency_exr(normal,dict(X=[0,0,-.6,-.8],Y=[0,0,.8,.8],Z=[0,0,0,.8]),depth_bits)
        return combined,depth,normal

    def test_pass_consistency_preserves_raw_values_and_separates_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            combined,depth,normal=self.consistency_fixture(Path(temporary),depth_bits=16)
            output_spec=output('exr',16,alpha='straight',passes=['combined','depth','normal'])
            # The foreground selector deliberately excludes transparent and partial pixels.
            foreground=np.array([[False,False],[True,True]])
            report=analyze_passes(combined,depth,normal,output=output_spec,resolution=[2,2],
                                  foreground_mask=foreground,tolerance=.02,memory_bytes=2**20)
            m=report['measurements']
            self.assertEqual(m['foreground_pixels'],2)
            self.assertEqual(m['depth_min'],0)
            self.assertEqual(m['depth_max'],4)
            self.assertEqual(m['depth_zero_count'],1)
            self.assertAlmostEqual(m['normal_length_error_min'],0,places=3)
            self.assertGreater(m['normal_length_error_max'],.3)
            self.assertEqual(m['normal_outside_tolerance_count'],1)
            self.assertEqual(m['transparent_pixel_count'],1)
            self.assertEqual(m['partial_coverage_pixel_count'],1)
            self.assertAlmostEqual(report['passes']['normal']['channels']['X']['minimum'],-.8,places=3)
            self.assertEqual(report['passes']['combined']['channels']['R']['maximum'],3)
            self.assertEqual(report['sha256']['combined'],hashlib.sha256(combined.read_bytes()).hexdigest())
            self.assertEqual(report['sha256']['depth'],hashlib.sha256(depth.read_bytes()).hexdigest())
            self.assertEqual(report['sha256']['normal'],hashlib.sha256(normal.read_bytes()).hexdigest())

    def test_pass_consistency_finds_short_vectors_and_rejects_bad_frame_or_budget(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            combined,depth,normal=self.consistency_fixture(root)
            self.consistency_exr(normal,dict(X=[0,0,0,.8],Y=[0,0,.6,.8],Z=[0,0,.79,.8]))
            output_spec=output('exr',32,alpha='straight',passes=['combined','depth','normal'])
            foreground=np.array([[False,False],[True,True]])
            report=analyze_passes(combined,depth,normal,output=output_spec,resolution=[2,2],
                                  foreground_mask=foreground,tolerance=.05,memory_bytes=2**20)
            self.assertEqual(report['measurements']['normal_outside_tolerance_count'],1)
            # Same dimensions and channels are insufficient when one pass is another frame.
            other=root/'depth'/'000002.exr'
            self.consistency_exr(other,dict(Z=[0,0,2,4]))
            with self.assertRaisesRegex(Render3DError,'frame|identity'):
                analyze_passes(combined,other,normal,output=output_spec,resolution=[2,2],
                               foreground_mask=foreground,tolerance=.05,memory_bytes=2**20)
            with self.assertRaisesRegex(Render3DError,'budget|memory|exceed'):
                analyze_passes(combined,depth,normal,output=output_spec,resolution=[2,2],
                               foreground_mask=foreground,tolerance=.05,memory_bytes=1)

    def test_pass_consistency_rejects_empty_foreground_and_unsupported_encoding(self):
        with tempfile.TemporaryDirectory() as temporary:
            combined,depth,normal=self.consistency_fixture(Path(temporary))
            output_spec=output('exr',32,alpha='straight',passes=['combined','depth','normal'])
            with self.assertRaisesRegex(Render3DError,'empty|foreground|measurement'):
                analyze_passes(combined,depth,normal,output=output_spec,resolution=[2,2],
                               foreground_mask=np.zeros((2,2),dtype=bool),tolerance=.01,memory_bytes=2**20)
            output_spec['format']='png'
            with self.assertRaisesRegex(Render3DError,'unsupported|EXR|encoding'):
                analyze_passes(combined,depth,normal,output=output_spec,resolution=[2,2],
                               foreground_mask=np.ones((2,2),dtype=bool),tolerance=.01,memory_bytes=2**20)

    def test_native_metadata_and_complete_header_refusals(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'metadata.exr'
            self.exr(path, header={'comments': 'café', 'labels': ['left', 'right'],
                                   'rate': 24, 'gain': 0.5, 'matrix': np.eye(4, dtype=np.float32)})
            options = dict(output=output('exr', 32), resolution=[3, 2])
            self.assertEqual(verify_image(path, **options)['channels']['R']['maximum'], 10)
            self.assertEqual(decode_image(path, **options)[1]['R'][0, 1], 2)
            original = path.read_bytes()
            damaged = original.replace(b'A\0\x02\0\0\0', b'\xff\0\x02\0\0\0', 1)
            self.assertNotEqual(original, damaged)
            path.write_bytes(damaged)
            with mock.patch.object(OpenEXR, 'InputFile') as reader:
                with self.assertRaisesRegex(Render3DError, 'UTF-8'):
                    verify_image(path, **options)
                reader.assert_not_called()
            self.exr(path, header={'preview': OpenEXR.PreviewImage(1, 1)})
            with mock.patch.object(OpenEXR, 'InputFile') as reader:
                with self.assertRaises(Render3DError) as error:
                    decode_image(path, **options)
                self.assertEqual(error.exception.report['category'], 'unsupported-feature')
                reader.assert_not_called()

    def test_unverified_compressions_reject_actual_files_before_decoder(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'new-compression.exr'
            for name in ('HTJ2K32_COMPRESSION','HTJ2K256_COMPRESSION','LJ2K_COMPRESSION','ZSTD_COMPRESSION'):
                self.exr(path,header={'compression':getattr(OpenEXR,name)})
                original=path.read_bytes()
                # Genuine codec output and trailing bytes both require refusal:
                # native decode support alone does not verify the chunk envelope.
                for payload in (original,original+b'unreferenced'):
                    path.write_bytes(payload)
                    for decode in (verify_image,decode_image):
                        with self.subTest(compression=name,decode=decode.__name__,trailing=payload!=original):
                            with mock.patch.object(OpenEXR,'InputFile') as constructor:
                                with self.assertRaisesRegex(Render3DError,'compression envelope'):
                                    decode(path,output=output('exr',32),resolution=[3,2])
                                constructor.assert_not_called()

    def test_standalone_contract_rejects_before_file_capture(self):
        import render3d_verify
        invalid=[(output('exr',depth),[3,2],'combined') for depth in (8,17,True,32.0)]
        invalid += [(dict(output('exr',32),alpha='premultiplied'),[3,2],'combined'),
                    (dict(output('exr',32),color_space='srgb'),[3,2],'combined'),
                    (dict(output(),passes=['depth']),[3,2],'depth'),
                    (dict(output('exr',32),passes=['combined','invented']),[3,2],'combined'),
                    (dict(output('exr',32),passes=['combined','combined']),[3,2],'combined'),
                    (output(),[0,2],'combined'),(output(),[3,2,1],'combined'),
                    (output(),[True,2],'combined'),(output(),[3,16385],'combined'),
                    (output(),[3,2],'depth'),({},[3,2],'combined')]
        for contract,resolution,selected in invalid:
            for decode in (verify_image,decode_image):
                with self.subTest(output=contract,resolution=resolution,pass_name=selected,decode=decode.__name__):
                    with mock.patch.object(render3d_verify,'_captured') as capture:
                        with self.assertRaises(Render3DError):
                            decode('must-not-open',output=contract,resolution=resolution,pass_name=selected)
                        capture.assert_not_called()

    def test_invalid_verification_budgets_reject_before_file_capture(self):
        import render3d_verify
        for option in ('max_bytes','memory_bytes'):
            for value in (-2,-1,0,True,False,1.0,float('nan'),float('inf'),2**40+1):
                for decode in (verify_image,decode_image):
                    with self.subTest(option=option,value=value,decode=decode.__name__):
                        with mock.patch.object(render3d_verify,'_captured') as capture:
                            with self.assertRaises(Render3DError):
                                decode('must-not-open',output=output(),resolution=[3,2],**{option:value})
                            capture.assert_not_called()

    def test_public_capture_uses_one_bounded_read_at_a_time(self):
        from contextlib import contextmanager
        import render3d_verify

        reads = []
        live_chunks = 0
        image_source = render3d_verify._image_source
        assert_released = self.assertEqual

        class ObservedChunk(bytes):
            def __new__(cls, contents):
                nonlocal live_chunks
                live_chunks += 1
                return super().__new__(cls, contents)

            def __del__(self):
                nonlocal live_chunks
                live_chunks -= 1

        @contextmanager
        def observed_source(*args, **kwargs):
            with image_source(*args, **kwargs) as stream:
                class ObservedReads:
                    def read(self, size):
                        reads.append(size)
                        assert_released(live_chunks, 0)
                        block = stream.read(size)
                        return ObservedChunk(block) if block else block

                yield ObservedReads()

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'one-pixel.png'
            with path.open('wb') as stream:
                png.Writer(1, 1, greyscale=False, alpha=True).write(stream, [[31, 63, 95, 255]])
            # Keep the source larger than the working budget even with
            # space reserved for zlib and decoder scratch.
            budget = 256 * 1024
            text = b'tEXtComment\0' + b'a' * (budget - 12)
            chunk = struct.pack('>I', len(text) - 4) + text + struct.pack('>I', zlib.crc32(text))
            original = path.read_bytes()
            path.write_bytes(original[:33] + chunk * 2 + original[33:])
            source = path.read_bytes()
            self.assertGreater(len(source), budget)
            with mock.patch.object(render3d_verify, '_image_source', observed_source):
                report = verify_image(path, output=output(), resolution=[1, 1], memory_bytes=budget)
            self.assertEqual(report['sha256'], hashlib.sha256(source).hexdigest())
            self.assertGreater(len(reads), 2)
            self.assertLessEqual(max(reads), budget)

    def test_capture_preserves_scratch_storage_exhaustion(self):
        import errno
        import io
        import render3d_verify

        marker = 'private-scratch-location'
        errors = (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'intact.png'
            self.png(path)
            before = verify_image(path, output=output(), resolution=[3, 2])
            for number in set(errors):
                failure = OSError(number, marker)
                for stage in ('create', 'write', 'seek'):
                    with self.subTest(number=number, stage=stage):
                        if stage == 'create':
                            scratch = mock.patch.object(render3d_verify.tempfile, 'TemporaryFile',
                                                        side_effect=failure)
                        else:
                            stream = io.BytesIO()
                            setattr(stream, stage, mock.Mock(side_effect=failure))
                            scratch = mock.patch.object(render3d_verify.tempfile, 'TemporaryFile',
                                                        return_value=stream)
                        with scratch, self.assertRaises(Render3DError) as raised:
                            verify_image(path, output=output(), resolution=[3, 2])
                        self.assertEqual(raised.exception.report['category'], 'storage-exhaustion')
                        self.assertEqual(raised.exception.report['path'], 'image')
                        self.assertNotIn(marker, str(raised.exception.report))
            class PartialWrites(io.BytesIO):
                def write(self, data):
                    return super().write(data[:7])

            with mock.patch.object(render3d_verify.tempfile, 'TemporaryFile', return_value=PartialWrites()):
                self.assertEqual(verify_image(path, output=output(), resolution=[3, 2]), before)
            self.assertEqual(verify_image(path, output=output(), resolution=[3, 2]), before)

    def test_float_exr_cannot_claim_unsupported_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'float.exr';self.exr(path)
            for depth in (8,17):
                for decode in (verify_image,decode_image):
                    with self.subTest(depth=depth,decode=decode.__name__):
                        with self.assertRaises(Render3DError):
                            decode(path,output=output('exr',depth),resolution=[3,2])

    def test_scanline_long_names_hdr_alpha_and_precision_remain_supported(self):
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (16,32):
                path=Path(temporary)/f'long-{depth}.exr'
                self.exr(path,depth,header={'synthetic_attribute_name_longer_than_thirty_one_bytes':'fixture'})
                self.assertTrue(struct.unpack('<I',path.read_bytes()[4:8])[0]&0x400)
                for decode in (verify_image,decode_image):
                    decoded=decode(path,output=output('exr',depth),resolution=[3,2])
                    report=decoded[0] if decode is decode_image else decoded
                    self.assertEqual(report['channels']['R']['maximum'],10)
                    self.assertEqual(report['channels']['A']['minimum'],1)
                    self.assertEqual(report['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
                    if decode is decode_image:
                        self.assertEqual(float(decoded[1]['R'][0,2]),10)
                    with self.assertRaisesRegex(Render3DError,'precision or sampling'):
                        decode(path,output=output('exr',32 if depth==16 else 16),resolution=[3,2])

    def test_actual_multipart_rejects_valid_first_part_with_invalid_second(self):
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (16,32):
                dtype=np.float16 if depth==16 else np.float32
                rgba={name:np.ones((2,3),dtype=dtype) for name in 'RGBA'}
                for invalid in (np.full((2,3),np.inf,dtype=dtype),np.ones((2,3),dtype=np.uint32)):
                    with self.subTest(depth=depth,second_dtype=invalid.dtype):
                        path=Path(temporary)/'multipart.exr'
                        parts=[OpenEXR.Part({},rgba,'valid-beauty'),
                               OpenEXR.Part({},dict(Z=invalid),'invalid-extra')]
                        with OpenEXR.File(parts) as fixture_writer:
                            fixture_writer.write(str(path))
                        with OpenEXR.File(str(path),separate_channels=True) as fixture:
                            self.assertEqual(len(fixture.parts),2)
                            self.assertEqual(set(fixture.channels(0)),set('RGBA'))
                            self.assertEqual(fixture.channels(1)['Z'].pixels.dtype,invalid.dtype)
                            np.testing.assert_array_equal(fixture.channels(1)['Z'].pixels,invalid)
                        for decode in (verify_image,decode_image):
                            with mock.patch.object(OpenEXR,'InputFile') as constructor:
                                with self.assertRaisesRegex(Render3DError,'unsupported flags'):
                                    decode(path,output=output('exr',depth),resolution=[3,2])
                                constructor.assert_not_called()

    def test_actual_tiled_and_deep_exrs_reject_before_native_constructor(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'unsupported.exr'
            values={name:np.ones((2,3),dtype=np.float32) for name in 'RGBA'}
            tiled={'type':OpenEXR.tiledimage,'tiles':OpenEXR.TileDescription()}
            self.exr(path,channels=values,header=tiled)
            tiled_bytes=path.read_bytes()
            deep=np.empty((2,3),dtype=object)
            for index in np.ndindex(deep.shape):
                deep[index]=np.array([.25,.75],dtype=np.float32)
            self.exr(path,channels={name:deep.copy() for name in 'RGBA'},
                     header={'type':OpenEXR.deepscanline,'compression':OpenEXR.ZIPS_COMPRESSION})
            deep_bytes=path.read_bytes()
            for label,payload in (('tiled',tiled_bytes),('deep',deep_bytes)):
                for flags_intact in (True,False):
                    # Cleared flags produce an intentionally inconsistent envelope;
                    # the storage attributes still must reject before native code.
                    path.write_bytes(payload if flags_intact else payload[:4]+struct.pack('<I',2)+payload[8:])
                    for decode in (verify_image,decode_image):
                        with self.subTest(storage=label,flags_intact=flags_intact,decode=decode.__name__):
                            with mock.patch.object(OpenEXR,'InputFile') as constructor:
                                with self.assertRaisesRegex(Render3DError,'unsupported flags|Tiled and multilevel|Only EXR scanlineimage'):
                                    decode(path,output=output('exr',32),resolution=[3,2])
                                constructor.assert_not_called()

    def test_png8_and_png16_decode_true_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8,16):
                path=Path(temporary)/f'{depth}.png';self.png(path,depth)
                report=verify_image(path,output=output(depth=depth),resolution=[3,2])
                self.assertEqual(report['bit_depth'],depth)
                self.assertEqual(report['channels']['R']['maximum'],1)
                self.assertAlmostEqual(report['channels']['A']['minimum'],((1<<depth)-1)//2/((1<<depth)-1))
                self.assertEqual(report['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())


    @unittest.skipIf(sys.platform == 'win32', 'POSIX no-follow directory walk')
    def test_temporary_paths_verify_without_following_nested_symlinks(self):
        # On macOS also exercise the standard /tmp alias explicitly.
        directories = (None, '/tmp') if sys.platform == 'darwin' else (None,)
        for directory in directories:
            with self.subTest(directory=directory), tempfile.TemporaryDirectory(dir=directory) as temporary:
                workspace = Path(temporary)
                fixture = workspace / 'fixture'
                fixture.mkdir()
                request, result, root, snapshot, backend = self.scene_result(fixture)
                settings = request['settings']
                relative = result['images'][0]['file']['path']
                options = dict(output=settings['output'], resolution=settings['resolution'])
                image = verify_image(root / relative, **options)
                self.assertEqual(image['sha256'], result['images'][0]['file']['sha256'])
                report = verify_result(request, result, root, snapshot_root=snapshot, expected_backend=backend)
                self.assertEqual(report['decoded_images'], 2)

                redirect = workspace / 'redirect'
                redirect.symlink_to(fixture, target_is_directory=True)
                redirected_root = redirect / root.name
                with self.assertRaisesRegex(Render3DError, 'captured safely'):
                    verify_image(redirected_root / relative, **options)
                with self.assertRaisesRegex(Render3DError, 'inventory could not be verified safely'):
                    verify_result(request, result, redirected_root, snapshot_root=snapshot, expected_backend=backend)

    def test_empty_idat_after_eof_accepts_but_trailing_compressed_data_rejects(self):
        def chunk(kind,payload):
            return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8,16):
                path=Path(temporary)/f'{depth}.png';self.png(path,depth)
                original=path.read_bytes()
                self.assertEqual(original[-8:-4],b'IEND')
                for payloads in ((b'',),(b'',b''),(b'garbage',),(b'',b'garbage'),(zlib.compress(b''),)):
                    with self.subTest(depth=depth,payloads=payloads):
                        path.write_bytes(original[:-12]+b''.join(chunk(b'IDAT',data) for data in payloads)+original[-12:])
                        for decode in (verify_image,decode_image):
                            if any(payloads):
                                with self.assertRaisesRegex(Render3DError,'Trailing compressed PNG stream'):
                                    decode(path,output=output(depth=depth),resolution=[3,2])
                            else:
                                decoded=decode(path,output=output(depth=depth),resolution=[3,2])
                                report=decoded[0] if decode is decode_image else decoded
                                self.assertEqual(report['channels']['R']['maximum'],1)
                                self.assertEqual(report['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())


    def test_png_idat_run_cannot_restart_after_ancillary_chunk(self):
        def chunk(kind,payload):
            return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
        text_chunk=chunk(b'tEXt',b'Comment\x00synthetic fixture')
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8,16):
                path=Path(temporary)/f'{depth}.png';self.png(path,depth)
                original=path.read_bytes()
                # Ancillary chunks before or after the one IDAT run remain valid.
                valid=(original[:33]+text_chunk+original[33:],original[:-12]+text_chunk+original[-12:])
                for payload in valid:
                    path.write_bytes(payload)
                    for decode in (verify_image,decode_image):
                        decode(path,output=output(depth=depth),resolution=[3,2])
                for tail in (b'',b'trailing data'):
                    path.write_bytes(original[:-12]+text_chunk+chunk(b'IDAT',tail)+original[-12:])
                    for decode in (verify_image,decode_image):
                        with self.subTest(depth=depth,tail=tail,decode=decode.__name__):
                            with self.assertRaisesRegex(Render3DError,'PNG IDAT chunks must be consecutive'):
                                decode(path,output=output(depth=depth),resolution=[3,2])

    def test_png_color_key_transparency_rejects_before_opaque_or_preview_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8,16):
                path=Path(temporary)/f'{depth}.png';self.png(path,depth,alpha=False)
                original=path.read_bytes()
                # Normal RGB remains supported as opaque output and preview input.
                for decode in (verify_image,decode_image):
                    decoded=decode(path,output=output(depth=depth,alpha='opaque'),resolution=[3,2])
                    report=decoded[0] if decode is decode_image else decoded
                    self.assertEqual(set(report['channels']),set('RGB'))
                key=struct.pack('>HHH',(1<<depth)-1,0,(1<<depth)-1)
                payload=b'tRNS'+key
                path.write_bytes(original[:33]+struct.pack('>I',len(key))+payload+
                                 struct.pack('>I',zlib.crc32(payload)&0xffffffff)+original[33:])
                # The fixture really displays transparent pixels in a PNG decoder.
                with path.open('rb') as fixture_stream:
                    _,_,rows,metadata=png.Reader(file=fixture_stream).asRGBA()
                    self.assertEqual(metadata['planes'],4)
                    self.assertTrue(all(sample == 0 for row in rows for sample in row[3::4]))
                for alpha in ('opaque','straight'):
                    for decode in (verify_image,decode_image):
                        with self.subTest(depth=depth,alpha=alpha,decode=decode.__name__):
                            with self.assertRaisesRegex(Render3DError,'PNG color-key transparency is unsupported'):
                                decode(path,output=output(depth=depth,alpha=alpha),resolution=[3,2])

    def test_png_ancillary_chunk_order_multiplicity_and_length(self):
        def chunk(kind, payload):
            return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)

        gama = chunk(b'gAMA', struct.pack('>I', 45455))
        srgb = chunk(b'sRGB', b'\x00')
        iccp = chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile()))
        phys = chunk(b'pHYs', struct.pack('>IIB', 2835, 2835, 1))
        time_chunk = chunk(b'tIME', struct.pack('>HBBBBB', 2026, 1, 1, 0, 0, 0))
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8, 16):
                path = Path(temporary) / f'rgb-{depth}.png'
                self.png(path, depth, alpha=False)
                original = path.read_bytes()
                opts = dict(output=output(depth=depth, alpha='opaque'), resolution=[3, 2])
                # Legal pre-IDAT gAMA and post-IDAT tIME pass through both APIs.
                for label, payload in (
                    ('pre-idat-gama', original[:33] + gama + original[33:]),
                    ('post-idat-time', original[:-12] + time_chunk + original[-12:]),
                ):
                    path.write_bytes(payload)
                    for decode in (verify_image, decode_image):
                        with self.subTest(depth=depth, case=label, decode=decode.__name__):
                            decoded = decode(path, **opts)
                            report = decoded[0] if decode is decode_image else decoded
                            self.assertEqual(set(report['channels']), set('RGB'))
                # Late gAMA and other pre-IDAT chunks after IDAT must reject.
                invalid = (
                    ('late-gama', original[:-12] + gama + original[-12:], 'corrupt-output', 'precede IDAT'),
                    ('late-srgb', original[:-12] + srgb + original[-12:], 'corrupt-output', 'precede IDAT'),
                    ('late-phys', original[:-12] + phys + original[-12:], 'corrupt-output', 'precede IDAT'),
                    ('duplicate-gama', original[:33] + gama + gama + original[33:], 'corrupt-output', 'Duplicate PNG ancillary'),
                    ('duplicate-time', original[:33] + time_chunk + original[33:-12] + time_chunk + original[-12:], 'corrupt-output', 'Duplicate PNG ancillary'),
                    ('srgb-and-iccp', original[:33] + srgb + iccp + original[33:], 'corrupt-output', 'both sRGB and iCCP'),
                    ('short-gama', original[:33] + chunk(b'gAMA', b'\x00\x00\x00') + original[33:], 'corrupt-output', 'ancillary chunk length'),
                    ('wrong-sbit-rgb', original[:33] + chunk(b'sBIT', b'\x08\x08\x08\x08') + original[33:], 'corrupt-output', 'ancillary chunk length'),
                    ('short-text', original[:33] + chunk(b'tEXt', b'x') + original[33:], 'corrupt-output', 'ancillary chunk length'),
                    ('hist-without-plte', original[:33] + chunk(b'hIST', b'\x00\x01') + original[33:], 'corrupt-output', 'hIST'),
                    ('unknown-ancillary', original[:33] + chunk(b'abCd', b'1234') + original[33:], 'unsupported-feature', 'Unsupported ancillary'),
                    ('invalid-reserved-bit', original[:33] + chunk(b'tExt', b'a\x00b') + original[33:], 'corrupt-output', 'Invalid PNG chunk type'),
                )
                for label, payload, category, message in invalid:
                    path.write_bytes(payload)
                    for decode in (verify_image, decode_image):
                        with self.subTest(depth=depth, case=label, decode=decode.__name__):
                            with self.assertRaisesRegex(Render3DError, message) as caught:
                                decode(path, **opts)
                            self.assertEqual(caught.exception.report['category'], category)
                            self.assertEqual(caught.exception.report['path'], 'image')

    def test_png_ancillary_payload_fields_and_entry_sizes(self):
        def chunk(kind, payload):
            return struct.pack('>I', len(payload)) + kind + payload + struct.pack('>I', zlib.crc32(kind + payload) & 0xffffffff)

        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8, 16):
                path = Path(temporary) / f'ancillary-{depth}.png'
                self.png(path, depth, alpha=False)
                original = path.read_bytes()
                opts = dict(output=output(depth=depth, alpha='opaque'), resolution=[3, 2])
                pre = lambda *chunks: original[:33] + b''.join(chunks) + original[33:]
                post = lambda *chunks: original[:-12] + b''.join(chunks) + original[-12:]

                valid_icc = _srgb_icc_profile()
                valid_icc_v4 = _srgb_icc_profile(version=(4, 0x40, 0, 0))
                valid_icc_lut = _srgb_icc_profile(
                    profile_class=b'prtr',
                    pcs=b'Lab ',
                    drop_tags=(b'rXYZ', b'gXYZ', b'bXYZ', b'rTRC', b'gTRC', b'bTRC'),
                    extra_tags=((b'A2B0', b'mft2\x00\x00\x00\x00' + b'\x00' * 16),),
                )

                # Valid payloads across supported core ancillary chunks must pass both APIs.
                valid_cases = (
                    ('valid-text-empty', post(chunk(b'tEXt', b'Author\x00'))),
                    ('valid-text-post', post(chunk(b'tEXt', b'Comment\x00render'))),
                    ('valid-ztxt', post(chunk(b'zTXt', b'Comment\x00\x00' + zlib.compress(b'compressed')))),
                    ('valid-itxt-plain', post(chunk(b'iTXt', b'Title\x00\x00\x00en-US\x00Titre\x00caf\xc3\xa9'))),
                    ('valid-itxt-compressed', post(chunk(b'iTXt', b'Title\x00\x01\x00en\x00\x00' + zlib.compress('café'.encode('utf-8'))))),
                    ('valid-itxt-bcp47-tags', post(
                        chunk(b'iTXt', b'A\x00\x00\x00\x00\x00empty'),
                        chunk(b'iTXt', b'B\x00\x00\x00zh-Hans-CN\x00\x00script-region'),
                        chunk(b'iTXt', b'C\x00\x00\x00es-419\x00\x00numeric-region'),
                        chunk(b'iTXt', b'D\x00\x00\x00zh-cmn-Hans-CN\x00\x00extlang'),
                        chunk(b'iTXt', b'E\x00\x00\x00sl-rozaj-biske-1994\x00\x00variants'),
                        chunk(b'iTXt', b'F\x00\x00\x00en-US-u-ca-gregory-x-priv\x00\x00ext-priv'),
                        chunk(b'iTXt', b'G\x00\x00\x00x-klingon\x00\x00privateuse'),
                        chunk(b'iTXt', b'H\x00\x00\x00i-default\x00\x00irregular'),
                        chunk(b'iTXt', b'I\x00\x00\x00en-GB-oed\x00\x00irregular2'),
                        chunk(b'iTXt', b'J\x00\x00\x00no-bok\x00\x00regular'),
                    )),
                    ('valid-iccp', pre(chunk(b'iCCP', b'sRGB\x00\x00' + zlib.compress(valid_icc)))),
                    ('valid-iccp-v4', pre(chunk(b'iCCP', b'sRGBv4\x00\x00' + zlib.compress(valid_icc_v4)))),
                    ('valid-iccp-lut', pre(chunk(b'iCCP', b'rgbLUT\x00\x00' + zlib.compress(valid_icc_lut)))),
                    ('valid-splt-8-and-16', pre(
                        chunk(b'sPLT', b'p8-dec\x00\x08' + b'\xff\x00\x00\xff\x00\x0a' + b'\x00\xff\x00\xff\x00\x05' + b'\x00\x00\xff\xff\x00\x05' + b'\x00\x00\x00\xff\x00\x00'),
                        chunk(b'sPLT', b'p8-zeros\x00\x08' + b'\xff\x00\x00\xff\x00\x00' * 3),
                        chunk(b'sPLT', b'p16-dec\x00\x10' + (b'\x00' * 8 + b'\xff\xff') + (b'\x00' * 8 + b'\x00\x05') + (b'\x00' * 8 + b'\x00\x05') + (b'\x00' * 8 + b'\x00\x00')),
                        chunk(b'sPLT', b'p16-zeros\x00\x10' + b'\x00' * 30),
                    )),
                    ('valid-chrm-sbit-bkgd-cicp-mdcv-clli-time', pre(
                        chunk(b'cHRM', struct.pack('>8I', 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),
                        chunk(b'sBIT', bytes((depth, depth, depth))),
                        chunk(b'bKGD', struct.pack('>3H', 0, (1 << depth) - 1, 1)),
                        chunk(b'cICP', bytes((1, 13, 0, 1))),
                        chunk(b'mDCV', struct.pack('>8H2I', 34000, 16000, 13250, 34500, 7500, 3000, 15635, 16450, 10000000, 50)),
                        chunk(b'cLLI', struct.pack('>2I', 10000000, 4000000)),
                    )[:-12] + chunk(b'tIME', struct.pack('>HBBBBB', 2024, 2, 29, 23, 59, 60)) + original[-12:]),
                )
                for label, payload in valid_cases:
                    path.write_bytes(payload)
                    for decode in (verify_image, decode_image):
                        with self.subTest(depth=depth, case=label, decode=decode.__name__):
                            decoded = decode(path, **opts)
                            report = decoded[0] if decode is decode_image else decoded
                            self.assertEqual(set(report['channels']), set('RGB'))

                # Malformed ancillary payloads (including tEXt without NUL and
                # 3-byte sPLT without an entry) must reject in both APIs.
                invalid_cases = (
                    ('text-no-nul-post', post(chunk(b'tEXt', b'ab')), 'corrupt-output'),
                    ('text-no-nul-pre', pre(chunk(b'tEXt', b'ab')), 'corrupt-output'),
                    ('text-empty-keyword', post(chunk(b'tEXt', b'\x00value')), 'corrupt-output'),
                    ('text-leading-space-keyword', post(chunk(b'tEXt', b' Key\x00value')), 'corrupt-output'),
                    ('text-double-space-keyword', post(chunk(b'tEXt', b'A  B\x00value')), 'corrupt-output'),
                    ('text-long-keyword', post(chunk(b'tEXt', b'k' * 80 + b'\x00v')), 'corrupt-output'),
                    ('text-nul-in-value', post(chunk(b'tEXt', b'Key\x00a\x00b')), 'corrupt-output'),
                    ('splt-three-bytes', pre(chunk(b'sPLT', b'a\x00\x08')), 'corrupt-output'),
                    ('splt-no-entry-16', pre(chunk(b'sPLT', b'a\x00\x10' + b'\x00' * 6)), 'corrupt-output'),
                    ('splt-partial-entry-8', pre(chunk(b'sPLT', b'a\x00\x08' + b'\x00' * 7)), 'corrupt-output'),
                    ('splt-bad-depth', pre(chunk(b'sPLT', b'a\x00\x04' + b'\x00' * 6)), 'corrupt-output'),
                    ('splt-no-nul', pre(chunk(b'sPLT', b'abcdefghi')), 'corrupt-output'),
                    ('splt-duplicate-name', pre(
                        chunk(b'sPLT', b'dup\x00\x08' + b'\x00' * 6),
                        chunk(b'sPLT', b'dup\x00\x08' + b'\x00' * 6),
                    ), 'corrupt-output'),
                    ('splt-8-increasing', pre(
                        chunk(b'sPLT', b'inc8\x00\x08' + b'\xff\x00\x00\xff\x00\x01' + b'\x00\xff\x00\xff\x00\x02'),
                    ), 'corrupt-output'),
                    ('splt-8-zero-then-one', pre(
                        chunk(b'sPLT', b'inc8z\x00\x08' + b'\xff\x00\x00\xff\x00\x00' + b'\x00\xff\x00\xff\x00\x01'),
                    ), 'corrupt-output'),
                    ('splt-8-late-increase', pre(
                        chunk(b'sPLT', b'inc8l\x00\x08' + b'\xff\x00\x00\xff\x00\x0a' + b'\x00\xff\x00\xff\x00\x05' + b'\x00\x00\xff\xff\x00\x06'),
                    ), 'corrupt-output'),
                    ('splt-16-increasing', pre(
                        chunk(b'sPLT', b'inc16\x00\x10' + (b'\x00' * 8 + b'\x00\x01') + (b'\x00' * 8 + b'\x00\x02')),
                    ), 'corrupt-output'),
                    ('splt-16-zero-then-one', pre(
                        chunk(b'sPLT', b'inc16z\x00\x10' + (b'\x00' * 8 + b'\x00\x00') + (b'\x00' * 8 + b'\x00\x01')),
                    ), 'corrupt-output'),
                    ('splt-16-late-increase', pre(
                        chunk(b'sPLT', b'inc16l\x00\x10' + (b'\x00' * 8 + b'\x00\x0a') + (b'\x00' * 8 + b'\x00\x05') + (b'\x00' * 8 + b'\x00\x06')),
                    ), 'corrupt-output'),
                    ('ztxt-no-nul', post(chunk(b'zTXt', b'abcd')), 'corrupt-output'),
                    ('ztxt-bad-method', post(chunk(b'zTXt', b'a\x00\x01' + zlib.compress(b'x'))), 'corrupt-output'),
                    ('ztxt-corrupt-zlib', post(chunk(b'zTXt', b'a\x00\x00notzlib')), 'corrupt-output'),
                    ('ztxt-trailing-zlib', post(chunk(b'zTXt', b'a\x00\x00' + zlib.compress(b'x') + b'z')), 'corrupt-output'),
                    ('ztxt-nul-in-text', post(chunk(b'zTXt', b'a\x00\x00' + zlib.compress(b'a\x00b'))), 'corrupt-output'),
                    ('itxt-no-nuls', post(chunk(b'iTXt', b'abcdef')), 'corrupt-output'),
                    ('itxt-bad-flag', post(chunk(b'iTXt', b'a\x00\x02\x00\x00\x00')), 'corrupt-output'),
                    ('itxt-bad-method', post(chunk(b'iTXt', b'a\x00\x01\x01\x00\x00' + zlib.compress(b'x'))), 'corrupt-output'),
                    ('itxt-bad-lang', post(chunk(b'iTXt', b'a\x00\x00\x00-en\x00\x00x')), 'corrupt-output'),
                    ('itxt-numeric-primary-lang', post(chunk(b'iTXt', b'a\x00\x00\x00123\x00\x00x')), 'corrupt-output'),
                    ('itxt-numeric-primary-subtag', post(chunk(b'iTXt', b'a\x00\x00\x00123-en\x00\x00x')), 'corrupt-output'),
                    ('itxt-trailing-newline-lang', post(chunk(b'iTXt', b'a\x00\x00\x00en\n\x00\x00x')), 'corrupt-output'),
                    ('itxt-bare-x-lang', post(chunk(b'iTXt', b'a\x00\x00\x00x\x00\x00x')), 'corrupt-output'),
                    ('itxt-single-letter-lang', post(chunk(b'iTXt', b'a\x00\x00\x00a\x00\x00x')), 'corrupt-output'),
                    ('itxt-trailing-dash-lang', post(chunk(b'iTXt', b'a\x00\x00\x00en-\x00\x00x')), 'corrupt-output'),
                    ('itxt-double-dash-lang', post(chunk(b'iTXt', b'a\x00\x00\x00en--US\x00\x00x')), 'corrupt-output'),
                    ('itxt-empty-ext-lang', post(chunk(b'iTXt', b'a\x00\x00\x00en-u\x00\x00x')), 'corrupt-output'),
                    ('itxt-dup-singleton-lang', post(chunk(b'iTXt', b'a\x00\x00\x00en-u-ca-U-nu\x00\x00x')), 'corrupt-output'),
                    ('itxt-region-before-script', post(chunk(b'iTXt', b'a\x00\x00\x00en-US-Latn\x00\x00x')), 'corrupt-output'),
                    ('itxt-bad-utf8-plain', post(chunk(b'iTXt', b'a\x00\x00\x00\x00\x00\xff')), 'corrupt-output'),
                    ('itxt-bad-utf8-compressed', post(chunk(b'iTXt', b'a\x00\x01\x00\x00\x00' + zlib.compress(b'\xff'))), 'corrupt-output'),
                    ('iccp-bad-method', pre(chunk(b'iCCP', b's\x00\x01' + zlib.compress(valid_icc))), 'corrupt-output'),
                    ('iccp-empty-profile', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(b''))), 'corrupt-output'),
                    ('iccp-seven-byte-profile', pre(chunk(b'iCCP', b'sRGB\x00\x00' + zlib.compress(b'profile'))), 'corrupt-output'),
                    ('iccp-gray-profile', pre(chunk(b'iCCP', b'g\x00\x00' + zlib.compress(_srgb_icc_profile(color_space=b'GRAY')))), 'corrupt-output'),
                    ('iccp-cmyk-profile', pre(chunk(b'iCCP', b'c\x00\x00' + zlib.compress(_srgb_icc_profile(color_space=b'CMYK')))), 'corrupt-output'),
                    ('iccp-bad-signature', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(signature=b'xxxx')))), 'corrupt-output'),
                    ('iccp-bad-version', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(version=(3, 0, 0, 0))))), 'corrupt-output'),
                    ('iccp-bad-class', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(profile_class=b'link')))), 'corrupt-output'),
                    ('iccp-bad-pcs', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(pcs=b'RGB ')))), 'corrupt-output'),
                    ('iccp-bad-intent', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(intent=4)))), 'corrupt-output'),
                    ('iccp-nonzero-reserved', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(reserved=b'\x01' + b'\x00' * 27)))), 'corrupt-output'),
                    ('iccp-size-mismatch-short', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(declared_size=len(valid_icc) + 4)))), 'corrupt-output'),
                    ('iccp-size-mismatch-trailing', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(trailing=b'\x00\x00\x00\x00')))), 'corrupt-output'),
                    ('iccp-dup-tag', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(dup_tag=True)))), 'corrupt-output'),
                    ('iccp-misaligned-tag', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(misalign_first=True)))), 'corrupt-output'),
                    ('iccp-overflow-tag', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(overflow_first=True)))), 'corrupt-output'),
                    ('iccp-missing-required-tag', pre(chunk(b'iCCP', b's\x00\x00' + zlib.compress(_srgb_icc_profile(drop_tags=(b'wtpt',))))), 'corrupt-output'),
                    ('iccp-corrupt-zlib', pre(chunk(b'iCCP', b's\x00\x00garbage')), 'corrupt-output'),
                    ('gama-zero', pre(chunk(b'gAMA', struct.pack('>I', 0))), 'corrupt-output'),
                    ('chrm-zero-wy', pre(chunk(b'cHRM', struct.pack('>8I', 31270, 0, 64000, 33000, 30000, 60000, 15000, 6000))), 'corrupt-output'),
                    ('srgb-bad-intent', pre(chunk(b'sRGB', b'\x04')), 'corrupt-output'),
                    ('sbit-zero', pre(chunk(b'sBIT', bytes((0, depth, depth)))), 'corrupt-output'),
                    ('sbit-exceeds-depth', pre(chunk(b'sBIT', bytes((depth + 1, depth, depth)))), 'corrupt-output'),
                    ('phys-bad-unit', pre(chunk(b'pHYs', struct.pack('>IIB', 2835, 2835, 2))), 'corrupt-output'),
                    ('cicp-bad-matrix', pre(chunk(b'cICP', bytes((1, 13, 1, 1)))), 'corrupt-output'),
                    ('cicp-bad-range', pre(chunk(b'cICP', bytes((1, 13, 0, 2)))), 'corrupt-output'),
                    ('mdcv-bad-luminance', pre(chunk(b'mDCV', struct.pack('>8H2I', 34000, 16000, 13250, 34500, 7500, 3000, 15635, 16450, 10, 50))), 'corrupt-output'),
                    ('clli-fall-gt-cll', pre(chunk(b'cLLI', struct.pack('>2I', 100, 200))), 'corrupt-output'),
                    ('time-bad-month', post(chunk(b'tIME', struct.pack('>HBBBBB', 2026, 13, 1, 0, 0, 0))), 'corrupt-output'),
                    ('time-nonleap-feb29', post(chunk(b'tIME', struct.pack('>HBBBBB', 2026, 2, 29, 0, 0, 0))), 'corrupt-output'),
                    ('time-bad-second', post(chunk(b'tIME', struct.pack('>HBBBBB', 2026, 1, 1, 0, 0, 61))), 'corrupt-output'),
                    ('unsupported-exif', post(chunk(b'eXIf', b'II*\x00\x08\x00\x00\x00')), 'unsupported-feature'),
                    ('unsupported-offs', pre(chunk(b'oFFs', struct.pack('>iiB', 0, 0, 0))), 'unsupported-feature'),
                    ('unsupported-pcal', pre(chunk(b'pCAL', b'a\x00' + b'\x00' * 13)), 'unsupported-feature'),
                    ('unsupported-scal', pre(chunk(b'sCAL', b'\x011\x001')), 'unsupported-feature'),
                    ('unsupported-ster', pre(chunk(b'sTER', b'\x00')), 'unsupported-feature'),
                )
                if depth == 8:
                    invalid_cases += (('bkgd-exceeds-8bit', pre(chunk(b'bKGD', struct.pack('>3H', 256, 0, 0))), 'corrupt-output'),)
                for label, payload, category in invalid_cases:
                    path.write_bytes(payload)
                    for decode in (verify_image, decode_image):
                        with self.subTest(depth=depth, case=label, decode=decode.__name__):
                            with self.assertRaises(Render3DError) as caught:
                                decode(path, **opts)
                            self.assertEqual(caught.exception.report['category'], category)
                            self.assertEqual(caught.exception.report['path'], 'image')

                # Decompression bombs in zTXt and iCCP must reject within memory_bytes.
                iccp_bomb = pre(chunk(b'iCCP', b'sRGB\x00\x00' + zlib.compress(
                    _srgb_icc_profile(declared_size=512 * 1024, trailing=b'\x00' * (512 * 1024 - len(valid_icc))))))
                for label, bomb in (
                    ('ztxt-bomb', post(chunk(b'zTXt', b'Comment\x00\x00' + zlib.compress(b'a' * (512 * 1024))))),
                    ('iccp-bomb', iccp_bomb),
                ):
                    path.write_bytes(bomb)
                    for decode in (verify_image, decode_image):
                        with self.subTest(depth=depth, case=label, decode=decode.__name__):
                            with self.assertRaises(Render3DError) as caught:
                                decode(path, memory_bytes=256 * 1024, **opts)
                            self.assertEqual(caught.exception.report['category'], 'system-memory')
                            self.assertEqual(caught.exception.report['path'], 'image')

            # Long private-use BCP 47 iTXt tag (~98 KiB) must validate in bounded memory.
            long_path = Path(temporary) / 'itxt-long-private.png'
            self.png(long_path, 8, alpha=False)
            original = long_path.read_bytes()
            long_tag = b'x' + b'-a' * 50000
            long_png = original[:33] + chunk(b'iTXt', b'Title\x00\x00\x00' + long_tag + b'\x00\x00ok') + original[33:]
            long_path.write_bytes(long_png)
            budget = 256 * 1024
            opts = dict(output=output(depth=8, alpha='opaque'), resolution=[3, 2], memory_bytes=budget)
            for decode in (verify_image, decode_image):
                decode(long_path, **opts)
                tracemalloc.start()
                try:
                    baseline, _ = tracemalloc.get_traced_memory()
                    decoded = decode(long_path, **opts)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                report = decoded[0] if decode is decode_image else decoded
                self.assertEqual(set(report['channels']), set('RGB'))
                self.assertLessEqual(peak - baseline, budget)

    def test_policy_and_option_errors_preserve_sanitized_diagnostic_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'private-policy-dir'
            folder.mkdir()
            rgb = folder / 'private-rgb.png'
            self.png(rgb, alpha=False)
            rgba = folder / 'private-rgba.png'
            self.png(rgba, alpha=True)
            depth_exr = folder / 'private-depth.exr'
            self.exr(depth_exr, channels={'Z': np.full((2, 3), -1.0, dtype=np.float32)})
            normal_exr = folder / 'private-normal.exr'
            self.exr(normal_exr, channels={name: np.full((2, 3), 2.0, dtype=np.float32) for name in 'RGB'})
            cases = (
                ('rgb-missing-alpha', rgb, dict(output=output(alpha='straight'), resolution=[3, 2]), 'corrupt-output'),
                ('opaque-transparent', rgba, dict(output=output(alpha='opaque'), resolution=[3, 2]), 'corrupt-output'),
                ('negative-depth', depth_exr, dict(output=output('exr', 32, passes=['depth']), resolution=[3, 2], pass_name='depth'), 'corrupt-output'),
                ('out-of-range-normal', normal_exr, dict(output=output('exr', 32, passes=['normal']), resolution=[3, 2], pass_name='normal'), 'corrupt-output'),
                ('invalid-pass-option', rgb, dict(output=output(), resolution=[3, 2], pass_name='depth'), 'invalid-input'),
                ('invalid-budget-option', rgb, dict(output=output(), resolution=[3, 2], max_bytes=0), 'invalid-input'),
            )
            for label, path, kwargs, category in cases:
                for decode in (verify_image, decode_image):
                    with self.subTest(case=label, decode=decode.__name__):
                        with self.assertRaises(Render3DError) as caught:
                            decode(path, **kwargs)
                        report = caught.exception.report
                        self.assertEqual(report['category'], category)
                        self.assertEqual(report['path'], 'image')
                        self.assertNotIn('private-', json.dumps(report))

            # Full-result post-decode failure must report the canonical frame path.
            request, result, root, snapshot, backend = self.scene_result(Path(temporary))
            second = root / 'frames/000001.png'
            self.png(second, alpha=False)
            second_bytes = second.read_bytes()
            bad_result = deepcopy(result)
            bad_result['images'][1]['file'].update(
                bytes=len(second_bytes),
                sha256=hashlib.sha256(second_bytes).hexdigest(),
            )
            with self.assertRaises(Render3DError) as caught:
                verify_result(request, bad_result, root, snapshot_root=snapshot, expected_backend=backend)
            self.assertEqual(caught.exception.report['category'], 'corrupt-output')
            self.assertEqual(caught.exception.report['path'], 'frames/000001.png')

            # Declaration mismatch also identifies the canonical frame path.
            mismatch = deepcopy(result)
            mismatch['images'][1]['bit_depth'] = 16
            with self.assertRaises(Render3DError) as caught:
                verify_result(request, mismatch, root, snapshot_root=snapshot, expected_backend=backend)
            self.assertEqual(caught.exception.report['category'], 'corrupt-output')
            self.assertEqual(caught.exception.report['path'], 'frames/000001.png')

    def test_exr_requires_matching_zero_origin_data_and_display_windows(self):
        def window(x,y,width=3,height=2):
            return (np.array([x,y],dtype=np.int32),np.array([x+width-1,y+height-1],dtype=np.int32))
        full=window(0,0)
        cases=(
            ('full',full,full,True),
            ('larger-canvas',full,window(0,0,4,3),False),
            ('shifted-data',window(1,1),full,False),
            ('shifted-display',full,window(1,1),False),
            ('negative-origin',window(-1,-1),window(-1,-1),False),
            ('shifted-both',window(1,1),window(1,1),False),
        )
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (16,32):
                for label,data,display,accepted in cases:
                    with self.subTest(depth=depth,case=label):
                        path=Path(temporary)/f'{depth}-{label}.exr'
                        self.exr(path,depth,header={'dataWindow':data,'displayWindow':display})
                        for decode in (verify_image,decode_image):
                            if accepted:
                                decoded=decode(path,output=output('exr',depth),resolution=[3,2])
                                report=decoded[0] if decode is decode_image else decoded
                                self.assertEqual(report['resolution'],[3,2])
                                self.assertEqual(report['channels']['R']['maximum'],10)
                                if decode is decode_image:
                                    self.assertEqual(decoded[1]['R'].shape,(2,3))
                                    self.assertEqual(float(decoded[1]['R'][0,2]),10)
                            else:
                                with self.assertRaisesRegex(Render3DError,'zero-origin requested full frame'):
                                    decode(path,output=output('exr',depth),resolution=[3,2])

    def test_half_full_exr_decode_hdr_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (16,32):
                path=Path(temporary)/f'{depth}.exr';self.exr(path,depth)
                report=verify_image(path,output=output('exr',depth),resolution=[3,2])
                self.assertEqual(report['channels']['R']['maximum'],10)
                self.assertEqual(report['channels']['R']['type'],'half' if depth==16 else 'float')

    def test_preview_arrays_retain_png16_and_hdr_precision(self):
        with tempfile.TemporaryDirectory() as temporary:
            png_path=Path(temporary)/'test.png';self.png(png_path,16)
            report,pixels=decode_image(png_path,output=output(depth=16),resolution=[3,2])
            self.assertEqual(pixels['A'].shape,(2,3))
            self.assertEqual(float(pixels['A'][0,0]),32767/65535)
            exr_path=Path(temporary)/'test.exr';self.exr(exr_path)
            report,pixels=decode_image(exr_path,output=output('exr',32),resolution=[3,2])
            self.assertEqual(float(pixels['R'][0,2]),10)

    @unittest.skipUnless(hasattr(__import__('os'),'mkfifo'),'FIFO support required')
    def test_fifo_rejects_without_waiting_for_writer(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'pipe';os.mkfifo(path)
            with self.assertRaises(Render3DError):verify_image(path,output=output(),resolution=[3,2])

    def test_malformed_wrong_size_precision_and_alpha_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'test.png';self.png(path)
            for kwargs in (dict(output=output(),resolution=[1,2]),dict(output=output(depth=16),resolution=[3,2]),dict(output=output(alpha='opaque'),resolution=[3,2])):
                with self.assertRaises(Render3DError):verify_image(path,**kwargs)
            original=path.read_bytes()
            for payload in (original[:30],original+b'extra',b'not an image',original[:50]+b'bad'+original[53:]):
                path.write_bytes(payload)
                with self.assertRaises(Render3DError):verify_image(path,output=output(),resolution=[3,2])

    def test_image_resource_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'test.png';self.png(path)
            for kwargs in (dict(max_bytes=2),dict(memory_bytes=1)):
                with self.assertRaises(Render3DError):verify_image(path,output=output(),resolution=[3,2],**kwargs)

    def test_nonfinite_exr_and_wrong_channels_reject(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'test.exr'
            self.exr(path,channels={'Z':np.full((2,3),np.inf,dtype=np.float32)})
            with self.assertRaises(Render3DError):verify_image(path,output=output('exr',32,passes=['depth']),resolution=[3,2],pass_name='depth')
            self.exr(path,channels={'Z':np.ones((2,3),dtype=np.float32)})
            with self.assertRaises(Render3DError):verify_image(path,output=output('exr',32),resolution=[3,2])
            report=verify_image(path,output=output('exr',32,passes=['depth']),resolution=[3,2],pass_name='depth')
            self.assertEqual(set(report['channels']),{'Z'})

    def scene_result(self,root):
        source=root/'source';snapshot_root=root/'snapshot';build_example(source)
        snapshot=create_snapshot(source,snapshot_root,Scene3DAdapter());raw=(snapshot_root/'snapshot.json').read_bytes()
        request=dict(schema_version=1,kind='render3d-request',id='test',project={'id':'project','version':'1.0.0'},
            scene={'id':'example-scene','version':'1.0.0'},shot={'id':'example-shot','version':'1.0.0'},mode='3d',
            snapshot={'path':'snapshot.json','sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)},fps={'numerator':24,'denominator':1},
            frame_range={'start':0,'end':2},source_start={'numerator':0,'denominator':1},playback_rate={'numerator':1,'denominator':1},camera='camera',
            settings=dict(engine='cycles',device_policy='cpu',device=None,allow_cpu_fallback=False,resolution=[3,2],samples=1,seed=0,denoise=False,
                output=output(),exposure=0,view_transform='standard',resources={'memory_bytes':1024**3,'storage_bytes':1024**3,'timeout_seconds':60,'workers':1,'max_frames':2}),
            priority=0,max_attempts=1,cache_policy='verify-reuse',destination={'path':'output','owner_token':'test'})
        backend=dict(id='blender',adapter_version='1.0.0',application_version='fixture',executable_sha256='0'*64,worker_sha256='1'*64,platform='fixture',engine='cycles',device='cpu')
        destination=root/'output';(destination/'frames').mkdir(parents=True)
        images=[]
        for n in range(2):
            path=destination/'frames'/f'{n:06d}.png';self.png(path)
            images.append(dict(frame=n,file={'path':f'frames/{n:06d}.png','bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},format='png',bit_depth=8,pass_name='combined',resolution=[3,2]))
        result=dict(schema_version=1,kind='render3d-result',job='test',request_sha256=object_hash(request),snapshot_sha256=snapshot['snapshot_sha256'],
            backend=backend,status='complete',requested_frames=[0,1],successful=[0,1],failed=[],skipped=[],reused=[],images=images,diagnostics=[],
            usage={'elapsed_seconds':0,'peak_memory_bytes':None,'output_bytes':None,'measurement':'unavailable'},logs=[],manifest=None,
            verification={'status':'not-run','verifier':None,'evidence':None})
        return request,result,destination,snapshot_root,backend

    def test_result_enforces_requested_engine_device_and_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            cases=[('cpu',None,False,'cpu','eevee',False),
                   ('cpu',None,False,'cuda','cycles',False),
                   ('gpu-required','cuda',False,'cpu','cycles',False),
                   ('gpu-required','cuda',False,'metal','cycles',False),
                   ('gpu-required','cuda',False,'cuda','cycles',True),
                   ('gpu-required',None,False,'cuda','cycles',True),
                   ('gpu-preferred','cuda',False,'cpu','cycles',False),
                   ('gpu-preferred','cuda',True,'cpu','cycles',True),
                   ('gpu-preferred','cuda',True,'metal','cycles',False),
                   ('gpu-preferred','cuda',False,'cuda','cycles',True),
                   ('cpu',None,False,'cpu','cycles',True)]
            for policy,device,fallback,actual,engine,accepted in cases:
                req=deepcopy(request);res=deepcopy(result);observed=deepcopy(backend)
                req['settings'].update(device_policy=policy,device=device,allow_cpu_fallback=fallback)
                observed.update(device=actual,engine=engine)
                res.update(request_sha256=object_hash(req),backend=observed)
                with self.subTest(policy=policy,device=device,actual=actual,engine=engine,fallback=fallback):
                    if accepted:
                        self.assertEqual(verify_result(req,res,root,snapshot_root=snapshot,expected_backend=observed)['status'],'passed')
                    else:
                        with self.assertRaises(Render3DError):
                            verify_result(req,res,root,snapshot_root=snapshot,expected_backend=observed)

    def test_result_full_decode_provisional_status_and_input_bindings(self):
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            before=deepcopy(result)
            report=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(report['decoded_frames'],2);self.assertEqual(report['decoded_images'],2)
            self.assertEqual(result,before)
            self.assertEqual(report['request_sha256'],object_hash(request))
            self.assertEqual(report['settings_sha256'],object_hash(request['settings']))
            self.assertEqual(report['images'][1]['presentation_time'],{'numerator':1,'denominator':24})
            bad=deepcopy(result);bad['status']='invented'
            with self.assertRaises(Render3DError):verify_result(request,bad,root,snapshot_root=snapshot,expected_backend=backend)

    def test_result_verifier_identity_binds_loaded_verifier_and_helper(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            request, result, root, snapshot, backend = self.scene_result(folder)
            scripts = folder / 'scripts'
            scripts.mkdir()
            names = ('render3d_verify.py', 'exr_consumption.py')
            for name in names:
                (scripts / name).write_bytes((ROOT / 'scripts' / name).read_bytes())

            def source_digests():
                return {name: hashlib.sha256((scripts / name).read_bytes()).hexdigest() for name in names}

            def load_verifier(*, fresh_helper):
                sys.modules.pop('render3d_verify', None)
                if fresh_helper:
                    sys.modules.pop('exr_consumption', None)
                module = importlib.import_module('render3d_verify')
                return module.RenderArtifactVerifier(snapshot, backend)

            def identity(verifier):
                report = verifier.verify(request, result, root)
                self.assertEqual(report['decoded_images'], 2)
                return report['verifier']

            with mock.patch.dict(sys.modules), mock.patch.object(sys, 'path', [str(scripts), *sys.path]):
                original_sources = source_digests()
                resident = load_verifier(fresh_helper=True)
                original = identity(resident)
                self.assertEqual(original['code_sha256'], object_hash(original_sources))

                with (scripts / names[1]).open('ab') as helper:
                    helper.write(b'\n# independent fixture revision\n')
                helper_sources = source_digests()
                self.assertEqual(identity(resident), original)
                self.assertEqual(identity(load_verifier(fresh_helper=False)), original)
                helper_revision = identity(load_verifier(fresh_helper=True))
                self.assertEqual(helper_revision['code_sha256'], object_hash(helper_sources))
                self.assertNotEqual(helper_revision['code_sha256'], original['code_sha256'])

                verifier_file = scripts / names[0]
                updated_id = 'render3d-test-revision'
                verifier_file.write_bytes(verifier_file.read_bytes().replace(
                    b"'render3d-independent-pixels'", repr(updated_id).encode('ascii')))
                self.assertEqual(identity(resident), original)
                new_instance = load_verifier(fresh_helper=True)
                fresh = identity(new_instance)
                self.assertEqual(fresh['id'], updated_id)
                self.assertEqual(fresh['code_sha256'], object_hash(source_digests()))
                self.assertNotEqual(fresh['code_sha256'], helper_revision['code_sha256'])

                # reload() keeps the old module namespace alive for existing instances.
                with verifier_file.open('ab') as source:
                    source.write(b'\n# in-place verifier reload\n')
                module = importlib.reload(sys.modules['render3d_verify'])
                with self.assertRaisesRegex(Render3DError, 'implementation changed after loading'):
                    identity(new_instance)
                next_instance = module.RenderArtifactVerifier(snapshot, backend)
                self.assertEqual(identity(next_instance)['code_sha256'], object_hash(source_digests()))
                with (scripts / names[1]).open('ab') as helper:
                    helper.write(b'\n# in-place helper reload\n')
                importlib.reload(sys.modules['exr_consumption'])
                with self.assertRaisesRegex(Render3DError, 'implementation changed after loading'):
                    identity(next_instance)

    def test_import_detects_cached_bytecode_from_another_source_revision(self):
        import os
        import py_compile

        for name, old, new in (
                ('render3d_verify', b'render3d-independent-pixels', b'render3d-independent-sample'),
                ('exr_consumption', b'EXR compressed payload', b'EXR compressed samples')):
            with self.subTest(module=name), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                for module in ('render3d_verify', 'exr_consumption'):
                    source = ROOT / 'scripts' / (module + '.py')
                    (folder / source.name).write_bytes(source.read_bytes())
                path = folder / (name + '.py')
                previous = path.read_bytes()
                self.assertIn(old, previous)
                self.assertEqual(len(old), len(new))
                py_compile.compile(str(path), doraise=True,
                                   invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
                timestamp = path.stat()
                path.write_bytes(previous.replace(old, new))
                os.utime(path, ns=(timestamp.st_atime_ns, timestamp.st_mtime_ns))
                with mock.patch.dict(sys.modules), mock.patch.object(sys, 'path', [str(folder), *sys.path]):
                    for module in ('render3d_verify', 'exr_consumption'):
                        sys.modules.pop(module, None)
                    with self.assertRaisesRegex(Render3DError, 'source differs from the loaded code'):
                        importlib.import_module('render3d_verify')

    def test_result_decodes_from_a_scoped_output_directory(self):
        from atomic_publish import pinned_directory, private_stage_supported
        from rig_errors import directory_capability

        if not private_stage_supported():
            self.skipTest('Scoped output requires the Linux descriptor adapter.')
        with tempfile.TemporaryDirectory() as temporary:
            request, result, root, snapshot, backend = self.scene_result(Path(temporary))
            with pinned_directory(root) as descriptor, directory_capability(descriptor) as capability:
                report = verify_result(request, result, capability.path, snapshot_root=snapshot,
                                       expected_backend=backend)
            self.assertEqual(report['decoded_frames'], 2)
            self.assertEqual([image['sha256'] for image in report['images']],
                             [image['file']['sha256'] for image in result['images']])

    def test_optional_source_budget_fails_closed(self):
        import render3d_snapshot

        with tempfile.TemporaryDirectory() as temporary:
            request, result, root, snapshot, backend = self.scene_result(Path(temporary))
            with self.assertRaises(Render3DError) as caught:
                verify_result(request, result, root, snapshot_root=snapshot,
                              expected_backend=backend, max_total_bytes=1)
            category = ('storage-exhaustion' if hasattr(render3d_snapshot, 'native_memory_budget')
                        else 'unsupported-feature')
            self.assertEqual(caught.exception.report['category'], category)

    def test_scoped_source_requires_the_bounded_snapshot_owner(self):
        from atomic_publish import pinned_directory, private_stage_supported
        from rig_errors import directory_capability

        if not private_stage_supported():
            self.skipTest('Scoped source requires the Linux descriptor adapter.')
        with tempfile.TemporaryDirectory() as temporary:
            request, result, root, snapshot, backend = self.scene_result(Path(temporary))
            legacy_owner = mock.Mock(spec=['verify_snapshot'])
            with (pinned_directory(snapshot) as descriptor,
                  directory_capability(descriptor) as capability,
                  mock.patch.dict(sys.modules, {'render3d_snapshot': legacy_owner}),
                  self.assertRaises(Render3DError) as caught):
                verify_result(request, result, root, snapshot_root=capability.path,
                              expected_backend=backend)
            self.assertEqual(caught.exception.report['category'], 'unsupported-feature')
            legacy_owner.verify_snapshot.assert_not_called()

    def test_result_rejects_missing_corrupt_extra_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            for key in ('request_sha256','snapshot_sha256'):
                bad=deepcopy(result);bad[key]='2'*64
                with self.assertRaises(Render3DError):verify_result(request,bad,root,snapshot_root=snapshot,expected_backend=backend)
            bad=deepcopy(result);bad['backend']['application_version']='different'
            with self.assertRaises(Render3DError):verify_result(request,bad,root,snapshot_root=snapshot,expected_backend=backend)
            extra=root/'frames'/'unexpected.png';extra.write_bytes((root/'frames/000000.png').read_bytes())
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            extra.unlink();(root/'frames/000000.png').write_bytes(b'corrupt')
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            (root/'frames/000000.png').unlink()
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)

    def test_result_rejects_symlink_image_and_changed_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            image=root/'frames/000000.png';target=root/'copy.png';image.rename(target);image.symlink_to(target)
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            image.unlink();target.rename(image)
            (snapshot/'triangle.obj').write_bytes(b'changed')
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)

    def test_unexpected_directory_and_nonregular_inventory_reject(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            extra=root/'frames'/'unexpected';extra.mkdir()
            with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            extra.rmdir()
            if hasattr(os,'mkfifo'):
                os.mkfifo(extra)
                with self.assertRaises(Render3DError):verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)


    def test_preserved_policy_probe_requires_affirmative_device_class(self):
        # Preserve all six cases from the independent policy probe, then cover
        # opaque selected IDs, ambiguous spellings, and explicit fallback.
        cases=[('cpu',None,False,'cpu',True),
               ('gpu-required',None,False,'cuda',True),
               ('gpu-required',None,False,'cpu',False),
               ('gpu-required',None,False,'CPU',False),
               ('gpu-required',None,False,'unknown',False),
               ('gpu-preferred',None,False,'unavailable',False),
               ('gpu-preferred',None,True,'unknown',False),
               ('gpu-preferred',None,True,'CPU',False),
               ('gpu-required','unknown',False,'unknown',False),
               ('gpu-required','CUDA:0',False,'CUDA:0',False),
               ('gpu-required',None,False,'CUDA',False),
               ('gpu-preferred',None,True,'cpu',True),
               ('gpu-preferred','cuda',True,'cpu',True),
               ('gpu-preferred','cuda',False,'cuda',True)]
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            for policy,selected,fallback,actual,accepted in cases:
                req,res,observed=deepcopy(request),deepcopy(result),deepcopy(backend)
                req['settings'].update(device_policy=policy,device=selected,allow_cpu_fallback=fallback)
                observed['device']=actual
                res.update(request_sha256=object_hash(req),backend=observed)
                with self.subTest(policy=policy,selected=selected,fallback=fallback,actual=actual):
                    if accepted:
                        report=verify_result(req,res,root,snapshot_root=snapshot,expected_backend=observed)
                        self.assertEqual(report['status'],'passed')
                        self.assertEqual(report['decoded_images'],2)
                        self.assertEqual(report['backend'],observed)
                    else:
                        with self.assertRaises(Render3DError) as caught:
                            verify_result(req,res,root,snapshot_root=snapshot,expected_backend=observed)
                        self.assertEqual(caught.exception.report['category'],'unsupported-device')

    def test_real_parent_symlink_replacement_between_validation_and_capture_rejects(self):
        import render3d_verify
        original=render3d_verify._image_source
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            control=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(control['decoded_images'],2)
            replacement=root.parent/'replacement';replacement.mkdir()
            for image in (root/'frames').iterdir():
                (replacement/image.name).write_bytes(image.read_bytes())
            scheduled=[]
            @contextmanager
            def replace_parent(path, **options):
                replaced=False
                if path.parent == root/'frames' and not scheduled:
                    (root/'frames').rename(root/'held-frames')
                    (root/'frames').symlink_to(replacement,target_is_directory=True)
                    scheduled.append(True);replaced=True
                try:
                    with original(path,**options) as source:
                        yield source
                finally:
                    if replaced:
                        (root/'frames').unlink();(root/'held-frames').rename(root/'frames')
            with mock.patch.object(render3d_verify,'_image_source',replace_parent):
                with self.assertRaises(Render3DError) as caught:
                    verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(scheduled,[True])
            self.assertEqual(caught.exception.report['category'],'corrupt-output')
            restored=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(restored['images'],control['images'])

    def test_real_parent_replacement_during_read_rejects(self):
        import render3d_verify
        original=render3d_verify.open_payload
        with tempfile.TemporaryDirectory() as temporary:
            parent=Path(temporary)/'images';parent.mkdir()
            path=parent/'image.png';self.png(path)
            reference=hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(verify_image(path,output=output(),resolution=[3,2])['sha256'],reference)
            scheduled=[]
            @contextmanager
            def replace_parent(root,name,**options):
                with original(root,name,**options) as opened:
                    scheduled.append(True)
                    parent.rename(parent.with_name('held-images'))
                    parent.mkdir();self.png(path)
                    yield opened
            with mock.patch.object(render3d_verify,'open_payload',replace_parent):
                with self.assertRaises(Render3DError) as caught:
                    verify_image(path,output=output(),resolution=[3,2])
            self.assertEqual(scheduled,[True])
            self.assertEqual(caught.exception.report['category'],'corrupt-output')
            # Replacement bytes are valid; refusal is directory/file identity.
            self.assertEqual(verify_image(path,output=output(),resolution=[3,2])['sha256'],reference)

    def test_scoped_output_retains_authority_after_ordinary_name_replacement(self):
        from atomic_publish import pinned_directory, private_stage_supported
        from rig_errors import directory_capability
        if not private_stage_supported():
            self.skipTest('Scoped output requires the Linux descriptor adapter.')
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            with pinned_directory(root) as descriptor, directory_capability(descriptor) as capability:
                root.rename(root.with_name('held-output'))
                root.mkdir();(root/'frames').mkdir()
                (root/'frames/000000.png').write_bytes(b'not the scoped image')
                report=verify_result(request,result,capability.path,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(report['decoded_images'],2)
            self.assertEqual([image['sha256'] for image in report['images']],
                             [image['file']['sha256'] for image in result['images']])

    def test_inventory_root_replacement_is_not_accepted(self):
        import render3d_verify
        original=render3d_verify._image_inventory
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            scheduled=[]
            def replace_root(path,descriptor,passes,limit):
                scheduled.append(True)
                root.rename(root.with_name('held-output'))
                root.mkdir();(root/'frames').mkdir()
                for image in root.with_name('held-output').joinpath('frames').iterdir():
                    (root/'frames'/image.name).write_bytes(image.read_bytes())
                return original(path,descriptor,passes,limit)
            with mock.patch.object(render3d_verify,'_image_inventory',replace_root):
                with self.assertRaises(Render3DError) as caught:
                    verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(scheduled,[True])
            self.assertEqual(caught.exception.report['category'],'corrupt-output')

    def test_actual_exr_channels_and_decoded_budget_reject_before_constructor(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'channels.exr'
            for count,resolution,budget,decode in ((65,[3,2],1024**3,verify_image),
                                                  (64,[64,32],100000,verify_image),
                                                  (64,[64,32],600000,decode_image)):
                values={f'C{n}':np.ones((resolution[1],resolution[0]),dtype=np.float32) for n in range(count)}
                self.exr(path,channels=values)
                with self.subTest(channels=count,resolution=resolution,decode=decode.__name__):
                    with mock.patch.object(OpenEXR,'InputFile',wraps=OpenEXR.InputFile) as constructor:
                        with self.assertRaisesRegex(Render3DError,'channel count|channels exceed|preview arrays exceed'):
                            decode(path,output=output('exr',32),resolution=resolution,memory_bytes=budget)
                        constructor.assert_not_called()

    def test_public_capture_diagnostics_do_not_expose_caller_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'private-caller-namespace';root.mkdir()
            image=root/'private-arbitrary-basename.png';self.png(image)
            empty=root/'private-empty-basename.png';empty.write_bytes(b'')
            for path,budget,category in ((image,1,'storage-exhaustion'),
                                         (empty,65536,'corrupt-output'),
                                         (root/'private-missing-basename.png',65536,'corrupt-output')):
                for decode in (verify_image,decode_image):
                    with self.subTest(case=category,decode=decode.__name__):
                        with self.assertRaises(Render3DError) as caught:
                            decode(path,output=output(),resolution=[3,2],max_bytes=budget)
                        report=caught.exception.report
                        self.assertEqual(report['category'],category)
                        self.assertEqual(report['code'],'RENDER3D_'+category.upper().replace('-','_'))
                        self.assertEqual(report['path'],'image')
                        self.assertNotIn(str(root),json.dumps(report))
                        self.assertNotIn('private-',json.dumps(report))

    def test_native_and_external_owner_failures_have_fixed_public_diagnostics(self):
        import render3d_verify
        import render3d_snapshot
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            private=str(root/'private-native-detail.png')
            for native in (OSError(private),ValueError(private),RuntimeError(private)):
                with self.subTest(native=type(native).__name__):
                    with mock.patch.object(render3d_verify,'_png',side_effect=native):
                        with self.assertRaises(Render3DError) as caught:
                            verify_image(root/'frames/000000.png',output=output(),resolution=[3,2])
                    self.assertEqual(caught.exception.report['category'],'corrupt-output')
                    self.assertEqual(caught.exception.report['path'],'image')
                    self.assertNotIn(private,json.dumps(caught.exception.report))
                    self.assertNotIn(private,str(caught.exception))
                    self.assertIsNone(caught.exception.__cause__)
                    self.assertTrue(caught.exception.__suppress_context__)
            failures=[(render3d_verify,'_image_inventory',OSError(private),'corrupt-output',''),
                      (render3d_snapshot,'verify_snapshot',Render3DError('stale-asset',private,path=private),'stale-asset','snapshot.json')]
            for owner,operation,error,category,path in failures:
                with self.subTest(operation=operation):
                    with mock.patch.object(owner,operation,side_effect=error):
                        with self.assertRaises(Render3DError) as caught:
                            verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
                    self.assertEqual(caught.exception.report['category'],category)
                    self.assertEqual(caught.exception.report['path'],path)
                    self.assertNotIn(private,json.dumps(caught.exception.report))
                    self.assertIsNone(caught.exception.__cause__)
                    self.assertTrue(caught.exception.__suppress_context__)
            invalid=deepcopy(request);invalid['id']=private
            with self.assertRaises(Render3DError) as caught:
                verify_result(invalid,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(caught.exception.report['category'],'invalid-input')
            self.assertNotIn(private,json.dumps(caught.exception.report))
            with self.assertRaises(Render3DError) as caught:
                verify_image('must-not-open',output=dict(output(),color_space=private),resolution=[3,2])
            self.assertEqual(caught.exception.report['category'],'invalid-input')
            self.assertNotIn(private,json.dumps(caught.exception.report))

    def test_result_aggregate_budget_exhaustion_stops_before_next_capture(self):
        import render3d_verify
        original=render3d_verify._image_source
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            first=result['images'][0]['file']['bytes']
            total=sum(image['file']['bytes'] for image in result['images'])
            for budget,expected,captures in ((1,'frames/000000.png',1),
                                             (first,'frames/000001.png',1),
                                             (total-1,'frames/000001.png',2)):
                req,res=deepcopy(request),deepcopy(result)
                req['settings']['resources']['storage_bytes']=budget
                res['request_sha256']=object_hash(req)
                captured=[]
                @contextmanager
                def observe(path,**options):
                    if path.parent == root/'frames':captured.append(path.name)
                    with original(path,**options) as source:
                        yield source
                with self.subTest(budget=budget):
                    with mock.patch.object(render3d_verify,'_image_source',observe):
                        with self.assertRaises(Render3DError) as caught:
                            verify_result(req,res,root,snapshot_root=snapshot,expected_backend=backend)
                    self.assertEqual(caught.exception.report['category'],'storage-exhaustion')
                    self.assertEqual(caught.exception.report['path'],expected)
                    self.assertNotIn(str(root),json.dumps(caught.exception.report))
                    self.assertEqual(len(captured),captures)
            request['settings']['resources']['storage_bytes']=total
            result['request_sha256']=object_hash(request)
            report=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(report['status'],'passed')
            self.assertEqual(report['output_bytes'],total)

    def test_inventory_stream_stops_at_first_excess_entry_and_closes(self):
        import render3d_verify
        original=render3d_verify.os.scandir
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            for index in range(32):
                (root/'frames'/f'extra-{index:03d}.png').write_bytes(b'extra')
            visited=[];closed=[]
            @contextmanager
            def streaming(path):
                with original(path) as entries:
                    def observed():
                        for entry in entries:
                            visited.append(entry.name)
                            if len(visited)>3:
                                raise AssertionError('Inventory consumed beyond its first excess entry.')
                            yield entry
                    try:
                        yield observed()
                    finally:
                        closed.append(True)
            with mock.patch.object(render3d_verify.os,'scandir',streaming):
                with self.assertRaises(Render3DError) as caught:
                    verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(caught.exception.report['category'],'incomplete-output')
            self.assertEqual(len(visited),3)
            self.assertEqual(closed,[True])

    def test_image_hashes_describe_capture_and_do_not_freeze_live_destination(self):
        import render3d_verify
        original=render3d_verify._image_inventory
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            captured=result['images'][0]['file']['sha256']
            def change_after_capture(path,descriptor,passes,limit):
                (root/'frames/000000.png').write_bytes(b'changed after captured verification')
                return original(path,descriptor,passes,limit)
            with mock.patch.object(render3d_verify,'_image_inventory',change_after_capture):
                report=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(report['images'][0]['sha256'],captured)
            self.assertNotEqual(hashlib.sha256((root/'frames/000000.png').read_bytes()).hexdigest(),captured)

    def test_png_declared_chunk_fits_capture_before_payload_read(self):
        import render3d_verify
        def chunk(kind,payload):
            return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
        signature=b'\x89PNG\r\n\x1a\n'
        ihdr=chunk(b'IHDR',struct.pack('>IIBBBBB',3,2,8,6,0,0,0))
        class BoundedReads(io.BytesIO):
            def __init__(self,payload):
                super().__init__(payload);self.requests=[]
            def read(self,size=-1):
                self.requests.append(size)
                if not 0 <= size <= 64:
                    raise AssertionError('Parser requested data beyond this tiny captured extent.')
                return super().read(size)
        cases=[signature+struct.pack('>I4s',2**28,b'IHDR'),
               signature+ihdr+struct.pack('>I4s',2**28,b'IDAT'),
               signature+struct.pack('>I4s',13,b'IHDR')+b'\x00'*13+b'\x00'*3,
               signature+ihdr+struct.pack('>I4s',1,b'IDAT')+b'x'+b'\x00'*3]
        for payload in cases:
            stream=BoundedReads(payload)
            with self.subTest(captured_bytes=len(payload)):
                with self.assertRaisesRegex(Render3DError,'Truncated PNG payload'):
                    render3d_verify._png(stream,[3,2],8,2**29)
                self.assertEqual(max(stream.requests),13 if payload.startswith(signature+ihdr) else 8)
                self.assertNotIn(2**28,stream.requests)
        with tempfile.TemporaryDirectory() as temporary:
            for depth in (8,16):
                path=Path(temporary)/f'positive-{depth}.png';self.png(path,depth)
                report=verify_image(path,output=output(depth=depth),resolution=[3,2])
                self.assertEqual(report['sha256'],hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(report['bit_depth'],depth)

    def test_png_exact_chunk_budget_checks_separate_crc_inputs_and_bounded_idat(self):
        import render3d_verify

        def chunk(kind, data):
            crc = zlib.crc32(data, zlib.crc32(kind))
            return struct.pack('>I4s', len(data), kind) + data + struct.pack('>I', crc)

        # A real one-pixel RGBA stream with ordinary PNG text chunks exactly
        # as large as the admitted pixel budget, followed by a stored zlib block.
        memory_bytes = 512 * 1024
        text = b'Comment\x00' + b'a' * (memory_bytes - 8)
        image_data = zlib.compress(bytes((0, 255, 128, 64, 255)), level=0)
        # Empty stored blocks force multiple bounded IDAT reads.
        image_data = image_data[:2] + b'\0\0\0\xff\xff' * 14000 + image_data[2:]
        header = struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0)
        image = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'tEXt', text) * 2
                 + chunk(b'IDAT', image_data) + chunk(b'IEND', b''))
        calls = []
        crc32 = zlib.crc32

        def record_crc(data, seed=0):
            calls.append((data, seed))
            return crc32(data, seed)

        with mock.patch.object(zlib, 'crc32', record_crc):
            report = render3d_verify._png(io.BytesIO(image), [1, 1], 8, memory_bytes)
        self.assertEqual(report['channels']['G']['maximum'], 128 / 255)
        # Check the admission pass alone. pypng runs a second CRC pass while decoding.
        admission = calls[:calls.index((b'IEND', 0))]
        self.assertEqual(admission.count((text, crc32(b'tEXt'))), 2)
        idat = admission[admission.index((b'IDAT', 0)) + 1:]
        self.assertGreater(len(idat), 1)
        self.assertEqual(b''.join(data for data, _ in idat), image_data)
        with self.assertRaisesRegex(Render3DError, 'PNG chunk exceeds verification memory budget'):
            render3d_verify._png(io.BytesIO(image.replace(chunk(b'tEXt', text),
                chunk(b'tEXt', text + b'b'))), [1, 1], 8, memory_bytes)

    def test_result_rejects_actual_hardlink_aliases_but_accepts_equal_copies(self):
        import os
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            first=root/'frames/000000.png';second=root/'frames/000001.png'
            expected=first.read_bytes()
            self.assertEqual(second.read_bytes(),expected)
            self.assertNotEqual(first.stat().st_ino,second.stat().st_ino)
            control=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(control['decoded_images'],2)
            second.unlink();os.link(first,second)
            self.assertEqual(first.stat().st_nlink,2)
            with self.assertRaises(Render3DError) as caught:
                verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(caught.exception.report['category'],'corrupt-output')
            self.assertEqual(caught.exception.report['path'],'frames/000000.png')
            # Standalone inspection intentionally accepts an explicitly supplied
            # linked source; unique materialization is a result-output policy.
            for decode in (verify_image,decode_image):
                decoded=decode(first,output=output(),resolution=[3,2])
                report=decoded[0] if decode is decode_image else decoded
                self.assertEqual(report['sha256'],hashlib.sha256(expected).hexdigest())
            second.unlink();second.write_bytes(expected)
            restored=verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(restored['images'],control['images'])
            external=root.parent/'external-alias.png';os.link(first,external)
            with self.assertRaises(Render3DError) as caught:
                verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(caught.exception.report['category'],'corrupt-output')
            external.unlink()
            self.assertEqual(verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)['decoded_images'],2)

    def test_result_link_policy_uses_original_opened_stat(self):
        import os
        import render3d_verify
        original=render3d_verify.open_payload
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            first=root/'frames/000000.png';alias=root.parent/'external-alias.png'
            os.link(first,alias)
            opened_counts=[]
            @contextmanager
            def unlink_after_open(parent,name,**options):
                with original(parent,name,**options) as opened:
                    if parent == root and name == 'frames/000000.png':
                        opened_counts.append(opened[1].st_nlink)
                        alias.unlink()
                        self.assertEqual(first.stat().st_nlink,1)
                    yield opened
            with mock.patch.object(render3d_verify,'open_payload',unlink_after_open):
                with self.assertRaisesRegex(Render3DError,'independently materialized'):
                    verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(opened_counts,[2])
            self.assertEqual(verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)['decoded_images'],2)

    def test_final_result_inventory_refuses_a_new_external_hardlink(self):
        import os
        import render3d_verify
        original=render3d_verify._image_inventory
        with tempfile.TemporaryDirectory() as temporary:
            request,result,root,snapshot,backend=self.scene_result(Path(temporary))
            first=root/'frames/000000.png';alias=root.parent/'external-alias.png'
            def link_before_inventory(path,descriptor,passes,limit):
                os.link(first,alias)
                return original(path,descriptor,passes,limit)
            with mock.patch.object(render3d_verify,'_image_inventory',link_before_inventory):
                with self.assertRaisesRegex(Render3DError,'independently materialized') as caught:
                    verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)
            self.assertEqual(caught.exception.report['category'],'corrupt-output')
            alias.unlink()
            self.assertEqual(verify_result(request,result,root,snapshot_root=snapshot,expected_backend=backend)['decoded_images'],2)
