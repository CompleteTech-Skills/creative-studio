"""Actual raster/UV execution; optional dependencies only inside native tests."""
import contextlib
import errno
import hashlib
import io
import os
import stat
from pathlib import Path, PureWindowsPath
import sys
import tempfile
import traceback
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from PIL import Image
from rig_errors import RigError
import lookdev_textures as t


def png(array):
    output=io.BytesIO();Image.fromarray(array).save(output,format='PNG');return output.getvalue()


class TextureTests(unittest.TestCase):
    def test_srgb_is_decoded_once_and_alpha_is_linear(self):
        data=png(np.array([[[128,128,128,64]]],dtype=np.uint8))
        image=t.decode_texture(data,role='base-color',encoding='srgb')
        self.assertAlmostEqual(float(image.pixels[0,0,0]),0.2158605,places=6)
        self.assertAlmostEqual(float(image.pixels[0,0,3]),64/255,places=6)
        again=t.decode_texture(t.encode_png(image.pixels,encoding='srgb'),role='base-color',encoding='srgb')
        np.testing.assert_allclose(again.pixels,image.pixels)
        self.assertEqual(image.source_sha256,hashlib.sha256(data).hexdigest())

    def test_independently_written_exr_half_float_and_compressions(self):
        import json
        root=Path(__file__).parent/'fixtures'/'lookdev-textures'
        provenance=json.loads((root/'provenance.json').read_text())
        for record in provenance['records']:
            data=(root/record['file']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),record['sha256'])
            image=t.decode_texture(data,role='environment',encoding='linear-srgb')
            dtype=np.float16 if record['file'].startswith('float16') else np.float32
            expected=np.linspace(0,4,17*19*4,dtype=dtype).reshape(17,19,4);expected[:,:,3]=1
            np.testing.assert_array_equal(image.pixels,expected.astype(np.float32))
            self.assertEqual(image.bit_depth,16 if dtype is np.float16 else 32)
            for malformed in (data[:-1],data+b'extra',data[:4]+b'\x02\x10\x00\x00'+data[8:]):
                with self.assertRaises(RigError):t.decode_texture(malformed,role='environment',encoding='linear-srgb')

    def test_high_bit_color_preserves_low_bits(self):
        import zlib,struct
        def chunk(kind,payload):return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
        for color_type,channels in [(0,1),(2,3),(4,2),(6,4)]:
            header=struct.pack('>IIBBBBB',1,1,16,color_type,0,0,0)
            samples=[0x1234]*channels
            if color_type in (4,6):samples[-1]=65534
            raw=b'\x00'+struct.pack('>'+'H'*channels,*samples)
            data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b'')
            actual=t.decode_texture(data,role='base-color',encoding='linear-srgb')
            self.assertEqual(actual.channels,channels);self.assertEqual(actual.bit_depth,16)
            self.assertAlmostEqual(float(actual.pixels[0,0,0]),0x1234/65535,places=7)
            if color_type in (4,6):self.assertLess(float(actual.pixels[0,0,3]),1)

    def test_sixteen_bit_transparency_and_every_filter(self):
        import zlib,struct
        def chunk(kind,payload):return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
        for color,channels in [(0,1),(2,3)]:
            source=(np.arange(5*4*channels,dtype=np.uint16)*1001+12345).reshape(5,4,channels)
            rows=source.astype('>u2').view(np.uint8).reshape(5,4*channels*2)
            packed=[];bpp=channels*2
            for y,row in enumerate(rows):
                filtered=[]
                for x,value in enumerate(row):
                    a=int(row[x-bpp]) if x>=bpp else 0;b=int(rows[y-1,x]) if y else 0;c=int(rows[y-1,x-bpp]) if y and x>=bpp else 0
                    if y==0:prediction=0
                    elif y==1:prediction=a
                    elif y==2:prediction=b
                    elif y==3:prediction=(a+b)//2
                    else:
                        estimate=a+b-c;distances=[abs(estimate-a),abs(estimate-b),abs(estimate-c)]
                        prediction=[a,b,c][distances.index(min(distances))]
                    filtered.append((int(value)-prediction)%256)
                packed.append(bytes([y])+bytes(filtered))
            header=struct.pack('>IIBBBBB',4,5,16,color,0,0,0)
            transparent=source[0,0].astype('>u2').tobytes()
            data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+chunk(b'tRNS',transparent)+chunk(b'IDAT',zlib.compress(b''.join(packed)))+chunk(b'IEND',b'')
            actual=t.decode_texture(data,role='base-color',encoding='linear-srgb')
            expected=source.astype(np.float32)/65535
            np.testing.assert_allclose(actual.pixels[:,:,:3],np.repeat(expected,3,axis=2) if channels==1 else expected,atol=1e-7)
            self.assertEqual(actual.pixels[0,0,3],0)
            self.assertEqual(actual.pixels[0,1,3],1)
            # Pillow independently validates the same filtered pixel stream.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if channels==1:np.testing.assert_array_equal(np.array(image),source[:,:,0])
                else:np.testing.assert_array_equal(np.array(image),source.astype('>u2').view(np.uint8).reshape(5,4,channels,2)[:,:,:,0])

    def test_unsigned_height_arithmetic_is_not_wrapped(self):
        values=np.array([[1,0],[1,0]],np.uint8)
        actual=t.normal_from_height(values,wrap='clamp')
        expected=t.normal_from_height(values.astype(np.float32),wrap='clamp')
        np.testing.assert_allclose(actual,expected,atol=1e-6)
        self.assertGreater(actual[0,0,0],.5)

    def test_unbounded_or_unphysical_height_rejected(self):
        for value in (1e38,float('inf'),float('nan'),-1):
            with self.assertRaises(RigError):t.normal_from_height(np.full((2,2),value,np.float32))

    def test_data_stays_linear(self):
        image=t.decode_texture(png(np.full((2,3,3),128,np.uint8)),role='roughness',encoding='data')
        self.assertAlmostEqual(float(image.pixels[0,0,0]),128/255,places=6)
        with self.assertRaises(RigError):t.decode_texture(png(np.zeros((1,1,3),np.uint8)),role='roughness',encoding='srgb')

    def test_corrupt_png_and_limit_fail(self):
        data=png(np.zeros((4,4,3),np.uint8))
        for damaged in (data[:-12],data[:45]+bytes([data[45]^0x40])+data[46:]):
            with self.assertRaises(RigError):t.decode_texture(damaged,role='base-color',encoding='srgb')
        with self.assertRaises(RigError):t.decode_texture(data,role='base-color',encoding='srgb',limits=t.Limits(pixels=15))
        with self.assertRaises(RigError):t.decode_texture(data,role='base-color',encoding='srgb',limits=t.Limits(encoded_bytes=10))

    def test_jpeg_webp_actual_decode(self):
        for fmt in ('JPEG','WEBP'):
            output=io.BytesIO();Image.new('RGB',(8,5),(42,71,92)).save(output,format=fmt)
            image=t.decode_texture(output.getvalue(),role='base-color',encoding='srgb')
            self.assertEqual((image.width,image.height,image.format),(8,5,fmt))
            with self.assertRaises(RigError):t.decode_texture(output.getvalue()[:-4],role='base-color',encoding='srgb')

    def test_hdr_rle_has_unclipped_values_and_correct_orientation(self):
        # Two constant RGBE scanlines: red=2, green=1, blue=0.5.
        header=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n'
        row=b'\x02\x02\x00\x08'+bytes([136,128,136,64,136,32,136,130])
        image=t.decode_texture(header+row+row,role='environment',encoding='linear-srgb')
        np.testing.assert_allclose(image.pixels[0,0],[2,1,.5,1])
        with self.assertRaises(RigError):t.encode_png(image.pixels)
        for bad in (header+row[:-1],header+row+row+b'x',header+row[:4]+bytes([137,128])):
            with self.assertRaises(RigError):t.decode_texture(bad,role='environment',encoding='linear-srgb')

    def test_hdr_header_allocation_guard(self):
        data=b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 100000 +X 100000\n'
        with self.assertRaises(RigError):t.decode_texture(data,role='environment',encoding='linear-srgb')

    def test_all_procedural_materials_reproducible_actual_maps(self):
        signatures=[]
        for kind in t.KINDS:
            a=t.procedural_maps(kind,width=16,height=16,seed=7)
            b=t.procedural_maps(kind,width=16,height=16,seed=7)
            self.assertEqual(a,b)
            self.assertEqual(set(a['maps']),{'base-color','height','normal','roughness','metallic'})
            for role,data in a['maps'].items():
                image=t.decode_texture(data,role=role,encoding='srgb' if role=='base-color' else 'data')
                self.assertEqual((image.width,image.height),(16,16))
            signatures.append(hashlib.sha256(a['maps']['height']).hexdigest())
        self.assertGreater(len(set(signatures)),9)

    def test_seed_changes_actual_texture(self):
        a=t.procedural_maps('wood',width=16,height=16,seed=1)
        b=t.procedural_maps('wood',width=16,height=16,seed=2)
        self.assertNotEqual(a['maps']['base-color'],b['maps']['base-color'])
        for kwargs in ({'seed':True},{'frequency':float('nan')},{'width':0},{'color_low':[-1,0,0]}):
            with self.assertRaises((RigError,ValueError)):t.procedural_maps('wood',**kwargs)

    def test_flat_and_sloped_height_tangent_normals(self):
        flat=t.normal_from_height(np.zeros((3,4),np.float32))
        np.testing.assert_allclose(flat[0,0],[.5,.5,1,1])
        slope=np.tile(np.arange(4,dtype=np.float32),(3,1))/4
        normal=t.normal_from_height(slope,wrap='clamp')
        self.assertLess(normal[1,1,0],.5)
        # Source raster rows run down; positive tangent Y points up. A height
        # rising toward later raster rows therefore tilts the normal toward +Y.
        vertical=np.tile(np.arange(4,dtype=np.float32)[:,None],(1,3))/4
        vertical_normal=t.normal_from_height(vertical,wrap='clamp')
        self.assertGreater(vertical_normal[1,1,1],.5)
        self.assertAlmostEqual(float(vertical_normal[1,1,0]),.5)
        self.assertLess(t.normal_from_height(vertical[::-1].copy(),wrap='clamp')[1,1,1],.5)
        np.testing.assert_allclose(np.linalg.norm(normal[:,:,:3]*2-1,axis=-1),1,atol=1e-6)

    def test_mipmaps_odd_dimension_average_and_normals(self):
        values=np.arange(15,dtype=np.float32).reshape(3,5)/14
        pixels=np.concatenate((np.repeat(values[:,:,None],3,axis=2),np.ones((3,5,1),np.float32)),axis=2)
        image=t.DecodedTexture(pixels,'PNG','0'*64,'roughness','data')
        chain=t.mipmaps(image)
        self.assertEqual([x.shape for x in chain],[(1,2,4),(1,1,4)])
        self.assertAlmostEqual(float(chain[-1][0,0,0]),float(values.mean()),places=6)
        pixels[:,:,:3]=t.normal_from_height(values)[:,:,:3]
        image.role='normal'
        for level in t.mipmaps(image):np.testing.assert_allclose(np.linalg.norm(level[:,:,:3]*2-1,axis=-1),1,atol=1e-5)

    def test_color_mipmap_respects_straight_alpha(self):
        pixels=np.array([[[1,0,0,0],[0,0,1,1]]],np.float32)
        image=t.DecodedTexture(pixels,'PNG','0'*64,'base-color','linear-srgb')
        result=t.mipmaps(image)[0]
        np.testing.assert_allclose(result[0,0],[0,0,1,.5])
        np.testing.assert_array_equal(image.pixels,pixels)

    def test_orm_packing_and_dimension_validation(self):
        maps=[t.decode_texture(png(np.full((2,2,3),v,np.uint8)),role=role,encoding='data') for v,role in zip([32,128,255],['occlusion','roughness','metallic'])]
        result=t.decode_texture(t.pack_channels(maps),role='roughness',encoding='data')
        np.testing.assert_allclose(result.pixels[0,0],[32/255,128/255,1,1],atol=1e-6)
        maps[-1]=t.decode_texture(png(np.zeros((1,1,3),np.uint8)),role='metallic',encoding='data')
        with self.assertRaises(RigError):t.pack_channels(maps)

    def test_uv_transform_order_and_wrapping(self):
        result=t.transform_uv([[1,0]],scale=(2,1),rotation=np.pi/2,offset=(.2,.3),wrap='none')
        np.testing.assert_allclose(result,[[.2,2.3]],atol=1e-10)
        np.testing.assert_allclose(t.transform_uv([[-.2,1.2]],wrap='mirror'),[[.2,.8]])
        with self.assertRaises(RigError):t.transform_uv([[float('nan'),0]])

    def test_uv_overlap_and_mirrored_reports(self):
        uv=np.array([[0,0],[1,0],[0,1],[0,0],[0,1],[1,0]],float)
        report=t.validate_uvs([uv],[[0,1,2],[3,4,5]],tangents=np.tile([1,0,0,1],(6,1)))
        self.assertEqual(report['sets'][0]['mirrored_triangles'],[1])
        self.assertEqual(report['sets'][0]['overlap_pairs'],[[0,1]])
        self.assertTrue(t.validate_uvs([],[[0,1,2]])['missing'])
        with self.assertRaises(RigError):t.validate_uvs([uv],[[0,1,9]])
        with self.assertRaises(RigError):t.validate_uvs([uv],[[0,1,2]],tangents=np.zeros((6,4)))

    def test_uv_zero_area_faces_consume_budget_without_overlapping(self):
        uv = [[0, 0], [1, 0], [0, 1], [.25, .25], [.25, .25], [.25, .25]]
        valid, collapsed = [0, 1, 2], [3, 4, 5]
        for faces, collapsed_index in [([valid, collapsed], 1), ([collapsed, valid], 0)]:
            with self.subTest(collapsed_index=collapsed_index):
                report = t.validate_uvs([uv], faces, max_pairs=1)['sets'][0]
                self.assertEqual(report['degenerate_triangles'], [collapsed_index])
                self.assertEqual(report['overlap_pairs'], [])
                self.assertEqual(report['overlap_pairs_tested'], 1)
                self.assertTrue(report['overlap_complete'])

    def test_uv_signed_area_recovers_finite_determinant_cancellation(self):
        extent = 2**30
        vertices = [
            (0, 0), (extent, extent - 1), (extent + 1, extent),
            (0, 0), (extent + 1, extent), (extent, extent - 1),
        ]
        for faces, mirrored in (([[0, 1, 2], [3, 4, 5]], [1]),
                                ([[3, 4, 5], [0, 1, 2]], [0])):
            with self.subTest(faces=faces):
                report = t.validate_uvs([vertices], faces, max_pairs=1)["sets"][0]
                self.assertEqual(report["degenerate_triangles"], [])
                self.assertEqual(report["mirrored_triangles"], mirrored)
                self.assertEqual(report["overlap_pairs"], [[0, 1]])
                self.assertEqual(report["overlap_pairs_tested"], 1)
                self.assertTrue(report["overlap_complete"])

    def test_uv_small_positive_area_still_overlaps(self):
        uv = [[0, 0], [1, 0], [0, 1], [0, 0], [2e-6, 0], [0, 2e-6]]
        for faces in [([0, 1, 2], [3, 4, 5]), ([3, 4, 5], [0, 1, 2])]:
            with self.subTest(faces=faces):
                report = t.validate_uvs([uv], faces)['sets'][0]
                self.assertEqual(report['degenerate_triangles'], [])
                self.assertEqual(report['overlap_pairs'], [[0, 1]])

    def test_uv_overlap_is_translation_invariant(self):
        uv = np.array([[0, 0], [1, 0], [0, 1],
                       [.25, .25], [1.25, .25], [.25, 1.25],
                       [.75, .75], [1.75, .75], [.75, 1.75]])
        first, overlapping, separated = [0, 1, 2], [3, 4, 5], [6, 7, 8]
        for offset in (0, 1e9, -1e12):
            for faces in ([first, overlapping], [overlapping, first]):
                with self.subTest(offset=offset, faces=faces):
                    report = t.validate_uvs([uv + offset], faces)['sets'][0]
                    self.assertEqual(report['overlap_pairs'], [[0, 1]])
            with self.subTest(offset=offset, faces=[first, separated]):
                report = t.validate_uvs([uv + offset], [first, separated])['sets'][0]
                self.assertEqual(report['overlap_pairs'], [])

    def test_uv_mixed_scales_preserve_small_face_position(self):
        large = [[-1e16, -1e16], [1e16, -1e16], [-1e16, 1e16]]
        small = [[.25, .25], [.5, .25], [.25, .5]]
        for direction, expected in ((1, []), (-1, [[0, 1]])):
            uv = large + [[direction * x, direction * y] for x, y in small]
            for faces in ([[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]):
                with self.subTest(direction=direction, faces=faces):
                    report = t.validate_uvs([uv], faces)['sets'][0]
                    self.assertEqual(report['overlap_pairs'], expected)
                    self.assertEqual(report['overlap_pairs_tested'], 1)
                    self.assertTrue(report['overlap_complete'])

    def test_uv_clip_normalizes_large_opposite_edge_distances(self):
        # The first vertical clip edge has signed distances of +/-1e308
        # to the horizontal subject edge endpoints.
        uv = [[-1e154, 0], [1e154, 0], [0, .5e154],
              [0, .5e154], [0, -.5e154], [.6e154, 0]]
        for faces in ([[0, 1, 2], [3, 4, 5]], [[3, 4, 5], [0, 1, 2]]):
            with self.subTest(faces=faces):
                report = t.validate_uvs([uv], faces)['sets'][0]
                self.assertEqual(report['overlap_pairs'], [[0, 1]])

    def test_uv_arithmetic_overflow_is_a_typed_failure(self):
        cases = [
            ([[-1e308, 0], [1e308, 0], [0, 1]], [[0, 1, 2]]),
            ([[0, 0], [1e200, 0], [0, 1e200]], [[0, 1, 2]]),
            ([[0, 0], [1e200, 0], [0, 1e-100], [1e-100, 0], [0, 1e200]],
             [[0, 1, 2], [0, 3, 4]]),
        ]
        for uv, faces in cases:
            with self.subTest(uv=uv):
                with self.assertRaises(RigError) as caught:
                    t.validate_uvs([uv], faces)
                self.assertEqual(caught.exception.report['code'], 'TEXTURE_UV')

    def test_uv_adjacent_edges_are_not_overlap_and_work_is_bounded(self):
        uv=[[0,0],[1,0],[0,1],[1,1]]
        self.assertEqual(t.validate_uvs([uv],[[0,1,2],[1,3,2]])['sets'][0]['overlap_pairs'],[])
        report=t.validate_uvs([uv],[[0,1,2]]*20,max_pairs=3)['sets'][0]
        self.assertFalse(report['overlap_complete']);self.assertEqual(report['overlap_pairs_tested'],3)

    def test_projection_and_udim_actual_pixels(self):
        np.testing.assert_allclose(t.project_uvs([[1,2,3]],mode='planar'),[[1,2]])
        with self.assertRaises(RigError):t.project_uvs([[0,0,0]],mode='spherical')
        red=t.decode_texture(png(np.array([[[255,0,0]]],np.uint8)),role='base-color',encoding='srgb')
        blue=t.decode_texture(png(np.array([[[0,0,255]]],np.uint8)),role='base-color',encoding='srgb')
        atlas=t.atlas_udim({1001:red,1011:blue})
        actual=t.decode_texture(atlas['png'],role='base-color',encoding='srgb')
        np.testing.assert_allclose(actual.pixels[0,0],[0,0,1,1]);np.testing.assert_allclose(actual.pixels[1,0],[1,0,0,1])
        self.assertEqual(atlas['uv_scale'],[1,.5])

    def assert_refused(self,root,destination,code,message,*,during=contextlib.nullcontext(),staged=False,added=None,
                       handling_caller_error=False):
        """A typed refusal shows no local path, also when chained, and leaves the disk as it was."""
        def tree():return {path.relative_to(root).as_posix():path.read_bytes() if path.is_file() else None for path in root.rglob('*')}
        data=png(np.zeros((2,2,3),np.uint8));expected={**tree(),**(added or {})}

        def publish():
            with mock.patch.object(t.os,'mkdir',wraps=t.os.mkdir) as staging,during,self.assertRaises(RigError) as caught:
                t.publish_texture(data,destination,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
            return caught.exception, staging.called

        if handling_caller_error:
            try:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(destination))
            except FileNotFoundError:
                error, made_stage = publish()
        else:
            error, made_stage = publish()
            self.assertIsNone(error.__context__)
        self.assertEqual((error.report['code'], str(error)), (code, message))
        self.assertIsNone(error.__cause__)
        self.assertNotIn(root.name, ''.join(traceback.format_exception(error)) + repr(error.report))
        self.assertEqual(made_stage, staged)
        self.assertEqual(tree(),expected)

    def test_unusable_destination_names_are_refused_before_staging(self):
        # Runs on every platform: these names are refused before the file system is asked.
        unencodable='Destination names must be encodable as file names.'
        cases=[(('\ud800x',),unencodable),(('\ud800x','out'),unencodable),
               (('\udc80x',),unencodable),(('\udcffx',),unencodable),
               (('caf\udce9',),unencodable),(('caf\udce9','out'),unencodable)]
        for parts,message in cases:
            for convert in (str,Path):
                with self.subTest(parts=[ascii(part[:8]) for part in parts],convert=convert),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary).resolve()
                    self.assert_refused(root,convert(root.joinpath(*parts)),'TEXTURE_PATH',message)
        # Windows' filesystem encoding may accept surrogates; strict UTF-8 must still reject.
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            self.assert_refused(root,root/'\ud800x','TEXTURE_PATH',unencodable,
                                during=mock.patch.object(t.os,'fsencode',lambda name:str(name).encode('utf-8','surrogatepass')))
        # A Python started with an ASCII locale can't write this name, though UTF-8 could.
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            self.assert_refused(root,root/'\u00e9','TEXTURE_PATH',unencodable,
                                during=mock.patch.object(t.os,'fsencode',lambda name:name.encode('ascii')))

    def test_parents_that_are_not_folders_are_refused_before_staging(self):
        for parts in (('file','out'),('file','below','out'),('missing','out'),('null\0byte','out')):
            with self.subTest(parts=parts),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary).resolve();(root/'file').write_bytes(b'keep')
                self.assert_refused(root,root.joinpath(*parts),'TEXTURE_PATH','Destination parents must be existing real directories.')

    def test_file_system_refusals_are_typed_before_staging(self):
        # Limits differ between file systems, so every platform gets the refusal simulated.
        cases=[(errno.ENAMETOOLONG,'Destination name or path is too long for this file system.'),
               (errno.EILSEQ,"Destination name can't be encoded on this file system."),
               (errno.EACCES,f"Destination can't be checked: {os.strerror(errno.EACCES)}.")]
        lstat=os.lstat
        for number,message in cases:
            for refused in ('parent','parent/out'):
                with self.subTest(number=number,refused=refused),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary).resolve();(root/'parent').mkdir()
                    def refuse(path,**options):
                        if Path(path)==root/refused or (refused=='parent/out' and path=='out' and options.get('dir_fd') is not None):
                            raise OSError(number,os.strerror(number),str(path))
                        return lstat(path,**options)
                    self.assert_refused(root,root/'parent'/'out','TEXTURE_PATH',message,
                                        during=mock.patch.object(t.os,'lstat',refuse))

    def test_long_leaf_lookup_is_typed_without_relative_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination = root / 'out'
            lstat = os.lstat

            def refuse_leaf(path, **options):
                if Path(path) == destination:
                    raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(path))
                return lstat(path, **options)

            with mock.patch.object(t.sys, 'platform', 'win32'), \
                 mock.patch.object(t.os, 'open', side_effect=AssertionError('opened')):
                self.assert_refused(root, destination, 'TEXTURE_PATH',
                                    'Destination name or path is too long for this file system.',
                                    during=mock.patch.object(t.os, 'lstat', refuse_leaf))

    def test_windows_length_lookup_with_enoent_is_typed_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            parent = root / 'parent'
            parent.mkdir()
            destination = parent / 'out'
            lstat = os.lstat

            for refused in (parent, destination):
                def refuse_lookup(path, **options):
                    if path == refused:
                        # CPython maps ERROR_FILENAME_EXCED_RANGE to ENOENT.
                        error = FileNotFoundError(errno.ENOENT, 'The filename is too long.', str(path))
                        error.winerror = 206
                        raise error
                    return lstat(path, **options)

                with self.subTest(refused=refused.name), mock.patch.object(t.sys, 'platform', 'win32'), \
                     mock.patch.object(t.os, 'open', side_effect=AssertionError('opened')):
                    self.assert_refused(root, destination, 'TEXTURE_PATH',
                                        'Destination name or path is too long for this file system.',
                                        during=mock.patch.object(t.os, 'lstat', refuse_lookup))

    def test_windows_lstat_value_error_is_typed_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            parent = root / 'parent'
            parent.mkdir()
            destination = parent / ('x' * 200)
            lstat = os.lstat

            for refused in (parent, destination):
                for handling_caller_error in (False, True):
                    checked_parent = False

                    def refuse_lookup(path, **options):
                        nonlocal checked_parent
                        if path == refused:
                            # CPython on Windows rejects paths over 32,767 UTF-16 units with ValueError.
                            raise ValueError(f'lstat: path too long for Windows: {path}')
                        if path == parent:
                            checked_parent = True
                        return lstat(path, **options)

                    with self.subTest(refused=refused.name[:8], handling_caller_error=handling_caller_error), \
                         mock.patch.object(t.sys, 'platform', 'win32'), \
                         mock.patch.object(t.os, 'open', side_effect=AssertionError('opened')):
                        self.assert_refused(root, destination, 'TEXTURE_PATH',
                                            'Destination path is invalid or too long for this file system.',
                                            during=mock.patch.object(t.os, 'lstat', refuse_lookup),
                                            handling_caller_error=handling_caller_error)
                        if refused == destination:
                            self.assertTrue(checked_parent)

    @unittest.skipUnless(sys.platform.startswith('linux') or sys.platform == 'darwin', 'Native publication required.')
    def test_deferred_length_error_survives_parent_open_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            parent = root / 'checked-parent'
            parent.mkdir()
            destination = parent / ('x' * 256)
            lstat, open_directory = os.lstat, os.open

            def refuse_leaf(path, **options):
                if path == destination:
                    raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), str(path))
                return lstat(path, **options)

            for denied in (parent.anchor, parent.name):
                opened = []

                def refuse_open(path, *args, **options):
                    if path == denied:
                        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(parent))
                    fd = open_directory(path, *args, **options)
                    opened.append(fd)
                    return fd

                with self.subTest(denied=denied), mock.patch.object(t.os, 'lstat', refuse_leaf), \
                     mock.patch.object(t.os, 'open', side_effect=refuse_open) as open_attempt:
                    self.assert_refused(root, destination, 'TEXTURE_PATH',
                                        'Destination name or path is too long for this file system.')
                    self.assertEqual(open_attempt.call_args.args[0], denied)
                    for fd in set(opened):
                        with self.assertRaises(OSError) as caught:
                            os.fstat(fd)
                        self.assertEqual(caught.exception.errno, errno.EBADF)

    def test_destination_checks_hide_active_caller_exception(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / 'occupied').mkdir()
            lstat = os.lstat

            def refuse_leaf(path, **options):
                if path == root / 'blocked':
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
                return lstat(path, **options)

            cases = (
                ('null\0byte', 'TEXTURE_PATH', 'Destination name must not contain a null byte.'),
                ('null\0byte/out', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('\udcffx', 'TEXTURE_PATH', 'Destination names must be encodable as file names.'),
                ('missing/out', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('blocked', 'TEXTURE_PATH', f"Destination can't be checked: {os.strerror(errno.EACCES)}."),
                ('occupied', 'TEXTURE_EXISTS', 'Destination already exists.'),
            )
            with mock.patch.object(t.os, 'lstat', refuse_leaf):
                for name, code, message in cases:
                    with self.subTest(name=ascii(name)):
                        self.assert_refused(root, root / name, code, message, handling_caller_error=True)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Requires Linux PATH_MAX behavior.')
    def test_publish_leaf_beyond_path_max(self):
        data=png(np.zeros((2,2,3),np.uint8))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();parent=root
            # Align the 240-byte components so the parent reaches 3999 bytes.
            # With one byte left, there is room for the slash alone.
            padding = (3999 - len(os.fsencode(parent))) % 241
            if padding:
                parent = parent / ('p' * (241 if padding == 1 else padding - 1))
                parent.mkdir()
            while (remaining := 4000 - len(os.fsencode(parent)) - 1) > 0:
                part='p'*min(240,remaining)
                parent=parent/part
                parent.mkdir()
            self.assertEqual(len(os.fsencode(parent)), 3999)
            leaf='x'*100
            self.assertGreater(len(os.fsencode(parent/leaf)),4096)
            t.publish_texture(data,parent/leaf,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
            fd=os.open(parent,os.O_RDONLY | os.O_DIRECTORY)
            try:
                self.assertTrue(stat.S_ISDIR(os.stat(leaf,dir_fd=fd,follow_symlinks=False).st_mode))
                self.assertEqual(os.listdir(fd),[leaf])
                with self.assertRaises(RigError) as caught:
                    t.publish_texture(data,parent/leaf,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual(caught.exception.report['code'],'TEXTURE_EXISTS')
                self.assertEqual(os.listdir(fd),[leaf])
            finally:os.close(fd)

    def test_dangling_destination_symlink_is_taken_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve()
            try:(root/'out').symlink_to(root/'missing',target_is_directory=True)
            except OSError:self.skipTest('Symbolic links are unavailable on this filesystem.')
            self.assert_refused(root,root/'out','TEXTURE_EXISTS','Destination already exists.')

    def test_root_is_taken_before_open_or_staging(self):
        data=png(np.zeros((2,2,3),np.uint8))
        with mock.patch.object(t.os,'open',side_effect=AssertionError('opened')), \
             mock.patch.object(t.os,'mkdir',side_effect=AssertionError('staged')), self.assertRaises(RigError) as caught:
            t.publish_texture(data,Path(Path.cwd().anchor),role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
        self.assertEqual(caught.exception.report['code'],'TEXTURE_EXISTS')

    def test_windows_root_paths_are_checked_before_reporting_exists(self):
        class FakeWindowsPath(PureWindowsPath):
            def absolute(self):
                return self

        data = png(np.zeros((2, 2, 3), np.uint8))
        with tempfile.TemporaryDirectory() as temporary:
            dir_stat = os.stat(temporary)
            symlink_stat = mock.Mock(st_mode=stat.S_IFLNK | 0o777)

            cases = (
                ('Z:\\', 'missing', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('\\\\missing\\share\\', 'missing', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('\\\\nullhost\0x\\share\\', 'forbid', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('\\\\blocked\\share\\', 'denied', 'TEXTURE_PATH', f"Destination can't be checked: {os.strerror(errno.EACCES)}."),
                ('Y:\\', 'symlink', 'TEXTURE_PATH', 'Destination parents must be existing real directories.'),
                ('C:\\', 'dir', 'TEXTURE_EXISTS', 'Destination already exists.'),
            )
            for raw_path, behavior, code, message in cases:
                for handling_caller_error in (False, True):
                    lstat_calls = []

                    def fake_lstat(path, **options):
                        lstat_calls.append(path)
                        if behavior == 'forbid':
                            raise AssertionError(f'lstat should not run for {path!r}')
                        if behavior == 'missing':
                            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))
                        if behavior == 'denied':
                            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
                        if behavior == 'symlink':
                            return symlink_stat
                        return dir_stat

                    with self.subTest(path=ascii(raw_path), handling_caller_error=handling_caller_error), \
                         mock.patch.object(t, 'Path', FakeWindowsPath), \
                         mock.patch.object(t.os, 'name', 'nt'), \
                         mock.patch.object(t.sys, 'platform', 'win32'), \
                         mock.patch.object(t.os, 'lstat', fake_lstat), \
                         mock.patch.object(t.os, 'open', side_effect=AssertionError('opened')), \
                         mock.patch.object(t.os, 'mkdir', side_effect=AssertionError('staged')):
                        if handling_caller_error:
                            try:
                                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw_path)
                            except FileNotFoundError:
                                with self.assertRaises(RigError) as caught:
                                    t.publish_texture(data, raw_path, role='base-color', encoding='srgb',
                                                      attribution='fixture', license_id='CC0')
                        else:
                            with self.assertRaises(RigError) as caught:
                                t.publish_texture(data, raw_path, role='base-color', encoding='srgb',
                                                  attribution='fixture', license_id='CC0')
                            self.assertIsNone(caught.exception.__context__)
                        error = caught.exception
                        self.assertEqual((error.report['code'], str(error)), (code, message))
                        self.assertIsNone(error.__cause__)
                        formatted = ''.join(traceback.format_exception(error)) + repr(error.report)
                        for leak in ('missing', 'nullhost', 'blocked', 'share', 'Z:', 'Y:', 'C:'):
                            self.assertNotIn(leak, formatted)
                        if behavior == 'forbid':
                            self.assertEqual(lstat_calls, [])
                        else:
                            self.assertEqual(lstat_calls, [FakeWindowsPath(raw_path)])

    def test_leaf_lookup_precedes_parent_read_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();parent=root/'parent';parent.mkdir();(parent/'out').mkdir()
            with mock.patch.object(t.os,'open',side_effect=AssertionError('opened')):
                self.assert_refused(root,parent/'out','TEXTURE_EXISTS','Destination already exists.')
            lstat=os.lstat
            def denied(path,**options):
                if Path(path)==parent/'out':raise PermissionError(errno.EACCES,'denied',str(path))
                return lstat(path,**options)
            with mock.patch.object(t.os,'open',side_effect=AssertionError('opened')):
                self.assert_refused(root,parent/'out','TEXTURE_PATH',f"Destination can't be checked: {os.strerror(errno.EACCES)}.",
                                    during=mock.patch.object(t.os,'lstat',denied))

    @unittest.skipUnless(sys.platform.startswith('linux') and os.geteuid() != 0, 'Needs unprivileged Linux permissions.')
    def test_search_only_and_inaccessible_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();parent=root/'parent';parent.mkdir();(parent/'out').mkdir()
            try:
                parent.chmod(0o111)
                data=png(np.zeros((2,2,3),np.uint8))
                with mock.patch.object(t.os,'mkdir',side_effect=AssertionError('staged')), self.assertRaises(RigError) as caught:
                    t.publish_texture(data,parent/'out',role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual(caught.exception.report['code'],'TEXTURE_EXISTS')
                parent.chmod(0)
                with mock.patch.object(t.os,'mkdir',side_effect=AssertionError('staged')), self.assertRaises(RigError) as caught:
                    t.publish_texture(data,parent/'out',role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual(caught.exception.report['code'],'TEXTURE_PATH')
                self.assertNotIn(str(root),''.join(traceback.format_exception(caught.exception)))
            finally:parent.chmod(0o700)

    @unittest.skipUnless(os.name == 'posix', 'POSIX filesystem name limits.')
    def test_long_components_are_left_to_filesystem(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();long='a'*256;lstat=os.lstat
            for destination in (root/long,root/long/'out'):
                def lookup(path,**options):
                    if Path(path)==root/long:
                        if destination.name == long:raise FileNotFoundError()
                        return os.stat(root)
                    if Path(path)==destination:raise FileNotFoundError()
                    return lstat(path,**options)
                with self.subTest(parent=destination.name != long), mock.patch.object(t.os,'lstat',lookup):
                    t._check_destination(destination)
                    self.assertIsNone(t._entry_mode(destination, defer_long=True))

    @unittest.skipUnless(os.name == 'posix', 'POSIX filesystem name limits.')
    def test_filesystem_rejects_component_above_its_limit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();limit=os.pathconf(root,'PC_NAME_MAX')
            if limit < 1 or limit > 2048:self.skipTest('No practical component limit reported.')
            name='a'*(limit+1)
            for destination in (root/name,root/name/'out'):
                with self.subTest(parent=destination.name != name):
                    self.assert_refused(root,destination,'TEXTURE_PATH','Destination name or path is too long for this file system.')

    @unittest.skipUnless(sys.platform.startswith('linux') or sys.platform=='darwin', 'Native publication required.')
    def test_failed_rename_and_cleanup_keep_typed_error_and_close_descriptors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();data=png(np.zeros((2,2,3),np.uint8));close=os.close;closed=[]
            def record_close(fd):
                closed.append(fd);return close(fd)
            def fail_cleanup(path,**kwargs):
                raise PermissionError(errno.EACCES,'denied',str(root/path))
            def take_name(fd):
                (root/'out').mkdir(exist_ok=True)
            with mock.patch.object(t.os,'fsync',side_effect=take_name), \
                 mock.patch.object(t.os,'rmdir',side_effect=fail_cleanup), \
                 mock.patch.object(t.os,'close',side_effect=record_close), self.assertRaises(RigError) as caught:
                t.publish_texture(data,root/'out',role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
            self.assertEqual(caught.exception.report['code'],'TEXTURE_EXISTS')
            self.assertIn('cleanup was incomplete',str(caught.exception))
            self.assertEqual(caught.exception.report['message'],str(caught.exception))
            self.assertNotIn(str(root),''.join(traceback.format_exception(caught.exception))+repr(caught.exception.report))
            self.assertIsNone(caught.exception.__context__)
            self.assertGreaterEqual(len(closed),2)
            for fd in closed[-2:]:
                with self.assertRaises(OSError):os.fstat(fd)
            self.assertTrue(any(p.name.startswith('.texture-stage-') for p in root.iterdir()))

    @unittest.skipUnless(sys.platform.startswith('linux') or sys.platform == 'darwin', 'Native publication required.')
    def test_final_close_failure_does_not_change_callers_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination = root / 'out'
            data = png(np.zeros((2, 2, 3), np.uint8))
            fsync, close = os.fsync, os.close
            synced_fd = None

            def record_sync(fd):
                nonlocal synced_fd
                fsync(fd)
                synced_fd = fd

            def fail_last_synced_close(fd):
                close(fd)
                if fd == synced_fd:
                    raise OSError(errno.EIO, os.strerror(errno.EIO), str(root))

            caller_error = RigError('TEXTURE_EXISTS', 'The first destination was taken.')
            original_report = caller_error.report.copy()
            try:
                raise caller_error
            except RigError:
                with mock.patch.object(t.os, 'fsync', record_sync), \
                     mock.patch.object(t.os, 'close', fail_last_synced_close), self.assertRaises(RigError) as caught:
                    t.publish_texture(data, destination, role='base-color', encoding='srgb',
                                      attribution='fixture', license_id='CC0')
            self.assertEqual(caught.exception.report['code'], 'TEXTURE_PUBLISH')
            self.assertEqual(str(caught.exception), 'Staging cleanup was incomplete.')
            self.assertNotIn(str(root), ''.join(traceback.format_exception(caught.exception)))
            self.assertEqual(str(caller_error), 'The first destination was taken.')
            self.assertEqual(caller_error.report, original_report)
            self.assertEqual(list(root.iterdir()), [destination])
            self.assertEqual((destination / 'source.bin').read_bytes(), data)

    @unittest.skipUnless(sys.platform.startswith('linux') or sys.platform == 'darwin', 'Native publication required.')
    def test_non_rig_error_and_cleanup_failure_preserve_primary_exception(self):
        data = png(np.zeros((2, 2, 3), np.uint8))
        staging_cases = (
            ('oserror-rmdir', lambda: OSError(errno.ENOSPC, os.strerror(errno.ENOSPC)), 'rmdir'),
            ('oserror-unlink', lambda: OSError(errno.EIO, os.strerror(errno.EIO)), 'unlink'),
            ('oserror-close', lambda: OSError(errno.ENOSPC, os.strerror(errno.ENOSPC)), 'close'),
            ('keyboard-interrupt', lambda: KeyboardInterrupt('stop'), 'rmdir'),
            ('system-exit', lambda: SystemExit(2), 'unlink'),
        )
        for label, make_primary, failing_cleanup in staging_cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary).resolve()
                destination = root / 'out'
                primary = make_primary()
                close = os.close
                closed = []
                primary_raised = False

                def fail_staging_sync(fd):
                    nonlocal primary_raised
                    primary_raised = True
                    raise primary

                def record_close(fd):
                    closed.append(fd)
                    close(fd)
                    if primary_raised and failing_cleanup == 'close':
                        raise OSError(errno.EIO, os.strerror(errno.EIO), str(root))

                def fail_path_op(path, **kwargs):
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(root / path))

                with contextlib.ExitStack() as patches:
                    patches.enter_context(mock.patch.object(t.os, 'fsync', fail_staging_sync))
                    patches.enter_context(mock.patch.object(t.os, 'close', record_close))
                    if failing_cleanup == 'unlink':
                        patches.enter_context(mock.patch.object(t.os, 'unlink', fail_path_op))
                    elif failing_cleanup == 'rmdir':
                        patches.enter_context(mock.patch.object(t.os, 'rmdir', fail_path_op))
                    with self.assertRaises(type(primary)) as caught:
                        t.publish_texture(data, destination, role='base-color', encoding='srgb',
                                          attribution='fixture', license_id='CC0')
                self.assertTrue(primary_raised)
                self.assertIs(caught.exception, primary)
                self.assertIn('Staging cleanup was incomplete.', getattr(caught.exception, '__notes__', ()))
                self.assertNotIn(root.name, ''.join(traceback.format_exception(caught.exception)))
                self.assertGreaterEqual(len(closed), 2)
                for fd in closed[-2:]:
                    with self.assertRaises(OSError) as stat_error:
                        os.fstat(fd)
                    self.assertEqual(stat_error.exception.errno, errno.EBADF)
                self.assertFalse(destination.exists())

        with self.subTest(case='post-rename-fsync-and-close'), tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            destination = root / 'out'
            primary = OSError(errno.EIO, os.strerror(errno.EIO))
            fsync, close = os.fsync, os.close
            fsync_count = 0
            primary_raised = False
            closed = []

            def fail_final_sync(fd):
                nonlocal fsync_count, primary_raised
                fsync_count += 1
                # source.bin (1), receipt.json (2), stage_fd (3), parent fd after rename (4)
                if fsync_count == 4:
                    primary_raised = True
                    raise primary
                return fsync(fd)

            def fail_close(fd):
                closed.append(fd)
                close(fd)
                if primary_raised:
                    raise OSError(errno.EIO, os.strerror(errno.EIO), str(root))

            with mock.patch.object(t.os, 'fsync', fail_final_sync), \
                 mock.patch.object(t.os, 'close', fail_close), \
                 self.assertRaises(OSError) as caught:
                t.publish_texture(data, destination, role='base-color', encoding='srgb',
                                  attribution='fixture', license_id='CC0')
            self.assertTrue(primary_raised)
            self.assertIs(caught.exception, primary)
            self.assertIn('Staging cleanup was incomplete.', getattr(caught.exception, '__notes__', ()))
            self.assertNotIn(root.name, ''.join(traceback.format_exception(caught.exception)))
            self.assertEqual(list(root.iterdir()), [destination])
            self.assertEqual((destination / 'source.bin').read_bytes(), data)
            self.assertGreaterEqual(len(closed), 2)
            for fd in closed[-2:]:
                with self.assertRaises(OSError) as stat_error:
                    os.fstat(fd)
                self.assertEqual(stat_error.exception.errno, errno.EBADF)

    @unittest.skipUnless(os.name == 'posix', 'Raw byte names require POSIX.')
    def test_existing_parent_with_surrogate_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            for byte in range(0x80, 0x100):
                name = os.fsdecode(b'caf' + bytes([byte]))
                if not any('\udc80' <= char <= '\udcff' for char in name):
                    continue
                parent = root / name
                try:
                    parent.mkdir()
                except (OSError, UnicodeError):
                    continue
                self.assert_refused(root, parent / 'out', 'TEXTURE_PATH',
                                    'Destination names must be encodable as file names.')
                return
            self.skipTest('No raw byte name decodes to a surrogate and can be created here.')

    def test_failed_rename_is_typed_and_leaves_no_staging_folder(self):
        publishes=sys.platform.startswith('linux') or sys.platform=='darwin'
        cases=[(None,'TEXTURE_EXISTS','Destination already exists.'),
               (errno.ENAMETOOLONG,'TEXTURE_PATH','Destination name or path is too long for this file system.'),
               (errno.EILSEQ,'TEXTURE_PATH',"Destination name can't be encoded on this file system."),
               (errno.EACCES,'TEXTURE_PUBLISH',f'Texture package could not be published: {os.strerror(errno.EACCES)}.')]
        for number,code,message in cases:
            with self.subTest(number=number),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary).resolve();fsync=os.fsync
                def take_name(descriptor):
                    # Another process creates the name while this package is still staged.
                    (root/'out').mkdir(exist_ok=True);(root/'out'/'keep').write_bytes(b'keep')
                    return fsync(descriptor)
                with contextlib.ExitStack() as patches:
                    patches.enter_context(mock.patch.object(t.os,'fsync',take_name))
                    # None keeps the system's own error for a taken name.
                    if number is not None:patches.enter_context(mock.patch.object(t.ctypes,'get_errno',return_value=number))
                    if publishes:
                        self.assert_refused(root,root/'out',code,message,staged=True,added={'out':None,'out/keep':b'keep'},
                                            handling_caller_error=number == errno.EACCES)
                    else:
                        self.assert_refused(root,root/'out','TEXTURE_PLATFORM','Safe texture-package publication currently requires '
                                            'Linux/macOS; use the asset-library owner on other systems.')

    def test_unusual_names_that_fit_still_publish(self):
        data=png(np.zeros((2,2,3),np.uint8))
        publishes=sys.platform.startswith('linux') or sys.platform=='darwin'
        # A backslash is an ordinary character in a Linux or macOS name, and a separator on Windows.
        for name in ('back\\slash','a'*255,'\u5b57'*85):
            with self.subTest(name=ascii(name[:12])),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary).resolve()
                if not publishes:
                    with self.assertRaises(RigError) as caught:
                        t.publish_texture(data,root/name,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                    self.assertIn(caught.exception.report['code'],('TEXTURE_PLATFORM','TEXTURE_PATH'))
                    self.assertEqual(list(root.iterdir()),[])
                    continue
                t.publish_texture(data,root/name,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual([path.name for path in root.iterdir()],[name])
                self.assertEqual((root/name/'source.bin').read_bytes(),data)

    def test_source_publication_is_exact_and_never_overwrites(self):
        data=png(np.zeros((2,2,3),np.uint8))
        with tempfile.TemporaryDirectory() as temporary:
            # Every destination ancestor must be a real directory. Resolve the
            # temporary root because macOS places it below the /var symlink.
            root=Path(temporary).resolve()
            destination=root/'new'
            if not (sys.platform.startswith('linux') or sys.platform=='darwin'):
                with self.assertRaises(RigError) as caught:
                    t.publish_texture(data,destination,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual(caught.exception.report['code'],'TEXTURE_PLATFORM')
                self.assertFalse(destination.exists())
                return
            receipt=t.publish_texture(data,destination,role='base-color',encoding='srgb',attribution='self-authored fixture',license_id='CC0')
            self.assertEqual((destination/'source.bin').read_bytes(),data)
            self.assertEqual(receipt['source']['sha256'],hashlib.sha256(data).hexdigest())
            with self.assertRaises(RigError) as caught:
                t.publish_texture(data,destination,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
            self.assertEqual(caught.exception.report['code'],'TEXTURE_EXISTS')
            (root/'real'/'nested').mkdir(parents=True)
            link=root/'link'
            try:link.symlink_to(root/'real',target_is_directory=True)
            except OSError:self.skipTest('Symbolic links are unavailable on this filesystem.')
            # Both a symlinked parent and a symlinked higher ancestor reject.
            for target in (link/'escape',link/'nested'/'escape'):
                with self.subTest(target=target),self.assertRaises(RigError) as caught:
                    t.publish_texture(data,target,role='base-color',encoding='srgb',attribution='fixture',license_id='CC0')
                self.assertEqual(caught.exception.report['code'],'TEXTURE_PATH')
            self.assertEqual(sorted(x.name for x in (root/'real').iterdir()),['nested'])
            self.assertEqual(list((root/'real'/'nested').iterdir()),[])

    def test_null_byte_in_destination_name_is_refused_before_staging(self):
        # Runs on every platform: the name is refused before the platform check.
        data=png(np.zeros((2,2,3),np.uint8))
        for occupied in (None,'file','folder'):
            for convert in (str,Path):
                with self.subTest(occupied=occupied,convert=convert),tempfile.TemporaryDirectory() as temporary:
                    root=Path(temporary).resolve();shortened=root/'out'
                    if occupied=='file':shortened.write_bytes(b'keep')
                    elif occupied=='folder':shortened.mkdir();(shortened/'keep').write_bytes(b'keep')
                    before={path.relative_to(root):path.read_bytes() if path.is_file() else None for path in root.rglob('*')}
                    with mock.patch.object(t.os,'mkdir',wraps=t.os.mkdir) as staging,self.assertRaises(RigError) as caught:
                        t.publish_texture(data,convert(str(shortened)+'\0tail'),role='base-color',encoding='srgb',
                                          attribution='fixture',license_id='CC0')
                    staging.assert_not_called()
                    self.assertEqual(caught.exception.report['code'],'TEXTURE_PATH')
                    self.assertEqual(str(caught.exception),'Destination name must not contain a null byte.')
                    self.assertIsNone(caught.exception.__cause__);self.assertIsNone(caught.exception.__context__)
                    self.assertNotIn(root.name,''.join(traceback.format_exception(caught.exception)))
                    after={path.relative_to(root):path.read_bytes() if path.is_file() else None for path in root.rglob('*')}
                    self.assertEqual(after,before)

if __name__=='__main__':unittest.main()
