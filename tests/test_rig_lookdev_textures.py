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
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
from PIL import Image
from rig_errors import RigError
import lookdev_textures as t


def png(array):
    output=io.BytesIO();Image.fromarray(array).save(output,format='PNG');return output.getvalue()


class TextureTests(unittest.TestCase):
    def test_encode_png_integer_srgb_uses_float32_working_pixels(self):
        for dtype in (np.uint8, np.uint16, np.int8, np.int64):
            for channels in (3, 4):
                with self.subTest(dtype=dtype, channels=channels):
                    pixels = np.array([[[0, 1, 0, 1][:channels]]], dtype=dtype)
                    with patch.object(t, 'linear_to_srgb', wraps=t.linear_to_srgb) as convert:
                        encoded = t.encode_png(pixels, encoding='srgb', limits=t.Limits(working_bytes=96))
                    self.assertEqual(convert.call_count, 1)
                    self.assertEqual(convert.call_args.args[0].dtype, np.float32)
                    with Image.open(io.BytesIO(encoded)) as image:
                        np.testing.assert_array_equal(np.asarray(image), pixels.astype(np.uint8) * 255)

    def test_encode_png_binary_pixels_for_all_supported_dtypes(self):
        for dtype in (np.float16, np.float32, np.float64, np.bool_,
                      np.uint8, np.uint16, np.int64, np.int8):
            for encoding in ('data', 'linear-srgb', 'srgb'):
                for channels in (3, 4):
                    for value in (0, 1):
                        with self.subTest(dtype=dtype, encoding=encoding, channels=channels, value=value):
                            pixels = np.full((2, 2, channels), value, dtype=dtype)
                            original = pixels.copy()
                            encoded = t.encode_png(pixels, encoding=encoding)
                            with Image.open(io.BytesIO(encoded)) as image:
                                np.testing.assert_array_equal(np.asarray(image), np.full(pixels.shape, value * 255, np.uint8))
                            np.testing.assert_array_equal(pixels, original)

    def test_encode_png_float_and_bool_bytes_remain_unchanged(self):
        # Compare to the previous encoder's arithmetic, including float16 rounding.
        for dtype in (np.float16, np.float32, np.float64, np.bool_):
            for encoding in ('data', 'linear-srgb', 'srgb'):
                for channels in (3, 4):
                    with self.subTest(dtype=dtype, encoding=encoding, channels=channels):
                        values = np.linspace(0, 1, 2 * 3 * channels).reshape(2, 3, channels)
                        pixels = (values > .5 if dtype is np.bool_ else values).astype(dtype)
                        original = pixels.copy()
                        converted = pixels.copy()
                        if encoding == 'srgb':
                            converted[:, :, :3] = t.linear_to_srgb(converted[:, :, :3])
                        output = io.BytesIO()
                        Image.fromarray(np.rint(converted * 255).astype(np.uint8)).save(output, format='PNG', compress_level=9)
                        self.assertEqual(t.encode_png(pixels, encoding=encoding), output.getvalue())
                        np.testing.assert_array_equal(pixels, original)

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

    def test_public_scalar_admission_reports_structured_numeric_errors(self):
        calls={**{name:lambda value,name=name:t.procedural_maps('clay',width=1,height=1,**{name:value})
                  for name in ('scale','frequency','variation','turbulence')},
               'normal strength':lambda value:t.normal_from_height(np.zeros((2,2),np.float32),strength=value),
               'UV rotation':lambda value:t.transform_uv([[0,0]],rotation=value)}
        # The last whole number has more digits than Python agrees to print.
        for value in (10**400,-10**400,10**5000,True,float('inf'),float('-inf'),float('nan'),'1',None):
            for name,call in calls.items():
                with self.subTest(argument=name,value_type=type(value).__name__),self.assertRaises(RigError) as caught:call(value)
                self.assertEqual((caught.exception.report['code'],str(caught.exception)),
                                 ('TEXTURE_NUMBER',name+' must be a finite number that fits a float.'))
        for name,call in calls.items():
            with self.subTest(argument=name),self.assertRaises(RigError) as caught:call(10**12)
            self.assertEqual(str(caught.exception),name+' is outside its supported range.')

    def test_scalar_valid_endpoints_preserve_behavior(self):
        for argument,endpoints in {'scale':(.001,1000),'frequency':(.01,1024),'variation':(0,1),'turbulence':(0,1)}.items():
            for value in endpoints:
                result=t.procedural_maps('clay',width=1,height=1,**{argument:value})
                self.assertEqual(result['recipe'][argument],value);self.assertIs(type(result['recipe'][argument]),float)
        for value in (0,1000):
            np.testing.assert_array_equal(t.normal_from_height(np.zeros((2,2),np.float32),strength=value),np.tile([.5,.5,1,1],(2,2,1)))
        for value in (-10**9,1e9):np.testing.assert_array_equal(t.transform_uv([[0,0]],rotation=value),[[0,0]])

    def test_procedural_colors_reject_untyped_vectors_before_conversion(self):
        import warnings
        from decimal import Decimal
        from fractions import Fraction
        numbers='Color components must be real numbers in equal-length rows, each fitting a float.'
        values='Colors must be ordered linear RGB values in [0,1].'
        cases=[(value,numbers) for value in (None,'000',b'000',{0,.5,1},[[0],0,0],[10**400,0,0],[-10**400,0,0],[Fraction(10**400),0,0],
                    [Decimal('sNaN'),0,0],[np.zeros(2),np.zeros((2,2))],
                    ['0','0','0'],[False]*3,[0,0,True],[0.,0.,np.True_],[1j,0,0],np.array([False]*3),np.array(['0']*3),
                    np.array([0,0,0],'datetime64[s]'),np.zeros(3,'timedelta64[s]'),np.zeros(3,complex),[np.timedelta64(0,'s')]*3,np.array([0,0,10**400],object),np.array([0,0,'0'],object))]
        cases+=[(value,values) for value in ([],[0,0],0,np.zeros((1,3)),[float('nan'),0,0],[float('inf'),0,0],[1e39,0,0],[10**39,0,0],[-1,0,0])]
        # NumPy stops at 64 dimensions, and its flat iterator already at 32.
        def nested(depth,value=0):
            for _ in range(depth):value=[value]
            return value
        cyclic=[];cyclic.append(cyclic)
        cases+=[(nested(33),values),(nested(64),values),(nested(65),numbers),(cyclic,numbers)]
        for argument in ('color_low','color_high'):
            for value,message in cases:
                with self.subTest(argument=argument,value_type=type(value).__name__),warnings.catch_warnings(),self.assertRaises(RigError) as caught:
                    warnings.simplefilter('error')
                    t.procedural_maps('clay',width=1,height=1,**{'color_low':(0,0,0),'color_high':(1,1,1),argument:value})
                self.assertEqual((caught.exception.report['code'],str(caught.exception)),('TEXTURE_COLOR',message))

    def test_procedural_color_numeric_arraylike_endpoints_and_alpha(self):
        from array import array
        from decimal import Decimal
        from fractions import Fraction
        expected=t.procedural_maps('clay',width=2,height=2,color_low=(0.,0.,0.),color_high=(1.,1.,1.))
        for low,high in (([0,0,0],[1,1,1]),(np.zeros(3,np.float32),np.ones(3,np.float64)),(np.zeros(3,np.int64),np.ones(3,np.uint8)),
                         (array('f',[0,0,0]),array('d',[1,1,1])),([Fraction(0)]*3,[Decimal(1)]*3),
                         ([np.float32(0),0,0.],np.array([1,1.,Fraction(1)],object))):
            with self.subTest(low=type(low).__name__):
                result=t.procedural_maps('clay',width=2,height=2,color_low=low,color_high=high)
                self.assertEqual(result,expected);self.assertEqual(result['recipe']['color_high'],[1,1,1])
        recipe=t.procedural_maps('clay',width=1,height=1,color_low=(.1,0,0))['recipe']
        self.assertEqual(recipe['color_low'],[float(np.float32(.1)),0,0])
        for role,payload in expected['maps'].items():
            pixels=t.decode_texture(payload,role=role,encoding='srgb' if role=='base-color' else 'data').pixels
            np.testing.assert_array_equal(pixels[:,:,3],np.ones((2,2)))

    def test_array_inputs_reject_huge_numbers_text_and_booleans(self):
        uv=[[0,0],[1,0],[0,1]]
        calls=[('TEXTURE_UV','UVs',lambda v:t.transform_uv([[0,0],[v,0]])),
               ('TEXTURE_UV','UV scale',lambda v:t.transform_uv(uv,scale=(1,v))),
               ('TEXTURE_UV','UV offset',lambda v:t.transform_uv(uv,offset=(v,0))),
               ('TEXTURE_UV','UVs',lambda v:t.validate_uvs([uv,[[0,0],[1,0],[0,v]]],[[0,1,2]])),
               ('TEXTURE_TANGENT','Tangents',lambda v:t.validate_uvs([uv],[[0,1,2]],tangents=[[v,0,0,1]]*3)),
               ('TEXTURE_UV','Positions',lambda v:t.project_uvs([[v,0,1]]))]
        indices=('TEXTURE_UV','Triangle indices',lambda v:t.validate_uvs([uv],[[0,v,2]]))
        for value in (10**400,-10**400,'1',True,np.True_,None,1j,[1,0]):
            # A huge index stays a whole number, so the index range check refuses it.
            for code,name,call in calls+([] if type(value) is int else [indices]):
                with self.subTest(name=name,value_type=type(value).__name__),self.assertRaises(RigError) as caught:call(value)
                self.assertEqual((caught.exception.report['code'],str(caught.exception)),
                                 (code,name+' must be real numbers in equal-length rows, each fitting a float.'))
        for value in (10**400,'1',None):
            pixels=np.full((2,2,3),value,object)
            for dtype in (object,'U1' if value=='1' else object):
                with self.assertRaises(RigError) as caught:t.encode_png(pixels.astype(dtype))
                self.assertEqual(caught.exception.report['code'],'TEXTURE_PIXELS')
                with self.assertRaises(RigError) as caught:t.normal_from_height(pixels[:,:,0].astype(dtype))
                self.assertEqual(caught.exception.report['code'],'TEXTURE_HEIGHT')
        for call,values,code in ((t.encode_png,np.zeros((2,2,3),complex),'TEXTURE_PIXELS'),(t.normal_from_height,np.zeros((2,2),complex),'TEXTURE_HEIGHT')):
            with self.assertRaises(RigError) as caught:call(values)
            self.assertEqual(caught.exception.report['code'],code)
        with self.assertRaises(RigError) as caught:t.validate_uvs([uv],[[0,1,10**400]])
        self.assertEqual(caught.exception.report['code'],'TEXTURE_UV')

    def test_numeric_buffers_are_bounded_before_conversion(self):
        from unittest import mock
        # Broadcasting supplies a huge logical buffer without allocating its contents.
        def view(width, dtype=np.float32):
            return np.broadcast_to(np.zeros((1, width), dtype), (100_000_000, width))

        uv = [[0, 0], [1, 0], [0, 1]]
        cases = [
            (lambda v: t.transform_uv(v), 2, 'TEXTURE_UV'),
            (lambda v: t.transform_uv(uv, scale=v), 2, 'TEXTURE_UV'),
            (lambda v: t.transform_uv(uv, offset=v), 2, 'TEXTURE_UV'),
            (lambda v: t.validate_uvs([uv], v), 3, 'TEXTURE_UV'),
            (lambda v: t.validate_uvs([v], [[0, 1, 2]]), 2, 'TEXTURE_UV'),
            (lambda v: t.validate_uvs([uv], [[0, 1, 2]], tangents=v), 4, 'TEXTURE_TANGENT'),
            (lambda v: t.project_uvs(v), 3, 'TEXTURE_UV'),
            (lambda v: t.procedural_maps('clay', width=1, height=1, color_low=v), 3, 'TEXTURE_COLOR'),
        ]
        original = np.asarray
        def guarded(value, dtype=None, *args, **kwargs):
            if dtype is not None and getattr(value, 'size', 0) > 4_000_000:
                raise AssertionError('oversized input converted before validation')
            if dtype is not None and isinstance(value, memoryview) and value.nbytes > 16_000_000:
                raise AssertionError('oversized buffer converted before validation')
            return original(value, dtype, *args, **kwargs)
        for call, width, code in cases:
            for as_buffer in (False, True):
                value = view(width)
                if as_buffer: value = memoryview(value)
                with self.subTest(code=code, width=width, buffer=as_buffer), mock.patch.object(np, 'asarray', side_effect=guarded):
                    with self.assertRaises(RigError) as caught: call(value)
                    self.assertEqual(caught.exception.report['code'], code)
        np.testing.assert_array_equal(t.transform_uv(memoryview(np.array([[.25, .5]])), wrap='none'), [[.25, .5]])
        with self.assertRaises(RigError): t.transform_uv(memoryview(np.array([[True, False]])))

    def test_array_inputs_keep_every_kind_of_real_number(self):
        from decimal import Decimal
        from fractions import Fraction
        mixed=[[Fraction(1,2),np.float32(.25)],[Decimal('0.5'),1],[np.uint8(0),10**20]]
        np.testing.assert_array_equal(t.transform_uv(mixed,wrap='none'),[[.5,.25],[.5,1],[0,1e20]])
        np.testing.assert_array_equal(t.transform_uv(np.array(mixed,object),wrap='none'),[[.5,.25],[.5,1],[0,1e20]])
        for dtype in (np.uint8,np.int64,np.float16,'>f8'):
            np.testing.assert_array_equal(t.project_uvs(np.array([[1,2,3]],dtype)),[[1,2]])
        # Masks are valid pixels: false is 0 and true is 1.
        mask=np.array([[True,False],[False,True]])
        np.testing.assert_array_equal(t.normal_from_height(mask),t.normal_from_height(mask.astype(float)))
        colored=np.repeat(mask[:,:,None],3,axis=2)
        self.assertEqual(t.encode_png(colored),t.encode_png(colored.astype(float)))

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
        np.testing.assert_allclose(result,[[.2,-1.7]],atol=1e-10)
        np.testing.assert_allclose(t.transform_uv([[-.2,1.2]],wrap='mirror'),[[.2,.8]])
        with self.assertRaises(RigError):t.transform_uv([[float('nan'),0]])

    def test_uv_rotation_examples_and_inverse(self):
        corners=[[0,0],[1,0],[0,1],[1,1]]
        result=t.transform_uv(corners,scale=(.5,.5),rotation=np.pi/2,offset=(0,1),wrap='none')
        np.testing.assert_allclose(result,[[0,1],[0,.5],[.5,1],[.5,.5]],atol=1e-10)
        result=t.transform_uv([[1,2]],scale=(2,3),rotation=-np.pi/2,offset=(.25,-.5),wrap='none')
        np.testing.assert_allclose(result,[[-5.75,1.5]],atol=1e-10)
        np.testing.assert_allclose(t.transform_uv([[1,2]],rotation=np.pi,wrap='none'),[[-1,-2]],atol=1e-10)
        points=np.array([[.2,.7],[-2,3],[0,0]])
        rotated=t.transform_uv(points,rotation=.73,wrap='none')
        np.testing.assert_allclose(t.transform_uv(rotated,rotation=-.73,wrap='none'),points,atol=1e-10)

    def test_uv_wrap_modes_after_transform(self):
        points=[[.25,.5],[-.75,-1.5],[1.25,2.5]]
        expected={'none':[[1.5,-.75],[-2.5,1.25],[5.5,-2.75]],
                  'repeat':[[.5,.25],[.5,.25],[.5,.25]],
                  'mirror':[[.5,.75],[.5,.75],[.5,.75]],
                  'clamp':[[1,0],[0,1],[1,0]]}
        for wrap, values in expected.items():
            with self.subTest(wrap=wrap):
                result=t.transform_uv(points,scale=(2,2),rotation=np.pi/2,offset=(.5,-.25),wrap=wrap)
                np.testing.assert_allclose(result,values,atol=1e-10)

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
