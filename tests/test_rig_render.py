from pathlib import Path
import tempfile
import unittest
import numpy as np
from rig_test_helpers import fixture
from rig_render import render_rig_preview,render_frame_sequence,render_pose_sheet
from rig_errors import RigError,sha256


class RigRenderTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    def test_rasterized_geometry_changes_and_transparent_background_is_real(self):
        a=np.asarray(render_rig_preview(self.rig,clip='bend',time=0,width=128,height=128,transparent=True,camera='front'))
        b=np.asarray(render_rig_preview(self.rig,clip='bend',time=.5,width=128,height=128,transparent=True,camera='front'))
        self.assertGreater(np.count_nonzero(a[:,:,3]),50);self.assertGreater(np.count_nonzero(a[:,:,3]==0),100)
        self.assertGreater(np.count_nonzero(a!=b),50)
    def test_frame_bridge_retains_camera_timing_provenance_and_hashes(self):
        root=Path(self.temp.name)/'frames';report=render_frame_sequence(self.rig,root,clip='bend',fps=4,width=64,height=64)
        self.assertEqual(len(report['frames']),4);self.assertAlmostEqual(sum(f['duration'] for f in report['frames']),1.)
        self.assertTrue(report['fixture']);self.assertTrue(report['transparent']);self.assertEqual(report['review_status'],'pending')
        for frame in report['frames']:self.assertEqual(sha256(root/frame['path']),frame['sha256'])
        self.assertTrue((root/'animation.webp').is_file())
    def test_webp_timeout_keeps_completed_frames_only(self):
        from PIL import Image
        from unittest.mock import patch
        root=Path(self.temp.name)/'frames'
        save=Image.Image.save
        with patch('rig_render.clock.monotonic',return_value=0) as now:
            def slow_save(image,path,**kwargs):
                save(image,path,**kwargs)
                if Path(path).suffix=='.webp':
                    now.return_value=self.rig.manifest['limits']['timeout_seconds']
            with patch.object(Image.Image,'save',slow_save),self.assertRaises(RigError) as error:
                render_frame_sequence(self.rig,root,clip='bend',fps=1,width=64,height=64)
        self.assertEqual(error.exception.report['code'],'RIG_RENDER_TIMEOUT')
        self.assertEqual(list(root.iterdir()),[root/'frame-0000.png'])

    def test_saved_damaged_textures_fail_before_publication(self):
        from io import BytesIO
        from PIL import Image
        from rig_jobs import save_rig
        from rig_models import TextureImage, load_rig

        def encoded(mode, fmt):
            stream = BytesIO()
            Image.new(mode, (2, 2)).save(stream, format=fmt)
            return stream.getvalue()

        png16 = bytearray(encoded('I;16', 'PNG'))
        png16[-13] ^= 1  # Last IDAT CRC byte, immediately before IEND.
        for name, mime, data in (
                ('crc', 'image/png', bytes(png16)),
                ('header', 'image/png', encoded('RGBA', 'PNG')[:33]),
                ('entropy', 'image/jpeg', encoded('RGB', 'JPEG')[:-2]),
                ('trailing', 'image/jpeg', encoded('RGB', 'JPEG') + b'extra')):
            with self.subTest(name=name):
                geometry = self.rig.geometry
                geometry.images = [TextureImage(name, mime, data)]
                geometry.textures = [dict(source=0)]
                geometry.meshes[0].attributes['TEXCOORD_0'] = np.zeros((4, 2))
                geometry.materials[0]['pbrMetallicRoughness'] = dict(baseColorTexture=dict(index=0))
                save_rig(self.rig, operation='test-texture')
                rig = load_rig(self.rig.root)
                target = Path(self.temp.name)/(name + '.png')
                with self.assertRaises(RigError) as error:
                    render_rig_preview(rig, target, width=64, height=64)
                self.assertEqual(error.exception.report['code'], 'RIG_TEXTURE_DECODE')
                self.assertFalse(target.exists())

    def test_frame_memory_budget_fails_before_allocation(self):
        self.rig.manifest['limits']['memory_bytes']=4096
        with self.assertRaises(RigError):render_frame_sequence(self.rig,Path(self.temp.name)/'big',clip='bend',fps=60,width=2048,height=2048)

    def test_saved_jpeg_previews_with_integral_float_source_limit(self):
        from io import BytesIO
        from PIL import Image
        from rig_jobs import save_rig
        from rig_models import TextureImage, load_rig

        encoded = BytesIO()
        Image.new('RGB', (2, 2), (255, 0, 0)).save(encoded, format='JPEG')
        geometry = self.rig.geometry
        geometry.images = [TextureImage('red', 'image/jpeg', encoded.getvalue())]
        geometry.textures = [dict(source=0)]
        geometry.meshes[0].attributes['TEXCOORD_0'] = np.zeros((4, 2))
        geometry.materials[0]['pbrMetallicRoughness'] = dict(baseColorTexture=dict(index=0))
        self.rig.manifest['limits']['source_bytes'] = 268435456.0
        save_rig(self.rig, operation='test-texture')
        rig = load_rig(self.rig.root)

        image = render_rig_preview(rig, width=64, height=64, camera='front', transparent=True)
        self.assertEqual(image.info['texture_shading'], 'base-color-texture')
        self.assertIs(type(rig.manifest['limits']['source_bytes']), float)
        pixels = np.asarray(image)
        drawn = pixels[pixels[:, :, 3] > 0]
        self.assertGreater(len(drawn), 0)
        self.assertTrue(np.all(drawn[:, 0] > drawn[:, 1]))

    def test_saved_jpeg_with_many_header_comments_is_sampled(self):
        from io import BytesIO
        from PIL import Image
        from rig_jobs import save_rig
        from rig_load_limits import JPEG_IMAGE_SEGMENTS
        from rig_models import TextureImage, load_rig

        encoded = BytesIO()
        Image.new('RGB', (2, 2), 'red').save(encoded, format='JPEG')
        data = encoded.getvalue()
        comments = b'\xff\xfe\x00\x02' * (JPEG_IMAGE_SEGMENTS + 1)
        geometry = self.rig.geometry
        geometry.images = [TextureImage('red', 'image/jpeg', data[:2] + comments + data[2:])]
        geometry.textures = [dict(source=0)]
        mesh = geometry.meshes[0]
        mesh.attributes['TEXCOORD_0'] = np.zeros((len(mesh.positions), 2))
        geometry.materials[mesh.material]['pbrMetallicRoughness'] = dict(baseColorTexture=dict(index=0))
        save_rig(self.rig, operation='test-texture')
        rig = load_rig(self.rig.root)

        image = render_rig_preview(rig, width=64, height=64, camera='front', transparent=True)
        self.assertEqual(image.info['texture_shading'], 'base-color-texture')
        red, green, blue, alpha = image.getpixel((32, 32))
        self.assertGreater(red, max(green, blue))
        self.assertEqual(alpha, 255)


class TexturePreviewTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        from rig_models import Geometry, Mesh, TextureImage
        from PIL import Image
        from io import BytesIO
        from unittest.mock import patch
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.Mesh = Mesh
        self.positions = np.array([[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])
        self.uv = np.array([[0.,1.],[1.,1.],[1.,0.],[0.,0.]])
        self.triangles = np.array([[0,1,2],[0,2,3]])
        pixels = Image.new('RGBA',(2,1)); pixels.putdata([(255,0,0,255),(0,255,0,0)])
        data = BytesIO(); pixels.save(data,format='PNG')
        self.geometry = Geometry([], [], [TextureImage('colors','image/png',data.getvalue())],
                                 [dict(source=0,sampler=0)], [dict(wrapS=33071,wrapT=33071)])
        self.rig = SimpleNamespace(geometry=self.geometry, skeleton={}, clips={'neutral':{'duration':1}}, manifest={'id':'test','limits':{'source_bytes':1000000,'memory_bytes':10000000}})
        def deformation(rig,pose,normals=True):
            return {m.id:dict(positions=m.positions,normals=np.tile([0.,0.,1.],(len(m.positions),1))) for m in rig.geometry.meshes}
        for target, value in [('rig_render.evaluate_deformation',deformation),('rig_render.neutral_pose',lambda _: {}),
                              ('rig_render.evaluate_animation',lambda *a,**k: {'pose':{}})]:
            p=patch(target,value);p.start();self.addCleanup(p.stop)
    def card(self,name,z,material):
        points=self.positions.copy();points[:,2]=z
        return self.Mesh(name,points,self.triangles,material,{'TEXCOORD_0':self.uv})
    def render(self):
        return np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',transparent=True))
    def test_interpolated_mask_edge_is_straight_across_both_triangles(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode='MASK'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        front=self.card('front',1,0)
        self.geometry.meshes=[front,self.card('back',0,1)]
        for size,half_width,rows in ((125,1.,slice(12,110)),(257,float(np.float32(.01)),slice(26,226))):
            front.positions[:,0]=self.positions[:,0]*half_width
            middle=size//2
            for offset,mode in ((0,33071),(1,10497),(-2,33648)):
                with self.subTest(size=size,offset=offset):
                    self.geometry.samplers=[dict(wrapS=mode)]
                    self.uv[:,0]=np.array([0,1,1,0])+offset
                    image=np.asarray(render_rig_preview(self.rig,width=size,height=size,camera='front',transparent=True))
                    self.assertTrue(np.all(image[:,middle,0]==0))
                    self.assertTrue(np.all(image[rows,middle,2]>200))
                    self.assertTrue(np.all(image[rows,middle-1,0]>200))

    def test_trapezoid_mask_edge_survives_viewport_scaling(self):
        # At scale 99.45, scaling .75 and .25 separately breaks their 3:1 ratio.
        # U (or V) = x + .25 puts the entire center column on texel 1.
        for axis,(width,height) in enumerate(((4,1),(1,4))):
            pixels=np.zeros((height,width,4),dtype=np.uint8)
            pixels[0,0]=[255,0,0,255]
            raster=b''.join(b'\0'+row.tobytes() for row in pixels)
            self.set_png(6,raster,width,height,depth=8)
            self.geometry.materials[0]['alphaMode']='MASK'
            self.geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1])))
            front=self.geometry.meshes[0]
            self.geometry.meshes.append(self.card('back',0,1))
            front.positions[:,0]=[-.25,.75,.25,-.25]
            self.uv.fill(0)
            self.uv[:,axis]=front.positions[:,0]+.25
            for triangles in (self.triangles,np.array([[0,1,3],[1,2,3]])):
                with self.subTest(axis=axis,triangles=triangles.tolist()):
                    front.triangles=triangles
                    image=np.asarray(render_rig_preview(self.rig,width=255,height=255,camera='front',transparent=True))
                    self.assertTrue(np.all(image[25:224,127,2]>200))
                    self.assertTrue(np.all(image[25:224,126,0]>200))

    def test_mask_edge_survives_view_center_subtraction(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode='MASK'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        front=self.card('front',1,0)
        back=self.card('back',0,1)
        back.positions[:,0]+=.5
        # U=x. Subtracting the view center .5 in float loses the small
        # negative X at the left edge, but its UV still affects interpolation.
        front.positions[:,0]=[-2.**-55,1,1,-2.**-55]
        self.uv[:,0]=front.positions[:,0]
        self.geometry.meshes=[front,back]
        image=np.asarray(render_rig_preview(self.rig,width=125,height=125,camera='front',transparent=True))
        self.assertTrue(np.all(image[12:110,62,2]>200))
        self.assertTrue(np.all(image[12:110,61,0]>200))

    def test_diagonal_mask_boundary_survives_gradient_cancellation(self):
        from io import BytesIO
        from PIL import Image
        from rig_models import TextureImage
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode='MASK'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        points=np.array([[-.75,.7578125,1],[-.75,.7421875,1],[.75,-.7578125,1]])
        uv=np.zeros((3,2))
        front=self.Mesh('front',points,np.array([[0,1,2]]),0,{'TEXCOORD_0':uv})
        self.geometry.meshes=[front,self.card('back',0,1)]
        # Along y=x-2 the first vertex has weight 1/2 from the inclusive
        # left edge through the last pixel before the opposite edge.
        x=np.arange(41,100)
        for axis,shape in enumerate(((2,1),(1,2))):
            pixels=Image.new('RGBA',shape)
            pixels.putdata([(255,0,0,255),(0,255,0,0)])
            data=BytesIO()
            pixels.save(data,format='PNG')
            self.geometry.images=[TextureImage('colors','image/png',data.getvalue())]
            # Expected channels just below, on and just above each boundary.
            red,blue=0,2
            for mode,end,channels in ((33071,1.,(red,blue,blue)),
                                      (10497,2.,(blue,red,red)),
                                      (33648,-1.,(blue,blue,red))):
                self.geometry.samplers=[dict(wrapS=mode,wrapT=mode)]
                for delta,channel in zip((-2.**-54,0.,2.**-54),channels):
                    with self.subTest(axis=axis,mode=mode,delta=delta):
                        uv.fill(0)
                        uv[:,axis]=[delta,end,end]
                        image=np.asarray(render_rig_preview(self.rig,width=200,height=200,camera='front',
                                                            bounds=[[-1]*3,[1]*3],transparent=True))
                        line=image[x-2,x]
                        wrong=(line[:,channel]<=200) | (line[:,2-channel]!=0)
                        self.assertEqual(x[wrong].tolist(),[])

    def test_constant_uv_repeat_keeps_mask_surface_uniform(self):
        self.geometry.samplers=[{}]
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode='MASK')]
        card=self.card('card',0,0)
        card.attributes['TEXCOORD_0']=np.tile([1.,0.],(4,1))
        self.geometry.meshes=[card]
        image=self.render()
        self.assertTrue(np.all(image[13, 12:88, 3]==255))
        self.assertGreater(image[13,87,0],200)
        card.attributes['TEXCOORD_0'][:,0]=np.nextafter(1.,0.)
        self.assertTrue(np.all(self.render()[:,:,3]==0))

    def test_blend_over_untextured_opaque_ignores_factor_alpha(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,.5],baseColorTexture=dict(index=0)),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,0]))]
        front=self.card('front',1,0);back=self.card('back',0,1)
        for meshes in ([front,back],[back,front]):
            self.geometry.meshes=meshes
            pixel=self.render()[49,30]
            self.assertGreater(pixel[0],100);self.assertGreater(pixel[2],100);self.assertEqual(pixel[3],255)

    def test_blend_just_in_front_of_opaque_at_close_depth(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        front=self.card('front',.30000001,0);back=self.card('back',.3,1)
        for meshes in ([front,back],[back,front]):
            self.geometry.meshes=meshes
            image=np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',transparent=True,
                                                bounds=[[-1,-1,-1],[1,1,1]]))
            pixel=image[49,30]
            self.assertGreater(pixel[0],100);self.assertGreater(pixel[2],100);self.assertEqual(pixel[3],255)

    def test_close_depth_is_independent_of_transparent_mesh(self):
        self.geometry.materials = [
            dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0))),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1])),
            dict(alphaMode='BLEND', pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,0]))]
        red = self.card('red', 0, 0)
        red.positions[:,0] = red.positions[:,2] = [-.25,.75,.75,-.25]
        red.attributes['TEXCOORD_0'] = np.zeros_like(self.uv)
        blue = self.card('blue', -2.**-55, 1)
        clear = self.card('clear', 1, 2)
        for mode in ('MASK', 'OPAQUE'):
            self.geometry.materials[0]['alphaMode'] = mode
            for cards in ([red, blue], [blue, red]):
                for blend in (False, True):
                    with self.subTest(mode=mode, first=cards[0].id, blend=blend):
                        self.geometry.meshes = cards + ([clear] if blend else [])
                        frame = render_rig_preview(self.rig, width=107, height=107,
                            camera='front', bounds=[[-1]*3, [1]*3])
                        r, g, b, a = frame.getpixel((53, 21))
                        self.assertGreater(r, 200)
                        self.assertEqual((g,b,a), (0,0,255))

    def test_depth_cancellation_at_pixel_center(self):
        # At column 79, x = 29.5/39 is exactly 5/39 across the narrow
        # card. Its depth is zero, even though the plane terms are large.
        narrow=self.card('z',[-5/64,34/64,34/64,-5/64],0)
        narrow.positions[:,0]=np.array([198287,198298,198298,198287])/262144
        for mode in ('OPAQUE','BLEND'):
            self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND'),
                                     dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,.5]),alphaMode=mode)]
            for gap in (1e-12,0.,-1e-12):
                flat=self.card('a',gap,1)
                for meshes in ([narrow,flat],[flat,narrow]):
                    with self.subTest(mode=mode,gap=gap,first=meshes[0].id):
                        self.geometry.meshes=meshes
                        image=np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',
                                                           transparent=True,bounds=[[-1,-1,-1],[1,1,1]]))
                        column=image[10:88,79]
                        if mode=='OPAQUE':
                            self.assertTrue(np.all((column[:,0]>0)==(gap<0)))
                            self.assertTrue(np.all(column[:,3]==255))
                        else:
                            # Both layers survive peeling. Flat wins ties by mesh ID.
                            self.assertTrue(np.all((column[:,0]>column[:,2])==(gap<0)))
                            self.assertTrue(np.all(column[:,3]==191))

    def test_blend_against_opaque_slope_with_sub_ulp_depth_gap(self):
        # The slope's depth at column 79 differs from .3125 by less than
        # half an ulp. Rounding each depth once would still lose the gap.
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        flat=self.card('flat',.3125,0)
        for direction in (0.,1.):
            right=np.nextafter(54/64,direction)
            slope=self.card('slope',[15/64,right,right,15/64],1)
            slope.positions[:,0]=np.array([198287,198298,198298,198287])/262144
            self.geometry.meshes=[flat,slope]
            with self.subTest(direction=direction):
                image=np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',
                                                     transparent=True,bounds=[[-1,-1,-1],[1,1,1]]))
                self.assertTrue(np.all((image[10:88,79,0]>0)==(direction==0.)))

    def test_fractional_mask_cutoff(self):
        from io import BytesIO
        from PIL import Image
        from rig_models import TextureImage
        self.geometry.meshes=[self.card('front',1,0),self.card('back',0,1)]
        for alpha,factor,cutoff,visible in ((200,.6375,.5,0),(200,.6374999999999999,.5,2),
                                           (85,.1881,.0627,0),(255,.49999999999999994,.5,2),
                                           (0,0,0,0),(255,0,.1,2)):
            with self.subTest(alpha=alpha,factor=factor,cutoff=cutoff):
                data=BytesIO()
                Image.new('RGBA',(1,1),(255,0,0,alpha)).save(data,format='PNG')
                self.geometry.images=[TextureImage('red','image/png',data.getvalue())]
                pbr=dict(baseColorFactor=[1,1,1,factor],baseColorTexture=dict(index=0))
                self.geometry.materials=[dict(pbrMetallicRoughness=pbr,alphaMode='MASK',alphaCutoff=cutoff),
                                         dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
                pixel=self.render()[49,30]
                self.assertGreater(pixel[visible],200)
                self.assertEqual(pixel[2-visible],0)
                self.assertEqual(pixel[3],255)

    def test_descending_unsigned_uvs_match_float(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        card=self.card('card',0,0)
        self.geometry.meshes=[card]
        self.uv[:,0]=1-self.uv[:,0]
        expected=self.render()
        self.assertGreater(expected[60,70,0],200)
        card.attributes['TEXCOORD_0']=self.uv.astype(np.uint8)
        np.testing.assert_array_equal(self.render(),expected)

    def test_mirrored_mask_preserves_64_bit_integer_uvs(self):
        self.geometry.samplers = [dict(wrapS=33648)]
        self.geometry.materials = [
            dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)), alphaMode='MASK'),
            dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        front = self.card('front', 1, 0)
        self.geometry.meshes = [front, self.card('back', 0, 1)]
        for dtype, even in ((np.uint64, 2**53), (np.int64, -2**53)):
            odd = even + (1 if even > 0 else -1)
            for right in (odd, even):
                with self.subTest(dtype=dtype, right=right):
                    uv = np.zeros((4, 2), dtype=dtype)
                    uv[:,0] = [odd, right, right, odd]
                    front.attributes['TEXCOORD_0'] = uv
                    # Odd integers mirror to the hole. An adjacent even
                    # endpoint brings the opaque texel back halfway across.
                    card = self.render()[10:88, 11:89]
                    split = 78 if right == odd else 39
                    self.assertTrue(np.all(card[:,:split,2] > 200))
                    if right == even:
                        self.assertTrue(np.all(card[:,split:,0] > 200))

    def test_extreme_finite_uvs_clamp_and_repeat(self):
        self.geometry.materials = [dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes = [self.card('card', 0, 0)]
        # Descending U overflows the plane offset. Ascending U has a
        # finite offset but overflows when the step is multiplied by x.
        for left, right in ((1e308, 0.), (0., 1e308)):
            self.uv[:,0] = [left, right, right, left]
            for mode in (33071, 10497):
                with self.subTest(left=left, mode=mode), np.errstate(over='raise', invalid='raise'):
                    self.geometry.samplers = [dict(wrapS=mode)]
                    card = self.render()[10:88, 11:89]
                    # Pixel centers span the 78 columns at odd multiples
                    # of 1/156. All clamped samples are beyond the right edge.
                    green = np.array([
                        mode == 33071 or (int(left)*(156-i) + int(right)*i) % 156 >= 78
                        for i in range(1, 156, 2)])
                    self.assertTrue(np.all(card[:,green,1] > 200))
                    self.assertTrue(np.all(card[:,~green,0] > 200))

    def set_png(self,color,raster,width=2,height=1,interlace=0,*,depth=16,key=None):
        import struct,zlib
        from rig_models import TextureImage
        def chunk(kind,data):
            return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))
        header=struct.pack('>IIBBBBB',width,height,depth,color,0,0,interlace)
        transparency=b'' if key is None else chunk(b'tRNS',struct.pack('>H',key))
        data=(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+transparency+chunk(b'IDAT',zlib.compress(raster))
              +chunk(b'IEND',b''))
        self.geometry.images=[TextureImage('hi','image/png',data)]
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes=[self.card('front',1,0)]

    def test_grayscale_png_mask_reveals_backing_only_at_transparency_key(self):
        # Each row contains the keyed sample followed by a different gray.
        for depth,key,row in ((1,1,b'\x80'),(2,3,b'\xd0'),(2,1,b'\x70'),
                              (4,15,b'\xf5'),(4,5,b'\x5f'),(8,85,b'\x55\xff')):
            with self.subTest(depth=depth,key=key):
                self.set_png(0,b'\0'+row,depth=depth,key=key)
                self.geometry.materials[0]['alphaMode']='MASK'
                self.geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1])))
                self.geometry.meshes.append(self.card('back',0,1))
                hole,solid=self.render()[49,[30,70]]
                self.assertEqual(hole.tolist(),[0,0,238,255])
                self.assertEqual(len(set(solid[:3])),1)
                self.assertEqual(solid[3],255)

    def test_lookdev_grayscale_png_key_matches_expanded_texel(self):
        from lookdev_textures import decode_texture
        for depth,row in ((2,b'\x70'),(4,b'\x1f')):
            with self.subTest(depth=depth):
                self.set_png(0,b'\0'+row,depth=depth,key=1)
                texture=decode_texture(self.geometry.images[0].data,role='base-color',encoding='srgb')
                self.assertEqual(texture.pixels[0,:,3].tolist(),[0,1])

    def test_png16_grayscale_and_blend(self):
        self.set_png(0,b'\0'+np.array([32768,65535],'>u2').tobytes())
        gray=self.render()[49,30]
        self.assertTrue(115<gray[0]<125)
        self.assertEqual(len(set(gray[:3])),1)
        self.set_png(4,b'\0'+np.array([65535,255,65535,65280],'>u2').tobytes())
        self.geometry.materials[0]['alphaMode']='BLEND'
        self.assertEqual(self.render()[49,[30,70],3].tolist(),[1,254])

    def test_png16_mask_preserves_low_bit(self):
        red=np.array([[65535,0,0,65534],[65535,0,0,65535]],'>u2')
        for interlace in (0,1):
            with self.subTest(interlace=interlace):
                # Adam7 puts these two pixels in separate passes.
                self.set_png(6,b'\0'+red[0].tobytes()+bytes(interlace)+red[1].tobytes(),interlace=interlace)
                self.geometry.materials[0].update(alphaMode='MASK',alphaCutoff=1)
                self.geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1])))
                self.geometry.meshes.append(self.card('back',0,1))
                image=self.render()
                self.assertGreater(image[49,30,2],200)
                self.assertGreater(image[49,70,0],200)

    def test_texture_budget_is_independent_of_mesh_order(self):
        from io import BytesIO
        from PIL import Image
        from rig_models import TextureImage
        self.set_png(0,(b'\0'+b'\xff\xff'*1024)*1024,1024,1024)
        data=BytesIO()
        Image.new('RGBA',(2048,2048),(0,0,255,255)).save(data,format='PNG')
        self.geometry.images.insert(0,TextureImage('blue','image/png',data.getvalue()))
        self.geometry.textures=[dict(source=i) for i in range(2)]
        self.geometry.materials=[dict(alphaMode='BLEND',pbrMetallicRoughness=dict(
            baseColorTexture=dict(index=i),baseColorFactor=[1,1,1,.5])) for i in range(2)]
        self.rig.manifest['limits']['memory_bytes']=184*1024**2
        front=self.card('front',1,0);back=self.card('back',0,1)
        frames=[]
        for meshes in ([back,front],[front,back]):
            self.geometry.meshes=meshes
            frame=render_rig_preview(self.rig,width=256,height=256,camera='front',_allow_texture_fallback=True)
            self.assertEqual(frame.info['texture_shading'],'base-color-texture')
            self.assertNotIn('texture_fallback',frame.info)
            frames.append(np.asarray(frame))
        np.testing.assert_array_equal(*frames)

    def test_png16_decoder_workspace_counts_toward_budget(self):
        self.set_png(6,bytes(64*(1+64*8)),64,64)
        self.rig.manifest['limits']['memory_bytes']=800000
        with self.assertRaises(RigError) as error:
            self.render()
        self.assertEqual(error.exception.report['code'],'RIG_LIMIT_TEXTURE')

    def test_compressed_png_text_counts_against_preview_allowance(self):
        from io import BytesIO
        from unittest.mock import patch
        from PIL import Image, PngImagePlugin
        from rig_models import TextureImage
        from rig_render import PreviewMemoryError

        self.geometry.materials = [dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes = [self.card('card', 0, 0)]
        self.rig.manifest['limits']['memory_bytes'] = 256*1024**2
        original = self.geometry.images[0]
        expected = self.render()
        for international in (False, True):
            with self.subTest(international=international):
                metadata = PngImagePlugin.PngInfo()
                note = 'a'*(768*1024)
                for index in range(24):
                    if international:
                        metadata.add_itxt(f'note{index}', note + '🙂', lang='en', tkey='Note', zip=True)
                    else:
                        metadata.add_text(f'note{index}', note, zip=True)
                encoded = BytesIO()
                with Image.open(BytesIO(original.data)) as image:
                    image.save(encoded, format='PNG', pnginfo=metadata)
                data = encoded.getvalue()
                self.assertLess(len(data), 64*1024)
                self.geometry.images = [TextureImage('colors', 'image/png', data)]

                with patch('PIL.Image.open', side_effect=AssertionError('texture opened before admission')):
                    with self.assertRaises(PreviewMemoryError) as error:
                        render_rig_preview(self.rig, width=100, height=100, memory_bytes=16*1024**2)
                    self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_TEXTURE')
                    fallback = render_rig_preview(self.rig, width=100, height=100, memory_bytes=16*1024**2,
                                                  _allow_texture_fallback=True)
                    self.assertEqual(fallback.info['texture_fallback'], 'memory-budget')
                    self.assertEqual(fallback.info['texture_shading'], 'base-color-only')

                np.testing.assert_array_equal(self.render(), expected)

    def test_opposite_diagonals(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=color),alphaMode='BLEND')
                                 for color in ([1,0,0,.5],[0,0,1,.5])]
        depths=np.array([-.5,0,.5,0])
        a=self.card('a',depths,0)
        for gap in (0,1e-12):
            b=self.card('b',depths+gap,1)
            b.triangles=np.array([[0,1,3],[1,2,3]])
            for meshes in ([a,b],[b,a]):
                with self.subTest(gap=gap,first=meshes[0].id):
                    self.geometry.meshes=meshes
                    image=self.render()
                    pixels=image[image[:,:,3]>0]
                    self.assertTrue(np.all(pixels[:,3]==191))
                    self.assertTrue(np.all(pixels==pixels[0]))
                    self.assertEqual(pixels[0,0]>pixels[0,2],gap==0)

    def test_encoding_timeout(self):
        self.assert_encoding_timeout(lambda target: render_rig_preview(self.rig,target,width=64,height=64,deadline=1))

    def test_pose_sheet_encoding_timeout_preserves_destination(self):
        self.rig.manifest['limits']['timeout_seconds']=1
        self.assert_encoding_timeout(lambda target: render_pose_sheet(self.rig,target,cell=64))

    def assert_encoding_timeout(self,render):
        from PIL import Image
        from unittest.mock import patch
        self.geometry.materials=[{}]
        self.geometry.meshes=[self.card('card',0,0)]
        root=Path(self.temp.name)
        target=root/'preview.png'
        target.write_bytes(b'original')
        save=Image.Image.save
        with patch('rig_render.clock.monotonic',return_value=0) as now:
            def slow_save(image,path,**kwargs):
                save(image,path,**kwargs)
                now.return_value=1
            with patch.object(Image.Image,'save',slow_save), patch('rig_render.rig_signature',return_value='signature'), \
                    self.assertRaises(RigError) as error:
                render(target)
        self.assertEqual(error.exception.report['code'],'RIG_RENDER_TIMEOUT')
        self.assertEqual(target.read_bytes(),b'original')
        self.assertEqual(list(root.iterdir()),[target])

    def test_coincident_blends_keep_uniform_order(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=color),alphaMode='BLEND')
                                 for color in ([1,0,0,.5],[0,0,1,.5])]
        for depths in (.5,[-.3,.2,.7,.2]):
            a=self.card('a',depths,0)
            b=self.card('b',depths,1)
            a.triangles=np.array([[0,1,2]])
            b.triangles=np.array([[1,2,0]])
            for meshes in ([a,b],[b,a]):
                with self.subTest(depths=depths,first=meshes[0].id):
                    self.geometry.meshes=meshes
                    image=np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',
                                                        transparent=True,bounds=[[-1]*3,[1]*3]))
                    pixel=image[55,55]
                    self.assertGreater(pixel[0],pixel[2])
                    self.assertGreater(pixel[2],0)
                    self.assertEqual(pixel[3],191)
                    self.assertTrue(np.all(image[image[:,:,3]>0]==pixel))

    def test_mask_texture_holes_and_cutoff_equality(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],baseColorTexture=dict(index=0)),alphaMode='MASK',alphaCutoff=1),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        self.geometry.meshes=[self.card('front',1,0),self.card('back',0,1)]
        image=self.render()
        self.assertGreater(image[49,30,0],200);self.assertEqual(image[49,30,2],0)
        self.assertGreater(image[49,70,2],200);self.assertEqual(image[49,70,0],0)
        self.assertEqual(image[49,30,3],255)
    def test_two_opaque_texels_and_single_decode_for_shared_image(self):
        from PIL import Image
        from io import BytesIO
        from unittest.mock import patch
        from rig_models import TextureImage
        image=Image.new('RGBA',(2,1));image.putdata([(255,0,0,255),(0,255,0,255)])
        data=BytesIO();image.save(data,format='PNG')
        self.geometry.images=[TextureImage('colors','image/png',data.getvalue())]
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[.5,1,1,1],baseColorTexture=dict(index=0)))]
        self.geometry.meshes=[self.card('front',1,0),self.card('back',0,0)]
        from rig_import import _verify_png_raster
        from lookdev_textures import texture_rgba8
        with patch('rig_import._verify_png_raster', wraps=_verify_png_raster) as verify, \
                patch('lookdev_textures.texture_rgba8', wraps=texture_rgba8) as decoder:
            pixels=self.render()
            verify.assert_called_once()
            decoder.assert_called_once()
        self.assertTrue(160<pixels[49,30,0]<190);self.assertEqual(pixels[49,30,1],0)
        self.assertGreater(pixels[49,70,1],200);self.assertEqual(pixels[49,70,0],0)

    def test_jpeg_header_work_is_shared_within_each_preview(self):
        from io import BytesIO
        from PIL import Image
        from unittest.mock import patch
        from rig_load_limits import JPEG_IMAGE_SEGMENTS, JPEG_LOAD_SEGMENTS, _native_frame_offset
        from rig_models import TextureImage

        # Each probe fits the per-image cap. Only the last hits the frame's
        # aggregate cap, even after allowing for the other JPEG headers.
        comment_count = 3 * JPEG_IMAGE_SEGMENTS // 4
        comments = b'\xff\xfe\x00\x02' * comment_count
        image_count = JPEG_LOAD_SEGMENTS // comment_count + 1
        self.geometry.images = []
        self.geometry.textures = []
        self.geometry.materials = []
        self.geometry.meshes = []
        for index in range(image_count):
            name = f'card-{index}'
            encoded = BytesIO()
            Image.new('RGB', (2 + index, 2), 'red').save(encoded, format='JPEG')
            data = encoded.getvalue()
            self.geometry.images.append(TextureImage(name, 'image/jpeg', data[:2] + comments + data[2:]))
            self.geometry.textures.append(dict(source=index))
            self.geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=index))))
            self.geometry.meshes.append(self.card(name, index, index))

        with patch('rig_load_limits._native_frame_offset', wraps=_native_frame_offset) as fallback:
            for _ in range(2):
                self.render()
                fallback.assert_called_once()
                self.assertIs(fallback.call_args.args[0], self.geometry.images[-1].data)
                fallback.reset_mock()

    def test_blend_composites_in_linear_light(self):
        from io import BytesIO
        from PIL import Image
        from rig_models import TextureImage
        data=BytesIO()
        Image.new('RGBA',(1,1),(255,255,255,255)).save(data,format='PNG')
        self.geometry.images=[TextureImage('white','image/png',data.getvalue())]
        self.geometry.textures=[dict(source=0)]
        intensity=.30+.70*3/np.sqrt(14)
        def encode(linear):
            return np.where(linear<=.0031308,12.92*linear,1.055*linear**(1/2.4)-.055)*255
        for textured in (False,True):
            with self.subTest(textured=textured):
                pbr=dict(baseColorFactor=[1,1,1,.5])
                if textured:pbr['baseColorTexture']=dict(index=0)
                self.geometry.materials=[dict(pbrMetallicRoughness=pbr,alphaMode='BLEND'),
                                         dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,0,1]))]
                front=self.card('front',1,0);back=self.card('back',0,1)
                for meshes in ([front,back],[back,front]):
                    self.geometry.meshes=meshes
                    pixel=self.render()[49,30]
                    np.testing.assert_allclose(pixel[:3],encode(intensity*.5),atol=1)
                    self.assertEqual(pixel[3],255)
                # The gradient is specified in sRGB and must be decoded before mixing.
                self.geometry.meshes=[front]
                image=np.asarray(render_rig_preview(self.rig,width=100,height=100,camera='front',transparent=False))
                bg=np.array([17,26,39])+np.array([15,22,24])*49/99
                bg=bg.astype(np.uint8)/255
                linear_bg=np.where(bg<=.04045,bg/12.92,((bg+.055)/1.055)**2.4)
                np.testing.assert_allclose(image[49,30,:3],encode(.5*intensity+.5*linear_bg),atol=1)
                self.assertEqual(image[49,30,3],255)

    def test_textured_blend_over_opaque_in_both_orders(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,.5],baseColorTexture=dict(index=0)),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,1]))]
        front=self.card('front',1,0);back=self.card('back',0,1)
        self.geometry.meshes=[front,back];first=self.render()
        self.geometry.meshes=[back,front];second=self.render()
        np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(first[49,30,:3],[175,0,175],atol=1)
        self.assertEqual(first[49,30,3],255)
        self.assertEqual(first[49,70,0],0);self.assertGreater(first[49,70,2],200)
    def test_blend_depth_order_and_transparent_background(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,.5]),alphaMode='BLEND')]
        front=self.card('front',1,0);back=self.card('back',0,1)
        self.geometry.meshes=[front,back]; first=self.render()
        self.geometry.meshes=[back,front]; second=self.render()
        np.testing.assert_array_equal(first,second)
        pixel=first[45,45]
        np.testing.assert_allclose(pixel[:3],[199,0,145],atol=1)
        self.assertEqual(pixel[3],191)

    def test_pose_sheet_shares_deadline_across_cells(self):
        from lookdev_textures import texture_rgba8
        from unittest.mock import patch
        self.rig.clips['second']={'duration':1}
        self.rig.manifest['limits']['timeout_seconds']=1
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode='BLEND')]
        self.geometry.meshes=[self.card('front',0,0)]
        target=Path(self.temp.name)/'sheet.png'
        with patch('rig_render.clock.monotonic',return_value=0) as now:
            def animate(*args):
                now.return_value+=.7
                return {'pose':{}}
            with patch('rig_render.evaluate_animation',animate), patch('lookdev_textures.texture_rgba8',wraps=texture_rgba8) as decode, \
                    patch('rig_render.rig_signature',return_value='signature'), self.assertRaises(RigError) as error:
                render_pose_sheet(self.rig,target,cell=64)
        self.assertEqual(error.exception.report['code'],'RIG_RENDER_TIMEOUT')
        self.assertEqual(decode.call_count,1)
        self.assertFalse(target.exists())

    def test_pose_sheet_checks_memory_before_allocation(self):
        from unittest.mock import patch
        self.geometry.materials=[{}]
        self.geometry.meshes=[self.card('front',0,0)]
        self.rig.manifest['limits']['memory_bytes']=140000
        with patch('rig_render.Image.new',side_effect=AssertionError('sheet allocated')), self.assertRaises(RigError) as error:
            render_pose_sheet(self.rig,Path(self.temp.name)/'sheet.png',cell=64)
        self.assertEqual(error.exception.report['code'],'RIG_RENDER_BUDGET')

    def test_pose_sheet_reserves_rgb_storage_during_texture_decode(self):
        from io import BytesIO
        from PIL import Image
        from rig_models import TextureImage
        from unittest.mock import patch
        data=BytesIO()
        Image.new('RGBA',(128,128),'red').save(data,format='PNG')
        self.geometry.images=[TextureImage('red','image/png',data.getvalue())]
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes=[self.card('front',0,0)]
        # 128 KiB frame + 512 KiB verification fit alone. The 192x190 RGB sheet
        # needs another 142.5 KiB in Pillow's four-byte pixel storage.
        with self.assertRaises(RigError) as refused:
            render_rig_preview(self.rig,width=64,height=64,memory_bytes=512*1024)
        self.assertEqual(refused.exception.report['code'],'RIG_LIMIT_TEXTURE')
        self.rig.manifest['limits']['memory_bytes']=768*1024
        frame=render_rig_preview(self.rig,width=64,height=64)
        self.assertEqual(frame.info['texture_shading'],'base-color-texture')
        frame.close()
        target=Path(self.temp.name)/'sheet.png'
        with patch('rig_render.rig_signature',return_value='signature'), self.assertRaises(RigError) as error:
            render_pose_sheet(self.rig,target,cell=64)
        self.assertEqual(error.exception.report['code'],'RIG_LIMIT_TEXTURE')
        self.assertFalse(target.exists())

    def test_pose_sheet_closes_each_cell_before_rendering_another(self):
        from PIL import Image
        from unittest.mock import patch
        self.rig.clips['second']={'duration':1}
        pictures=[]
        def render(*args,**kwargs):
            if pictures:
                with self.assertRaises(ValueError):
                    pictures[-1].getpixel((0,0))
            pictures.append(Image.new('RGBA',(64,64),'red'))
            return pictures[-1]
        with patch('rig_render.render_rig_preview',render), patch('rig_render.rig_signature',return_value='signature'):
            render_pose_sheet(self.rig,Path(self.temp.name)/'sheet.png',cell=64)
        self.assertEqual(len(pictures),2)
        with self.assertRaises(ValueError):
            pictures[-1].getpixel((0,0))

    def test_pose_sheet_reports_textured_and_untextured(self):
        from unittest.mock import patch
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes=[self.card('front',0,0)]
        with patch('rig_render.rig_signature',return_value='signature'):
            report=render_pose_sheet(self.rig,Path(self.temp.name)/'sheet.png',cell=64)
            self.assertEqual(report['texture_shading'],'base-color-texture')
            self.geometry.materials[0]={}
            report=render_pose_sheet(self.rig,Path(self.temp.name)/'sheet.png',cell=64)
            self.assertEqual(report['texture_shading'],'base-color-only')

    def test_tilted_blend_quad_has_no_diagonal_seam(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND')]
        card=self.card('card',0,0);card.positions[:,2]=[-1,1,1,-1]
        self.geometry.meshes=[card]
        image=self.render()
        self.assertTrue(np.all(image[15:83,16:84,3]==128))

    def test_equal_depth_blends_keep_both_layers_in_either_order(self):
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND'),
                                 dict(pbrMetallicRoughness=dict(baseColorFactor=[0,0,1,.5]),alphaMode='BLEND')]
        a=self.card('a',0,0);b=self.card('b',0,1)
        self.geometry.meshes=[a,b];first=self.render()
        self.geometry.meshes=[b,a];second=self.render()
        np.testing.assert_array_equal(first,second)
        self.assertEqual(first[49,40,3],191)
        self.assertGreater(first[49,40,0],0);self.assertGreater(first[49,40,2],0)

    def test_tight_memory_budget_tiles_textured_opaque_and_blend(self):
        for mode,frame_bytes in (('OPAQUE',64*64*32),('MASK',64*64*32),('BLEND',64*64*256)):
            with self.subTest(mode=mode):
                self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),alphaMode=mode)]
                self.geometry.meshes=[self.card('card',0,0)]
                self.rig.manifest['limits']['memory_bytes']=10000000
                expected=np.asarray(render_rig_preview(self.rig,width=64,height=64,camera='front',transparent=True))
                self.rig.manifest['limits']['memory_bytes']=frame_bytes+50000
                actual=np.asarray(render_rig_preview(self.rig,width=64,height=64,camera='front',transparent=True))
                np.testing.assert_array_equal(actual,expected)
                self.rig.manifest['limits']['memory_bytes']=frame_bytes
                with self.assertRaises(RigError) as error:
                    render_rig_preview(self.rig,width=64,height=64,camera='front')
                self.assertEqual(error.exception.report['code'],'RIG_RENDER_BUDGET')

    def test_deadline_expires_during_preview_and_sequence(self):
        from unittest.mock import patch
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1,0,0,.5]),alphaMode='BLEND')]
        self.geometry.meshes=[self.card('card',0,0)]
        self.rig.manifest['limits'].update(timeout_seconds=1,fps=10)
        self.rig.manifest['source']={'sha256':'a'*64,'fixture':True}
        def ticks():
            for i in range(10000):yield i*.1
        for sequence in (False,True):
            with self.subTest(sequence=sequence), patch('rig_render.clock.monotonic',side_effect=ticks()), patch('rig_render.rig_signature',return_value='signature'):
                with self.assertRaises(RigError) as error:
                    if sequence:
                        render_frame_sequence(self.rig,Path(self.temp.name)/'timed',clip='neutral',fps=1,width=64,height=64)
                    else:render_rig_preview(self.rig,width=64,height=64)
                self.assertEqual(error.exception.report['code'],'RIG_RENDER_TIMEOUT')

    def test_texture_shading_reaches_scene_and_continuity_reports(self):
        from unittest.mock import patch
        from continuity_capability_owners import RigOwner
        from scene3d_import import _preview
        self.geometry.materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))]
        self.geometry.meshes=[self.card('card',0,0)]
        self.rig.manifest['limits']['memory_bytes']=30000000
        self.rig.skeleton={'bones':[]};self.rig.weights={'card':object()}
        self.rig.manifest.update(skeleton={'bones':[]},source={'sha256':'a'*64,'fixture':True})
        def deformation(rig,pose=None,normals=True):
            return {m.id:dict(positions=m.positions,normals=np.tile([0.,0.,1.],(len(m.positions),1))) for m in rig.geometry.meshes}
        owner=object.__new__(RigOwner);owner._rig=self.rig;owner._capability='visual-reference';owner._bound={}
        self.rig.resource_usage={'estimated_memory_bytes':0}
        owner._native_limits=lambda retained: dict(memory_bytes=30000000-retained)
        with patch('rig_skinning.evaluate_deformation',deformation), patch('rig_models.rig_signature',return_value='signature'), patch.object(RigOwner,'_emit',return_value={}):
            with self.subTest(consumer='scene'):
                report=_preview(self.rig,Path(self.temp.name)/'scene.png')
                self.assertEqual(report['textures'],'base-color-texture')
            with self.subTest(consumer='continuity'):
                result=owner._execute()
                self.assertEqual(result['measurements']['texture_shading'],'base-color-texture')
