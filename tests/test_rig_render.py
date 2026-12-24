from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from rig_test_helpers import fixture
from test_rig_math import chain_skeleton
from rig_contracts import DEFAULT_LIMITS
from rig_gltf import export_geometry
from rig_jobs import create_run
from rig_models import Geometry,Mesh,RigAsset,TextureImage,validate_geometry
import rig_render
from rig_render import render_rig_preview,render_frame_sequence,render_pose_sheet,texture_shading
from rig_errors import RigError,sha256
from rig_skinning import generate_skin_weights

RED,BLUE,GREEN,WHITE=(200,30,20,255),(20,60,220,255),(30,180,40,255),(255,255,255,255)
CLEAR=(255,255,255,0)
NEAREST=dict(magFilter=9728,wrapS=33071,wrapT=33071)


def png(rows):
    stream=io.BytesIO();Image.fromarray(np.asarray(rows)).save(stream,format='PNG');return stream.getvalue()


def texture(*rows):return png(np.array(rows,dtype=np.uint8))


def card_rig(*cards,sampler=NEAREST):
    """Build facing two-meter cards from (z, encoded image or None, material) tuples."""
    geometry=Geometry([],samplers=[sampler])
    for i,(z,image,material) in enumerate(cards):
        material=deepcopy(material)
        if image is not None:
            material.setdefault('pbrMetallicRoughness',{}).setdefault('baseColorTexture',{})['index']=len(geometry.textures)
            geometry.textures.append(dict(source=len(geometry.images),sampler=0));geometry.images.append(TextureImage(f'image-{i}','image/png',image))
        geometry.materials.append(material)
        geometry.meshes.append(Mesh(f'card-{i}',np.array([[-1,-1,z],[1,-1,z],[1,1,z],[-1,1,z]],dtype=float),np.array([[0,1,2],[0,2,3]]),
                                    material=i,attributes={'TEXCOORD_0':np.array([[0,1],[1,1],[1,0],[0,0]],dtype=np.float32)}))
    validate_geometry(geometry);skeleton=chain_skeleton(2)
    return RigAsset(dict(skeleton=skeleton,limits=dict(DEFAULT_LIMITS)),geometry,generate_skin_weights(geometry,skeleton))


def linear(value):
    value=np.asarray(value,dtype=float)/255;return np.where(value<=.04045,value/12.92,((value+.055)/1.055)**2.4)


def encoded(value):return np.where(value<=.0031308,value*12.92,1.055*value**(1/2.4)-.055)*255


# A card facing +Z under the renderer's fixed light.
LIGHT=.30+.70*3/np.sqrt(14)


def lit(color):return encoded(linear(color[:3])*LIGHT)


class RigTextureRenderTests(unittest.TestCase):
    def render(self,rig,**options):return np.asarray(render_rig_preview(rig,width=128,height=128,**{'camera':'front','transparent':True,**options}))
    # The front view maps the card to about 100 pixels centered at (64, 63).
    def quadrants(self,image):return [image[y,x].astype(int) for y in (38,88) for x in (39,89)]
    def assertColor(self,pixel,expected,tolerance=1):np.testing.assert_allclose(pixel[:len(expected)],expected,atol=tolerance)

    def test_imported_masked_quad_has_cutouts_and_sampled_color(self):
        with tempfile.TemporaryDirectory() as parent:
            source=Path(parent)/'card.glb'
            export_geometry(card_rig((0,texture([RED,CLEAR],[CLEAR,BLUE]),dict(alphaMode='MASK'))).geometry,source,provenance={'fixture':True})
            rig=create_run(source,Path(parent)/'card',identifier='card');rig.manifest['skeleton']=chain_skeleton(2)
            rig.weights=generate_skin_weights(rig.geometry,rig.skeleton);image=self.render(rig)
        a,b,c,d=self.quadrants(image)
        self.assertColor(a,[*lit(RED),255]);self.assertColor(d,[*lit(BLUE),255]);self.assertEqual((b[3],c[3]),(0,0))
        self.assertEqual(set(np.unique(image[:,:,3])),{0,255})
        self.assertFalse(np.any(np.all(image[:,:,:3]>=230,axis=2)))
    def test_mask_uses_material_cutoff_and_reveals_the_card_behind(self):
        faint=(*RED[:3],100);front=lambda cutoff:(.2,texture([faint]),dict(alphaMode='MASK',alphaCutoff=cutoff))
        back=(0,texture([BLUE]),{})
        for cards in ((front(.5),back),(back,front(.5))):self.assertColor(self.render(card_rig(*cards))[63,64],[*lit(BLUE),255])
        self.assertColor(self.render(card_rig(front(.3),back))[63,64],[*lit(RED),255])
    def test_blend_composites_far_to_near_once_per_pixel_for_any_mesh_order(self):
        cards=[(0,texture([BLUE]),{}),(.1,texture([(*GREEN[:3],128)]),dict(alphaMode='BLEND')),(.2,texture([(*RED[:3],64)]),dict(alphaMode='BLEND'))]
        expected=linear(BLUE[:3])
        for color,alpha in ((GREEN,128/255),(RED,64/255)):expected=linear(color[:3])*alpha+expected*(1-alpha)
        for order in ((0,1,2),(2,1,0),(1,2,0)):
            image=self.render(card_rig(*(cards[i] for i in order)))
            # Covers the diagonal shared by both triangles of every card.
            self.assertColor(image[30:96,31:97].reshape(-1,4),np.broadcast_to([*encoded(expected*LIGHT),255],(66*66,4)),tolerance=2)
    def test_blend_orders_every_pixel_by_depth_not_by_triangle_or_mesh_center(self):
        # In this view the far card's center is nearer to the camera than the near card's center.
        near=(.1,texture([(*RED[:3],128)]),dict(alphaMode='BLEND'));far=(0,texture([(*BLUE[:3],128)]),dict(alphaMode='BLEND'))
        images=[]
        for cards,index in (((near,far),1),((far,near),0)):
            rig=card_rig(*cards);rig.geometry.meshes[index].positions[:,0]=[.4,1,1,.4]
            images.append(self.render(rig,camera='three-quarter'))
        np.testing.assert_array_equal(*images)
        self.assertGreater(np.count_nonzero(images[0][:,:,3]>150),500)
        overlap=images[0][images[0][:,:,3]>150].astype(int);self.assertTrue(np.all(overlap[:,0]>overlap[:,2]))
    def test_blend_keeps_surfaces_separated_by_a_tiny_gap(self):
        overlay=lambda color:(1e-5,texture([(*color[:3],128)]),dict(alphaMode='BLEND'))
        for mode in ('OPAQUE','BLEND'):
            rig=card_rig((0,texture([BLUE]),dict(alphaMode=mode)),overlay(RED))
            expected=linear(RED[:3])*128/255+linear(BLUE[:3])*127/255
            with self.subTest(mode=mode):self.assertColor(self.render(rig)[63,64],[*encoded(expected*LIGHT),255],tolerance=2)
    def test_blend_fragment_budget_fails_explicitly(self):
        rig=card_rig((0,texture([(*RED[:3],128)]),dict(alphaMode='BLEND')));rig.manifest['limits']['memory_bytes']=4096
        with self.assertRaises(RigError) as caught:self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
    def test_invisible_blend_triangles_store_no_fragments(self):
        collect=rig_render._blend_fragments;stored=[]
        def record(*args):stored.append(collect(*args));return stored[-1]
        with patch.object(rig_render,'_blend_fragments',record):
            image=self.render(card_rig((0,texture([CLEAR]),dict(alphaMode='BLEND'))))
            self.render(card_rig((0,texture([(*RED[:3],1)]),dict(alphaMode='BLEND'))))
        self.assertFalse(np.any(image));self.assertEqual(len(stored[0]),0);self.assertEqual(len(stored[1]),2)
    def test_blend_work_follows_fragments_not_pixels_times_deepest_overlap(self):
        class Counted(np.ndarray):
            visited=0
            def __array_ufunc__(self,ufunc,method,*inputs,**options):
                Counted.visited+=sum(i.size for i in inputs if isinstance(i,Counted))
                return getattr(ufunc,method)(*(np.asarray(i) if isinstance(i,Counted) else i for i in inputs),**options)
        # One pixel is 500 layers deep, one three, and 4,000 have a single layer.
        layers=np.ones(4002,dtype=np.int64);layers[7]=500;layers[2000]=3;start=np.cumsum(layers)-layers
        color=np.random.default_rng(5).random((layers.sum(),4)).astype(np.float32);before=np.full((len(layers),3),.25)
        linear_rgb=before.copy();total=np.ones(len(layers))
        rig_render._composite_layers(linear_rgb,total,color,start,layers.view(Counted))
        for pixel in (0,7,2000,4001):
            expected=before[pixel]
            for *rgb,alpha in color[start[pixel]:start[pixel]+layers[pixel]].astype(float):expected=np.array(rgb)*alpha+expected*(1-alpha)
            np.testing.assert_allclose(linear_rgb[pixel],expected,atol=1e-6)
        np.testing.assert_allclose(total,1);self.assertLess(Counted.visited,10*len(layers))
    def test_blend_keeps_straight_alpha_on_a_transparent_background(self):
        rig=card_rig((0,texture([(*RED[:3],128),CLEAR]),dict(alphaMode='BLEND')));a,b,_,_=self.quadrants(self.render(rig))
        self.assertColor(a,[*lit(RED),128]);self.assertEqual(b[3],0)
        self.assertTrue(np.all(self.render(rig,transparent=False)[:,:,3]==255))
    def test_opaque_texture_ignores_alpha_and_applies_the_base_color_factor(self):
        rig=card_rig((0,texture([(*WHITE[:3],0)]),dict(pbrMetallicRoughness=dict(baseColorFactor=[.5,.25,1,.5]))))
        self.assertColor(self.render(rig)[63,64],[*encoded(np.array([.5,.25,1])*LIGHT),255])
    def test_sampler_wrap_and_filter_modes(self):
        rows=[RED,BLUE];uv=np.array([[1,1],[3,1],[3,0],[1,0]],dtype=np.float32)
        for wrap,expected in ((33071,(BLUE,BLUE,BLUE,BLUE)),(10497,(RED,BLUE,RED,BLUE)),(33648,(BLUE,RED,RED,BLUE))):
            rig=card_rig((0,texture(rows),{}),sampler=dict(magFilter=9728,wrapS=wrap,wrapT=wrap));rig.geometry.meshes[0].attributes['TEXCOORD_0']=uv
            image=self.render(rig)
            for x,color in zip((26,51,76,101),expected):
                with self.subTest(wrap=wrap,x=x):self.assertColor(image[63,x],lit(color))
        rig=card_rig((0,texture(rows),{}),sampler=dict(wrapS=33071));middle=self.render(rig)[63,64]
        self.assertColor(middle,encoded((linear(RED[:3])+linear(BLUE[:3]))/2*LIGHT),tolerance=3)
    def test_minification_filter_is_used_when_the_texture_shrinks(self):
        rng=np.random.default_rng(3);pixels=np.where(rng.random((512,512,1))<.5,RED,BLUE).astype(np.uint8)
        distinct=lambda sampler:len(np.unique(self.render(card_rig((0,png(pixels),{}),sampler=sampler))[20:100,20:100].reshape(-1,4),axis=0))
        self.assertEqual(distinct(dict(minFilter=9728,magFilter=9729)),2);self.assertEqual(distinct(dict(minFilter=9984,magFilter=9729)),2)
        self.assertGreater(distinct(dict(minFilter=9729,magFilter=9728)),50)
    def test_texture_transform_matches_the_published_quadrant_example(self):
        # KHR_texture_transform's example: only the lower-left quadrant, rotated clockwise by 90 degrees.
        transform=dict(offset=[0,1],rotation=np.pi/2,scale=[.5,.5])
        rows=[[WHITE]*4]*2+[[RED,GREEN,WHITE,WHITE],[BLUE,(90,90,90,255),WHITE,WHITE]]
        rig=card_rig((0,texture(*rows),dict(pbrMetallicRoughness=dict(baseColorTexture=dict(extensions=dict(KHR_texture_transform=transform))))))
        for pixel,color in zip(self.quadrants(self.render(rig)),(BLUE,RED,(90,90,90),GREEN)):self.assertColor(pixel,lit(color))
    def test_second_texture_coordinate_set_is_selected(self):
        rig=card_rig((0,texture([RED,BLUE]),{}));mesh=rig.geometry.meshes[0];mesh.attributes['TEXCOORD_1']=mesh.attributes['TEXCOORD_0'][:,::-1]*[0,1]+[.75,0]
        rig.geometry.materials[0]['pbrMetallicRoughness']['baseColorTexture']['texCoord']=1
        for pixel in self.quadrants(self.render(rig)):self.assertColor(pixel,lit(BLUE))
    def test_sixteen_bit_grayscale_is_scaled(self):
        rig=card_rig((0,png(np.full((2,2),0x8000,dtype=np.uint16)),{}));self.assertColor(self.render(rig)[63,64],lit((128,128,128)))
    def test_texture_budget_fails_before_decoding(self):
        rig=card_rig((0,texture([RED,BLUE]),{}));rig.manifest['limits']['memory_bytes']=60
        with self.assertRaises(RigError) as caught:self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
    def test_shading_metadata_names_what_ran(self):
        with tempfile.TemporaryDirectory() as parent:
            rig=fixture(parent);sheet=Path(parent)/'sheet.png'
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-only')
            geometry=rig.geometry;geometry.images=[TextureImage('red','image/png',texture([RED]))];geometry.textures=[dict(source=0)]
            geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0))))
            # An unassigned textured material is never sampled.
            self.assertEqual(texture_shading(geometry),'base-color-only')
            mesh=geometry.meshes[0];mesh.material=len(geometry.materials)-1;mesh.attributes['TEXCOORD_0']=np.zeros((len(mesh.positions),2))
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-texture')
            frames=render_frame_sequence(rig,Path(parent)/'frames',clip='bend',fps=2,width=64,height=64)
            pixels=np.asarray(Image.open(Path(parent)/'frames'/frames['frames'][0]['path']));visible=pixels[pixels[:,:,3]>0]
            self.assertTrue(np.all(visible[:,0]>visible[:,2]+20))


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
    def test_frame_memory_budget_fails_before_allocation(self):
        self.rig.manifest['limits']['memory_bytes']=4096
        with self.assertRaises(RigError):render_frame_sequence(self.rig,Path(self.temp.name)/'big',clip='bend',fps=60,width=2048,height=2048)
