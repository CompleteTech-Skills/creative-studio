from copy import deepcopy
import io
import json
from pathlib import Path
import struct
import tempfile
import weakref
import zlib
import tracemalloc
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
from rig_test_helpers import fixture
from test_rig_math import chain_skeleton
from continuity_capabilities import Admission,Policy
from continuity_capability_owners import RigOwner,pointer
from continuity_contracts import VERSION
from rig_animation import clip_from_poses
from rig_contracts import DEFAULT_LIMITS
from rig_gltf import export_geometry
from rig_jobs import create_run,save_rig
from rig_models import Geometry,Mesh,RigAsset,TextureImage,load_rig,validate_geometry
import rig_render
from rig_render import render_rig_preview,render_frame_sequence,render_pose_sheet
from rig_errors import RigError,sha256
from rig_skeleton import neutral_pose
from rig_skinning import generate_skin_weights
from scene3d_import import _preview

RED,BLUE,GREEN,WHITE=(200,30,20,255),(20,60,220,255),(30,180,40,255),(255,255,255,255)
CLEAR=(255,255,255,0)
NEAREST=dict(magFilter=9728,wrapS=33071,wrapT=33071)


def png(rows):
    stream=io.BytesIO();Image.fromarray(np.asarray(rows)).save(stream,format='PNG');return stream.getvalue()


def texture(*rows):return png(np.array(rows,dtype=np.uint8))


def png_chunk(kind,data):
    return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))


def png16(color,rows,interlace=0,key=None):
    """Two pixels on one row. Use Sub filtering or two Adam7 passes."""
    header=struct.pack('>IIBBBBB',2,1,16,color,0,0,interlace)
    a,b=np.asarray(rows,dtype='>u2').view(np.uint8)
    raw=b'\0'+a.tobytes()+b'\0'+b.tobytes() if interlace else b'\1'+a.tobytes()+(b-a).tobytes()
    transparency=png_chunk(b'tRNS',struct.pack('>HHH',*key)) if key else b''
    return (b'\x89PNG\r\n\x1a\n'+png_chunk(b'IHDR',header)+transparency+
            png_chunk(b'IDAT',zlib.compress(raw))+png_chunk(b'IEND',b''))


def card_rig(*cards,sampler=NEAREST):
    """Build facing two-meter cards from (z, encoded image or None, material) tuples."""
    geometry=Geometry([],samplers=[sampler])
    for i,(z,image,material) in enumerate(cards):
        material=deepcopy(material)
        if image is not None:
            material.setdefault('pbrMetallicRoughness',{}).setdefault('baseColorTexture',{})['index']=len(geometry.textures)
            mime='image/jpeg' if image.startswith(b'\xff\xd8') else 'image/png'
            geometry.textures.append(dict(source=len(geometry.images),sampler=0))
            geometry.images.append(TextureImage(f'image-{i}',mime,image))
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

    def test_nearest_mask_keeps_constant_uv_on_texel_boundary(self):
        for axis,image in enumerate((texture([CLEAR,RED]),texture([CLEAR],[RED]))):
            with self.subTest(axis=axis):
                rig=card_rig((0,image,dict(alphaMode='MASK')))
                rig.geometry.meshes[0].attributes['TEXCOORD_0'][:]=.5
                self.assertTrue(np.all(self.render(rig)[13:113,14:114,3]==255))

    def test_constant_uv_avoids_round_trip_through_triangle_area(self):
        # The projected area at 77px rounds (3 * area) / area below 3.
        rig=card_rig((0,texture([CLEAR]*3+[RED]*3),dict(alphaMode='MASK')))
        rig.geometry.meshes[0].attributes['TEXCOORD_0'][:,0]=.5
        image=render_rig_preview(rig,width=77,height=77,camera='front',transparent=True)
        self.assertTrue(np.all(np.asarray(image)[10:66,10:66,3]==255))

    def test_nearest_mask_boundary_is_straight_for_every_cyclic_order(self):
        for axis,image in enumerate((texture([CLEAR,RED,RED,RED]),texture([CLEAR],[RED],[RED],[RED]))):
            rig=card_rig((0,image,dict(alphaMode='MASK')))
            mesh=rig.geometry.meshes[0]
            for shift in range(3):
                with self.subTest(axis=axis,shift=shift):
                    mesh.triangles=np.roll(mesh.triangles,1,axis=1)
                    alpha=np.asarray(render_rig_preview(rig,width=100,height=100,camera='front',
                                                        transparent=True))[10:88,11:89,3]
                    # 19.5 pixels into the 78-pixel card is exactly one quarter.
                    lines=alpha.T if axis==0 else alpha
                    self.assertTrue(np.all(lines[:19]==0))
                    self.assertTrue(np.all(lines[19:]==255))

    def test_nearest_mask_on_nonbinary_texel_boundary(self):
        # The center of column 56 is 45.5 pixels into a 78-pixel card.
        # Its exact texel coordinate is 45.5 * 12 / 78 = 7.
        for axis in (0,1):
            row=[CLEAR]*7+[RED]*5
            image=texture(row) if axis==0 else texture(*[[pixel] for pixel in row])
            rig=card_rig((0,image,dict(alphaMode='MASK')))
            with self.subTest(axis=axis):
                alpha=np.asarray(render_rig_preview(rig,width=100,height=100,camera='front',
                                                    transparent=True))[10:88,11:89,3]
                lines=alpha.T if axis==0 else alpha
                self.assertTrue(np.all(lines[:45]==0))
                self.assertTrue(np.all(lines[45:]==255))

    def test_nearest_mask_resolves_split_strip_boundary_without_snapping_below(self):
        # Split the square horizontally at world Y = -0.25. At 95x95 column 47
        # lands on U = 0.5, where the two strip heights round differently.
        positions=np.array([[-1.,-1.,0.],[1.,-1.,0.],[-1.,-.25,0.],[1.,-.25,0.],[-1.,1.,0.],[1.,1.,0.]])
        triangles=np.array([[0,1,3],[0,3,2],[2,3,5],[2,5,4]])
        uv=np.array([[0.,1.],[1.,1.],[0.,.625],[1.,.625],[0.,0.],[1.,0.]],dtype=np.float64)
        rig=card_rig((0,texture([CLEAR,RED]),dict(alphaMode='MASK')))
        mesh=rig.geometry.meshes[0]
        mesh.positions=positions;mesh.triangles=triangles;mesh.attributes['TEXCOORD_0']=uv.copy()
        rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
        for shift in range(3):
            with self.subTest(case='exact-boundary',shift=shift):
                alpha=np.asarray(render_rig_preview(rig,width=95,height=95,camera='front',transparent=True))[:,:,3]
                rows=np.flatnonzero(alpha[:,48]==255)
                self.assertGreater(len(rows),70)
                self.assertTrue(np.all(alpha[rows,46]==0))
                self.assertTrue(np.all(alpha[rows,47]==255))
                mesh.triangles=np.roll(mesh.triangles,1,axis=1)
        with self.subTest(case='genuinely-below-varying'):
            mesh.attributes['TEXCOORD_0']=uv-[1e-12,0.]
            alpha=np.asarray(render_rig_preview(rig,width=95,height=95,camera='front',transparent=True))[:,:,3]
            rows=np.flatnonzero(alpha[:,48]==255)
            self.assertTrue(np.all(alpha[rows,47]==0))
        with self.subTest(case='genuinely-below-constant'):
            mesh.attributes['TEXCOORD_0']=np.full_like(uv,np.nextafter(.5,0.))
            alpha=np.asarray(render_rig_preview(rig,width=95,height=95,camera='front',transparent=True))[:,:,3]
            self.assertFalse(np.any(alpha))
        with self.subTest(case='vertical-split-v-boundary'):
            # Split vertically at world X = -0.25 at height 150, where row 73's
            # center (73.5 = 150 * 0.49) lands on V = 0.5.
            v_rig=card_rig((0,texture([CLEAR],[RED]),dict(alphaMode='MASK')))
            v_mesh=v_rig.geometry.meshes[0]
            v_mesh.positions=np.array([[-1.,-1.,0.],[-.25,-1.,0.],[1.,-1.,0.],[-1.,1.,0.],[-.25,1.,0.],[1.,1.,0.]])
            v_mesh.triangles=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4]])
            v_mesh.attributes['TEXCOORD_0']=np.array([[0.,1.],[.375,1.],[1.,1.],[0.,0.],[.375,0.],[1.,0.]])
            v_rig.weights=generate_skin_weights(v_rig.geometry,v_rig.skeleton)
            alpha=np.asarray(render_rig_preview(v_rig,width=150,height=150,camera='front',transparent=True))[:,:,3]
            cols=np.flatnonzero(alpha[74]==255)
            self.assertGreater(len(cols),110)
            self.assertTrue(np.all(alpha[72,cols]==0))
            self.assertTrue(np.all(alpha[73,cols]==255))
            v_mesh.attributes['TEXCOORD_0']=v_mesh.attributes['TEXCOORD_0']-[0.,1e-12]
            alpha=np.asarray(render_rig_preview(v_rig,width=150,height=150,camera='front',transparent=True))[:,:,3]
            self.assertTrue(np.all(alpha[73,cols]==0))

    def test_mask_varying_vertex_alpha_at_cutoff_near_clear_edge(self):
        for reverse in (False,True):
            alpha=np.array([0.,1.,1.,0.])
            if reverse:alpha=1-alpha
            for cutoff,expected in ((1/156,255),(1/156+1e-12,0)):
                rig=card_rig((0,texture([RED]),dict(alphaMode='MASK',alphaCutoff=cutoff)))
                mesh=rig.geometry.meshes[0]
                mesh.attributes['COLOR_0']=np.column_stack([np.ones((4,3)),alpha])
                for shift in range(3):
                    mesh.triangles=np.roll(mesh.triangles,1,axis=1)
                    with self.subTest(reverse=reverse,cutoff=cutoff,shift=shift):
                        out=render_rig_preview(rig,width=100,height=100,camera='front',transparent=True)
                        self.assertTrue(np.all(np.asarray(out)[10:88,88 if reverse else 11,3]==expected))

    def test_mask_bilinear_ramp_at_cutoff(self):
        # At 48.5 pixels into the card, the red texel has weight 1/78.
        for cutoff,expected in ((1/78,255),(1/78+1e-12,0)):
            rig=card_rig((0,texture([CLEAR,RED,CLEAR,CLEAR]),dict(alphaMode='MASK',alphaCutoff=cutoff)),
                         sampler=dict(magFilter=9729))
            with self.subTest(cutoff=cutoff):
                out=render_rig_preview(rig,width=100,height=100,camera='front',transparent=True)
                self.assertTrue(np.all(np.asarray(out)[10:88,59,3]==expected))

    def test_mask_bilinear_quarter_weight_matches_cutoff_across_both_triangles(self):
        # The center of column 25 is 18.46 pixels into the 49.92-pixel
        # card, so its texel coordinate is 17.75 and texel 18 has weight .25.
        for dimensions in (1,2):
            size=(1,48) if dimensions==1 else (48,48)
            pixels=np.full((*size,4),CLEAR,dtype=np.uint8)
            pixels[0 if dimensions==1 else 18,18]=RED
            tie=.25**dimensions
            for cutoff,expected in ((tie,255),(tie+1e-12,0)):
                with self.subTest(dimensions=dimensions,cutoff=cutoff):
                    rig=card_rig((0,png(pixels),dict(alphaMode='MASK',alphaCutoff=cutoff)),
                                 sampler=dict(minFilter=9729,magFilter=9729))
                    if dimensions==2:
                        uv=rig.geometry.meshes[0].attributes['TEXCOORD_0']
                        uv[:,1]=uv[:,0]
                    alpha=np.asarray(render_rig_preview(rig,width=64,height=64,camera='front',
                                                        transparent=True))[:,:,3]
                    rows=np.flatnonzero(alpha[:,26]==255)
                    self.assertGreater(len(rows),45)
                    np.testing.assert_array_equal(alpha[rows,25],expected)

    def test_bilinear_mask_preserves_exact_halfway_weight_at_integral_texel_coordinate(self):
        # Center column of a front-facing card at odd sizes lands at exact texel coordinate 16.
        for size in (65,69,95,129):
            mid=size//2
            for reverse in (False,True):
                row=([RED]*16+[CLEAR]*16) if reverse else ([CLEAR]*16+[RED]*16)
                image=texture(row)
                opaque_col=mid-1 if reverse else mid+1
                for cutoff,expected in ((.5,255),(.5+1e-12,0)):
                    with self.subTest(axis='u',size=size,reverse=reverse,cutoff=cutoff):
                        rig=card_rig((0,image,dict(alphaMode='MASK',alphaCutoff=cutoff)),
                                     sampler=dict(magFilter=9729,wrapS=33071,wrapT=33071))
                        alpha=np.asarray(render_rig_preview(rig,width=size,height=size,camera='front',transparent=True))[:,:,3]
                        rows=np.flatnonzero(alpha[:,opaque_col]==255)
                        self.assertGreater(len(rows),size*7//10)
                        self.assertTrue(np.all(alpha[rows,mid]==expected))
        # Genuine varying UV offsets away from the tie must not be snapped to 0.5.
        for size,reverse,shift in ((69,True,1e-12),(95,False,-1e-12)):
            mid=size//2
            row=([RED]*16+[CLEAR]*16) if reverse else ([CLEAR]*16+[RED]*16)
            opaque_col=mid-1 if reverse else mid+1
            with self.subTest(case='genuine-offset',size=size,reverse=reverse):
                rig=card_rig((0,texture(row),dict(alphaMode='MASK',alphaCutoff=.5)),
                             sampler=dict(magFilter=9729,wrapS=33071,wrapT=33071))
                mesh=rig.geometry.meshes[0]
                mesh.attributes['TEXCOORD_0']=mesh.attributes['TEXCOORD_0'].astype(np.float64)+[shift,0.]
                alpha=np.asarray(render_rig_preview(rig,width=size,height=size,camera='front',transparent=True))[:,:,3]
                rows=np.flatnonzero(alpha[:,opaque_col]==255)
                self.assertGreater(len(rows),size*7//10)
                self.assertTrue(np.all(alpha[rows,mid]==0))
        # Constant U coordinates remain exact and are not snapped across the tie.
        for reverse,u_value,expected in ((False,.5,255),(True,.5,255),
                                         (False,np.nextafter(.5,0.),0),(True,np.nextafter(.5,1.),0)):
            row=([RED]*16+[CLEAR]*16) if reverse else ([CLEAR]*16+[RED]*16)
            with self.subTest(case='constant-uv',reverse=reverse,u=u_value):
                rig=card_rig((0,texture(row),dict(alphaMode='MASK',alphaCutoff=.5)),
                             sampler=dict(magFilter=9729,wrapS=33071,wrapT=33071))
                mesh=rig.geometry.meshes[0]
                mesh.attributes['TEXCOORD_0']=np.full((4,2),u_value,dtype=np.float64)
                alpha=np.asarray(render_rig_preview(rig,width=69,height=69,camera='front',transparent=True))[:,:,3]
                if expected:self.assertTrue(np.all(alpha[10:58,10:58]==255))
                else:self.assertFalse(np.any(alpha))
        # Row 73 of a 150x150 front-facing card (center 73.5 = 150 * 0.49) lands at V = 0.5 (texel 16).
        for reverse in (False,True):
            column=[[RED]]*16+[[CLEAR]]*16 if reverse else [[CLEAR]]*16+[[RED]]*16
            image=texture(*column)
            opaque_row=72 if reverse else 74
            for cutoff,expected in ((.5,255),(.5+1e-12,0)):
                with self.subTest(axis='v',reverse=reverse,cutoff=cutoff):
                    rig=card_rig((0,image,dict(alphaMode='MASK',alphaCutoff=cutoff)),
                                 sampler=dict(magFilter=9729,wrapS=33071,wrapT=33071))
                    alpha=np.asarray(render_rig_preview(rig,width=150,height=150,camera='front',transparent=True))[:,:,3]
                    cols=np.flatnonzero(alpha[opaque_row]==255)
                    self.assertGreater(len(cols),110)
                    self.assertTrue(np.all(alpha[73,cols]==expected))

    def test_bilinear_mask_at_texel_center_preserves_stripe_and_real_offsets(self):
        # Column 32 on a 50.7-pixel card maps to the center of texel 20.
        stripe=[CLEAR]*20+[RED]+[CLEAR]*20
        for axis,data in enumerate((texture(stripe),texture(*[[pixel] for pixel in stripe]))):
            rig=card_rig((0,data,dict(alphaMode='MASK',alphaCutoff=1)),sampler=dict(magFilter=9729))
            mesh=rig.geometry.meshes[0]
            uv=mesh.attributes['TEXCOORD_0'].astype(float)
            # Use the same projected horizontal ramp for U and V.
            uv[:,axis]=uv[:,0]
            for constant in (False,True):
                for offset in (0.,-1e-12,1e-12):
                    with self.subTest(axis=axis,constant=constant,offset=offset):
                        coords=uv.copy()
                        # A constant channel has zero interpolation error. Even
                        # a single representable step off center must survive.
                        coords[:,axis]=np.nextafter(.5,.5+offset) if constant else uv[:,axis]+offset
                        mesh.attributes['TEXCOORD_0']=coords
                        image=render_rig_preview(rig,width=65,height=65,camera='front',transparent=True)
                        alpha=np.asarray(image)[7:57,31:34,3]
                        expected=[255,255,255] if constant else [0,255,0]
                        np.testing.assert_array_equal(alpha,np.broadcast_to(expected if offset==0 else 0,alpha.shape))

    def test_mask_combines_texel_and_material_alpha_at_cutoff(self):
        pbr=dict(baseColorFactor=[1,1,1,.75])
        for cutoff,expected in ((.45,255),(.450000000000001,0)):
            with self.subTest(cutoff=cutoff):
                material=dict(alphaMode='MASK',alphaCutoff=cutoff,pbrMetallicRoughness=pbr)
                rig=card_rig((0,texture([(*RED[:3],153)]),material))
                self.assertTrue(np.all(self.render(rig)[13:113,14:114,3]==expected))

    def test_mask_at_product_of_three_alpha_factors(self):
        for cutoff,expected in ((.198,255),(.198000000000001,0)):
            with self.subTest(cutoff=cutoff):
                material=dict(alphaMode='MASK',alphaCutoff=cutoff,
                              pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,.85]))
                rig=card_rig((0,texture([(*RED[:3],81)]),material))
                rig.geometry.meshes[0].attributes['COLOR_0']=np.tile([1.,1.,1.,187/255],(4,1))
                self.assertTrue(np.all(self.render(rig)[13:113,14:114,3]==expected))

    def test_mask_preserves_sixteen_bit_alpha_and_transparency_key(self):
        white=(65535,)*3
        for interlace in (0,1):
            for color,values,key in ((6,[(*white,65534),(*white,65535)],None),
                                     (4,[(65535,65534),(65535,65535)],None),
                                     (2,[(65534,65535,65535),white],(65534,65535,65535))):
                with self.subTest(color=color,interlace=interlace):
                    front=(.2,png16(color,values,interlace,key),dict(alphaMode='MASK',alphaCutoff=1))
                    image=self.render(card_rig(front,(0,texture([BLUE]),{})))
                    self.assertColor(image[63,39],lit(BLUE))
                    self.assertColor(image[63,89],lit(WHITE))

    def test_bilinear_mask_filters_sixteen_bit_alpha_before_cutoff(self):
        image=png16(6,[(65535,0,0,65534),(65535,0,0,65535)])
        rig=card_rig((0,image,dict(alphaMode='MASK',alphaCutoff=65534.5/65535)),sampler=dict(magFilter=9729))
        np.testing.assert_array_equal(self.render(rig)[63,63:65,3],[0,255])

    def test_mask_rounding_preserves_coverage_limits(self):
        for texel,cutoff in ((CLEAR,5e-324),(RED,1.0000000000000002)):
            with self.subTest(cutoff=cutoff):
                rig=card_rig((0,texture([texel]),dict(alphaMode='MASK',alphaCutoff=cutoff)))
                self.assertFalse(np.any(self.render(rig)[:,:,3]))

    def test_mask_keeps_bilinear_alpha_equal_to_cutoff(self):
        material=dict(alphaMode='MASK',alphaCutoff=200/255)
        for image in (texture([(*RED[:3],200)]),
                      texture([(*RED[:3],200),(*BLUE[:3],200)],[(*GREEN[:3],200),(*WHITE[:3],200)])):
            with self.subTest(image_bytes=len(image)):
                rig=card_rig((0,image,material),sampler=dict(magFilter=9729))
                self.assertTrue(np.all(self.render(rig)[30:96,31:97,3]==255))

    def test_mask_keeps_constant_vertex_alpha_equal_to_cutoff(self):
        rig=card_rig((0,texture([RED]),dict(alphaMode='MASK',alphaCutoff=.75)))
        rig.geometry.meshes[0].attributes['COLOR_0']=np.tile([1.,1.,1.,.75],(4,1))
        self.assertTrue(np.all(self.render(rig)[30:96,31:97,3]==255))

    def test_zero_vertex_alpha_reveals_the_card_behind(self):
        for mode in ('MASK','BLEND'):
            for front_index in (0,1):
                with self.subTest(mode=mode,front_index=front_index):
                    cards=[(0,texture([BLUE]),{})]
                    cards.insert(front_index,(.2,texture([WHITE]),dict(alphaMode=mode)))
                    rig=card_rig(*cards)
                    rig.geometry.meshes[front_index].attributes['COLOR_0']=np.tile([1.,1.,1.,0.],(4,1))
                    self.assertColor(self.render(rig)[63,64],[*lit(BLUE),255])

    def test_vertex_rgba_interpolates_in_linear_light_and_multiplies_texture_and_factor(self):
        texel=(*GREEN[:3],200)
        factor=np.array([.5,1.,.75,.75])
        left=np.array([1.,.25,0.,0.]);right=np.array([0.,.75,.5,1.])
        for mode in ('OPAQUE','MASK','BLEND'):
            with self.subTest(mode=mode):
                material=dict(alphaMode=mode,alphaCutoff=.35,pbrMetallicRoughness=dict(baseColorFactor=factor.tolist()))
                rig=card_rig((0,texture([texel]),material))
                rig.geometry.meshes[0].attributes['COLOR_0']=np.array([left,right,right,left],dtype=np.float32)
                image=self.render(rig)
                for x in (39,89):
                    u=.5+(x+.5-64)/(128*.78)
                    color=(1-u)*left+u*right
                    rgb=encoded(linear(texel[:3])*factor[:3]*color[:3]*LIGHT)
                    alpha=texel[3]*factor[3]*color[3]
                    if mode=='MASK' and alpha<255*.35:self.assertColor(image[63,x],[0,0,0,0],tolerance=0)
                    else:self.assertColor(image[63,x],[*rgb,alpha if mode=='BLEND' else 255])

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
    def test_blend_depth_matches_opaque_depth_away_from_view_origin(self):
        bounds=[[-1,-1,0],[1,1,200]]
        back=(0.0000005,texture([(*RED[:3],128)]),dict(alphaMode='BLEND'))
        front=(0.000001,texture([BLUE]),{})
        self.assertColor(self.render(card_rig(back,front),bounds=bounds)[63,64],[*lit(BLUE),255])
        self.assertColor(self.render(card_rig(front,(0.0000015,*back[1:])),bounds=bounds)[63,64],
                         [*encoded((linear(RED[:3])*128+linear(BLUE[:3])*127)/255*LIGHT),255])

    def test_blend_distinguishes_adjacent_constant_depths(self):
        bounds=[[-1,-1,-2],[1,1,2]]
        for base in (None,texture([BLUE])):
            with self.subTest(textured_base=base is not None):
                front=(float(np.nextafter(1.,2.)),texture([RED]),dict(alphaMode='BLEND'))
                rig=card_rig((1.,base,{}),front)
                image=self.render(rig,bounds=bounds)
                self.assertTrue(np.all(image[14:112,15:113,2]<50))
                self.assertTrue(np.all(image[14:112,15:113,0]>150))

    def test_blend_alpha_that_underflows_in_storage_leaves_no_color(self):
        faint=(0,texture([BLUE]),dict(alphaMode='BLEND',pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1e-50])))
        near=(.1,texture([(*RED[:3],128)]),dict(alphaMode='BLEND'))
        with np.errstate(invalid='raise',divide='raise'):
            self.assertFalse(np.any(self.render(card_rig(faint))))
            np.testing.assert_array_equal(self.render(card_rig(faint,near)),self.render(card_rig(near)))

    def test_blend_fragment_budget_fails_explicitly(self):
        image=texture([(*RED[:3],128)])
        rig=card_rig(*[(i*.01,image,dict(alphaMode='BLEND')) for i in range(16)])
        rig.manifest['limits']['memory_bytes']=10*1024**2
        with self.assertRaisesRegex(RigError,'Overlapping transparent surfaces') as caught:self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')

    def test_blend_raster_workspace_counts_cached_textures_and_retained_fragments(self):
        image=png(np.tile(np.array([*RED[:3],128],dtype=np.uint8),(256,256,1)))
        rig=card_rig((0,image,dict(alphaMode='BLEND')))
        # The first triangle fits alongside the live buffers and decoded texture.
        # Its retained fragments leave too little room to shade the next triangle.
        rig.manifest['limits']['memory_bytes']=4_050_000+128*128*12+4*144+256*256*4
        with patch.object(rig_render,'_shade_textured',wraps=rig_render._shade_textured) as shade:
            with self.assertRaisesRegex(RigError,'Triangle rasterization') as caught:
                self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
        shade.assert_called_once()

    def test_blend_workspace_is_admitted_after_fragment_collection(self):
        red=texture([(*RED[:3],128)])
        rig=card_rig((0,red,dict(alphaMode='BLEND')),(.1,red,dict(alphaMode='BLEND')))
        # Tessellate the broad card so that its triangle workspace fits at 64 MiB.
        broad=rig.geometry.meshes[0]
        broad.positions=np.array([(x,y,0.) for y in np.linspace(-1,1,9) for x in (-1.,1.)])
        broad.triangles=np.array([(a,b,c) for i in range(0,16,2) for a,b,c in ((i,i+1,i+3),(i,i+3,i+2))])
        broad.attributes['TEXCOORD_0']=(broad.positions[:,:2]*[1,-1]+1)/2
        rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
        rig.geometry.meshes[1].positions[:,:2]*=.1
        options=dict(width=832,height=832,camera='front',transparent=True)
        rig.manifest['limits']['memory_bytes']=64*1024**2
        collect=rig_render._blend_fragments
        completed=[]
        def record_collection(*args):
            result=collect(*args)
            completed.append(True)
            return result
        with patch.object(rig_render,'_blend_fragments',record_collection), \
                patch.object(rig_render,'_composite_layers',wraps=rig_render._composite_layers) as composite:
            with self.assertRaises(RigError) as caught:
                render_rig_preview(rig,**options)
            self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
            # The triangles fit the collection limit. The pixel workspace does not.
            self.assertEqual(completed,[True])
            composite.assert_not_called()
        rig.manifest['limits']['memory_bytes']=256*1024**2
        self.assertColor(np.asarray(render_rig_preview(rig,**options))[407,416],[*lit(RED),192])

    def test_invisible_blend_triangles_store_no_fragments(self):
        collect=rig_render._blend_fragments;stored=[]
        def record(*args):
            result=collect(*args)
            stored.append(result[0])
            return result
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
    def test_packed_grayscale_transparency_reveals_background(self):
        for depth,key in ((1,1),(2,3),(4,9)):
            header=struct.pack('>IIBBBBB',2,1,depth,0,0,0,0)
            # One unfiltered row with black and the keyed gray, packed high bits first.
            raw=bytes([0,key << (8-2*depth)])
            image=(b'\x89PNG\r\n\x1a\n'+png_chunk(b'IHDR',header)+
                   png_chunk(b'tRNS',struct.pack('>H',key))+
                   png_chunk(b'IDAT',zlib.compress(raw))+png_chunk(b'IEND',b''))
            for mode in ('MASK','BLEND'):
                with self.subTest(depth=depth,mode=mode):
                    front=(.2,image,dict(alphaMode=mode))
                    pixels=self.render(card_rig(front,(0,texture([BLUE]),{})))
                    self.assertColor(pixels[63,39],[0,0,0,255])
                    self.assertColor(pixels[63,89],[*lit(BLUE),255])

    def test_sixteen_bit_grayscale_is_scaled(self):
        rig=card_rig((0,png(np.full((2,2),0x8000,dtype=np.uint16)),{}));self.assertColor(self.render(rig)[63,64],lit((128,128,128)))
    def test_sixteen_bit_grayscale_conversion_stays_within_admitted_workspace(self):
        gray=np.full((1024,1024),0x8012,dtype=np.uint16)
        gray[0,1]=0x8013
        stream=io.BytesIO()
        Image.fromarray(gray).save(stream,format='PNG',transparency=0x8012)
        rig=card_rig((0,stream.getvalue(),{}))
        rig.manifest['limits']['memory_bytes']=32*gray.size
        tracemalloc.start()
        try:
            surfaces=rig_render._load_surfaces(rig)
            _,peak=tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # NumPy allocations and Pillow's byte export fit even with 4 bytes/pixel
        # reserved separately for Pillow's native raster.
        self.assertLess(peak,12*gray.size)
        np.testing.assert_array_equal(surfaces[0].pixels[0,:2],[[128,128,128,0],[128,128,128,255]])

    def test_sixteen_bit_workspace_and_frame_cache_are_admitted_before_decode(self):
        image=png16(6,[(0,0,0,65534),(0,0,0,65535)])
        rig=card_rig((0,image,{}))
        rig.clips={'walk':{'duration':1.}}
        with tempfile.TemporaryDirectory() as root,patch.object(Image,'open') as decode:
            rig.manifest['limits']['memory_bytes']=2*2*32
            with self.assertRaises(RigError) as caught:rig_render._load_surfaces(rig)
            self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
            rig.manifest['limits']['memory_bytes']=64**2*12+4*rig_render._PREVIEW_BYTES_PER_VERTEX+2*8-1
            output=Path(root)/'frames'
            with self.assertRaises(RigError) as caught:
                render_frame_sequence(rig,output,clip='walk',fps=1,width=64,height=64)
            self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
            self.assertFalse(output.exists())
            decode.assert_not_called()

    def test_png_preview_skips_compressed_metadata_within_caller_budget(self):
        # Each set of small chunks would retain 12 MiB of text in Pillow.
        compressed=zlib.compress(b'a'*(512*1024))
        stream=io.BytesIO()
        palette=Image.new('P',(2,1))
        palette.putpalette([*RED[:3],*BLUE[:3]])
        palette.putpixel((1,0),1)
        palette.save(stream,format='PNG',transparency=0)
        original=stream.getvalue()
        limit=8*1024**2
        for kind,header,split in ((b'zTXt',b'\0\0',33),(b'iTXt',b'\0\1\0\0\0',-12)):
            with self.subTest(kind=kind):
                metadata=b''.join(png_chunk(kind,str(i).encode()+header+compressed) for i in range(24))
                data=original[:split]+metadata+original[split:]
                rig=card_rig((0,data,dict(alphaMode='MASK')))
                tracemalloc.start()
                try:
                    image=self.render(rig,memory_bytes=limit)
                    _,peak=tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                self.assertLess(peak,limit)
                self.assertEqual(rig.geometry.images[0].data,data)
                self.assertEqual(image[63,39,3],0)
                self.assertColor(image[63,89],[*lit(BLUE),255])

    def test_jpeg_preview_admits_metadata_before_opening(self):
        stream=io.BytesIO()
        Image.new('RGB',(8,8),RED[:3]).save(stream,format='JPEG')
        original=stream.getvalue()
        small=original[:2]+b'\xff\xfe\0\x06note'+original[2:]
        baseline=self.render(card_rig((0,original,{})),memory_bytes=8*1024**2)
        np.testing.assert_array_equal(self.render(card_rig((0,small,{})),memory_bytes=8*1024**2),baseline)
        self.assertEqual(baseline[63,64,3],255)

        # Large payloads can appear on either side of the frame header,
        # and empty comments still add an object to Pillow's applist.
        for name,marker,offset,payload_size,segments,size,limit,retained in (
                ('large comments',b'\xff\xfe',2,60*1024,192,128,8192,0),
                ('APP after SOF',b'\xff\xe3',original.index(b'\xff\xda'),60*1024,192,128,8192,0),
                ('empty comments',b'\xff\xfe',2,0,3000,64,1280,0),
                ('retained frame',b'\xff\xfe',2,60*1024,9,64,8192,6144)):
            with self.subTest(case=name):
                segment=marker+struct.pack('>H',payload_size+2)+b'x'*payload_size
                data=original[:offset]+segment*segments+original[offset:]
                rig=card_rig((0,data,{}))
                with patch.object(Image,'open',wraps=Image.open) as opener:
                    with self.assertRaises(RigError) as caught:
                        render_rig_preview(rig,width=size,height=size,camera='front',transparent=True,
                                           memory_bytes=limit*1024,retained_frame_bytes=retained*1024)
                    self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
                    opener.assert_not_called()

    def test_native_texture_decode_diagnostics(self):
        good=texture([RED])
        # Pillow can display a PNG despite a bad IDAT checksum.
        damaged=bytearray(good)
        damaged[-13]^=1
        jpeg=io.BytesIO()
        Image.new('RGB',(8,8)).save(jpeg,format='JPEG')
        # Valid CRC, but the profile ends before its compression method.
        profile=png_chunk(b'iCCP',b'n\0')
        for index,data in enumerate((bytes(damaged),good[:33],jpeg.getvalue()[:-8],
                     good[:33]+profile+good[33:],good[:-12]+profile+good[-12:])):
            with self.subTest(case=index):
                rig=card_rig((0,data,{}))
                with self.assertRaises(RigError) as caught:self.render(rig)
                self.assertEqual(caught.exception.report['code'],'RIG_TEXTURE_DECODE')

    def test_native_texture_requires_a_static_image(self):
        stream=io.BytesIO()
        Image.new('RGBA',(2,2),RED).save(stream,format='PNG',save_all=True,
                                         append_images=[Image.new('RGBA',(2,2),BLUE)])
        rig=card_rig((0,stream.getvalue(),{}))
        with self.assertRaises(RigError) as caught:self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_TEXTURE_FORMAT')

    def test_texture_allocation_failure_is_a_memory_refusal(self):
        rig=card_rig((0,texture([RED]),{}))
        with patch.object(Image.Image,'convert',side_effect=MemoryError),self.assertRaises(RigError) as caught:
            self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')

    def test_normal_workspace_admitted_before_deformation(self):
        rig=card_rig((0,texture([RED]),dict(alphaMode='BLEND')))
        mesh=rig.geometry.meshes[0]
        mesh.triangles=np.tile(mesh.triangles,(5000,1))
        # Just the two N x 3 float64 edge arrays would exceed this cap.
        with patch.object(rig_render,'evaluate_deformation',side_effect=AssertionError('allocated')):
            with self.assertRaises(RigError) as caught:
                render_rig_preview(rig,width=64,height=64,memory_bytes=400000)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')

    def _triangle_rig(self,vertices,joints):
        triangles=np.arange(vertices,dtype=np.int32).reshape(-1,3)
        positions=np.tile(np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]), (len(triangles),1))
        uv=np.tile(np.array([[0.,1.],[1.,1.],[.5,0.]],dtype=np.float32), (len(triangles),1))
        rig=card_rig((0,texture([RED]),{}))
        mesh=rig.geometry.meshes[0]
        mesh.positions=positions;mesh.triangles=triangles;mesh.attributes['TEXCOORD_0']=uv
        rig.manifest['skeleton']=chain_skeleton(joints)
        rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
        return rig

    def test_skinning_palette_workspace_admitted_before_deformation(self):
        # 8,190 vertices in 2,730 separate triangles with 4 influences fit one
        # skinning chunk, where two 4x4 float64 palettes coexist (~2.6 MiB).
        rig=self._triangle_rig(8190,2)
        self.assertEqual(rig.weights['card-0'].indices.shape,(8190,4))
        with patch.object(rig_render,'evaluate_deformation',side_effect=AssertionError('allocated')):
            with self.assertRaises(RigError) as caught:
                render_rig_preview(rig,width=64,height=64,memory_bytes=2*1024**2)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
        image=render_rig_preview(rig,width=64,height=64,camera='front',transparent=True,memory_bytes=3*1024**2)
        self.assertEqual(image.info['texture_shading'],'base-color-texture')

    def test_single_influence_palette_overlap_between_chunks(self):
        # Even one influence needs two full palettes at the second chunk gather.
        rig=self._triangle_rig(16386,1)
        skin=rig.weights['card-0']
        skin.indices=skin.indices[:,:1].copy()
        skin.weights=skin.weights[:,:1].copy()
        with patch.object(rig_render,'evaluate_deformation',side_effect=AssertionError('allocated')):
            with self.assertRaises(RigError) as caught:
                render_rig_preview(rig,width=64,height=64,memory_bytes=5*1024**2//2)
        self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
        image=render_rig_preview(rig,width=64,height=64,camera='front',memory_bytes=4*1024**2)
        self.assertEqual(image.info['texture_shading'],'base-color-texture')

    def test_untextured_factor_alpha_writes_alpha_and_depth_without_blending(self):
        front=(.2,None,dict(alphaMode='BLEND',pbrMetallicRoughness=dict(baseColorFactor=[1.,1.,1.,.5])))
        back=(0,texture([BLUE]),{})
        image=render_rig_preview(card_rig(front,back),width=128,height=128,camera='front',transparent=True)
        pixel=np.asarray(image)[63,64]
        self.assertColor(pixel,[*lit(WHITE),128])
        self.assertEqual(image.info['texture_shading'],'base-color-only')

    def test_texture_budget_fails_before_decoding(self):
        rig=card_rig((0,texture([RED]),{}),(.1,texture([BLUE]),{}))
        rig.manifest['limits']['memory_bytes']=60
        with patch.object(Image,'open') as opener,self.assertRaises(RigError) as caught:
            self.render(rig)
        self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
        opener.assert_not_called()

    def test_opened_texture_size_must_match_admission_before_loading(self):
        rig=card_rig((0,texture([RED,BLUE]),{}))
        for size in ((4097,4097),(50,50),(1,2)):
            with self.subTest(size=size):
                opened=MagicMock(size=size,mode='RGBA')
                opened.__enter__.return_value=opened
                opened.convert.side_effect=AssertionError('Texture conversion ran before dimension checks.')
                with patch.object(Image,'open',return_value=opened),self.assertRaises(RigError) as caught:
                    self.render(rig)
                self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
                opened.load.assert_not_called()
                opened.convert.assert_not_called()

    def test_pillow_size_refusal_uses_texture_budget_diagnostic(self):
        rig=card_rig((0,texture([RED]),{}))
        for error in (Image.DecompressionBombWarning,Image.DecompressionBombError):
            with self.subTest(error=error.__name__):
                with patch.object(Image,'open',side_effect=error),self.assertRaises(RigError) as caught:
                    self.render(rig)
                self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')

    def test_pose_sheet_checks_cell_before_decoding_or_allocating(self):
        rig=card_rig((0,texture([RED]),{}))
        rig.clips={'walk':{}}
        for cell in (63,2049,128.5):
            with self.subTest(cell=cell),patch.object(Image,'new') as new,patch.object(Image,'open') as decode:
                with self.assertRaises(RigError) as caught:render_pose_sheet(rig,'unused',cell=cell)
                self.assertEqual(caught.exception.report['code'],'RIG_RENDER_SIZE')
                new.assert_not_called()
                decode.assert_not_called()

    def test_frame_dimensions_checked_before_decoding_or_creating_output(self):
        rig=card_rig((0,texture([RED]),{}))
        rig.clips={'walk':{'duration':1.}}
        with tempfile.TemporaryDirectory() as root,patch.object(Image,'open') as decode:
            output=Path(root)/'frames'
            with self.assertRaises(RigError) as caught:
                render_frame_sequence(rig,output,clip='walk',width=63)
            self.assertEqual(caught.exception.report['code'],'RIG_RENDER_SIZE')
            self.assertFalse(output.exists())
            decode.assert_not_called()

    def test_pose_sheet_admits_unique_cache_and_cell_before_allocation(self):
        image=png16(6,[(0,0,0,65534),(0,0,0,65535)])
        rig=card_rig((0,image,{}),(.1,image,{}))
        rig.geometry.textures[1]['source']=0
        rig.clips={'walk':{}}
        cell=64
        required=(3*cell*(cell+126)*4+cell**2*12+8*rig_render._PREVIEW_BYTES_PER_VERTEX+2*8)
        with patch.object(Image,'new',side_effect=AssertionError('allocated')) as new:
            rig.manifest['limits']['memory_bytes']=required-1
            with self.assertRaises(RigError) as caught:render_pose_sheet(rig,'unused',cell=cell)
            self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
            new.assert_not_called()
            rig.manifest['limits']['memory_bytes']=required
            with self.assertRaisesRegex(AssertionError,'allocated'):render_pose_sheet(rig,'unused',cell=cell)

    def test_shading_metadata_names_what_ran(self):
        with tempfile.TemporaryDirectory() as parent:
            rig=fixture(parent);sheet=Path(parent)/'sheet.png'
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-only')
            geometry=rig.geometry;geometry.images=[TextureImage('red','image/png',texture([RED]))];geometry.textures=[dict(source=0)]
            geometry.materials.append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0))))
            # An unassigned textured material is never sampled.
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-only')
            mesh=geometry.meshes[0];mesh.material=len(geometry.materials)-1;mesh.attributes['TEXCOORD_0']=np.zeros((len(mesh.positions),2))
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-texture')
            frames=render_frame_sequence(rig,Path(parent)/'frames',clip='bend',fps=2,width=64,height=64)
            pixels=np.asarray(Image.open(Path(parent)/'frames'/frames['frames'][0]['path']));visible=pixels[pixels[:,:,3]>0]
            self.assertTrue(np.all(visible[:,0]>visible[:,2]+20))

    def test_pose_sheet_combines_sampling_across_visible_and_occluded_cells(self):
        rig=card_rig((.2,None,{}),(0,texture([RED]),{}))
        rig.manifest['id']='cards'
        front=rig.geometry.meshes[0]
        front.positions[:,:2]*=1.5
        front.morphs['move']={'POSITION':np.tile([5.,0,0],(len(front.positions),1))}
        hidden=neutral_pose(rig.skeleton)
        shown=deepcopy(hidden)
        shown['morphs']={front.id:{'move':1.}}
        rig.clips['hidden']=clip_from_poses(rig,'hidden',[0.,1.],[hidden,hidden])
        with tempfile.TemporaryDirectory() as parent:
            sheet=Path(parent)/'cards.png'
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-only')
            exposed=clip_from_poses(rig,'exposed',[0.,1.],[hidden,shown])
            rig.clips={'exposed':exposed,**rig.clips}
            self.assertEqual(render_pose_sheet(rig,sheet,cell=64)['texture_shading'],'base-color-texture')

    def test_native_receipts_report_occluded_and_sampled_textures(self):
        with tempfile.TemporaryDirectory() as parent:
            root=Path(parent).resolve()
            (root/'evidence').mkdir()
            geometry=card_rig((.2,None,{}),(0,texture([RED]),{})).geometry
            geometry.meshes[0].positions[:,:2]*=1.5
            source=root/'cards.glb'
            export_geometry(geometry,source,provenance={'fixture':True})
            rig=create_run(source,root/'cards',identifier='cards')
            rig.manifest['skeleton']=chain_skeleton(2)
            rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
            for expected in ('base-color-only','base-color-texture'):
                save_rig(rig,operation='test-cards')
                with self.subTest(shading=expected,receipt='Scene3D'):
                    self.assertEqual(_preview(rig,root/'scene.png')['textures'],expected)
                with self.subTest(shading=expected,receipt='continuity'):
                    owner=RigOwner(root,'cards/rig.json','evidence','visual-reference')
                    receipt=next(entry for entry in owner.snapshot()['evidence'] if entry['path'].endswith('.json'))
                    evidence=json.loads((root/receipt['path']).read_text(encoding='utf-8'))
                    self.assertEqual(evidence['measurements']['texture_shading'],expected)
                rig.geometry.meshes[0].positions[:,0]+=5

    def check_render_refusal(self,root,name,retained,remaining_mib,code,gate='resource-memory_bytes',
                             pixel_limit=None):
        project=root/'project.json'
        project.write_bytes(b'{}')
        baseline=64*1024**2
        with patch('continuity_capabilities._peak_memory_bytes',return_value=baseline):
            owner=RigOwner(root,name+'/rig.json','evidence','visual-reference')
            policy=Policy(asset_rights=True,allowed_owners=frozenset(['hatch-rig']))
            runner=Admission(root,policy=policy,owners=[owner])
            reservation=baseline+retained+(32+remaining_mib)*1024**2
            check=dict(id='check',capability='visual-reference',schema_version=VERSION,
                       inputs=[owner.bound],input_types=['hatch-3d-rig'],output_types=['native-inspection'],
                       resources=dict(memory_bytes=reservation,disk_bytes=8*1024**2,cpu_seconds=30,
                                      gpu_bytes=0,concurrency=1),required_fields=[],allow_fallback=True,
                       gpu_required=False,needs_visual_approval=False)
            request=dict(schema_version=VERSION,kind='continuity-capability-request',request_id='render',
                         project_revision=pointer(root,project,kind='project-revision'),checks=[check])
            with patch.object(rig_render,'_TEXTURE_PIXEL_LIMIT',pixel_limit or rig_render._TEXTURE_PIXEL_LIMIT):
                result=runner.run(request)['checks'][0]
        self.assertEqual(result['outcome'],'failed',result)
        self.assertIn(code,result['error'])
        self.assertEqual(result['unsatisfied_gates'],[gate])

    def test_continuity_probe_caps_blend_buffers_after_admitting_load(self):
        with tempfile.TemporaryDirectory() as parent:
            root=Path(parent).resolve()
            (root/'evidence').mkdir()
            geometry=card_rig((0,texture([(*RED[:3],128)]),dict(alphaMode='BLEND'))).geometry
            mesh=geometry.meshes[0]
            mesh.triangles=np.tile(mesh.triangles,(128,1))
            source=root/'cards.glb'
            export_geometry(geometry,source,provenance={'fixture':True})
            rig=create_run(source,root/'cards',identifier='cards')
            rig.manifest['skeleton']=chain_skeleton(2)
            rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
            save_rig(rig,operation='test-blend-reservation')
            retained=load_rig(root/'cards').resource_usage['estimated_memory_bytes']-16  # One texel
            # A busy process can still load this small rig but has only 4 MiB
            # left to render once the retained rig and evidence workspace are charged.
            peak=(512-32-4)*1024**2-retained
            collect=rig_render._blend_fragments
            completed=[]

            def record_collection(*args):
                result=collect(*args)
                completed.append(True)
                return result

            with patch('continuity_capabilities._peak_memory_bytes',return_value=peak), \
                    patch.object(rig_render,'_blend_fragments',side_effect=record_collection) as fragments:
                with self.assertRaisesRegex(RigError,'Overlapping transparent surfaces') as caught:
                    RigOwner(root,'cards/rig.json','evidence','visual-reference')
            self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
            fragments.assert_called_once()
            self.assertEqual(completed,[])
            self.assertEqual(list((root/'evidence').iterdir()),[])
            self.check_render_refusal(root,'cards',retained,4,'RIG_RENDER_BUDGET')

    def test_continuity_probe_counts_texture_decoding_once(self):
        with tempfile.TemporaryDirectory() as parent:
            root=Path(parent).resolve()
            (root/'evidence').mkdir()
            cards=[]
            for i,color in enumerate((RED,GREEN,BLUE)):
                stream=io.BytesIO()
                Image.new('RGBA',(2048,2048),color).save(stream,format='PNG')
                cards.append((i*.1,stream.getvalue(),{}))
            source=root/'cards.glb'
            export_geometry(card_rig(*cards).geometry,source,provenance={'fixture':True})
            rig=create_run(source,root/'cards',identifier='cards')
            rig.manifest['skeleton']=chain_skeleton(2)
            rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
            save_rig(rig,operation='test-texture-reservation')
            # The three images need 192 MiB of decode workspace. Both native
            # loads fit, and the renderer has over 384 MiB before decoding.
            with patch('continuity_capabilities._peak_memory_bytes',return_value=60*1024**2), \
                    patch.object(rig_render,'_decode_rgba',wraps=rig_render._decode_rgba) as decode:
                owner=RigOwner(root,'cards/rig.json','evidence','visual-reference')
            self.assertEqual(decode.call_count,3)
            self.assertEqual(owner.snapshot()['status'],'available')

    def test_continuity_probe_caps_textures_before_decoding(self):
        with tempfile.TemporaryDirectory() as parent:
            root=Path(parent).resolve()
            (root/'evidence').mkdir()
            image=png(np.tile(np.array(RED,dtype=np.uint8),(512,512,1)))
            geometry=card_rig((0,image,{})).geometry
            source=root/'card.glb'
            export_geometry(geometry,source,provenance={'fixture':True})
            rig=create_run(source,root/'card',identifier='card')
            rig.manifest['skeleton']=chain_skeleton(2)
            rig.weights=generate_skin_weights(rig.geometry,rig.skeleton)
            save_rig(rig,operation='test-texture-reservation')
            retained=load_rig(root/'card').resource_usage['estimated_memory_bytes']-4*1024**2
            # Native load fits. The 4 MiB decoding estimate exceeds half of the
            # remaining 6 MiB render budget.
            peak=(512-32-6)*1024**2-retained
            with patch('continuity_capabilities._peak_memory_bytes',return_value=peak), \
                    patch.object(rig_render,'_decode_rgba',wraps=rig_render._decode_rgba) as decode:
                with self.assertRaisesRegex(RigError,'Decoded textures exceed') as caught:
                    RigOwner(root,'card/rig.json','evidence','visual-reference')
            self.assertEqual(caught.exception.report['code'],'RIG_LIMIT_TEXTURE')
            decode.assert_not_called()
            self.assertEqual(list((root/'evidence').iterdir()),[])
            with self.subTest(limit='memory'):
                self.check_render_refusal(root,'card',retained,6,'RIG_LIMIT_TEXTURE')
            with self.subTest(limit='pixels'):
                self.check_render_refusal(root,'card',retained,16,'RIG_LIMIT_TEXTURE','resource-admission',1)

    def test_discarded_texture_samples_still_count_as_sampling(self):
        for mode in ('MASK','BLEND'):
            with self.subTest(mode=mode):
                rig=card_rig((0,texture([CLEAR]),dict(alphaMode=mode)))
                image=render_rig_preview(rig,width=64,height=64,camera='front',transparent=True)
                self.assertEqual(image.info['texture_shading'],'base-color-texture')
                self.assertIsNone(image.getbbox())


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

    def test_frame_sequence_deadline_includes_texture_decoding(self):
        original_decode=rig_render._decode_rgba
        for case,colors,step,expected_decodes in (
            ('between-images',(RED,GREEN,BLUE),.6,2),
            ('after-last-image',(RED,),2.,1),
        ):
            with self.subTest(case=case):
                rig=card_rig(*[(i*.1,texture([color]),{}) for i,color in enumerate(colors)])
                rig.manifest.update(id='cards',source=self.rig.manifest['source'])
                rig.manifest['limits']['timeout_seconds']=1
                pose=neutral_pose(rig.skeleton)
                rig.clips['static']=clip_from_poses(rig,'static',[0.,1.],[pose,pose])
                now=[0.]
                def slow_decode(data,size):
                    result=original_decode(data,size)
                    now[0]+=step
                    return result
                output=Path(self.temp.name)/f'timeout-{case}'
                with patch.object(rig_render.clock,'monotonic',side_effect=lambda:now[0]), \
                        patch.object(rig_render,'_decode_rgba',side_effect=slow_decode) as decode, \
                        patch.object(rig_render,'_frame_bounds',side_effect=AssertionError('bounds ran after timeout')):
                    with self.assertRaises(RigError) as caught:
                        render_frame_sequence(rig,output,clip='static',fps=1,width=64,height=64,camera='front')
                self.assertEqual(caught.exception.report['code'],'RIG_RENDER_TIMEOUT')
                self.assertEqual(decode.call_count,expected_decodes)
                self.assertFalse(output.exists())

    def test_frame_sequence_releases_bounds_positions_before_next_deformation(self):
        class TrackedArray(np.ndarray):
            pass
        original=rig_render.evaluate_deformation
        for fps in (1,2):
            with self.subTest(fps=fps):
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
                with patch.object(rig_render,'evaluate_deformation',side_effect=tracked):
                    report=render_frame_sequence(self.rig,Path(self.temp.name)/f'release-{fps}',
                                                 clip='bend',fps=fps,width=64,height=64)
                self.assertEqual(calls,2*len(report['frames']))

    def test_frame_triangle_budget_fails_before_raster_allocations(self):
        for mode in ('BLEND','MASK','OPAQUE'):
            with self.subTest(mode=mode):
                image=texture([(*RED[:3],128)])
                material=dict(alphaMode=mode)
                rig=card_rig((0,image,material),(.1,image,material))
                rig.manifest.update(id='cards',source=self.rig.manifest['source'])
                rig.manifest['limits']['memory_bytes']=64*1024**2
                pose=neutral_pose(rig.skeleton)
                rig.clips['static']=clip_from_poses(rig,'static',[0.,1.],[pose,pose])
                with patch.object(rig_render.np,'mgrid') as grid:
                    grid.__getitem__.side_effect=AssertionError('Raster grid was allocated before budget admission.')
                    with self.assertRaisesRegex(RigError,'Triangle rasterization') as caught:
                        render_frame_sequence(rig,Path(self.temp.name)/str(mode),clip='static',fps=1,
                                              width=2048,height=2048,camera='front')
                self.assertEqual(caught.exception.report['code'],'RIG_RENDER_BUDGET')
                grid.__getitem__.assert_not_called()

    def test_flat_vertex_encoding_stays_within_caller_budget(self):
        rig=card_rig((0,None,{}))
        mesh=rig.geometry.meshes[0]
        copies=112500
        mesh.positions=np.tile(mesh.positions,(copies,1))
        mesh.triangles=np.arange(len(mesh.positions),dtype=np.int32).reshape(-1,3)
        skin=rig.weights[mesh.id]
        skin.indices=np.tile(skin.indices,(copies,1))
        skin.weights=np.tile(skin.weights,(copies,1))
        limit=64*1024**2
        # Stop at the first triangle to measure the vertex pass in isolation.
        class RasterStarted(Exception):pass
        with patch.object(rig_render,'_draw_flat',side_effect=RasterStarted):
            tracemalloc.start()
            try:
                with self.assertRaises(RasterStarted):
                    render_rig_preview(rig,width=64,height=64,memory_bytes=limit)
                _,peak=tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        self.assertLess(peak,limit)

    def test_flat_preview_tiles_match_full_triangle_rasterization(self):
        rig=card_rig((0,None,{}))
        # At 512px a whole triangle exceeds 21 MiB with the live buffers.
        # The 64px case has space for only 32 pixels, less than a whole row.
        for size,limit in ((512,21*1024**2),(64,64*64*8+4*144+32*128)):
            with self.subTest(size=size):
                options=dict(width=size,height=size,camera='front',transparent=True)
                rig.manifest['limits']['memory_bytes']=DEFAULT_LIMITS['memory_bytes']
                expected=render_rig_preview(rig,**options).tobytes()
                rig.manifest['limits']['memory_bytes']=limit
                pixel_limit=(limit-size*size*8-4*144)//128
                mgrid=np.mgrid

                def checked_grid(window):
                    rows,columns=window
                    pixels=(rows.stop-rows.start)*(columns.stop-columns.start)
                    self.assertLessEqual(pixels,pixel_limit)
                    return mgrid[window]

                with patch.object(rig_render.np,'mgrid') as grid:
                    grid.__getitem__.side_effect=checked_grid
                    actual=render_rig_preview(rig,**options)
                self.assertEqual(actual.tobytes(),expected)
