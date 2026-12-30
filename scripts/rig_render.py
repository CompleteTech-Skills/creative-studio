"""Deterministic CPU triangle renderer for inspectable poses and transparent frames.

Uses real evaluated mesh vertices and a z-buffer. The portable CPU renderer uses
material base colors and base-color textures; the Three.js/Blender previews provide
normal, metallic, roughness and emissive shading.
"""
from __future__ import annotations
from dataclasses import dataclass
import io
import math
import time as clock
import warnings
import zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rig_animation import evaluate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, atomic_json, require, sha256
from rig_import import _png_passes, _verify_png_raster
from rig_load_limits import _JPEG_FRAMES, image_dimensions
from rig_math import unit
from rig_models import rig_signature
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation

_REPEAT,_CLAMP,_MIRROR=10497,33071,33648
_NEAREST_FILTERS=(9728,9984,9986)
_TEXTURE_PIXEL_LIMIT=16_777_216
# Allow for the Pillow raster and RGBA conversion, including NumPy's byte export.
_TEXTURE_WORK_BYTES_PER_PIXEL=16
# Filtered raster, one byte plane and its zlib stream, Pillow raster/export,
# and the retained uint16 RGBA array.
_PNG16_WORK_BYTES_PER_PIXEL=48
_FRAGMENT_BYTES=36  # int64 pixel index, float64 depth, and four float32 channels
_FRAGMENT_TRIANGLE_BYTES=512  # Array objects and the tuple that holds them
# Pixel runs, source and destination colors, ordering, and blend/encoding temporaries.
_BLEND_WORK_BYTES_PER_PIXEL=256
# Live deformation, projected vertices, and per-vertex shading inputs.
_PREVIEW_BYTES_PER_VERTEX=3*8*6
# rig_skinning.deform_mesh processes vertices in 8,192-vertex chunks.
_SKIN_CHUNK_VERTICES=8192
# Coverage, depth tests, and flat-color encoding. Texturing also needs selected
# weights, interpolated attributes, texel lookup, and bilinear/alpha temporaries.
_FLAT_TRIANGLE_BYTES_PER_PIXEL=128
_TEXTURED_TRIANGLE_BYTES_PER_PIXEL=384


def _encode_srgb(linear):
    return np.where(linear<=.0031308,linear*12.92,1.055*linear**(1/2.4)-.055)


_BYTE=np.arange(256)/255
_LINEAR=np.where(_BYTE<=.04045,_BYTE/12.92,((_BYTE+.055)/1.055)**2.4)


@dataclass
class _Surface:
    """One material's decoded base-color texture and the glTF state that samples it."""
    pixels:np.ndarray
    factor:np.ndarray
    alpha_mode:str
    cutoff:float
    sampler:dict
    texcoord:str
    transform:dict

    def coordinates(self,mesh):
        uv=np.asarray(mesh.attributes[self.texcoord],dtype=np.float64)*self.transform.get('scale',(1,1))
        # KHR_texture_transform: scale, rotate counter-clockwise with V pointing down, translate.
        angle=self.transform.get('rotation',0.);c,s=math.cos(angle),math.sin(angle)
        uv=np.column_stack([c*uv[:,0]+s*uv[:,1],c*uv[:,1]-s*uv[:,0]])+self.transform.get('offset',(0,0))
        require(np.isfinite(uv*self.pixels.shape[1::-1]).all(),'RIG_TEXTURE_UV','Texture coordinates overflow.')
        return uv

    def _texels(self,x,y,*,alpha_only=False):
        def wrap(index,size,mode):
            if mode==_CLAMP:index=np.clip(index,0,size-1)
            elif mode==_MIRROR:index=np.mod(index,2*size);index=np.where(index<size,index,2*size-1-index)
            else:index=np.mod(index,size)
            return index.astype(np.int64)
        height,width=self.pixels.shape[:2]
        texel=self.pixels[wrap(y,height,self.sampler.get('wrapT',_REPEAT)),wrap(x,width,self.sampler.get('wrapS',_REPEAT))]
        if alpha_only:return texel[:,3:4]/np.iinfo(texel.dtype).max
        if texel.dtype==np.uint16:
            rgb=texel[:,:3]/65535
            linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            return np.column_stack([linear,texel[:,3]/65535])
        return np.column_stack([_LINEAR[texel[:,:3]],texel[:,3]/255])

    def uses_nearest(self,gradient):
        minified=np.linalg.norm(gradient,axis=1).max()>1
        return self.sampler.get('minFilter' if minified else 'magFilter') in _NEAREST_FILTERS

    def sample(self,texels,divisor,nearest_filter,tolerance=0.,*,alpha_only=False):
        """Sample in texel space, deferring division until the texel lookup."""
        x,y=texels.T
        sx,sy=divisor
        tx,ty=np.broadcast_to(tolerance,2)
        if nearest_filter:
            def nearest(position,scale,bound):
                coord=position/scale
                rounded=np.rint(coord)
                return np.where((coord<rounded)&(rounded-coord<=bound),rounded,np.floor(coord))
            value=self._texels(nearest(x,sx,tx),nearest(y,sy,ty),alpha_only=alpha_only)
        else:
            # Resolve both halfway ties and exact centers within the interpolation
            # error bound. Near a center, subtract before division to preserve
            # small genuine weights. Elsewhere use the divided fraction.
            def neighbors(position,scale,bound):
                coord=position/scale
                rounded=np.rint(coord)
                coord=np.where(np.abs(coord-rounded)<=bound,rounded,coord)
                center=np.floor(coord)
                frac=coord-center-.5
                offset=position-(center+.5)*scale
                delta=np.where(np.abs(frac)<.25,offset/scale,frac)
                delta[np.abs(delta)<=bound]=0.
                return center,center+np.sign(delta),np.abs(delta)[:,None]
            x0,x1,fx=neighbors(x,sx,tx)
            y0,y1,fy=neighbors(y,sy,ty)
            top=self._texels(x0,y0,alpha_only=alpha_only)
            top+=(self._texels(x1,y0,alpha_only=alpha_only)-top)*fx
            bottom=self._texels(x0,y1,alpha_only=alpha_only)
            bottom+=(self._texels(x1,y1,alpha_only=alpha_only)-bottom)*fx
            value=top+(bottom-top)*fy
        return value*(self.factor[3] if alpha_only else self.factor)

    def mask_coverage(self,alpha,texels,divisor,nearest_filter,tolerance,vertex_alpha):
        # Normalization, the factors and the cutoff itself can all round.
        cutoff=self.cutoff
        if 0<cutoff<=1:cutoff*=1-3*np.finfo(float).eps
        keep=alpha>=cutoff
        if nearest_filter or not 0<cutoff<=1:return keep

        # A singleton axis always fetches the same texel, even when it wraps.
        tolerance=np.where(np.array(self.pixels.shape[1::-1])>1,tolerance,0.)
        bound=tolerance.sum()
        if not bound:return keep
        # Alpha changes by at most one per texel in each direction. Include
        # the possible snap of the original sample when selecting candidates.
        candidates=np.flatnonzero(~keep&(alpha+2*bound>=cutoff))
        for start in range(0,len(candidates),256):
            rows=candidates[start:start+256]
            positions=texels[rows]
            choices=[]
            for axis,(radius,scale) in enumerate(zip(tolerance,divisor)):
                pos=positions[:,axis]
                if not radius:
                    choices.append((pos,))
                    continue
                low,high=pos-radius*scale,pos+radius*scale
                center=(np.floor(pos/scale)+.5)*scale
                # Bilinear is affine in either coordinate within a cell.
                # Its maximum over the error rectangle is at a corner or
                # where that rectangle crosses a texel center.
                choices.append((low,np.clip(center,low,high),high)
                               if np.any((low<center)&(center<high)) else (low,high))
            for x in choices[0]:
                for y in choices[1]:
                    upper=self.sample(np.column_stack([x,y]),divisor,False,alpha_only=True)[:,0]
                    if vertex_alpha is not None:upper*=vertex_alpha[rows]
                    keep[rows]|=upper>=cutoff
        return keep


def _textured_materials(geometry):
    """Map each assigned material with a base-color texture to its image index."""
    result={}
    for index in sorted({mesh.material for mesh in geometry.meshes}):
        info=geometry.materials[index].get('pbrMetallicRoughness',{}).get('baseColorTexture')
        if info is not None:result[index]=geometry.textures[info['index']]['source']
    return result


def _memory_budget(rig,requested=None):
    declared=rig.manifest.get('limits',{}).get('memory_bytes',DEFAULT_LIMITS['memory_bytes'])
    return declared if requested is None else min(declared,requested)


def _multichannel_png16(data):
    return data.startswith(b'\x89PNG') and data[24]==16 and data[25] in (2,4,6)


def _cache_bytes(rig,sizes):
    return sum(w*h*(8 if _multichannel_png16(rig.geometry.images[source].data) else 4)
               for source,(w,h) in sizes.items())


def _jpeg_workspace(data):
    """Probe through the scan header and estimate Pillow's Python allocations."""
    header_bytes=0

    def charge(marker,start,size):
        nonlocal header_bytes
        if 0xe0<=marker<=0xef or marker==0xfe:
            # Pillow retains every APP/COM payload and its list entry. Allow
            # extra copies for ICC assembly, XMP and concatenated EXIF.
            header_bytes+=4*size+256
            if marker==0xe1 and data.startswith(b'Exif\0\0',start,start+size):
                # Pillow bounds the embedded TIFF value bytes by the EXIF
                # length. Reserve the decoded values and directory objects.
                header_bytes+=48*size
            elif marker==0xe2 and data.startswith(b'MPF\0',start,start+size):
                header_bytes+=96*size  # TIFF directory and per-image dictionaries
            elif marker==0xed and data.startswith(b'Photoshop 3.0\0',start,start+size):
                header_bytes+=16*size  # resource dictionary and value objects
        elif marker==0xdb:
            header_bytes+=32*size  # quantization tables expand to Python integers
        else:
            # A marker Pillow does not consume by length can make it read
            # more APP/COM payloads than were encountered by this probe.
            require(marker in _JPEG_FRAMES or marker in (0xc4,0xcc,0xda,0xdc,0xdd,0xdf),
                    'RIG_TEXTURE_DECODE','Unsupported marker in JPEG texture header.')
            header_bytes+=size  # frame, coding tables and scan header reads

    dimensions=image_dimensions(data,jpeg_segment=charge)
    return dimensions,header_bytes


def _texture_sizes(rig,sources,*,memory_bytes=None,retained_frame_bytes=0):
    """Admit all assigned images and their decoding workspace before opening them."""
    budget=_memory_budget(rig,memory_bytes)
    limit=min(budget//2,budget-retained_frame_bytes)
    sizes={};raster_workspace=jpeg_peak=0
    for source in dict.fromkeys(sources):
        data=rig.geometry.images[source].data
        if data.startswith(b'\xff\xd8'):
            (width,height),header_bytes=_jpeg_workspace(data)
            # Pillow drops each image's header when it returns the RGBA array.
            jpeg_peak=max(jpeg_peak,header_bytes)
        else:
            width,height=image_dimensions(data)
        raster_workspace+=width*height*(_PNG16_WORK_BYTES_PER_PIXEL if _multichannel_png16(data) else _TEXTURE_WORK_BYTES_PER_PIXEL)
        workspace=raster_workspace+jpeg_peak
        require(0<width*height<=_TEXTURE_PIXEL_LIMIT,
                'RIG_LIMIT_TEXTURE','Decoded texture exceeds the pixel limit.')
        require(workspace<=limit,
                'RIG_LIMIT_TEXTURE','Decoded textures exceed the memory budget.',
                expected={'memory_bytes':limit},observed={'memory_bytes':workspace})
        sizes[source]=(width,height)
    return sizes


class _PngRasterView:
    """Seekable view of a verified PNG without metadata that Pillow would expand."""

    def __init__(self,data,size):
        self.filtered=bytearray() if _multichannel_png16(data) else None
        _verify_png_raster(data,size,filtered=self.filtered)
        # The verifier checked all lengths and CRCs, and guarantees one IHDR,
        # at most one PLTE, consecutive IDATs and a final IEND. Keep only a
        # bounded header, one view of the compressed raster, and the trailer.
        view=memoryview(data)
        header=bytearray(view[:33])
        offset=33
        first=last=None
        transparency=False
        while offset<len(data):
            end=offset+12+int.from_bytes(view[offset:offset+4],'big')
            kind=data[offset+4:offset+8]
            if kind==b'IDAT':
                if first is None:first=offset
                last=end
            elif kind==b'PLTE':
                header.extend(view[offset:end])
            elif kind==b'tRNS':
                require(not transparency and first is None and end-offset<=12+256,
                        'RIG_TEXTURE_DECODE','Invalid PNG transparency chunk.')
                transparency=True
                header.extend(view[offset:end])
            elif kind==b'iCCP':
                # Keep the malformed-profile diagnostic without inflating the profile.
                separator=data.find(b'\0',offset+8,end-4)
                require(offset+8<separator<end-6 and data[separator+1]==0,
                        'RIG_TEXTURE_DECODE','Invalid PNG profile header.')
            elif kind==b'acTL':
                require(end-offset==20 and data[offset+8:offset+12]==b'\0\0\0\1',
                        'RIG_TEXTURE_FORMAT','Expected a static texture.')
            elif kind==b'fdAT':
                raise RigError('RIG_TEXTURE_FORMAT','Expected a static texture.')
            offset=end
        self.parts=(memoryview(header),view[first:last],view[-12:])
        self.position=0

    def tell(self):return self.position

    def seek(self,offset):
        self.position=offset
        return offset

    def read(self,size):
        start=self.position
        pieces=[]
        for part in self.parts:
            if start<len(part):
                piece=part[start:start+size]
                pieces.append(piece)
                size-=len(piece)
                if not size:break
            start=max(0,start-len(part))
        result=b''.join(pieces)
        self.position+=len(result)
        return result


def _decode_png16(data,size,key,raw):
    """Unfilter high and low bytes separately to avoid Pillow's 8-bit conversion.

    Every PNG filter predicts each byte from the same byte of nearby pixels.
    Splitting the filtered samples preserves those neighbors and row filters,
    including in each Adam7 pass. Pillow can then decode both planes losslessly.
    """
    width,height=size
    mode={2:'RGB',4:'LA',6:'RGBA'}[data[25]]
    channels=len(mode);interlace=data[28]
    plane=np.empty(len(raw)-width*height*channels,dtype=np.uint8)
    pixels=np.empty((height,width,4),dtype='>u2')
    lanes=pixels.view(np.uint8).reshape(height,width,4,2)
    for byte in (0,1):
        src=dst=0
        for x,y,dx,dy in _png_passes(interlace):
            columns=len(range(x,width,dx));rows=len(range(y,height,dy))
            if not columns or not rows:continue
            row_samples=columns*channels
            count=rows*(1+2*row_samples)
            source=np.frombuffer(raw,np.uint8,count,src).reshape(rows,-1)
            target=plane[dst:dst+rows*(1+row_samples)].reshape(rows,-1)
            target[:,0]=source[:,0]
            target[:,1:]=source[:,1+byte::2]
            src+=count;dst+=target.size
        with Image.frombytes(mode,size,zlib.compress(plane,0),'zip',mode,interlace) as decoded:
            samples=np.asarray(decoded)
            if mode=='LA':
                lanes[:,:,:3,byte]=samples[:,:,:1]
                lanes[:,:,3,byte]=samples[:,:,1]
            else:lanes[:,:,:channels,byte]=samples
            del samples
    if mode=='RGB':
        pixels[:,:,3]=65535
        if key is not None:pixels[:,:,3][np.all(pixels[:,:,:3]==key,axis=2)]=0
    return pixels.astype(np.uint16,copy=False)


def _decode_rgba(data,size):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            png=data.startswith(b'\x89PNG')
            stream=_PngRasterView(data,size) if png else io.BytesIO(data)
            with Image.open(stream,formats=('PNG',) if png else ('JPEG',)) as image:
                # Exact agreement keeps the per-image and aggregate admission valid.
                require(image.size==size,'RIG_LIMIT_TEXTURE','Opened texture dimensions differ from its admitted header.')
                require(getattr(image,'n_frames',1)==1,'RIG_TEXTURE_FORMAT','Expected a static texture.')
                if png:
                    if stream.filtered is not None:
                        return _decode_png16(data,size,image.info.get('transparency'),stream.filtered)
                    # Pillow expands packed grayscale samples to L but leaves
                    # their tRNS key in the original range. Mode 1 scales both.
                    depth=data[24]
                    if image.mode=='L' and depth in (2,4) and 'transparency' in image.info:
                        image.info['transparency']*=255//((1<<depth)-1)
                return _convert_rgba(image)
    except RigError:
        raise
    except (Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
        raise RigError('RIG_LIMIT_TEXTURE','Texture exceeds Pillow decoding safeguards.') from exc
    except MemoryError as exc:
        raise RigError('RIG_RENDER_BUDGET','Texture working-memory allocation failed.') from exc
    except (OSError,ValueError,SyntaxError,IndexError,zlib.error) as exc:
        raise RigError('RIG_TEXTURE_DECODE','Texture pixels or container cannot be decoded.') from exc


def _convert_rgba(image):
    if not image.mode.startswith('I'):return np.asarray(image.convert('RGBA'))
    # Pillow clips 16-bit grayscale instead of scaling it to eight bits.
    gray=np.asarray(image)
    pixels=np.empty((*gray.shape,4),dtype=np.uint8)
    red=pixels[:,:,0]
    np.right_shift(gray,8,out=red,casting='unsafe')
    pixels[:,:,1]=pixels[:,:,2]=red
    pixels[:,:,3]=gray!=image.info.get('transparency',-1)
    pixels[:,:,3]*=255
    return pixels


def _load_surfaces(rig,*,sizes=None,memory_bytes=None,check_deadline=None):
    geometry=rig.geometry;materials=_textured_materials(geometry);images={};surfaces={}
    if sizes is None:sizes=_texture_sizes(rig,materials.values(),memory_bytes=memory_bytes)
    for index,source in materials.items():
        if source not in images:
            if check_deadline is not None:check_deadline()
            images[source]=_decode_rgba(geometry.images[source].data,sizes[source])
        material=geometry.materials[index];pbr=material['pbrMetallicRoughness'];info=pbr['baseColorTexture']
        texture=geometry.textures[info['index']];transform=info.get('extensions',{}).get('KHR_texture_transform',{})
        surfaces[index]=_Surface(images[source],np.asarray(pbr.get('baseColorFactor',[1.,1.,1.,1.]),dtype=np.float64),
                                 material.get('alphaMode','OPAQUE'),material.get('alphaCutoff',.5),
                                 geometry.samplers[texture['sampler']] if 'sampler' in texture else {},
                                 'TEXCOORD_'+str(transform.get('texCoord',info.get('texCoord',0))),transform)
    return surfaces


def _triangle_window(tri,width,height):
    """Clip the triangle's bounds to the image and discard degenerate triangles."""
    x0=max(0,int(np.floor(tri[:,0].min())));x1=min(width-1,int(np.ceil(tri[:,0].max())))
    y0=max(0,int(np.floor(tri[:,1].min())));y1=min(height-1,int(np.ceil(tri[:,1].max())))
    if x1<x0 or y1<y0:return None
    a,b,c=tri;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
    if abs(den)<1e-10:return None
    return (slice(y0,y1+1),slice(x0,x1+1)),den


def _coverage(tri,window,den,*,precise_depth=False):
    """Compute weights and view depth at image-space pixel centers in the window."""
    a,b,c=tri
    ys,xs=np.mgrid[window];xs=xs+.5;ys=ys+.5
    wa=((b[1]-c[1])*(xs-c[0])+(c[0]-b[0])*(ys-c[1]))/den
    wb=((c[1]-a[1])*(xs-c[0])+(a[0]-c[0])*(ys-c[1]))/den;wc=1-wa-wb
    inside=(wa>=-1e-7)&(wb>=-1e-7)&(wc>=-1e-7)
    # Preserve a constant depth exactly, including on an untextured occluder.
    # Entirely flat previews retain their original arithmetic and float32 buffer.
    z=a[2]+wb*(b[2]-a[2])+wc*(c[2]-a[2]) if precise_depth else wa*a[2]+wb*b[2]+wc*c[2]
    return (wa,wb,wc),z,inside


def _textured_coverage(tri,width,height,available_bytes):
    found=_triangle_window(tri,width,height)
    if found is None:return None
    window,den=found;rows,columns=window
    pixels=(rows.stop-rows.start)*(columns.stop-columns.start)
    require(pixels*_TEXTURED_TRIANGLE_BYTES_PER_PIXEL<=available_bytes,'RIG_RENDER_BUDGET',
            'Triangle rasterization exceeds the remaining processing memory budget.')
    return window,*_coverage(tri,window,den,precise_depth=True)


def _owned_pixels(tri,window):
    """Cover pixel centers so that triangles sharing an edge never both claim one on it.

    Each edge is evaluated from its lower to its higher endpoint, so both neighbors
    compute the same value, and a center exactly on it goes to the positive side.
    """
    rows,columns=window;ys,xs=np.mgrid[rows,columns];xs=xs+.5;ys=ys+.5;inside=np.ones(xs.shape,dtype=bool)
    for i in range(3):
        (ax,ay),(bx,by)=sorted((tuple(tri[i,:2]),tuple(tri[(i+1)%3,:2])));cx,cy=tri[(i+2)%3,:2]
        side=(bx-ax)*(ys-ay)-(by-ay)*(xs-ax)
        inside&=side>=0 if (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)>0 else side<0
    return inside


def _shade_textured(surface,tri,intensity,uv,vertex_color,weights,window,mask):
    """Return linear lit RGB and coverage for the selected pixels of one triangle."""
    weights=np.column_stack([w[mask] for w in weights])
    # Use the same screen-space origin for every cyclic ordering. Defer
    # division until after interpolation: e.g. 45.5 * (1/78) * 12 rounds
    # below texel 7 even though 45.5 * 12 / 78 is exactly 7.
    order=np.lexsort((tri[:,1],tri[:,0]))
    xy=tri[order,:2]
    (ax,ay),(bx,by)=xy[1:]-xy[0]
    area=ax*by-ay*bx
    require(area!=0,'RIG_TEXTURE_UV','Cannot interpolate a degenerate projection.')
    adjugate=np.array([[by,-ay],[-bx,ax]])*np.sign(area)
    area=abs(area)
    rows,columns=np.nonzero(mask)
    dx=columns+window[1].start+.5-xy[0,0]
    dy=rows+window[0].start+.5-xy[0,1]

    def interpolate(values):
        origin=values[0]
        delta=values[1:]-origin
        slopes=adjugate@delta
        # Leave constant channels exact even when the screen area is fractional.
        divisor=np.where(np.any(delta!=0,axis=0),area,1.)
        numerator=origin*divisor+dx[:,None]*slopes[0]+dy[:,None]*slopes[1]
        return numerator,divisor,slopes

    uv_texels=uv[order]*surface.pixels.shape[1::-1]
    texels,divisor,slopes=interpolate(uv_texels)
    require(np.isfinite(texels).all(),'RIG_TEXTURE_UV','Texture interpolation overflow.')
    # Bound screen-space interpolation error so nearest and bilinear sampling
    # resolve exact texel boundaries and centers, while staying zero on
    # constant channels and not snapping genuine offsets.
    origin=uv_texels[0];delta=uv_texels[1:]-origin
    varying=np.any(delta!=0,axis=0)
    xy_max=np.maximum(np.abs(xy).max(axis=0),[window[1].stop,window[0].stop])
    max_dx=float(np.abs(dx).max(initial=0.));max_dy=float(np.abs(dy).max(initial=0.))
    area_err=(abs(ax*by)+abs(ay*bx)+(abs(ax)+abs(bx))*xy_max[1]+(abs(ay)+abs(by))*xy_max[0])
    slope_err=np.abs(adjugate)@np.abs(delta)+np.outer(xy_max[::-1],np.abs(delta).sum(axis=0))
    delta_bound=(max_dx*np.abs(slopes[0])+max_dy*np.abs(slopes[1]))/divisor
    num_err=(max_dx*slope_err[0]+max_dy*slope_err[1]
             +np.abs(slopes[0])*xy_max[0]+np.abs(slopes[1])*xy_max[1])/divisor
    tolerance=np.where(varying,4*np.finfo(float).eps*(np.abs(origin)+delta_bound*(1+area_err/divisor)+num_err),0.)
    tolerance=np.minimum(np.where(np.isfinite(tolerance),tolerance,0.),.25)
    nearest_filter=surface.uses_nearest(slopes/area)
    value=surface.sample(texels,divisor,nearest_filter,tolerance)
    vertex_alpha=None
    if vertex_color is not None:
        channels,color_divisor,_=interpolate(np.asarray(vertex_color,dtype=np.float64)[order])
        channels/=color_divisor
        np.clip(channels,0,1,out=channels)
        value*=channels
        vertex_alpha=channels[:,3]
    coverage=value[:,3]
    if surface.alpha_mode=='MASK':
        coverage=surface.mask_coverage(coverage,texels,divisor,nearest_filter,tolerance,vertex_alpha)
    return np.clip(value[:,:3]*(weights@intensity)[:,None],0,1),coverage


def _draw_textured(rgba,depth,surface,tri,intensity,uv,vertex_color,available_bytes):
    """Draw one OPAQUE or MASK triangle and report whether it sampled the texture."""
    found=_textured_coverage(tri,rgba.shape[1],rgba.shape[0],available_bytes)
    if found is None:return False
    window,weights,z,inside=found;region=depth[window];mask=inside&(z>region)
    if not np.any(mask):return False
    linear,coverage=_shade_textured(surface,tri,intensity,uv,vertex_color,weights,window,mask)
    if surface.alpha_mode=='MASK':
        mask[mask]=coverage;linear=linear[coverage]
    rgba[window][mask]=np.rint(np.column_stack([_encode_srgb(linear),np.ones(len(linear))])*255).astype(np.uint8)
    region[mask]=z[mask]
    return True


def _draw_flat(rgba,depth,tri,colors,alpha,available_bytes):
    found=_triangle_window(tri,rgba.shape[1],rgba.shape[0])
    if found is None:return
    window,den=found;rows,columns=window
    tile_pixels=int(available_bytes//_FLAT_TRIANGLE_BYTES_PER_PIXEL)
    require(tile_pixels>0,'RIG_RENDER_BUDGET',
            'Triangle rasterization exceeds the remaining processing memory budget.')
    # Keep full rows when possible. Use columns as well if even one row cannot fit.
    tile_width=min(columns.stop-columns.start,tile_pixels)
    tile_height=tile_pixels//tile_width
    for y in range(rows.start,rows.stop,tile_height):
        for x in range(columns.start,columns.stop,tile_width):
            tile=(slice(y,min(y+tile_height,rows.stop)),slice(x,min(x+tile_width,columns.stop)))
            _draw_flat_tile(rgba,depth,tri,colors,alpha,den,tile)


def _draw_flat_tile(rgba,depth,tri,colors,alpha,den,window):
    (wa,wb,wc),z,inside=_coverage(tri,window,den,precise_depth=depth.dtype==np.float64);region=depth[window];mask=inside&(z>region)
    if not np.any(mask):return
    color=wa[:,:,None]*colors[0]+wb[:,:,None]*colors[1]+wc[:,:,None]*colors[2]
    rgba[window][:,:,:3][mask]=np.clip(color[mask],0,255).astype(np.uint8)
    rgba[window][:,:,3][mask]=alpha;region[mask]=z[mask]


def _require_blend_memory(used,available_bytes):
    require(used<=available_bytes,'RIG_RENDER_BUDGET',
            'Overlapping transparent surfaces exceed the processing memory budget.')


def _blend_triangle(depth,surface,tri,intensity,uv,vertex_color,available_bytes):
    height,width=depth.shape
    found=_textured_coverage(tri,width,height,available_bytes)
    if found is None:return None,False
    window,weights,z,_=found;mask=_owned_pixels(tri,window)&(z>depth[window])
    if not np.any(mask):return None,False
    linear,alpha=_shade_textured(surface,tri,intensity,uv,vertex_color,weights,window,mask)
    alpha=alpha.astype(np.float32)
    keep=alpha>0
    visible=np.count_nonzero(keep)
    if not visible:return None,True
    _require_blend_memory(visible*_FRAGMENT_BYTES+_FRAGMENT_TRIANGLE_BYTES,available_bytes)
    rows,columns=np.nonzero(mask);pixel=(rows+window[0].start)*width+columns+window[1].start
    colors=np.empty((visible,4),dtype=np.float32)
    colors[:,:3]=linear[keep];colors[:,3]=alpha[keep]
    return (pixel[keep],z[mask][keep],colors),True


def _blend_fragments(depth,items,available_bytes):
    """Collect visible fragments and report whether any texture samples were taken."""
    fragments=[];count=0;retained_bytes=0;sampled=False
    for surface,screen,intensity,uv,vertex_colors,triangles in items:
        for triangle in triangles:
            vertex_color=None if vertex_colors is None else vertex_colors[triangle]
            fragment,did_sample=_blend_triangle(depth,surface,screen[triangle],intensity[triangle],uv[triangle],
                                                vertex_color,available_bytes-retained_bytes)
            sampled|=did_sample
            if fragment is None:continue
            count+=len(fragment[0])
            retained_bytes=count*_FRAGMENT_BYTES+(len(fragments)+1)*_FRAGMENT_TRIANGLE_BYTES
            # Joining can hold both copies of all fragments. This also covers the depth sort.
            _require_blend_memory(retained_bytes+count*_FRAGMENT_BYTES,available_bytes)
            fragments.append(fragment)
    return fragments,sampled


def _composite_layers(linear,total,color,start,layers):
    """Blend each pixel's run of far-to-near fragments into its linear RGB and alpha.

    Pixels are visited deepest first, so the work follows the number of fragments
    and not the number of pixels times the deepest overlap.
    """
    deepest=np.argsort(-layers,kind='stable');start=start[deepest];finished=-layers[deepest]
    under_color=linear[deepest];under_alpha=total[deepest]
    for layer in range(-finished[0]):
        active=np.searchsorted(finished,-layer)
        source=color[start[:active]+layer];alpha=source[:,3].astype(np.float64)
        # Every stored fragment has positive alpha even after conversion to float32.
        under=under_alpha[:active]*(1-alpha);coverage=alpha+under
        under_alpha[:active]=coverage
        under_color[:active]=(source[:,:3]*alpha[:,None]+under_color[:active]*under[:,None])/coverage[:,None]
    linear[deepest]=under_color;total[deepest]=under_alpha


def _draw_blended(rgba,depth,items,available_bytes):
    """Composite BLEND triangles over the opaque image in exact depth order at every pixel."""
    fragments,sampled=_blend_fragments(depth,items,available_bytes)
    if not fragments:return sampled
    pixel,z,color=(np.concatenate(part) for part in zip(*fragments));del fragments
    order=np.lexsort((z,pixel));del z
    pixel=pixel[order];color=color[order];del order
    # Find runs directly in the sorted pixel indices.
    first=np.empty(len(pixel),dtype=bool);first[0]=True
    np.not_equal(pixel[1:],pixel[:-1],out=first[1:])
    start=np.flatnonzero(first);del first
    used=pixel[start];del pixel
    layers=np.diff(start,append=len(color))
    _require_blend_memory(color.nbytes+len(used)*_BLEND_WORK_BYTES_PER_PIXEL,available_bytes)
    # Source-over in linear light with straight alpha, as the output PNG stores it.
    flat=rgba.reshape(-1,4)
    linear=_LINEAR[flat[used,:3]];total=flat[used,3]/255
    _composite_layers(linear,total,color,start,layers)
    flat[used]=np.rint(np.column_stack([_encode_srgb(np.clip(linear,0,1)),np.clip(total,0,1)])*255).astype(np.uint8)
    return sampled


def _validate_dimensions(width,height):
    require(type(width) is int and type(height) is int and 64<=width<=2048 and 64<=height<=2048,
            'RIG_RENDER_SIZE','Use dimensions from 64 to 2048 pixels.')


def _deformation_bytes(rig):
    """Peak working memory for evaluate_deformation(rig, pose, normals=True)."""
    prior=0;peak=0
    for mesh in rig.geometry.meshes:
        vertices=len(mesh.positions);faces=len(mesh.triangles)
        skin=rig.weights.get(mesh.id)
        influences=skin.indices.shape[1] if skin is not None else 0
        joints=len(skin.joints) if skin is not None else 0
        chunk=min(vertices,_SKIN_CHUNK_VERTICES)
        # In deform_mesh, prior meshes retain positions+normals (48 B/v), the
        # current mesh holds input copy+output (48 B/v) plus joint matrices.
        # The next gather can be another influence or the next vertex chunk.
        # Allow a float64 palette and transformed XYZ (128+24 B) for each
        # side of the overlap, or the single pass with arithmetic temporaries.
        next_chunk=chunk if influences>1 else min(chunk,vertices-chunk)
        chunk_bytes=max(192*chunk,152*(chunk+next_chunk)) if influences else 0
        skin_peak=(prior+vertices)*48+joints*128+chunk_bytes
        # In vertex_normals, gathered edges and cross product scale with faces,
        # while the normal output and lengths scale with vertices.
        normal_peak=prior*48+vertices*24+max(faces*128,faces*24+vertices*32)
        peak=max(peak,skin_peak,normal_peak)
        prior+=vertices
    return peak


def _preview_buffers(rig,width,height,textured,texture_bytes,retained_frame_bytes,memory_bytes):
    # Textured passes compare against the same precision used to compute fragment depth.
    depth_type=np.dtype(np.float64 if textured else np.float32)
    live_bytes=(retained_frame_bytes+texture_bytes+width*height*(4+depth_type.itemsize)
                +rig.geometry.vertex_count*_PREVIEW_BYTES_PER_VERTEX)
    # Deformation and normal generation precede the framebuffer.
    require(retained_frame_bytes+texture_bytes+_deformation_bytes(rig)<=memory_bytes,
            'RIG_RENDER_BUDGET','Deformation exceeds the processing memory budget.')
    available_bytes=memory_bytes-live_bytes
    require(available_bytes>=0,'RIG_RENDER_BUDGET','Preview buffers exceed the processing memory budget.')
    return depth_type,available_bytes


def render_rig_preview(rig,destination=None,*,clip=None,time=0.,pose=None,width=512,height=512,
                       camera='three-quarter',transparent=False,skeleton=False,bounds=None,surfaces=None,
                       retained_frame_bytes=0,memory_bytes=None):
    """Render a Pillow image within the manifest and any smaller caller memory cap."""
    _validate_dimensions(width,height)
    require(camera in ('front','side','back','three-quarter'),'RIG_CAMERA','Unknown camera view.')
    memory_bytes=_memory_budget(rig,memory_bytes)
    if surfaces is None:surfaces=_prepare_surfaces(rig,width,height,retained_frame_bytes=retained_frame_bytes,memory_bytes=memory_bytes)
    cached_images={id(surface.pixels):surface.pixels for surface in surfaces.values()}
    texture_bytes=sum(pixels.nbytes for pixels in cached_images.values())
    depth_type,available_bytes=_preview_buffers(rig,width,height,bool(surfaces),texture_bytes,
                                                retained_frame_bytes,memory_bytes)
    if pose is None:pose=evaluate_animation(rig,clip,time)['pose'] if clip else neutral_pose(rig.skeleton)
    evaluated=evaluate_deformation(rig,pose,normals=True)
    if bounds is None:
        all_points=np.concatenate([v['positions'] for v in evaluated.values()])
        original=np.concatenate([m.positions for m in rig.geometry.meshes]);lower=np.minimum(original.min(axis=0),all_points.min(axis=0));upper=np.maximum(original.max(axis=0),all_points.max(axis=0))
        del all_points,original
    else:lower,upper=np.asarray(bounds)
    center=(lower+upper)*.5
    eye={'front':[0,0,1],'side':[1,0,0],'back':[0,0,-1],'three-quarter':[2.3,1.1,3.8]}[camera]
    forward=unit(eye);right=unit(np.cross([0,1,0],forward));up=np.cross(forward,right)
    basis=np.stack([right,up,forward],axis=1)
    corners=np.array([[x,y,z] for x in (lower[0],upper[0]) for y in (lower[1],upper[1]) for z in (lower[2],upper[2])]);view=(corners-center)@basis
    extent=np.maximum(np.ptp(view[:,:2],axis=0),.1);scale=min(width*.78/extent[0],height*.80/extent[1])
    def project(points):
        value=(np.asarray(points)-center)@basis
        return np.column_stack([width*.5+value[:,0]*scale,height*.49-value[:,1]*scale,value[:,2]])
    rgba=np.zeros((height,width,4),dtype=np.uint8)
    if not transparent:
        top=np.array([17,26,39]);bottom=np.array([32,48,63])
        rgba[:,:,:3]=(top[None,None,:]+(bottom-top)[None,None,:]*np.linspace(0,1,height)[:,None,None]).astype(np.uint8);rgba[:,:,3]=255
    depth=np.full((height,width),-np.inf,dtype=depth_type)
    light=unit([-1,2,3]);blended=[];sampled=False
    for mesh in rig.geometry.meshes:
        positions=evaluated[mesh.id]['positions'];normals=evaluated[mesh.id]['normals'];screen=project(positions)
        intensity=.30+.70*np.maximum(0,normals@light);surface=surfaces.get(mesh.material)
        if surface is not None:
            uv=surface.coordinates(mesh);vertex_colors=mesh.attributes.get('COLOR_0')
            if surface.alpha_mode=='BLEND':blended.append((surface,screen,intensity,uv,vertex_colors,mesh.triangles));continue
            for triangle in mesh.triangles:
                vertex_color=None if vertex_colors is None else vertex_colors[triangle]
                sampled|=_draw_textured(rgba,depth,surface,screen[triangle],intensity[triangle],uv[triangle],
                                         vertex_color,available_bytes)
            continue
        material=rig.geometry.materials[mesh.material];base=np.array(material.get('pbrMetallicRoughness',{}).get('baseColorFactor',[.7,.7,.7,1.]))
        # Positions, normals, screen, intensity and output use 104 of the
        # reserved 144 bytes/vertex. The sRGB input, both branches, result
        # and mask need 99 bytes per vertex in the current chunk.
        colors=np.empty((len(intensity),3),dtype=np.float64)
        chunk=min(8192,max(1,len(intensity)//3))
        for start in range(0,len(intensity),chunk):
            block=slice(start,start+chunk)
            colors[block]=_encode_srgb(np.clip(base[:3]*intensity[block,None],0,1))*255
        alpha=round(base[3]*255)
        for triangle in mesh.triangles:
            _draw_flat(rgba,depth,screen[triangle],colors[triangle],alpha,available_bytes)
    if blended:sampled|=_draw_blended(rgba,depth,blended,available_bytes)
    result=Image.fromarray(rgba)
    result.info['texture_shading']='base-color-texture' if sampled else 'base-color-only'
    if skeleton:
        draw=ImageDraw.Draw(result);world=evaluate_fk(rig.skeleton,pose)
        for bone in rig.skeleton['bones']:
            if bone['parent']:
                p=project([world[bone['parent']][:3,3],world[bone['id']][:3,3]])
                draw.line([tuple(p[0,:2]),tuple(p[1,:2])],fill=(255,195,91,230),width=2)
    if destination:
        target=Path(destination);target.parent.mkdir(parents=True,exist_ok=True);result.save(target)
    return result


def _prepare_surfaces(rig,width,height,*,retained_frame_bytes=0,memory_bytes=None,check_deadline=None):
    """Admit texture and preview budgets before decoding assigned surfaces once."""
    budget=_memory_budget(rig,memory_bytes)
    sizes=_texture_sizes(rig,_textured_materials(rig.geometry).values(),memory_bytes=budget,
                         retained_frame_bytes=retained_frame_bytes)
    _preview_buffers(rig,width,height,bool(sizes),_cache_bytes(rig,sizes),retained_frame_bytes,budget)
    return _load_surfaces(rig,sizes=sizes,check_deadline=check_deadline)


def _frame_bounds(rig,pose,lower,upper):
    """Expand bounds for one pose and release deformed vertex arrays on return."""
    for value in evaluate_deformation(rig,pose).values():
        lower=np.minimum(lower,value['positions'].min(axis=0))
        upper=np.maximum(upper,value['positions'].max(axis=0))
    return lower,upper


def render_pose_sheet(rig,destination,*,cell=320):
    clips=list(rig.clips);require(clips,'RIG_RENDER_ANIMATION','Pose sheet needs executable animations.')
    _validate_dimensions(cell,cell)
    columns=3;rows=math.ceil(len(clips)/columns)
    size=(columns*cell,rows*(cell+50)+76)
    sheet_bytes=math.prod(size)*4
    surfaces=_prepare_surfaces(rig,cell,cell,retained_frame_bytes=sheet_bytes)
    sheet=Image.new('RGB',size,(13,21,32))
    draw=ImageDraw.Draw(sheet)
    try:
        font=ImageFont.truetype('DejaVuSans.ttf',18);title=ImageFont.truetype('DejaVuSans.ttf',25)
    except OSError:font=title=ImageFont.load_default()
    draw.text((22,14),rig.manifest['id'].replace('-',' ').title(),font=title,fill='#f0f5f7')
    draw.text((22,48),'REAL TRIANGLE DEFORMATION  /  SYNTHETIC ENGINEERING FIXTURE',font=font,fill='#8ca8bb')
    samples=[];sampled=False
    for i,name in enumerate(clips):
        t=.75 if 'blink' in name else .32 if 'wing' in name else .5 if name in ('head-turn','gaze') else .65 if name in ('walk','trot','tail-wag') else 1.
        t=min(t,rig.clips[name]['duration']);x=(i%columns)*cell;y=76+(i//columns)*(cell+50)
        picture=render_rig_preview(rig,clip=name,time=t,width=cell,height=cell,surfaces=surfaces,
                                   retained_frame_bytes=sheet_bytes)
        sampled|=picture.info['texture_shading']=='base-color-texture'
        sheet.paste(picture.convert('RGB'),(x,y));draw.text((x+14,y+cell+10),name.replace('-',' ').title()+f'  ·  {t:.2f}s',font=font,fill='#d8e6ee')
        del picture
        samples.append(dict(clip=name,time=t))
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);sheet.save(destination)
    return dict(path=str(destination),sha256=sha256(destination),rig_sha256=rig_signature(rig.manifest),samples=samples,
                renderer='CPU z-buffer over native skinned triangles',
                texture_shading='base-color-texture' if sampled else 'base-color-only',visual_review='pending')


def render_frame_sequence(rig,destination,*,clip,fps=12,width=256,height=256,camera='three-quarter',transparent=True):
    require(clip in rig.clips,'RIG_CLIP','Unknown clip.')
    require(type(fps) is int and 1<=fps<=rig.manifest['limits']['fps'],'RIG_FRAME_RATE','Frame rate exceeds the limit.')
    _validate_dimensions(width,height)
    destination=Path(destination);require(not destination.exists(),'RIG_RENDER_EXISTS','Use a new output directory.')
    duration=rig.clips[clip]['duration'];count=int(math.ceil(duration*fps))
    deadline=clock.monotonic()+rig.manifest['limits']['timeout_seconds']
    def check_deadline(*,preserved=False):
        extra={'preserved':str(destination)} if preserved else {}
        require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.',**extra)
    sizes=_texture_sizes(rig,_textured_materials(rig.geometry).values())
    texture_bytes=_cache_bytes(rig,sizes)
    require(count*width*height*4*3+rig.geometry.vertex_count*_PREVIEW_BYTES_PER_VERTEX+texture_bytes<=rig.manifest['limits']['memory_bytes'],
            'RIG_RENDER_BUDGET','Frame sequence exceeds its estimated processing memory budget.')
    _preview_buffers(rig,width,height,bool(sizes),texture_bytes,(count-1)*width*height*4,_memory_budget(rig))
    surfaces=_load_surfaces(rig,sizes=sizes,check_deadline=check_deadline)
    check_deadline()
    destination.mkdir(parents=True);frames=[];images=[]
    lower=np.full(3,np.inf);upper=np.full(3,-np.inf)
    for i in range(count):
        check_deadline(preserved=True)
        pose=evaluate_animation(rig,clip,i/fps)['pose']
        lower,upper=_frame_bounds(rig,pose,lower,upper)
    bounds=[lower.tolist(),upper.tolist()]
    for i in range(count):
        check_deadline(preserved=True)
        pose=evaluate_animation(rig,clip,i/fps)['pose']
        name=f'frame-{i:04d}.png';image=render_rig_preview(rig,destination/name,pose=pose,width=width,height=height,
                                                        camera=camera,transparent=transparent,bounds=bounds,surfaces=surfaces,
                                                        retained_frame_bytes=i*width*height*4)
        frames.append(dict(path=name,sha256=sha256(destination/name),time=i/fps,duration=min(1/fps,duration-i/fps)));images.append(image)
    check_deadline(preserved=True)
    if images:images[0].save(destination/'animation.webp',save_all=True,append_images=images[1:],duration=round(1000/fps),loop=0,lossless=True)
    report=dict(schema_version=1,kind='hatch-3d-rendered-frames',rig_sha256=rig_signature(rig.manifest),
                source_sha256=rig.manifest['source']['sha256'],fixture=rig.manifest['source']['fixture'],
                clip=clip,fps=fps,duration=duration,width=width,height=height,camera=camera,bounds=bounds,
                transparent=transparent,frames=frames,review_status='pending',
                note='Derived 2D frames retain 3D provenance; existing 2D packaging and visual review gates still apply.')
    atomic_json(destination/'frames.json',report);return report
