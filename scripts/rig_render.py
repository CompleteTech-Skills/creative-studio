"""Deterministic CPU triangle renderer for inspectable poses and transparent frames.

Uses real evaluated mesh vertices and a z-buffer. The portable CPU renderer uses
material base colors and embedded base-color textures, without full PBR shading.
"""
from __future__ import annotations
import math
import tempfile
import time as clock
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rig_animation import evaluate_animation
from rig_contracts import merge_limits
from rig_errors import RigError, atomic_json, require, sha256
from rig_load_limits import JpegWork, image_dimensions
from rig_math import unit
from rig_models import rig_signature
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation


def _save_before_deadline(image, target, check_deadline, **options):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        image.save(temporary, **options)
        check_deadline()
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _depth_plane(centered, basis, pixel_grid):
    """Exact depth at pixel (0, 0) and increments per column and row."""
    a, b, c = centered
    u = [x-y for x,y in zip(b,a)]
    v = [x-y for x,y in zip(c,a)]
    normal = [u[i]*v[j]-u[j]*v[i] for i,j in ((1,2),(2,0),(0,1))]
    def dot(vector):
        return sum(n*x for n,x in zip(normal,vector))
    right, up, forward = map(dot, basis)
    if not forward:
        return None
    first_x, first_y, pixel_size = pixel_grid
    start = (dot(a) - right*first_x - up*first_y) / forward
    return start, -right*pixel_size/forward, up*pixel_size/forward


def _integer_plane(start, dx, dy):
    unit = math.lcm(start.denominator, dx.denominator, dy.denominator)
    return int(start*unit), int(dx*unit), int(dy*unit), unit


def _depth_test(mask, region, z, rank, depths, ranks, errors, plane_for, *, behind=False):
    """Keep nearer fragments, or those after the previous layer when peeling."""
    other = ranks[region]
    delta = z - depths[region]
    passed = delta < 0 if behind else delta > 0
    # An empty buffer has rank -1 and infinite depth. A face cannot be
    # behind itself, even when two consecutive passes evaluate the same tile.
    uncertain = mask & (other >= 0) & (other != rank) & (abs(delta) <= errors[rank] + errors[other])
    if np.any(uncertain):
        rows, cols = np.nonzero(uncertain)
        previous = other[uncertain]
        for old in np.unique(previous):
            select = previous == old
            y, x = rows[select], cols[select]
            # Subtract before rounding. The common denominator is positive,
            # so only the integer numerator at each pixel center is needed.
            base, dx, dy, _ = _integer_plane(*(a-b for a,b in zip(plane_for(rank),plane_for(int(old)))))
            diff = base + dx*(x+region[1].start).astype(object) + dy*(y+region[0].start).astype(object)
            if behind:
                passed[y,x] = (diff < 0) | ((diff == 0) & (rank > old))
            else:
                # Candidates arrive in rank order. Earlier faces win ties,
                # including opaque faces before any blended face.
                passed[y,x] = diff > 0
    mask &= passed


def _texel_sampler(view_tri, values, size, mode, pixel_grid):
    """Build one affine texel coordinate over integer pixel indices."""
    def wrap(scaled, unit):
        # The exact path keeps the denominator through reflection and repeat.
        extent = size * unit
        if mode == 33071:
            scaled = np.clip(scaled, 0, extent)
        elif mode == 33648:
            phase = scaled % (2 * extent)
            scaled = np.minimum(phase, 2 * extent - phase)
        else:
            scaled = scaled % extent
        if unit != 1:
            scaled = scaled // unit
        return np.minimum(scaled, size - 1).astype(np.intp)

    # Use Python integers before any arithmetic. Float conversion can lose
    # mirror parity, and subtracting unsigned NumPy scalars can wrap.
    scalar = int if values.dtype.kind in 'iu' else float
    if size == 1 or values[0] == values[1] == values[2]:
        value = Fraction(scalar(values[0])) * size
        index = wrap(np.array([value.numerator], dtype=object), value.denominator)[0]
        return lambda x, y, mask: np.full(x.shape, index, dtype=np.intp)

    # Solve exactly once so cancellation in the determinant or gradients
    # cannot affect the error bound for evaluating the plane.
    (ax, ay), (bx, by), (cx, cy) = view_tri
    a, b, c = (Fraction(scalar(v)) * size for v in values)
    det = (bx-ax)*(cy-ay) - (cx-ax)*(by-ay)
    if not det:
        return None
    dx = ((b-a)*(cy-ay) - (c-a)*(by-ay)) / det
    dy = ((c-a)*(bx-ax) - (b-a)*(cx-ax)) / det
    # Map pixel centers into the unscaled view. Rows increase downwards.
    first_x, first_y, pixel_size = pixel_grid
    start = a + dx*(first_x-ax) + dy*(first_y-ay)
    dx, dy = dx*pixel_size, -dy*pixel_size
    base, step_x, step_y, unit = _integer_plane(start, dx, dy)

    def exact(x, y):
        scaled = base + step_x*x.astype(object) + step_y*y.astype(object)
        return wrap(scaled, unit)

    # At 2**52 binary64 spacing reaches one texel. Check before conversion
    # so even the largest finite UVs cannot overflow here or at pixel indices
    # up to 2047 during evaluation.
    if max(abs(base), abs(step_x), abs(step_y)) >= unit * 2**52:
        return lambda x, y, mask: exact(x, y)
    offset, gx, gy = map(float, (start, dx, dy))

    def sample(x, y, mask):
        x_term, y_term = gx*x, gy*y
        scaled = offset + x_term + y_term
        # Bound roundoff before the terms cancel, including wrapping a
        # negative value into a period of up to twice the texture size.
        error = 8*np.finfo(float).eps*(abs(offset) + abs(x_term) + abs(y_term) + size)
        uncertain = mask & (abs(scaled - np.rint(scaled)) <= error)
        indices = wrap(scaled, 1)
        if np.any(uncertain):
            # Python integers keep even sub-ulp offsets on the correct side.
            indices[uncertain] = exact(x[uncertain], y[uncertain])
        return indices
    return sample


def _minimum_alpha(factor,cutoff,maximum):
    # Decimal material values define equality. Round only the final texel threshold.
    if cutoff==0:return 0
    if factor==0:return maximum+1
    return min(maximum+1,math.ceil(maximum*Fraction(str(cutoff))/Fraction(str(factor))))


def _check_render_size(width,height):
    require(type(width) is int and type(height) is int and 64<=width<=2048 and 64<=height<=2048,
            'RIG_RENDER_SIZE','Use dimensions from 64 to 2048 pixels.')


class PreviewMemoryError(RigError):
    """Preview workspace refusal, distinct from source and pixel limits."""


def _preview_budget(rig,width,height,reserved_bytes,memory_bytes=None):
    # Reserve space for frame arrays, geometry/deformation and bounded shading tiles.
    mesh_bytes=sum(m.positions.nbytes + m.triangles.nbytes + sum(a.nbytes for a in m.attributes.values()) + sum(a.nbytes for morph in m.morphs.values() for a in morph.values()) for m in rig.geometry.meshes)
    mesh_bytes+=sum(sum(getattr(w,k).nbytes for k in ('indices','weights','inverse_bind','locked') if hasattr(w,k)) for w in getattr(rig,'weights',{}).values())
    # RGBA, depth, face IDs and output copies need no depth-peeling or compositing arrays.
    has_blend=any(rig.geometry.materials[m.material].get('alphaMode')=='BLEND' for m in rig.geometry.meshes)
    frame_bytes=width*height*(256 if has_blend else 32)
    fixed=(frame_bytes + mesh_bytes*8 + 256*sum(len(m.triangles) for m in rig.geometry.meshes)
           + sum(len(image.data) for image in rig.geometry.images) + reserved_bytes)
    budget=rig.manifest['limits']['memory_bytes']
    if memory_bytes is not None:
        budget=min(budget,memory_bytes)
    if fixed+1024>budget:
        raise PreviewMemoryError('RIG_RENDER_BUDGET','Preview exceeds its estimated processing memory budget.')
    return budget,fixed


def render_rig_preview(rig,destination=None,*,clip=None,time=0.,pose=None,width=512,height=512,
                       camera='three-quarter',transparent=False,skeleton=False,bounds=None, deadline=None, _reserved_bytes=0,
                       _allow_texture_fallback=False, memory_bytes=None):
    _check_render_size(width,height)
    require(camera in ('front','side','back','three-quarter'),'RIG_CAMERA','Unknown camera view.')
    if deadline is None:deadline=clock.monotonic()+rig.manifest['limits'].get('timeout_seconds',30)
    def check_deadline():
        require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.')
    check_deadline()
    budget,fixed=_preview_budget(rig,width,height,_reserved_bytes,memory_bytes)
    if pose is None:pose=evaluate_animation(rig,clip,time)['pose'] if clip else neutral_pose(rig.skeleton)
    evaluated=evaluate_deformation(rig,pose,normals=True)
    all_points=np.concatenate([v['positions'] for v in evaluated.values()])
    if bounds is None:
        original=np.concatenate([m.positions for m in rig.geometry.meshes]);lower=np.minimum(original.min(axis=0),all_points.min(axis=0));upper=np.maximum(original.max(axis=0),all_points.max(axis=0))
    else:lower,upper=np.asarray(bounds)
    center=(lower+upper)*.5
    eye={'front':[0,0,1],'side':[1,0,0],'back':[0,0,-1],'three-quarter':[2.3,1.1,3.8]}[camera]
    forward=unit(eye);right=unit(np.cross([0,1,0],forward));up=np.cross(forward,right)
    basis=np.stack([right,up,forward],axis=1)
    corners=np.array([[x,y,z] for x in (lower[0],upper[0]) for y in (lower[1],upper[1]) for z in (lower[2],upper[2])]);view=(corners-center)@basis
    extent=np.maximum(np.ptp(view[:,:2],axis=0),.1);scale=min(width*.78/extent[0],height*.80/extent[1])
    # Keep vertices and pixel centers relative to the viewport origin. Adding
    # it to narrow faces can round the two edges unevenly and shift UV seams.
    origin_x,origin_y=width*.5,height*.49
    def project(points):
        value=(np.asarray(points)-center)@basis
        return np.column_stack([value[:,0]*scale,-value[:,1]*scale,value[:,2]])
    rgba=np.zeros((height,width,4),dtype=np.uint8)
    if not transparent:
        top=np.array([17,26,39]);bottom=np.array([32,48,63])
        rgba[:,:,:3]=(top[None,None,:]+(bottom-top)[None,None,:]*np.linspace(0,1,height)[:,None,None]).astype(np.uint8);rgba[:,:,3]=255
    depth=np.full((height,width),-np.inf,dtype=np.float64);light=unit([-1,2,3])
    # Plan the whole frame before decoding. Scene imports can omit all sampling
    # when its workspace would exceed the budget, without mixing shading modes.
    limits=merge_limits(rig.manifest['limits'])
    jpeg_work = JpegWork(native_compatibility=True)
    texture_budget=int(budget-fixed-1024)
    bindings={}; planned={}; texture_bytes=0; peak=0
    for mesh in rig.geometry.meshes:
        check_deadline()
        pbr=rig.geometry.materials[mesh.material].get('pbrMetallicRoughness',{})
        info=pbr.get('baseColorTexture')
        if info and info.get('texCoord',0)==0 and not info.get('extensions') and 'TEXCOORD_0' in mesh.attributes:
            binding=rig.geometry.textures[info['index']]
            bindings[mesh.id]=binding
            index=binding['source']
            if index in planned:continue
            data=rig.geometry.images[index].data
            w, h = image_dimensions(data, jpeg_work)
            pixels = w * h
            require(len(data)<=limits['source_bytes'] and 0<pixels<=16_777_216,
                    'RIG_LIMIT_TEXTURE','Texture exceeds the source or pixel limit.')
            is_png=data.startswith(b'\x89PNG')
            png16=is_png and data[24]==16
            # Native verification reserves half its budget for 16 bytes/pixel.
            # Include encoded buffers and the larger lossless PNG16 workspace.
            workspace=(160 if png16 else 32)*pixels + 2*len(data)
            if is_png and workspace<=texture_budget:
                from rig_import import png_metadata_workspace
                workspace+=png_metadata_workspace(data,texture_budget-workspace,check_deadline)
            retained=pixels*(8 if png16 else 4)
            planned[index]=(png16,workspace,retained)
    # Release the largest temporary workspaces first, breaking ties by image index.
    def decode_priority(index):
        _,workspace,retained=planned[index]
        return retained-workspace,index
    decode_order=sorted(planned,key=decode_priority)
    for index in decode_order:
        _,workspace,retained=planned[index]
        peak=max(peak,texture_bytes+workspace)
        texture_bytes+=retained
    fallback=peak>texture_budget
    if fallback:
        if not _allow_texture_fallback:
            raise PreviewMemoryError('RIG_LIMIT_TEXTURE','Decoded textures exceed the memory budget.')
        bindings.clear();decode_order.clear();texture_bytes=0
    textures={}
    for index in decode_order:
        from rig_import import verified_texture
        from lookdev_textures import png16_samples, texture_rgba8
        png16,workspace,_=planned[index]
        check_deadline()
        source=rig.geometry.images[index]
        with verified_texture(source.data, dict(limits, memory_bytes=workspace)) as (image, mime):
            require(mime == source.mime_type, 'RIG_TEXTURE_FORMAT', 'Texture MIME does not match its actual bytes.')
            check_deadline()
            if png16:
                textures[index],_=png16_samples(source.data,check_deadline)
            else:
                textures[index]=np.asarray(texture_rgba8(image,source.data)).copy()
        del image  # The next decoder's workspace excludes prior metadata.

    thresholds={}; textured=False; opaque=[]; blended=[]
    for mesh in rig.geometry.meshes:
        check_deadline()
        positions=evaluated[mesh.id]['positions'];normals=evaluated[mesh.id]['normals'];screen=project(positions)
        material=rig.geometry.materials[mesh.material];pbr=material.get('pbrMetallicRoughness',{})
        base=np.array(pbr.get('baseColorFactor',[1.,1.,1.,1.] if pbr.get('baseColorTexture') else [.7,.7,.7,1.]))
        intensity=.30+.70*np.maximum(0,normals@light)
        colors=np.clip(base[:3][None,:]*intensity[:,None],0,1)
        texture=None; sampler={}
        if mesh.id in bindings:
            binding=bindings[mesh.id]
            texture=textures[binding['source']]
            if 'sampler' in binding:sampler=rig.geometry.samplers[binding['sampler']]
        maximum=65535 if texture is not None and texture.dtype==np.uint16 else 255
        if texture is not None and material.get('alphaMode')=='MASK' and mesh.material not in thresholds:
            thresholds[mesh.material]=_minimum_alpha(base[3],material.get('alphaCutoff',.5),maximum)
        item=(mesh,screen,material,base,colors,intensity,texture,sampler,maximum)
        (blended if material.get('alphaMode','OPAQUE')=='BLEND' else opaque).append(item)

    tile_pixels=min(1024,(budget-fixed-texture_bytes)//1024)
    if tile_pixels<1:
        raise PreviewMemoryError('RIG_RENDER_BUDGET','Preview has no space for raster work.')
    tile_side=max(1,int(math.sqrt(tile_pixels)))

    exact_center = [Fraction(float(x)) for x in center]
    exact_basis = [list(map(Fraction, axis)) for axis in basis.T]
    pixel_size = 1 / Fraction(scale)
    pixel_grid = ((Fraction(.5)-Fraction(origin_x))*pixel_size,
                  (Fraction(origin_y)-Fraction(.5))*pixel_size, pixel_size)

    def centered_points(mesh, triangle):
        points = evaluated[mesh.id]['positions'][triangle]
        return [[Fraction(float(x))-y for x,y in zip(point,exact_center)] for point in points]

    # Preserve opaque submission order, then rank blends by mesh ID and
    # triangle index. Keep only a bounded cache of the rational planes.
    faces = [(item,i) for item in opaque for i in range(len(item[0].triangles))]
    blend_start = len(faces)
    faces.extend((item,i) for item in sorted(blended,key=lambda item:item[0].id)
                 for i in range(len(item[0].triangles)))
    errors = np.zeros(len(faces)+1)  # Last entry is for empty pixels (-1).
    depth_id = np.full((height,width),-1,dtype=np.int64)

    @lru_cache(maxsize=64)
    def plane_for(rank):
        item, index = faces[rank]
        mesh = item[0]
        return _depth_plane(centered_points(mesh,mesh.triangles[index]), exact_basis, pixel_grid)

    def fragments(item,triangle,rank):
        nonlocal textured
        mesh,screen,material,base,colors,intensity,texture,sampler,maximum=item
        # Equivalent faces must use the same arithmetic even across meshes
        # with different vertex numbering or winding.
        tri=screen[triangle]
        order=np.lexsort((tri[:,1],tri[:,0]))
        triangle=triangle[order]
        tri=tri[order]
        x0=max(0,int(np.floor(tri[:,0].min()+origin_x)));x1=min(width-1,int(np.ceil(tri[:,0].max()+origin_x)))
        y0=max(0,int(np.floor(tri[:,1].min()+origin_y)));y1=min(height-1,int(np.ceil(tri[:,1].max()+origin_y)))
        if x1<x0 or y1<y0:return
        a,b,c=tri;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-10:return
        plane = plane_for(rank)
        if plane is None:return
        z0, zx, zy = map(float,plane)
        # Bound coefficient rounding, multiplies and additions before
        # cancellation, over every pixel where this face can be stored.
        magnitude = abs(z0) + abs(zx)*x1 + abs(zy)*y1
        errors[rank] = 8*np.finfo(float).eps*magnitude + np.finfo(float).tiny
        if texture is not None:
            centered = centered_points(mesh,triangle)
            uv=mesh.attributes['TEXCOORD_0'][triangle]
            h,w=texture.shape[:2]
            # Rounding each projected vertex separately can split an affine
            # mask edge at a triangle boundary. Share the exact view for U and V.
            view_tri = [[sum(x*y for x,y in zip(point,axis)) for axis in exact_basis[:2]]
                        for point in centered]
            sample_u=_texel_sampler(view_tri,uv[:,0],w,sampler.get('wrapS',10497),pixel_grid)
            sample_v=_texel_sampler(view_tri,uv[:,1],h,sampler.get('wrapT',10497),pixel_grid)
            if sample_u is None or sample_v is None:return
        for ty0 in range(y0,y1+1,tile_side):
            for tx0 in range(x0,x1+1,tile_side):
                check_deadline()
                ty1=min(y1,ty0+tile_side-1);tx1=min(x1,tx0+tile_side-1)
                rows,cols=np.mgrid[ty0:ty1+1,tx0:tx1+1]
                xs=cols+.5-origin_x;ys=rows+.5-origin_y
                wa=((b[1]-c[1])*(xs-c[0])+(c[0]-b[0])*(ys-c[1]))/den
                wb=((c[1]-a[1])*(xs-c[0])+(a[0]-c[0])*(ys-c[1]))/den;wc=1-wa-wb
                # Evaluate shared edges from the same endpoint in both triangles.
                # The tolerance is in screen space, independent of triangle area.
                def owns(p,q):
                    if den<0:p,q=q,p
                    dx=q[0]-p[0];dy=q[1]-p[1]
                    inclusive=dy<0 or (dy==0 and dx>0)
                    if (p[0],p[1])>(q[0],q[1]):
                        p,q=q,p;sign=-1
                    else:sign=1
                    edge=sign*((q[0]-p[0])*(ys-p[1])-(q[1]-p[1])*(xs-p[0]))
                    eps=1e-10*max(1,abs(dx)+abs(dy))
                    return (edge>eps) | ((np.abs(edge)<=eps) & inclusive)
                mask=owns(b,c)&owns(c,a)&owns(a,b)
                if not np.any(mask):continue
                z=z0+zx*cols+zy*rows
                color=wa[:,:,None]*colors[triangle[0]]+wb[:,:,None]*colors[triangle[1]]+wc[:,:,None]*colors[triangle[2]]
                alpha=np.full(wa.shape,base[3],dtype=float)
                if texture is not None:
                    tx=sample_u(cols,rows,mask)
                    ty=sample_v(cols,rows,mask)
                    sample=texture[ty,tx]
                    # Texture RGB is sRGB; multiply factors and lighting in linear space.
                    rgb=sample[:,:,:3]/maximum;rgb=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                    shade=wa*intensity[triangle[0]]+wb*intensity[triangle[1]]+wc*intensity[triangle[2]]
                    linear=np.clip(rgb*base[:3]*shade[:,:,None],0,1)
                    color=linear
                    textured=True
                mode=material.get('alphaMode','OPAQUE')
                if mode=='MASK':
                    if texture is not None:
                        mask &= sample[:,:,3]>=thresholds[mesh.material]
                    else:
                        mask &= alpha>=material.get('alphaCutoff',.5)
                    alpha[:]=1
                elif mode=='OPAQUE':alpha[:]=1
                elif texture is not None:
                    alpha*=sample[:,:,3]/maximum
                yield (slice(ty0,ty1+1),slice(tx0,tx1+1)),z,mask,color,alpha

    # The background gradient is specified in sRGB bytes. Keep a linear
    # framebuffer for blended scenes so opaque fragments are never quantized
    # or encoded before the translucent layers are composited.
    if blended:
        background=rgba[:,:,:3].astype(float)/255
        background=np.where(background<=.04045,background/12.92,((background+.055)/1.055)**2.4)

    rank = -1
    for item in opaque:
        for triangle in item[0].triangles:
            rank += 1
            check_deadline()
            for region,z,mask,color,alpha in fragments(item,triangle,rank):
                d=depth[region]
                _depth_test(mask,region,z,rank,depth,depth_id,errors,plane_for)
                depth_id[region][mask]=rank
                if blended:
                    background[region][mask]=color[mask]
                else:
                    linear=np.clip(color[mask],0,1)
                    encoded=np.where(linear<=.0031308,linear*12.92,1.055*linear**(1/2.4)-.055)
                    rgba[region][:,:,:3][mask]=(encoded*255).astype(np.uint8)
                rgba[region][:,:,3][mask]=np.rint(alpha[mask]*255).astype(np.uint8);d[mask]=z[mask]

    if blended:
        ceiling=np.full((height,width),np.inf);ceiling_id=np.full((height,width),-1,dtype=np.int64)
        accum=np.zeros((height,width,3));coverage=np.zeros((height,width))
        while True:
            check_deadline()
            nearest=np.full((height,width),-np.inf);nearest_id=np.full((height,width),-1,dtype=np.int64)
            layer=np.zeros((height,width,4))
            for rank in range(blend_start,len(faces)):
                check_deadline()
                item,index=faces[rank]
                for region,z,mask,color,alpha in fragments(item,item[0].triangles[index],rank):
                    mask &= alpha>0
                    _depth_test(mask,region,z,rank,depth,depth_id,errors,plane_for)
                    _depth_test(mask,region,z,rank,ceiling,ceiling_id,errors,plane_for,behind=True)
                    _depth_test(mask,region,z,rank,nearest,nearest_id,errors,plane_for)
                    nearest[region][mask]=z[mask];nearest_id[region][mask]=rank
                    layer[region][:,:,:3][mask]=color[mask];layer[region][:,:,3][mask]=alpha[mask]
            found=np.isfinite(nearest)
            if not np.any(found):break
            weight=(1-coverage)*layer[:,:,3];accum+=weight[:,:,None]*layer[:,:,:3];coverage+=weight
            ceiling[found]=nearest[found];ceiling_id[found]=nearest_id[found]
        bg_alpha=rgba[:,:,3].astype(float)/255
        out_alpha=coverage+(1-coverage)*bg_alpha
        premult=accum+(1-coverage)[:,:,None]*bg_alpha[:,:,None]*background
        linear=np.clip(np.divide(premult,out_alpha[:,:,None],out=np.zeros_like(premult),where=out_alpha[:,:,None]>0),0,1)
        encoded=np.where(linear<=.0031308,linear*12.92,1.055*linear**(1/2.4)-.055)
        rgba[:,:,:3]=(encoded*255).astype(np.uint8)
        rgba[:,:,3]=np.rint(out_alpha*255).astype(np.uint8)
    check_deadline()
    result=Image.fromarray(rgba)
    result.info['texture_shading']='base-color-texture' if textured else 'base-color-only'
    if fallback:result.info['texture_fallback']='memory-budget'
    if skeleton:
        draw=ImageDraw.Draw(result);world=evaluate_fk(rig.skeleton,pose)
        for bone in rig.skeleton['bones']:
            if bone['parent']:
                p=project([world[bone['parent']][:3,3],world[bone['id']][:3,3]])
                p[:,:2]+=(origin_x,origin_y)
                draw.line([tuple(p[0,:2]),tuple(p[1,:2])],fill=(255,195,91,230),width=2)
    check_deadline()
    if destination:
        _save_before_deadline(result,destination,check_deadline)
    return result


def render_pose_sheet(rig,destination,*,cell=320):
    deadline=clock.monotonic()+rig.manifest['limits'].get('timeout_seconds',30)
    def check_deadline():
        require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Pose sheet processing exceeded its deadline.')
    clips=list(rig.clips);require(clips,'RIG_RENDER_ANIMATION','Pose sheet needs executable animations.')
    _check_render_size(cell,cell)
    columns=3;rows=math.ceil(len(clips)/columns)
    width=columns*cell;height=rows*(cell+50)+76
    # Pillow keeps RGB pixels in four bytes. The full sheet stays live during decoding.
    sheet_bytes=width*height*4
    _preview_budget(rig,cell,cell,sheet_bytes)
    sheet=Image.new('RGB',(width,height),(13,21,32))
    draw=ImageDraw.Draw(sheet)
    try:
        font=ImageFont.truetype('DejaVuSans.ttf',18);title=ImageFont.truetype('DejaVuSans.ttf',25)
    except OSError:font=title=ImageFont.load_default()
    draw.text((22,14),rig.manifest['id'].replace('-',' ').title(),font=title,fill='#f0f5f7')
    draw.text((22,48),'REAL TRIANGLE DEFORMATION  /  SYNTHETIC ENGINEERING FIXTURE',font=font,fill='#8ca8bb')
    samples=[];texture_shading='base-color-only'
    for i,name in enumerate(clips):
        t=.75 if 'blink' in name else .32 if 'wing' in name else .5 if name in ('head-turn','gaze') else .65 if name in ('walk','trot','tail-wag') else 1.
        t=min(t,rig.clips[name]['duration']);x=(i%columns)*cell;y=76+(i//columns)*(cell+50)
        picture=render_rig_preview(rig,clip=name,time=t,width=cell,height=cell,deadline=deadline,_reserved_bytes=sheet_bytes)
        try:
            if picture.info.get('texture_shading')=='base-color-texture':texture_shading='base-color-texture'
            sheet.paste(picture,(x,y))
        finally:
            picture.close()
        draw.text((x+14,y+cell+10),name.replace('-',' ').title()+f'  ·  {t:.2f}s',font=font,fill='#d8e6ee')
        samples.append(dict(clip=name,time=t))
    check_deadline()
    _save_before_deadline(sheet,destination,check_deadline)
    return dict(path=str(destination),sha256=sha256(destination),rig_sha256=rig_signature(rig.manifest),samples=samples,
                renderer='CPU z-buffer over native skinned triangles',texture_shading=texture_shading,visual_review='pending')


def render_frame_sequence(rig,destination,*,clip,fps=12,width=256,height=256,camera='three-quarter',transparent=True):
    require(clip in rig.clips,'RIG_CLIP','Unknown clip.')
    require(type(fps) is int and 1<=fps<=rig.manifest['limits']['fps'],'RIG_FRAME_RATE','Frame rate exceeds the limit.')
    destination=Path(destination);require(not destination.exists(),'RIG_RENDER_EXISTS','Use a new output directory.')
    duration=rig.clips[clip]['duration'];count=int(math.ceil(duration*fps))
    require(count*width*height*4*3+rig.geometry.vertex_count*3*8*6<=rig.manifest['limits']['memory_bytes'],
            'RIG_RENDER_BUDGET','Frame sequence exceeds its estimated processing memory budget.')
    destination.mkdir(parents=True);frames=[];images=[]
    lower=np.full(3,np.inf);upper=np.full(3,-np.inf);deadline=clock.monotonic()+rig.manifest['limits']['timeout_seconds']
    for i in range(count):
        require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.',preserved=str(destination))
        pose=evaluate_animation(rig,clip,i/fps)['pose']
        for value in evaluate_deformation(rig,pose).values():
            lower=np.minimum(lower,value['positions'].min(axis=0));upper=np.maximum(upper,value['positions'].max(axis=0))
    bounds=[lower.tolist(),upper.tolist()]
    for i in range(count):
        require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.',preserved=str(destination))
        pose=evaluate_animation(rig,clip,i/fps)['pose']
        name=f'frame-{i:04d}.png';image=render_rig_preview(rig,destination/name,pose=pose,width=width,height=height,
                                                        camera=camera,transparent=transparent,bounds=bounds,deadline=deadline,
                                                        _reserved_bytes=count*width*height*4*3)
        frames.append(dict(path=name,sha256=sha256(destination/name),time=i/fps,duration=min(1/fps,duration-i/fps)));images.append(image)
    require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.',preserved=str(destination))
    if images:
        def check_deadline():
            require(clock.monotonic()<deadline,'RIG_RENDER_TIMEOUT','Frame processing exceeded its deadline.',preserved=str(destination))
        _save_before_deadline(images[0],destination/'animation.webp',check_deadline,save_all=True,
                              append_images=images[1:],duration=round(1000/fps),loop=0,lossless=True)
    report=dict(schema_version=1,kind='hatch-3d-rendered-frames',rig_sha256=rig_signature(rig.manifest),
                source_sha256=rig.manifest['source']['sha256'],fixture=rig.manifest['source']['fixture'],
                clip=clip,fps=fps,duration=duration,width=width,height=height,camera=camera,bounds=bounds,
                transparent=transparent,frames=frames,review_status='pending',
                note='Derived 2D frames retain 3D provenance; existing 2D packaging and visual review gates still apply.')
    atomic_json(destination/'frames.json',report);return report
