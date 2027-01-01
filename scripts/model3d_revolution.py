"""Convert a traced image side profile into editable native Model3D geometry."""
from __future__ import annotations
import hashlib, io, math, re
import numpy as np
from PIL import Image
from rig_geometry import vertex_normals
from rig_models import Geometry, Mesh, validate_geometry

_MAX_PROFILE_POINTS = 256
_MAX_VERTICES, _MAX_TRIANGLES = 200_000, 200_000


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number.')
    if positive and value <= 0:
        raise ValueError(f'{label} must be greater than zero.')
    return float(value)


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _on_segment(a, b, p):
    return min(a[0],b[0]) <= p[0] <= max(a[0],b[0]) and min(a[1],b[1]) <= p[1] <= max(a[1],b[1])


def _intersects(a, b, c, d):
    x,y,z,w = _cross(a,b,c),_cross(a,b,d),_cross(c,d,a),_cross(c,d,b)
    if ((x > 0 and y < 0) or (x < 0 and y > 0)) and ((z > 0 and w < 0) or (z < 0 and w > 0)):
        return True
    return ((x == 0 and _on_segment(a,b,c)) or (y == 0 and _on_segment(a,b,d)) or
            (z == 0 and _on_segment(c,d,a)) or (w == 0 and _on_segment(c,d,b)))


def _validate_profile(points, axis_x, width, height):
    try:
        raw = list(points)
    except TypeError as exc:
        raise ValueError('Profile must be an ordered sequence of image points.') from exc
    if len(raw) < 3:
        raise ValueError('Profile must contain at least three points.')
    if len(raw) > _MAX_PROFILE_POINTS:
        raise ValueError(f'Profile exceeds the {_MAX_PROFILE_POINTS}-point input budget.')
    result = []
    for point in raw:
        try:
            if len(point) != 2:
                raise ValueError('Each profile point must contain x and y coordinates.')
            x,y = _number(point[0],'Profile x coordinate'),_number(point[1],'Profile y coordinate')
        except (TypeError, IndexError) as exc:
            raise ValueError('Each profile point must contain finite x and y coordinates.') from exc
        if not 0 <= x < width or not 0 <= y < height:
            raise ValueError('Profile coordinates must be within source image bounds.')
        result.append((x,y))
    if any(a == b for a,b in zip(result,result[1:])) or result[0] == result[-1]:
        raise ValueError('Profile cannot contain duplicate adjacent points or duplicate endpoints.')
    if result[0][0] != axis_x or result[-1][0] != axis_x:
        raise ValueError('Profile endpoints must lie on the declared vertical axis.')
    sides = {1 if x > axis_x else -1 if x < axis_x else 0 for x,_ in result}
    if -1 in sides and 1 in sides:
        raise ValueError('Profile crosses the declared vertical axis.')
    if any(x == axis_x for x,_ in result[1:-1]):
        raise ValueError('Profile may meet the vertical axis only at its endpoints.')
    for i in range(len(result)-1):
        for j in range(i+2,len(result)-1):
            if _intersects(result[i],result[i+1],result[j],result[j+1]):
                raise ValueError('Profile segments intersect.')
    return result


def profile_to_mesh(image_bytes, points, *, axis_x, axis_y, pixels_per_unit,
                    scale_kind='measured', segments=32, name='profile'):
    """Bind sketch pixels and ordered profile points to a native revolved mesh.

    Image origin is upper-left: radius = abs(x-axis_x)/pixels_per_unit and
    height = (axis_y-y)/pixels_per_unit. Rotational symmetry is an assumption.
    """
    if not isinstance(image_bytes,(bytes,bytearray,memoryview)) or not image_bytes:
        raise ValueError('Original image bytes are required.')
    image_bytes = bytes(image_bytes)
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            width,height = image.size
    except Exception as exc:
        raise ValueError('Original image bytes must contain a readable image.') from exc
    axis_x,axis_y = _number(axis_x,'Vertical axis x coordinate'),_number(axis_y,'Vertical axis y coordinate')
    pixels_per_unit = _number(pixels_per_unit,'Pixel scale',positive=True)
    if not 0 <= axis_x < width or not 0 <= axis_y < height:
        raise ValueError('Declared axis must be within source image bounds.')
    if scale_kind not in ('measured','estimated'):
        raise ValueError("scale_kind must be 'measured' or 'estimated'.")
    if type(segments) is not int or not 3 <= segments <= 256:
        raise ValueError('Segments must be an integer in [3, 256].')
    if not isinstance(name,str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}',name) is None:
        raise ValueError('Name must be a portable Model3D identifier of at most 128 characters.')
    pixel_points = _validate_profile(points,axis_x,width,height)
    profile = [(abs(x-axis_x)/pixels_per_unit,(axis_y-y)/pixels_per_unit) for x,y in pixel_points]
    vertex_count = sum(1 if r == 0 else segments for r,_ in profile)
    triangle_count = sum(segments if a[0] == 0 or b[0] == 0 else 2*segments
                         for a,b in zip(profile,profile[1:])) + segments
    if vertex_count > _MAX_VERTICES or triangle_count > _MAX_TRIANGLES:
        raise ValueError('Requested revolution exceeds the native mesh output budget.')
    from scene3d_geometry import revolve
    generated = revolve(profile,segments)
    positions = np.asarray(generated.vertices,dtype=np.float64)
    faces = np.asarray(generated.triangles,dtype=np.int64)
    mesh = Mesh(name,positions,faces,name=name,attributes={'NORMAL':vertex_normals(positions,faces)})
    geometry = Geometry([mesh],materials=[{}])
    validate_geometry(geometry)
    return {'mesh':mesh,'geometry':geometry,
            'source':{'image_bytes':image_bytes,'image_sha256':hashlib.sha256(image_bytes).hexdigest(),
                      'profile_points_px':list(pixel_points),'image_size_px':[width,height]},
            'conversion':{'radius_equation':'radius = abs(x - axis_x) / pixels_per_unit',
                          'height_equation':'height = (axis_y - y) / pixels_per_unit',
                          'pixels_per_unit':pixels_per_unit,'scale_kind':scale_kind},
            'metadata':{'rotational_symmetry_assumption':
                        'The traced side profile is assumed rotationally symmetric around the declared vertical axis.'}}
