"""Pixel-centred cubemap/panorama reprojection in canonical Y-up coordinates.

The panorama spans longitude [-pi, pi], with zero at -Z and positive towards
+X; latitude goes from +Y at the top to -Y at the bottom. Face coordinates
(u,v) increase right and down, from -1 to +1. Their unnormalised directions:

    +X (1,-v,-u)    -X (-1,-v,u)    +Y (u,1,v)
    -Y (u,-1,-v)    +Z (u,-v,1)     -Z (-u,-v,-1)

Bilinear cube taps beyond an edge are projected onto the neighbouring face;
those beyond two edges average the three texels at the shared corner.
Panorama taps wrap in longitude and reflect across the poles. Channels are
independent (including alpha); output is float64 in the input value scale.
Dimensions are limited to 16384 per side and 16,777,216 total output pixels
(across all six faces for cube output). Temporary arrays use at most 32 rows.
"""
from collections.abc import Mapping

import numpy as np

_NAMES = ('+X', '-X', '+Y', '-Y', '+Z', '-Z')
_LIMIT = 16384
_PIXELS = 16777216
_BAND = 32


def _size(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 1 <= value <= _LIMIT:
        raise ValueError('dimensions must be integers from 1 to 16384')
    return int(value)


def _image(value):
    if (not isinstance(value, np.ndarray) or value.ndim != 3 or
            value.shape[2] not in (3, 4) or not value.shape[0] or not value.shape[1] or
            value.dtype.kind not in 'uif'):
        raise ValueError('image must be a nonempty numeric RGB or RGBA array')
    return value


def _face_direction(face, u, v):
    one = np.ones_like(u)
    return ((one, -v, -u), (-one, -v, u), (u, one, v),
            (u, -one, -v), (u, -v, one), (-u, -v, -one))[face]


def _project(x, y, z):
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    axis = np.argmax(np.stack((ax, ay, az), axis=-1), axis=-1)
    face = np.where(axis == 0, np.where(x >= 0, 0, 1),
                    np.where(axis == 1, np.where(y >= 0, 2, 3), np.where(z >= 0, 4, 5)))
    m = np.maximum(np.maximum(ax, ay), az)
    u = np.select([face == 0, face == 1, face == 2, face == 3, face == 4],
                  [-z, z, x, x, x], default=-x) / m
    v = np.select([face == 0, face == 1, face == 2, face == 3, face == 4],
                  [-y, -y, z, -z, -y], default=-y) / m
    return face, u, v


def _blend(samples, weights):
    """Keep each weighted channel within its local range despite rounding."""
    low = high = samples[0]
    for sample in samples[1:]:
        low = np.minimum(low, sample)
        high = np.maximum(high, sample)

    # Leave headroom for rounded sums at the float64 limit. Scale each
    # channel independently so a bright channel cannot erase a faint one.
    magnitude = np.maximum(-low, high)
    scale = np.where(magnitude > np.finfo(np.float64).max / 4, .25, 1.)
    result = np.zeros_like(low)
    for sample, weight in zip(samples, weights):
        result += (sample * scale) * weight
    np.clip(result, low * scale, high * scale, out=result)
    return result / scale


def _cube_sample(faces, x, y, z):
    size = faces[0].shape[0]
    face, u, v = _project(x, y, z)
    px, py = (u + 1) * size / 2 - .5, (v + 1) * size / 2 - .5
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - ix, py - iy
    samples, weights = [], []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        tap = np.empty((*px.shape, faces[0].shape[2]), dtype=np.float64)
        tx, ty = ix + dx, iy + dy
        weight = (fx if dx else 1-fx) * (fy if dy else 1-fy)
        for f in range(6):
            mask = face == f
            if not np.any(mask):
                continue
            xx, yy = tx[mask], ty[mask]
            inside = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
            values = np.empty((len(xx), tap.shape[-1]), dtype=np.float64)
            values[inside] = faces[f][yy[inside], xx[inside]]
            if np.any(~inside):
                u2 = 2 * (xx[~inside] + .5) / size - 1
                v2 = 2 * (yy[~inside] + .5) / size - 1
                adjacent, au, av = _project(*_face_direction(f, u2, v2))
                ai = np.clip(((au + 1) * size / 2).astype(int), 0, size-1)
                aj = np.clip(((av + 1) * size / 2).astype(int), 0, size-1)
                edge = np.empty((len(ai), tap.shape[-1]))
                for g in range(6):
                    select = adjacent == g
                    edge[select] = faces[g][aj[select], ai[select]]
                outside_x = (xx[~inside] < 0) | (xx[~inside] >= size)
                outside_y = (yy[~inside] < 0) | (yy[~inside] >= size)
                corner = outside_x & outside_y
                if np.any(corner):
                    # Use the signs of the corner direction to find the corner
                    # texel on each of its three faces, independent of tie order.
                    cx, cy, cz = _face_direction(f, np.sign(u2[corner]), np.sign(v2[corner]))
                    cx, cy, cz = np.sign(cx), np.sign(cy), np.sign(cz)
                    texels = []
                    for ids, cu, cv in (
                        (np.where(cx > 0, 0, 1), -cz*cx, -cy),
                        (np.where(cy > 0, 2, 3), cx, cz*cy),
                        (np.where(cz > 0, 4, 5), cx*cz, -cy),
                    ):
                        ci = np.where(cu < 0, 0, size-1)
                        cj = np.where(cv < 0, 0, size-1)
                        texel = np.empty((len(cx), tap.shape[-1]), dtype=np.float64)
                        for g in range(6):
                            select = ids == g
                            texel[select] = faces[g][cj[select], ci[select]]
                        texels.append(texel)
                    edge[corner] = _blend(texels, (1 / 3,) * 3)
                values[~inside] = edge
            tap[mask] = values
        samples.append(tap)
        weights.append(weight[..., None])
    return _blend(samples, weights)


def cubemap_to_equirectangular(faces_dict, width, height):
    """Sample six matching square faces into a 2:1 float64 panorama."""
    width, height = _size(width), _size(height)
    if width != 2 * height or width * height > _PIXELS:
        raise ValueError('panorama must be 2:1 and within the output pixel limit')
    if not isinstance(faces_dict, Mapping) or set(faces_dict) != set(_NAMES):
        raise ValueError('cubemap requires exactly six named faces')
    faces = [_image(faces_dict[name]) for name in _NAMES]
    shape, dtype = faces[0].shape, faces[0].dtype
    if shape[0] != shape[1] or any(face.shape != shape or face.dtype != dtype for face in faces):
        raise ValueError('cubemap faces must be matching square arrays and dtype')
    output = np.empty((height, width, shape[2]), dtype=np.float64)
    lon = (np.arange(width) + .5) * (2 * np.pi / width) - np.pi
    for start in range(0, height, _BAND):
        lat = np.pi / 2 - (np.arange(start, min(start + _BAND, height)) + .5) * np.pi / height
        x = np.cos(lat)[:, None] * np.sin(lon)[None, :]
        y = np.broadcast_to(np.sin(lat)[:, None], x.shape)
        z = -np.cos(lat)[:, None] * np.cos(lon)[None, :]
        output[start:start + len(lat)] = _cube_sample(faces, x, y, z)
    return output


def _pano_sample(image, x, y, z):
    height, width = image.shape[:2]
    lon = np.arctan2(x, -z)
    lat = np.arctan2(y, np.hypot(x, z))
    px = (lon + np.pi) * width / (2 * np.pi) - .5
    py = (np.pi / 2 - lat) * height / np.pi - .5
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - ix, py - iy
    samples, weights = [], []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        row = iy + dy
        pole = (row < 0) | (row >= height)
        row = np.where(row < 0, -row-1, np.where(row >= height, 2*height-row-1, row))
        col = (ix + dx + np.where(pole, width // 2, 0)) % width
        weight = (fx if dx else 1-fx) * (fy if dy else 1-fy)
        samples.append(image[row, col].astype(np.float64, copy=False))
        weights.append(weight[..., None])
    return _blend(samples, weights)


def equirectangular_to_cubemap(equirect, face_size):
    """Sample a 2:1 panorama into six square float64 faces."""
    face_size = _size(face_size)
    if 6 * face_size * face_size > _PIXELS:
        raise ValueError('cubemap exceeds output pixel limit')
    image = _image(equirect)
    height, width = image.shape[:2]
    if width != 2 * height:
        raise ValueError('panorama must have a 2:1 aspect ratio')
    output = {}
    u = 2 * (np.arange(face_size) + .5) / face_size - 1
    for f, name in enumerate(_NAMES):
        face = np.empty((face_size, face_size, image.shape[2]), dtype=np.float64)
        for start in range(0, face_size, _BAND):
            v = 2 * (np.arange(start, min(start + _BAND, face_size)) + .5) / face_size - 1
            uu, vv = np.meshgrid(u, v)
            face[start:start + len(v)] = _pano_sample(image, *_face_direction(f, uu, vv))
        output[name] = face
    return output
