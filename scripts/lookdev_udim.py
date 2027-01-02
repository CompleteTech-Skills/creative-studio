"""Read-only verification of declared UDIM tiles for explicit atlas conversion.

The manifest has exactly ``pattern``, ``tiles``, ``role`` and ``encoding``.
Each tile is an object with integer ``id``, byte count ``bytes`` and lowercase
``sha256``. The returned insertion-ordered dict maps IDs to decoded textures.
No filename is returned as authority for a subsequent independent read.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import stat

from lookdev_contracts import portable_path
from lookdev_textures import Limits, decode_texture
from rig_errors import RigError, require


def verify_udim_set(root, manifest, *, limits=Limits(), total_bytes=64 * 1024 * 1024):
    """Capture and verify every declared tile, or raise a deterministic RigError.

    ``limits`` applies to each decoder invocation; ``total_bytes`` bounds the
    sum of captured encoded bytes. Retained decoded RGBA arrays are also bounded
    by the working-memory limit. Files and intermediate directories below root
    must be real, and platforms without descriptor-relative no-follow open fail
    closed. The caller supplies the trusted root directory.
    """
    require(type(total_bytes) is int and 0 < total_bytes <= 4 * 1024**3,
            'UDIM_LIMIT', 'Invalid aggregate byte limit.')
    require(isinstance(manifest, dict) and set(manifest) == {'pattern', 'tiles', 'role', 'encoding'},
            'UDIM_MANIFEST', 'Expected pattern, tiles, role and encoding.')
    require(isinstance(manifest['role'], str) and isinstance(manifest['encoding'], str),
            'UDIM_MANIFEST', 'Role and encoding must be strings.')
    pattern = manifest['pattern']
    require(isinstance(pattern, str) and pattern.count('<UDIM>') == 1,
            'UDIM_MANIFEST', 'Pattern must contain one literal <UDIM> placeholder.')
    portable_path(pattern.replace('<UDIM>', '1001'))
    entries = manifest['tiles']
    require(isinstance(entries, list) and 1 <= len(entries) <= 64,
            'UDIM_MANIFEST', 'Expected 1..64 declared tiles.')
    ids = set()
    for entry in entries:
        require(isinstance(entry, dict) and set(entry) == {'id', 'bytes', 'sha256'},
                'UDIM_MANIFEST', 'Each tile requires id, bytes and sha256.')
        number, size, digest = entry['id'], entry['bytes'], entry['sha256']
        require(type(number) is int and 1001 <= number <= 1100 and number not in ids,
                'UDIM_MANIFEST', 'Tile IDs must be distinct integers in 1001..1100.')
        require(type(size) is int and 0 < size <= limits.encoded_bytes and
                isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
                'UDIM_MANIFEST', 'Each tile needs a bounded byte count and lowercase SHA-256.')
        ids.add(number)
    require(sum(entry['bytes'] for entry in entries) <= total_bytes,
            'UDIM_LIMIT', 'Declared tiles exceed the aggregate byte limit.')
    require(os.name == 'posix' and os.open in os.supports_dir_fd and
            hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'),
            'UDIM_PLATFORM', 'Safe descriptor-relative tile reading is unavailable.')
    try:
        root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except (OSError, ValueError, TypeError):
        raise RigError('UDIM_FILE', 'Cannot open the supplied root directory.') from None
    result = {}
    first = None
    retained = 0
    try:
        for entry in sorted(entries, key=lambda item: item['id']):
            number = entry['id']
            parts = pattern.replace('<UDIM>', str(number)).split('/')
            try:
                directory = os.dup(root_fd)
                try:
                    for part in parts[:-1]:
                        child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                        parent, directory = directory, child
                        os.close(parent)
                    fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | getattr(os, 'O_NONBLOCK', 0), dir_fd=directory)
                    try:
                        stream = os.fdopen(fd, 'rb')
                    except BaseException:
                        os.close(fd)
                        raise
                    with stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode):
                            raise OSError('not a regular file')
                        payload = stream.read(entry['bytes'] + 1)
                finally:
                    os.close(directory)
            except (OSError, ValueError):
                raise RigError('UDIM_FILE', f'Tile {number} cannot be read safely.', asset=str(number)) from None
            require(len(payload) == entry['bytes'] and hashlib.sha256(payload).hexdigest() == entry['sha256'],
                    'UDIM_HASH', f'Tile {number} differs from its declared bytes or SHA-256.', asset=str(number))
            if first is not None:
                require(retained + first[0] * first[1] * 16 <= limits.working_bytes,
                        'UDIM_LIMIT', 'Decoded tiles exceed the aggregate memory limit.')
            tile = decode_texture(payload, role=manifest['role'], encoding=manifest['encoding'], limits=limits)
            metadata = (tile.width, tile.height, tile.channels, tile.bit_depth, tile.format, tile.role, tile.encoding)
            if first is None:
                first = metadata
            require(metadata == first, 'UDIM_METADATA', f'Tile {number} has incompatible texture metadata.', asset=str(number))
            retained += tile.pixels.nbytes
            require(retained <= limits.working_bytes, 'UDIM_LIMIT', 'Decoded tiles exceed the aggregate memory limit.')
            result[number] = tile
    finally:
        try:
            os.close(root_fd)
        except OSError:
            raise RigError('UDIM_FILE', 'Cannot close the supplied root directory.') from None
    return result


def convert_udim_mesh(root, manifest, uvs, triangles, *, limits=Limits()):
    """Verify a UDIM set and map bounded indexed triangle corners into its atlas.

    UVs use the conventional lower-left origin, with UDIM V rows increasing
    upward. Atlas pixels remain top-down; the returned coordinates use the same
    lower-left UV convention as the source. Every triangle must fit wholly in
    one declared tile. Exact integer edges are assigned according to the
    triangle interior, so neighboring faces can share a border without
    ambiguity. Inputs are only read and are never rewritten.
    """
    import numpy as np
    from lookdev_textures import _numbers, atlas_udim

    mesh_uvs = _numbers(uvs, 'TEXTURE_UV', 'UVs', np.float64,
                        max_elements=2_000_000, max_rows=1_000_000)
    faces = _numbers(triangles, 'TEXTURE_UV', 'Triangle indices', np.float64,
                     max_elements=300_000, max_rows=100_000)
    require(mesh_uvs.ndim == 2 and mesh_uvs.shape[1] == 2 and len(mesh_uvs) <= 1_000_000
            and np.isfinite(mesh_uvs).all(), 'TEXTURE_UV', 'Expected bounded finite two-dimensional UVs.')
    require(faces.ndim == 2 and faces.shape[1] == 3 and len(faces) <= 100_000
            and np.isfinite(faces).all() and (faces >= 0).all()
            and np.equal(faces, np.floor(faces)).all()
            and (not len(faces) or (np.all(faces[:, 0] != faces[:, 1])
                                    and np.all(faces[:, 1] != faces[:, 2])
                                    and np.all(faces[:, 0] != faces[:, 2]))),
            'TEXTURE_UV', 'Expected bounded nonnegative integer triangle indices.')
    require(not faces.size or faces.max() < len(mesh_uvs),
            'TEXTURE_UV', 'Triangle indices exceed the UV vertex count.')

    tiles = verify_udim_set(root, manifest, limits=limits)
    atlas = atlas_udim(tiles, limits=limits)
    declared = set(tiles)
    mapped = []
    for face in faces.astype(np.int64, copy=False):
        triangle = mesh_uvs[face]
        center = triangle.mean(axis=0)
        # The barycenter is strictly inside every nondegenerate triangle. A
        # constant integer axis has no interior side and is therefore ambiguous.
        if any(np.all(triangle[:, axis] == math.floor(float(triangle[0, axis])))
               for axis in range(2)):
            raise RigError('UDIM_TILE', 'A triangle on an integer tile border has no unique interior tile.')
        tile_x, tile_y = math.floor(float(center[0])), math.floor(float(center[1]))
        number = 1001 + tile_y * 10 + tile_x
        require(0 <= tile_x < 10 and 0 <= tile_y < 10 and number in declared,
                'UDIM_TILE', 'A triangle interior is outside the declared UDIM tiles.')
        require((triangle[:, 0] >= tile_x).all() and (triangle[:, 0] <= tile_x + 1).all()
                and (triangle[:, 1] >= tile_y).all() and (triangle[:, 1] <= tile_y + 1).all(),
                'UDIM_TILE', 'A triangle straddles UDIM tiles.')
        mapped.extend([[float(u) * atlas['uv_scale'][0], float(v) * atlas['uv_scale'][1]]
                       for u, v in triangle])
    return {'uvs': [mapped[i:i + 3] for i in range(0, len(mapped), 3)], 'receipt': atlas}
