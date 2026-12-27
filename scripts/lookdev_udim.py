"""Read-only verification of declared UDIM tiles for explicit atlas conversion.

The manifest has exactly ``pattern``, ``tiles``, ``role`` and ``encoding``.
Each tile is an object with integer ``id``, byte count ``bytes`` and lowercase
``sha256``. The returned insertion-ordered dict maps IDs to decoded textures.
No filename is returned as authority for a subsequent independent read.
"""
from __future__ import annotations

import hashlib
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
