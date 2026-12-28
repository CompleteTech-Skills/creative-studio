"""Build bounded, deterministic USDZ bytes from an explicit local inventory.

This only packages supplied files; it does not inspect USD references or validate
USD syntax. Callers own publication of the returned bytes.
"""
import io
from pathlib import Path
import stat
import struct
import unicodedata
import zipfile

from portable_paths import existing_relative, is_windows_device_name, name_keys
from rig_errors import open_payload

MAX_FILES = 4096
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_PATH_BYTES = 1024


def _validate_name(name):
    if not isinstance(name, str):
        raise ValueError('Archive path must be a string.')
    if len(name) > MAX_PATH_BYTES or len(name.encode('utf-8')) > MAX_PATH_BYTES:
        raise ValueError('Archive path is too long.')
    existing_relative(name)


def _inventory(root_layer, companions):
    if isinstance(companions, (str, bytes)):
        raise ValueError('Companions must be an iterable of relative names.')
    _validate_name(root_layer)
    names = [root_layer]
    for name in companions:
        if len(names) >= MAX_FILES:
            raise ValueError('Too many archive files.')
        _validate_name(name)
        names.append(name)
    entries = {}
    next_node = 1
    for name in names:
        parts = name.split('/')
        if any(len(part.encode('utf-8')) > 255 or is_windows_device_name(part)
               or unicodedata.normalize('NFC', part) != part for part in parts):
            raise ValueError('Nonportable archive path.')
        parent = 0
        for index, part in enumerate(parts):
            # Inputs are NFC, so the direct and NFC keys are identical apart
            # from their tags. Keep NFC and NFD, matching rig's comparisons.
            keys = [(parent, key) for key in name_keys(part) if key[0] != 'direct']
            is_dir = index < len(parts) - 1
            entry = next((entries[key] for key in keys if key in entries), None)
            if entry is not None:
                spelling, previous_dir, node = entry
                if spelling != part or not (is_dir and previous_dir):
                    raise ValueError('Duplicate, ambiguous or conflicting archive path.')
            else:
                node = next_node
                next_node += 1
                entry = (part, is_dir, node)
                for key in keys:
                    entries[key] = entry
            parent = node
    return [names[0], *sorted(names[1:])]


def build_usdz(source_dir, root_layer, companions):
    """Return USDZ bytes; names are portable paths relative to source_dir.

    The root layer is first, followed by companions sorted by name. Inputs are
    bounded regular files; links and aliases are refused. No ZIP64 is needed.
    """
    names = _inventory(root_layer, companions)
    root = Path(source_dir)
    root_info = root.lstat()
    if (not stat.S_ISDIR(root_info.st_mode) or stat.S_ISLNK(root_info.st_mode)
            or getattr(root_info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        raise ValueError('Source must be a regular directory, not a link.')
    identity = (root_info.st_dev, root_info.st_ino)
    output = io.BytesIO()
    total = 0
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in names:
            # open_payload pins parents and verifies the file before and after reading.
            # Explicitly reject reparse points, including directory components.
            cursor = root
            for part in name.split('/'):
                cursor = cursor / part
                info = cursor.lstat()
                if (stat.S_ISLNK(info.st_mode) or
                        getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
                    raise ValueError('Links are not supported.')
            with open_payload(root, name, root_identity=identity) as (stream, info):
                if info.st_nlink != 1 or info.st_size > MAX_FILE_BYTES:
                    raise ValueError('Linked or oversized file.')
                total += info.st_size
                if total > MAX_TOTAL_BYTES:
                    raise ValueError('Archive inventory is too large.')
                data = stream.read(info.st_size + 1)
                if len(data) != info.st_size:
                    raise ValueError('Input changed during reading.')
            member = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_STORED
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            # Local header is 30 bytes. A ZIP extra field needs a 4-byte
            # identifier/length header, even when only 1-3 bytes are needed.
            padding = (-(output.tell() + 30 + len(name.encode('utf-8')))) % 64
            if 0 < padding < 4:
                padding += 64
            if padding:
                member.extra = struct.pack('<HH', 0xffff, padding - 4) + bytes(padding - 4)
            archive.writestr(member, data)
    return output.getvalue()
