"""Read and replace material variants in bounded, self-contained GLB files.

The JSON editing contract lives in :mod:`lookdev_gltf_variants`.  This module
keeps the container boundary small: it admits a GLB through ``rig_gltf``,
retains its binary chunk byte-for-byte, and publishes edits only to a new file.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct

from rig_errors import RigError, require
from rig_gltf import read_gltf
from lookdev_gltf_variants import attach_variants, read_variants


_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_HEADER = struct.Struct('<4sII')
_CHUNK = struct.Struct('<II')


def _container(path, limits=None):
    """Return admitted document and original BIN bytes for an unambiguous GLB."""
    path = Path(path)
    require(path.suffix.lower() == '.glb', 'LOOKDEV_VARIANT_FORMAT',
            'Material variant file operations require a .glb container.')
    document = read_gltf(path, limits)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == document.source_sha256,
            'LOOKDEV_VARIANT_SOURCE_CHANGED',
            'GLB changed while it was being admitted.')
    require(len(raw) >= _HEADER.size, 'RIG_GLB_HEADER', 'GLB is truncated.')
    magic, version, total = _HEADER.unpack_from(raw)
    require(magic == b'glTF' and version == 2 and total == len(raw),
            'RIG_GLB_HEADER', 'Invalid GLB magic, version or length.')
    offset = _HEADER.size
    chunks = []
    while offset < len(raw):
        require(offset + _CHUNK.size <= len(raw) and len(chunks) < 2,
                'LOOKDEV_VARIANT_CONTAINER', 'GLB has truncated or ambiguous chunks.')
        length, kind = _CHUNK.unpack_from(raw, offset)
        offset += _CHUNK.size
        require(length % 4 == 0 and offset + length <= len(raw),
                'RIG_GLB_CHUNK', 'Invalid GLB chunk length.')
        chunks.append((kind, raw[offset:offset + length]))
        offset += length
    require(chunks and chunks[0][0] == _JSON_CHUNK and
            (len(chunks) == 1 or chunks[1][0] == _BIN_CHUNK),
            'LOOKDEV_VARIANT_CONTAINER',
            'GLB must contain one JSON chunk followed by at most one BIN chunk.')
    binary = chunks[1][1] if len(chunks) == 2 else None
    buffers = document.json.get('buffers', [])
    require(isinstance(buffers, list), 'LOOKDEV_VARIANT_CONTAINER',
            'GLB buffers must be an array.')
    if binary is None:
        require(not buffers, 'LOOKDEV_VARIANT_CONTAINER',
                'A GLB buffer has no BIN chunk.')
    else:
        require(len(buffers) == 1 and 'uri' not in buffers[0],
                'LOOKDEV_VARIANT_CONTAINER',
                'GLB binary data must use one URI-free buffer.')
    _reject_external_uris(document.json)
    return document, binary


def _reject_external_uris(value):
    """Do not emit GLBs whose JSON points at resources outside the container."""
    if isinstance(value, dict):
        uri = value.get('uri')
        if uri is not None:
            require(isinstance(uri, str) and uri.startswith('data:'),
                    'LOOKDEV_VARIANT_EXTERNAL',
                    'GLB variant files cannot depend on external URI resources.')
        for child in value.values():
            _reject_external_uris(child)
    elif isinstance(value, list):
        for child in value:
            _reject_external_uris(child)


def _pack(document, binary):
    encoded = json.dumps(document, ensure_ascii=False, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    chunks = [_CHUNK.pack(len(encoded), _JSON_CHUNK) + encoded]
    if binary is not None:
        chunks.append(_CHUNK.pack(len(binary), _BIN_CHUNK) + binary)
    payload = b''.join(chunks)
    return _HEADER.pack(b'glTF', 2, _HEADER.size + len(payload)) + payload


def read_variant_glb(path, limits=None):
    """Read and validate variant names and assignments from a self-contained GLB."""
    document, _ = _container(path, limits)
    return read_variants(document.json)


def _variant_signature(document):
    entries, assignments = read_variants(document)
    signature = []
    for assignment in assignments:
        signature.append((assignment['mesh'], assignment['primitive'],
                          tuple((mapping['material'], tuple(mapping['variants']))
                                for mapping in assignment['mappings'])))
    return entries, signature


def replace_variant_glb(source, destination, entries, assignments, *,
                        original_indices=None, limits=None):
    """Write a variant replacement to an exclusively-created destination.

    The input's JSON is edited by ``attach_variants`` and its BIN chunk is
    carried through unchanged. The new file is reopened with the bounded reader
    and its variant table and material-index assignments are compared before
    this function returns.
    """
    source, destination = Path(source), Path(destination)
    require(source.absolute() != destination.absolute(),
            'LOOKDEV_VARIANT_DESTINATION', 'Destination must differ from source.')
    document, binary = _container(source, limits)
    updated = attach_variants(document.json, deepcopy(entries), deepcopy(assignments),
                              original_indices=original_indices)
    payload = _pack(updated, binary)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    except FileExistsError as exc:
        raise RigError('LOOKDEV_VARIANT_DESTINATION',
                       'Destination already exists; choose a fresh file.') from exc
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        reopened, reopened_binary = _container(destination, limits)
        require(reopened_binary == binary, 'LOOKDEV_VARIANT_VERIFY',
                'Reopened GLB binary payload differs from the source.')
        expected = attach_variants(document.json, deepcopy(entries), deepcopy(assignments),
                                   original_indices=original_indices)
        require(_variant_signature(reopened.json) == _variant_signature(expected),
                'LOOKDEV_VARIANT_VERIFY',
                'Reopened GLB variant names or material indices differ from the requested data.')
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return destination
