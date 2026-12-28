"""Write GLB 2.0 files from bounded, individually aligned binary segments.

The caller supplies the glTF JSON, including a URI-free first buffer whose
byteLength equals the assembled segment length (including inter-segment
padding but excluding final GLB padding). Buffer views use offsets reported by
on_segment, or computed by aligning each preceding segment end to four bytes.
Other JSON semantics are the caller's responsibility. Each segment must fit
max_segment_bytes; split large data into segments only at valid aligned offsets.
The destination is replaced only after the producer and all checks succeed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

GLB_MAX = 0xffffffff


def write_glb(destination, document, segments, *, max_segment_bytes=1024 * 1024,
              max_bin_bytes=256 * 1024 * 1024, max_json_bytes=32 * 1024 * 1024,
              max_total_bytes=512 * 1024 * 1024, on_segment=None):
    """Spool segments, then atomically publish a GLB; return its byte length.

    on_segment, if supplied, receives each segment's aligned BIN offset. The
    caller must bound both its JSON document and each produced bytes-like item.
    Producer and callback exceptions propagate without publishing a partial file.
    """
    path = Path(destination).absolute()
    for limit in (max_segment_bytes, max_bin_bytes, max_json_bytes, max_total_bytes):
        if type(limit) is not int or limit < 0:
            raise ValueError('limits must be nonnegative integers')
    if not isinstance(document, dict):
        raise ValueError('document must be a JSON object')
    encoded = json.dumps(document, separators=(',', ':'), ensure_ascii=False,
                         allow_nan=False).encode('utf-8')
    json_size = len(encoded)
    json_padded = (json_size + 3) & ~3
    if json_size > max_json_bytes or json_padded > GLB_MAX:
        raise ValueError('JSON exceeds its limit')
    buffers = json.loads(encoded).get('buffers')
    if (not isinstance(buffers, list) or not buffers or not isinstance(buffers[0], dict)
            or 'uri' in buffers[0] or type(buffers[0].get('byteLength')) is not int):
        raise ValueError('first buffer must be URI-free and match assembled byte length')
    declared_size = buffers[0]['byteLength']
    with tempfile.TemporaryFile(mode='w+b') as spool:
        size = 0
        for segment in segments:
            try:
                if not isinstance(segment, (bytes, bytearray, memoryview)):
                    raise TypeError('segments must be bytes-like')
                with memoryview(segment) as raw_view:
                    if not raw_view.c_contiguous:
                        raise ValueError('segments must be contiguous')
                    with raw_view.cast('B') as view:
                        if len(view) > max_segment_bytes:
                            raise ValueError('segment exceeds its limit')
                        padding = -size % 4
                        offset = size + padding
                        next_size = offset + len(view)
                        padded_bin = (next_size + 3) & ~3
                        total = 28 + json_padded + padded_bin
                        if next_size > max_bin_bytes or padded_bin > GLB_MAX or total > min(max_total_bytes, GLB_MAX):
                            raise ValueError('GLB exceeds its size limit')
                        if on_segment is not None:
                            on_segment(offset)
                        spool.write(b'\0' * padding)
                        spool.write(view)
                        size = next_size
            finally:
                del segment
        if declared_size != size:
            raise ValueError('first buffer must be URI-free and match assembled byte length')
        bin_padded = (size + 3) & ~3
        total = 28 + json_padded + bin_padded
        if size > max_bin_bytes or bin_padded > GLB_MAX or total > min(max_total_bytes, GLB_MAX):
            raise ValueError('GLB exceeds its size limit')
        spool.seek(0)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w+b', dir=path.parent, prefix='.glb-', delete=False) as output:
                temp_name = output.name
                output.write(struct.pack('<4sII', b'glTF', 2, total))
                output.write(struct.pack('<I4s', json_padded, b'JSON'))
                output.write(encoded)
                output.write(b' ' * (json_padded - json_size))
                output.write(struct.pack('<I4s', bin_padded, b'BIN\0'))
                shutil.copyfileobj(spool, output, length=64 * 1024)
                output.write(b'\0' * (bin_padded - size))
            os.replace(temp_name, path)
        finally:
            if temp_name is not None and os.path.exists(temp_name):
                os.unlink(temp_name)
    return total
