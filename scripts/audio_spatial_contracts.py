"""Spatial audio scene v1: metres, seconds and a right-handed +Y-up world.

This contract validates requests and PCM WAV inputs; it does not render audio.
The JSON schema describes structure, while validate_scene also checks ordering,
orientation, portable paths and complete WAV decoding.
"""
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
import math
import os
from pathlib import Path
import re
import stat
import struct
import unicodedata
import wave

from portable_paths import existing_relative

SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
OUTPUT_MODES = ('binaural_hrtf', 'stereo_vbap', 'ambisonics_foa')
MAX_SAMPLES = 10000
MAX_EMITTERS = 64
MAX_WAV_BYTES = 64 * 1024 * 1024
MAX_TOTAL_WAV_BYTES = 256 * 1024 * 1024
MAX_RECORD_BYTES = 4 * 1024 * 1024
UNITS = {'distance': 'm', 'time': 's', 'up_axis': '+Y'}


def _object(fields):
    return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}


def schemas():
    number = {'type': 'number'}
    vector = {'type': 'array', 'items': number, 'minItems': 3, 'maxItems': 3}
    time = {'type': 'number', 'minimum': 0, 'maximum': 86400}
    listener = _object({'time_s': time, 'position': vector, 'forward': vector, 'up': vector})
    position = _object({'time_s': time, 'position': vector})
    def samples(item):
        return {'type': 'array', 'items': item, 'minItems': 1, 'maxItems': MAX_SAMPLES}
    emitter = _object({'id': {'type': 'string', 'pattern': '^[A-Za-z0-9_-]{1,128}$'},
                       'wav_ref': {'type': 'string', 'minLength': 1, 'maxLength': 1024},
                       'gain_db': number, 'ref_distance_m': {'type': 'number', 'exclusiveMinimum': 0},
                       'rolloff': {'type': 'number', 'minimum': 0},
                       'air_absorption': {'type': 'number', 'minimum': 0},
                       'doppler_scale': {'type': 'number', 'minimum': 0}, 'trajectory': samples(position)})
    document = _object({'schema_version': {'type': 'integer', 'const': 1},
                        'kind': {'const': 'spatial-audio-scene'}, 'units': {'const': UNITS},
                        'sample_rate': {'type': 'integer', 'enum': list(SAMPLE_RATES)},
                        'output_mode': {'enum': list(OUTPUT_MODES)}, 'listener': samples(listener),
                        'emitters': {'type': 'array', 'items': emitter, 'minItems': 1, 'maxItems': MAX_EMITTERS}})
    return {'spatial-audio-scene.schema.json': {'$schema': 'https://json-schema.org/draft/2020-12/schema',
             'title': 'Spatial audio scene v1', **deepcopy(document)}}


def _fields(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f'{label}: expected fields {", ".join(names)}')


def _number(value, label, minimum=None, strict=False):
    if type(value) not in (int, float, Decimal):
        raise ValueError(f'{label}: expected finite number')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (minimum is not None and (value <= minimum if strict else value < minimum)):
        raise ValueError(f'{label}: invalid number')


def _vector(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{label}: expected three numbers')
    for n in value:
        _number(n, label)


def _trajectory(items, listener=False):
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_SAMPLES:
        raise ValueError('trajectory: invalid sample count')
    previous = -1
    for sample in items:
        _fields(sample, ('time_s', 'position', 'forward', 'up') if listener else ('time_s', 'position'), 'sample')
        t = sample['time_s']; _number(t, 'time_s', 0)
        if t <= previous or t > 86400:
            raise ValueError('time_s: sample times must increase strictly and be at most 86400 seconds')
        previous = t
        _vector(sample['position'], 'position')
        if listener:
            f, u = sample['forward'], sample['up']
            _vector(f, 'forward'); _vector(u, 'up')
            # Normalize first to avoid overflow and underflow in the cross product.
            def unit(v):
                # Scale before float conversion so tiny directions do not become zero.
                components = [Decimal(x) for x in v]
                scale = max(x.copy_abs() for x in components)
                if not scale:
                    raise ValueError('orientation vectors must be nonzero')
                w = [float(x / scale) for x in components]
                length = math.sqrt(sum(x*x for x in w))
                return [x / length for x in w]
            f, u = unit(f), unit(u)
            cross = (f[1]*u[2]-f[2]*u[1], f[2]*u[0]-f[0]*u[2], f[0]*u[1]-f[1]*u[0])
            if sum(x*x for x in cross) <= 1e-20:
                raise ValueError('forward and up must be independent')


@contextmanager
def regular_input(path):
    def opener(name, flags):
        # An idle FIFO would otherwise block before we could inspect it.
        return os.open(name, flags | getattr(os, 'O_NONBLOCK', 0))

    with open(path, 'rb', opener=opener) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('input must be a regular file')
        yield stream, info.st_size


class _PCMReader(wave.Wave_read):
    def _read_fmt_chunk(self, chunk):
        # wave discards the byte rate, block alignment, extension size and valid bits.
        header = chunk.read(16)
        if len(header) != 16:
            raise EOFError
        tag, byte_rate, alignment, bits = struct.unpack('<H6xIHH', header)
        if tag == wave.WAVE_FORMAT_EXTENSIBLE:
            extension = chunk.read(4)
            if len(extension) != 4:
                raise EOFError
            cb_size, valid_bits = struct.unpack('<HH', extension)
            # cbSize counts bytes after the 18-byte WAVEFORMATEX header.
            if not 22 <= cb_size <= chunk.chunksize - 18:
                raise ValueError('invalid WAV extension size')
            # wave rounds the container width up to the next byte.
            if bits % 8:
                raise ValueError('extensible WAV container width must be in whole bytes')
            if valid_bits > bits:
                raise ValueError('WAV valid bits exceed container width')
        chunk.seek(0)
        super()._read_fmt_chunk(chunk)
        if alignment != self.getnchannels() * self.getsampwidth():
            raise ValueError('invalid WAV block alignment')
        if byte_rate != self.getframerate() * alignment:
            raise ValueError('invalid WAV byte rate')


def _wav(root, ref, rate, remaining_budget):
    existing_relative(ref, profile='scene3d')
    if not ref.lower().endswith('.wav'):
        raise ValueError('wav_ref must name a WAV file')
    try:
        path = root
        for part in ref.split('/'):
            # References are NFC. Some filesystems list decomposed names
            # and allow lookups with a different case.
            with os.scandir(path) as entries:
                if not any(unicodedata.normalize('NFC', e.name) == part for e in entries):
                    raise ValueError('wav_ref spelling does not match a directory entry')
            path = (path / part).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError('wav_ref escapes the scene directory')
        with regular_input(path) as (stream, size):
            # Strict resolution can collapse ".." after a non-directory.
            if not os.path.samestat(os.stat(root / ref), os.fstat(stream.fileno())):
                raise ValueError('wav_ref does not identify the opened file')
            if not 0 < size <= MAX_WAV_BYTES:
                raise ValueError('WAV file size exceeds limit')
            if size > remaining_budget:
                raise ValueError('aggregate WAV size exceeds limit')
            with _PCMReader(stream) as wav:
                if wav.getframerate() != rate or wav.getnchannels() not in (1, 2) or wav.getsampwidth() not in (1, 2, 3, 4):
                    raise ValueError('WAV must be mono or stereo PCM at the scene sample rate')
                frame_size = wav.getnchannels() * wav.getsampwidth()
                # wave rounds getnframes() down, so inspect the declared chunk size.
                remaining = wav._data_chunk.chunksize
                if remaining % frame_size:
                    raise ValueError('WAV data ends in a partial frame')
                if remaining == 0 or remaining > MAX_WAV_BYTES:
                    raise ValueError('WAV data size exceeds limit or is empty')
                while remaining:
                    frames = min(4096, remaining // frame_size)
                    data = wav.readframes(frames)
                    if not data or len(data) != frames * frame_size:
                        raise ValueError('truncated WAV data')
                    remaining -= len(data)
        return size
    except (OSError, EOFError, RuntimeError, wave.Error) as exc:
        raise ValueError(f'cannot decode WAV: {ref}') from exc


def validate_scene(value, root):
    """Validate one scene and its bounded WAVs, returning a small validation report."""
    _fields(value, ('schema_version', 'kind', 'units', 'sample_rate', 'output_mode', 'listener', 'emitters'), 'scene')
    # JSON Schema integers can have decimal or exponent notation. Compare exactly.
    version = value['schema_version']
    _number(version, 'schema_version')
    if version != 1 or value['kind'] != 'spatial-audio-scene' or value['units'] != UNITS:
        raise ValueError('invalid version, kind or canonical units')
    rate = value['sample_rate']
    _number(rate, 'sample_rate')
    if rate not in SAMPLE_RATES or value['output_mode'] not in OUTPUT_MODES:
        raise ValueError('unsupported sample rate or output mode')
    _trajectory(value['listener'], listener=True)
    emitters = value['emitters']
    if not isinstance(emitters, list) or not 1 <= len(emitters) <= MAX_EMITTERS:
        raise ValueError('invalid emitter count')
    root = Path(root).resolve(); names = set(); paths = {}; total = 0
    for emitter in emitters:
        _fields(emitter, ('id', 'wav_ref', 'gain_db', 'ref_distance_m', 'rolloff', 'air_absorption', 'doppler_scale', 'trajectory'), 'emitter')
        name = emitter['id']
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', name) or name in names:
            raise ValueError('invalid or duplicate emitter id')
        names.add(name)
        _number(emitter['gain_db'], 'gain_db')
        _number(emitter['ref_distance_m'], 'ref_distance_m', 0, strict=True)
        for field in ('rolloff', 'air_absorption', 'doppler_scale'):
            _number(emitter[field], field, 0)
        _trajectory(emitter['trajectory'])
        ref = existing_relative(emitter['wav_ref'], profile='scene3d')
        parts = ref.split('/')
        for index in range(1, len(parts) + 1):
            prefix = '/'.join(parts[:index])
            folded = unicodedata.normalize('NFC', prefix.casefold())
            entry = (prefix, index == len(parts))
            if folded in paths and paths[folded] != entry:
                raise ValueError('portable WAV path collision')
            paths[folded] = entry
        total += _wav(root, ref, rate, MAX_TOTAL_WAV_BYTES - total)
    return {'valid': True, 'kind': value['kind'], 'output_mode': value['output_mode'], 'emitters': len(emitters)}
