"""Render a PCM WAV waveform to aligned SVG and PNG review sheets.

``render(path, beats=..., shots=..., fps=Fraction(24), width=..., height=...)``
returns (UTF-8 SVG bytes, PNG bytes). Beat times and (time, name) shot
boundaries are in seconds; Fraction values preserve exact rational timing.
Times and FPS accept ints, floats, Fractions and numeric strings. Strings
and decimal exponent magnitudes are limited to 128 characters and 128
respectively. Reduced numerators and denominators are limited to 256 bits.
All channels contribute to each column's minimum and maximum. The ruler's
frame labels round the exact frame position to the nearest integer.
Shot names use two rows with pointers at the marker positions. If both
rows fill, a numbered key lists shots in time order with seconds. Long
entries are shortened and the last cell counts any omitted names.
PNG uses ASCII escapes for non-ASCII characters and doubles backslashes.
WAV files may contain up to 32 MiB of PCM plus 64 KiB of overhead.
The data payload must start within the first 64 KiB.
"""
from fractions import Fraction
from html import escape
from itertools import islice
import io
import os
import wave

from PIL import Image, ImageDraw

MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024
MAX_FRAMES = 4_000_000
MAX_MARKERS = 10_000
MAX_PIXELS = 4_000_000
WAVE_COLOR = (29, 78, 137)
BEAT_COLOR = (206, 106, 26)
SHOT_COLOR = (177, 39, 52)


def _fraction(value):
    try:
        if type(value) is float:
            value = str(value)
        if type(value) is str:
            if len(value) > 128:
                raise ValueError('numeric string too long')
            # Fraction expands decimal exponents before reducing the ratio.
            _, separator, exponent = value.lower().partition('e')
            if separator and abs(int(exponent)) > 128:
                raise ValueError('decimal exponent too large')
        elif type(value) not in (int, Fraction):
            raise TypeError('unsupported timing value')
        number = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError('expected a finite rational number') from exc
    if number.numerator.bit_length() > 256 or number.denominator.bit_length() > 256:
        raise ValueError('timing ratio too large')
    return number


class _WaveStream(io.BufferedReader):
    # wave skips unknown chunks by seeking. Check the absolute position
    # on every header read so skipped bytes count against the budget too.
    reading_header = True

    def read(self, size=-1):
        if self.reading_header and (size < 0 or self.tell() + size > MAX_HEADER_BYTES):
            raise ValueError('oversized WAV header')
        return super().read(size)


def _read_pcm(path):
    try:
        with _WaveStream(io.FileIO(str(path), 'r')) as stream:
            if os.fstat(stream.fileno()).st_size > MAX_AUDIO_BYTES + MAX_HEADER_BYTES:
                raise ValueError('oversized WAV file')
            with wave.open(stream, 'rb') as source:
                stream.reading_header = False
                channels = source.getnchannels()
                size = source.getsampwidth()
                rate = source.getframerate()
                frames = source.getnframes()
                if (source.getcomptype() != 'NONE' or not 1 <= channels <= 8 or
                        size not in (1, 2, 3, 4) or not 1 <= rate <= 384000 or
                        not 1 <= frames <= MAX_FRAMES or frames * channels * size > MAX_AUDIO_BYTES):
                    raise ValueError('unsupported or oversized PCM WAV')
                raw = source.readframes(frames)
                if len(raw) != frames * channels * size:
                    raise ValueError('truncated PCM WAV')
    except (wave.Error, EOFError) as exc:
        raise ValueError('invalid PCM WAV') from exc
    return raw, frames, channels, size, rate


def _markers(values, duration, shots=False):
    values = list(islice(iter(values), MAX_MARKERS + 1))
    if len(values) > MAX_MARKERS:
        raise ValueError('too many markers')
    result = []
    for item in values:
        if shots:
            try:
                time, name = item
            except (TypeError, ValueError) as exc:
                raise ValueError('shots must contain (time, name) pairs') from exc
            if (not isinstance(name, str) or len(name) > 256 or
                    any(not (c in '\t\n\r' or 0x20 <= ord(c) <= 0xD7FF or
                             0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF)
                        for c in name)):
                raise ValueError('invalid shot name')
        else:
            time, name = item, None
        time = _fraction(time)
        if not 0 <= time <= duration:
            raise ValueError('marker outside audio')
        result.append((time, name))
    return result


def render(path, *, beats=(), shots=(), fps=Fraction(24), width=1000, height=240):
    """Return deterministic SVG and PNG bytes for a bounded PCM WAV file."""
    if (type(width) is not int or type(height) is not int or
            not 200 <= width <= 4096 or not 160 <= height <= 2048 or width * height > MAX_PIXELS):
        raise ValueError('canvas dimensions exceed limits')
    fps = _fraction(fps)
    if fps <= 0 or fps > 1000:
        raise ValueError('fps must be positive and at most 1000')
    raw, frames, channels, size, rate = _read_pcm(path)
    duration = Fraction(frames, rate)
    beats = _markers(beats, duration)
    shots = _markers(shots, duration, shots=True)
    left, right = 40, width - 40
    center = (90 + height - 40) // 2
    amplitude = center - 90
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                f'<rect width="{width}" height="{height}" fill="white"/>']

    def line(kind, x, y1, y2, color):
        draw.line((x, y1, x, y2), fill=color)
        color_hex = '#%02x%02x%02x' % color
        cap = ' stroke-linecap="square"' if y1 == y2 else ''
        elements.append(f'<line class="{kind}" x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{color_hex}"{cap}/>')

    def png_text(value):
        # Pillow's bundled font has limited coverage. Escape before fitting
        # so each original character and its escape are shortened together.
        return value.replace('\\', '\\\\').encode('ascii', 'backslashreplace').decode('ascii')

    def text_width(label):
        box = draw.textbbox((0, 0), png_text(label))
        return max(0, box[2]) - min(0, box[0])

    def fit(value, limit):
        if text_width(value) > limit:
            low, high = 0, len(value)
            while low + 1 < high:
                mid = (low + high) // 2
                if text_width(value[:mid] + '...') <= limit:
                    low = mid
                else:
                    high = mid
            value = value[:low] + '...'
        return value, text_width(value)

    def label(kind, x, y, value, length):
        draw.text((x, y), png_text(value), fill=(0, 0, 0))
        elements.append(f'<text class="{kind}" x="{x}" y="{y + 10}" font-size="10" '
                        f'textLength="{length}" lengthAdjust="spacingAndGlyphs">{escape(value)}</text>')

    def shot_key(named):
        columns = min((len(named) + 2) // 3, width // 160)
        cell = width // columns
        capacity = 3 * columns
        for i, (time, name) in enumerate(named[:capacity]):
            if i == capacity - 1 and len(named) > capacity:
                entry = f'+{len(named) - i} more'
            else:
                seconds = f'{float(time):.6f}'.rstrip('0').rstrip('.')
                entry = f'{i + 1}. {seconds} s {name}'
            label('shot-key', (i // 3) * cell + 2, (i % 3) * 16,
                  *fit(entry, cell - 4))

    def shot_labels():
        named = sorted(((time, ' '.join(name.split())) for time, name in shots
                        if name.strip()), key=lambda item: item[0])
        # Plan before drawing so a crowded sheet can switch entirely to a key.
        next_free = {24: 0, 2: 0}
        layout = []
        for time, name in named:
            x = xpos(time)
            value, length = fit(name, width)
            start = min(x, width - length)
            for y, boundary in next_free.items():
                if start >= boundary:
                    next_free[y] = start + length + 6
                    layout.append((x, start, y, value, length))
                    break
            else:
                shot_key(named)
                return

        for x, start, y, value, length in layout:
            label('shot-label', start, y, value, length)
            points = [(x - 3, y + 15), (x + 3, y + 15), (x, y + 20)]
            draw.polygon(points, fill=SHOT_COLOR)
            coords = ' '.join(f'{px},{py}' for px, py in points)
            color = '#%02x%02x%02x' % SHOT_COLOR
            elements.append(f'<polygon class="shot-pointer" points="{coords}" fill="{color}"/>')

    def xpos(time):
        return left + round(time * (right - left) / duration)

    # Assign each sample to its nearest pixel; min/max keeps even isolated peaks.
    columns = {}
    step = size * channels
    scale = 1 << (size * 8 - 1)
    for frame in range(frames):
        x = left + round(Fraction(frame * (right - left), frames))
        low, high = columns.get(x, (scale, -scale))
        base = frame * step
        for channel in range(channels):
            offset = base + channel * size
            value = int.from_bytes(raw[offset:offset + size], 'little', signed=size != 1)
            if size == 1:
                value -= 128
            low, high = min(low, value), max(high, value)
        columns[x] = (low, high)
    for x, (low, high) in sorted(columns.items()):
        line('wave', x, center - round(high * amplitude / scale),
             center - round(low * amplitude / scale), WAVE_COLOR)
    for time, _ in beats:
        line('beat', xpos(time), 50, 65, BEAT_COLOR)
    for time, _ in shots:
        line('shot', xpos(time), 70, 85, SHOT_COLOR)
    shot_labels()

    def ruler_row(y, start, end):
        start_width, end_width = text_width(start), text_width(end)
        end_x = min(right - end_width // 2, width - end_width - 2)
        start_x = min(left - start_width // 2, end_x - start_width - 6)
        label('ruler', start_x, y, start, start_width)
        label('ruler', end_x, y, end, end_width)

    # Even one sample at the maximum rate spans more than two microseconds.
    precision = 6 if duration < Fraction(1, 1000) else 3
    ruler_row(height - 35, f'{0:.{precision}f} s', f'{float(duration):.{precision}f} s')
    ruler_row(height - 20, '0 frames', f'{round(duration * fps)} frames')
    elements.append('</svg>')
    output = io.BytesIO()
    image.save(output, format='PNG', optimize=False)
    return '\n'.join(elements).encode('utf-8'), output.getvalue()
