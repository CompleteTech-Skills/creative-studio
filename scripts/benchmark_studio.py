#!/usr/bin/env python3
"""Benchmark local atlas and topology operations with deterministic fixtures.

Quick mode uses one sample and a smaller mesh; the normal run uses 20,000
triangles and five samples. p95 uses the nearest-rank definition. Fixtures,
imports, output serialization and temporary-file cleanup are outside timings.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
import tracemalloc

import numpy as np
from PIL import Image, ImageDraw

from compose_atlas import compose_from_source_atlas
from model3d_topology import topology_report
from profile_spec import DEFAULT_PROFILE, load_profile, row_specs
from rig_models import Mesh
import validate_atlas


def atlas_fixture(path):
    profile = load_profile()
    layout = profile['layout']
    image = Image.new('RGBA', (layout['width'], layout['height']), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for _, row, count in row_specs(profile):
        for column in range(count):
            x, y = column * layout['cell_width'], row * layout['cell_height']
            draw.rectangle((x + 20, y + 20, x + 39, y + 39), fill=(80, 140, 200, 255))
    image.save(path)


def mesh_fixture(size):
    positions = np.array([(x, y, 0) for y in range(size + 1)
                          for x in range(size + 1)], dtype=np.float32)
    triangles = []
    for y in range(size):
        for x in range(size):
            a = y * (size + 1) + x
            b, c, d = a + 1, a + size + 1, a + size + 2
            triangles.extend(((a, b, d), (a, d, c)))
    return Mesh('grid', positions, np.array(triangles, dtype=np.int32))


def validate(path):
    # The existing validator is a CLI; run it in this process so allocations
    # and elapsed time include the actual validation, not a child process.
    previous = sys.argv
    try:
        sys.argv = ['validate_atlas', str(path), '--profile', str(DEFAULT_PROFILE)]
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                validate_atlas.main()
            except SystemExit as exc:
                if exc.code != 0:
                    raise RuntimeError('atlas validation failed') from None
            else:
                raise RuntimeError('atlas validator did not report success')
    finally:
        sys.argv = previous


def summarize(elapsed, peaks):
    if not elapsed or len(elapsed) != len(peaks):
        raise ValueError('expected equally sized nonempty samples')
    ordered = sorted(elapsed)
    return {'samples': len(ordered), 'median_seconds': statistics.median(ordered),
            'p95_seconds': ordered[math.ceil(0.95 * len(ordered)) - 1],
            'peak_bytes': max(peaks)}


def measure(operation, repeats):
    elapsed, peaks = [], []
    for _ in range(repeats):
        # Discard any tracing started before fixture setup, including via
        # PYTHONTRACEMALLOC, so each sample has a fresh allocation baseline.
        tracemalloc.stop()
        tracemalloc.start()
        try:
            start = time.perf_counter()
            operation()
            elapsed.append(time.perf_counter() - start)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    return summarize(elapsed, peaks)


def run(quick):
    repeats = 1 if quick else 5
    size = 15 if quick else 100
    with tempfile.TemporaryDirectory() as tmp:
        source, composed = Path(tmp) / 'source.png', Path(tmp) / 'composed.png'
        atlas_fixture(source)
        mesh = mesh_fixture(size)
        # Prepare the validator input independently of the measured runs.
        compose_from_source_atlas(source, False).save(composed)
        operations = {
            'compose_atlas': measure(lambda: compose_from_source_atlas(source, False), repeats),
            'validate_atlas': measure(lambda: validate(composed), repeats),
            'topology_report': measure(lambda: topology_report(mesh), repeats),
        }
    return {
        'schema_version': 1, 'quick': quick,
        'fixture': {'profile': 'codex-v1', 'triangles': len(mesh.triangles)},
        'measurement': {
            'elapsed': 'perf_counter wall time with tracemalloc enabled',
            'p95': 'nearest rank',
            'peak_bytes': 'maximum tracemalloc peak across samples, not process RSS',
            'outside_measurement': 'fixture setup, imports, report writing and cleanup; no child processes',
            'memory_limitations': 'native allocations not tracked by tracemalloc and other processes are excluded',
        },
        'operations': operations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = run(args.quick)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
