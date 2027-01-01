"""Write and verify an offline Geometry Nodes staircase example.

The graph is contract-validated data. Cable samples and terrain placements
are numerical references kept in a separate artifact; they are not executed
Geometry Nodes output or Blender evaluation evidence.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from atomic_publish import _rename_no_replace
from geonodes_contracts import validate_graph
from geonodes_presets_arch import parametric_staircase
from geonodes_presets_curves import cable_sweep
from geonodes_presets_scatter import poisson_scatter
from scene3d_terrain import Heightfield


SCENARIO = 'outdoor-staircase'
DEFAULTS = dict(width=1.2, riser_height=0.18, tread_depth=0.30, step_count=5,
                cable_start=[-1.8, 1.6, 0.0], cable_end=[1.8, 1.6, 0.0],
                cable_sag=0.24, cable_samples=33, seed=314159,
                terrain_width=6.0, terrain_depth=6.0, terrain_resolution=17,
                terrain_elevation=0.22, placement_count=6, placement_spacing=1.15,
                placement_max_slope=45.0, placement_scale=[0.8, 1.2],
                placement_spin=[0.0, 2 * math.pi])


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build(parameters):
    graph = parametric_staircase(width=parameters['width'],
                                 riser_height=parameters['riser_height'],
                                 tread_depth=parameters['tread_depth'],
                                 step_count=parameters['step_count'])
    staircase = dict(
        width=parameters['width'], riser_height=parameters['riser_height'],
        tread_depth=parameters['tread_depth'], step_count=parameters['step_count'],
        treads=[dict(index=i, elevation=(i + 1) * parameters['riser_height'],
                     rise=parameters['riser_height'], run=parameters['tread_depth'])
                for i in range(parameters['step_count'])],
    )
    start = parameters['cable_start']
    end = parameters['cable_end']
    cable_points, cable_u = cable_sweep(start, end, parameters['cable_sag'], parameters['cable_samples'])
    terrain = Heightfield(width=parameters['terrain_width'], depth=parameters['terrain_depth'],
                          resolution=parameters['terrain_resolution'], seed=parameters['seed'],
                          elevation=parameters['terrain_elevation'])
    items = poisson_scatter(terrain, total=parameters['placement_count'],
                            spacing=parameters['placement_spacing'], seed=parameters['seed'],
                            max_attempts=20000, slope_range=(0, parameters['placement_max_slope']),
                            altitude_range=(-parameters['terrain_elevation'], parameters['terrain_elevation']),
                            scale_range=parameters['placement_scale'], spin_range=parameters['placement_spin'])
    references = dict(
        schema_version=1, kind='geonodes-numerical-references', scenario=SCENARIO,
        units=dict(length='m', angle='rad'),
        statement='Numerical reference samples only; not executable graph data or evaluated geometry.',
        staircase=staircase,
        cable=dict(start=start, end=end, sag=parameters['cable_sag'],
                   samples=cable_points, normalized_polyline_distance=cable_u),
        placements=dict(seed=parameters['seed'], minimum_spacing=parameters['placement_spacing'],
                        items=items),
        repeatability_check=items,
    )
    return graph, references


def _verify(graph, references, manifest, root):
    validate_graph(graph)
    if graph.get('kind') != 'geonodes-graph' or 'references' in graph or 'samples' in graph:
        raise ValueError('Graph must contain only executable graph contract data.')
    if references.get('kind') != 'geonodes-numerical-references':
        raise ValueError('Numerical references are not clearly identified.')
    stairs = references['staircase']
    if len(stairs['treads']) != stairs['step_count']:
        raise ValueError('Tread count does not match the staircase parameters.')
    for i, tread in enumerate(stairs['treads']):
        exposed = {item['id']: item['default'] for item in graph['group_inputs']}
        size = exposed[f"size_{i}"]
        center = exposed[f"center_{i}"]
        graph_rise = center[2] + size[2] / 2
        graph_run = size[1]
        if (not math.isclose(tread['rise'], stairs['riser_height'], abs_tol=1e-12) or
                not math.isclose(tread['run'], stairs['tread_depth'], abs_tol=1e-12) or
                not math.isclose(tread['elevation'], (i + 1) * tread['rise'], abs_tol=1e-12) or
                not math.isclose(graph_rise, tread['elevation'], abs_tol=1e-12) or
                not math.isclose(graph_run, tread['run'], abs_tol=1e-12)):
            raise ValueError('Staircase rise or run verification failed.')
    cable = references['cable']
    samples = cable['samples']
    if samples[0] != cable['start'] or samples[-1] != cable['end']:
        raise ValueError('Cable samples do not preserve their explicit endpoints.')
    sag = samples[0][1] - min(point[1] for point in samples)
    if not math.isclose(sag, cable['sag'], abs_tol=1e-9):
        raise ValueError('Cable sag verification failed.')
    placements = references['placements']
    params = manifest['parameters']
    terrain = Heightfield(width=params['terrain_width'], depth=params['terrain_depth'],
                          resolution=params['terrain_resolution'], seed=params['seed'],
                          elevation=params['terrain_elevation'])
    rerun = poisson_scatter(terrain, total=params['placement_count'],
                            spacing=params['placement_spacing'], seed=params['seed'],
                            max_attempts=20000, slope_range=(0, params['placement_max_slope']),
                            altitude_range=(-params['terrain_elevation'], params['terrain_elevation']),
                            scale_range=params['placement_scale'], spin_range=params['placement_spin'])
    if placements['items'] != references['repeatability_check'] or placements['items'] != rerun:
        raise ValueError('Seeded placements are not repeatable.')
    for i, first in enumerate(placements['items']):
        for second in placements['items'][i + 1:]:
            distance = math.hypot(first['position'][0] - second['position'][0],
                                  first['position'][2] - second['position'][2])
            if distance + 1e-12 < placements['minimum_spacing']:
                raise ValueError('Placement spacing verification failed.')
    if set(manifest['artifacts']) != {'graph.json', 'references.json'}:
        raise ValueError('Manifest artifact list is incomplete.')
    for name, record in manifest['artifacts'].items():
        if _hash(root / name) != record['sha256']:
            raise ValueError('Manifest hash mismatch for ' + name)


def demonstrate(destination, *, riser_height=DEFAULTS['riser_height']):
    destination = Path(destination).absolute()
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'destination already exists: {destination}')
    parameters = dict(DEFAULTS, riser_height=float(riser_height), scenario=SCENARIO)
    stage = Path(tempfile.mkdtemp(prefix='.geonodes-demo-', dir=parent))
    try:
        graph, references = _build(parameters)
        (stage / 'graph.json').write_bytes(_json_bytes(graph))
        (stage / 'references.json').write_bytes(_json_bytes(references))
        manifest = dict(schema_version=1, kind='geonodes-demo-manifest', scenario=SCENARIO,
                        parameters=parameters, units=dict(length='m', angle='rad'),
                        scope='offline graph contract and numerical reference verification; no application execution',
                        artifacts={name: dict(sha256=_hash(stage / name))
                                   for name in ('graph.json', 'references.json')})
        (stage / 'manifest.json').write_bytes(_json_bytes(manifest))
        reopened_graph = json.loads((stage / 'graph.json').read_text(encoding='utf-8'))
        reopened_references = json.loads((stage / 'references.json').read_text(encoding='utf-8'))
        reopened_manifest = json.loads((stage / 'manifest.json').read_text(encoding='utf-8'))
        _verify(reopened_graph, reopened_references, reopened_manifest, stage)
        _rename_no_replace(stage, destination)
        return reopened_manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--riser-height', type=float, default=DEFAULTS['riser_height'])
    args = parser.parse_args(argv)
    try:
        manifest = demonstrate(args.destination, riser_height=args.riser_height)
        print(json.dumps(dict(ok=True, artifacts=len(manifest['artifacts']), scenario=SCENARIO)))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
