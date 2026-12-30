"""Build bounded offline tessellated previews for simple OpenCAD recipes.

Only one box, cylinder or sphere is supported. This adapter does not execute a
CAD kernel or approximate Boolean operations. Metrics are decoded from the GLB.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile

from rig_errors import require
from opencad_recipes import validate_recipe
from model3d_primitives import primitive
from model3d_coordinates import conversion_matrix, transform_geometry
from model3d_interchange import export_mesh
from model3d_topology import topology_report


_UNIT_TO_METERS = {'m': 1., 'cm': .01, 'mm': .001, 'in': .0254, 'ft': .3048}
_DIMENSIONS = {'box': ('width', 'depth', 'height'),
               'cylinder': ('radius', 'height'), 'sphere': ('radius',)}


def _resolved(value, parameters):
    return parameters[value['param']]['default'] if isinstance(value, dict) else value


def build_preview(recipe, *, unit=None, overrides=None):
    """Return a bounded GLB preview with metre dimensions and topology measurements.

    ``unit`` is required host input and must be ``m``, ``cm``, ``mm``, ``in``
    or ``ft``. ``dimensions_m`` always reports measured GLB dimensions in
    metres, regardless of the host unit. Each call validates the recipe and
    overrides through the authoritative validator before resolving dimension
    references. The recipe is not modified. Output geometry is explicitly
    identified as tessellated.
    """
    require(isinstance(unit, str) and unit in _UNIT_TO_METERS,
            'STUDIO_PREVIEW_UNIT', 'An explicit supported host unit is required.', stage='studio-preview')
    if overrides is None:
        overrides = {}
    validated = validate_recipe(recipe, overrides)
    require(len(validated['operations']) == 1, 'STUDIO_PREVIEW_OPERATION',
            'Preview accepts exactly one primitive operation.', stage='studio-preview')
    operation = validated['operations'][0]
    kind = operation['op']
    require(kind in _DIMENSIONS and operation['id'] == validated['result'],
            'STUDIO_PREVIEW_OPERATION', 'Preview result must be one box, cylinder or sphere.',
            stage='studio-preview')

    parameters = {key: _resolved(operation[key], validated['parameters'])
                  for key in _DIMENSIONS[kind]}
    scale = _UNIT_TO_METERS[unit]
    parameters = {key: value * scale for key, value in parameters.items()}
    mesh = primitive(kind, parameters, name=operation['id'])
    geometry = transform_geometry(mesh.geometry(), conversion_matrix(unit_scale=1.))

    # The exporter requires a path and verifies the actual encoded GLB. Keep
    # that path private and remove it on success or every exception.
    with tempfile.TemporaryDirectory(prefix='studio-param-preview-') as temporary:
        destination = Path(temporary) / 'preview'
        export_mesh(geometry, destination, format='glb')
        glb_path = destination / 'model.glb'
        payload = glb_path.read_bytes()
        from rig_import import load_character_model
        decoded = load_character_model(glb_path).geometry

    require(len(payload) <= 256 * 1024**2, 'STUDIO_PREVIEW_LIMIT',
            'Encoded preview exceeds the bounded payload size.', stage='studio-preview')
    measured = decoded.meshes[0].positions
    dimensions = (measured.max(axis=0) - measured.min(axis=0)).tolist()
    topology = topology_report(decoded.meshes[0])
    manifold = not (topology['boundary_edges'] or topology['nonmanifold_edges']
                    or topology['inconsistent_edges'] or topology['degenerate_faces'])
    return {
        'schema_version': 1,
        'kind': 'studio-param-tessellated-preview',
        'recipe': deepcopy(recipe),
        'overrides': deepcopy(overrides),
        'unit': unit,
        'glb': payload,
        'dimensions_m': dimensions,
        'triangles': topology['triangles'],
        'manifold': manifold,
        'topology': {
            'vertices': topology['vertices'],
            'boundary_edges': len(topology['boundary_edges']),
            'nonmanifold_edges': len(topology['nonmanifold_edges']),
            'inconsistent_edges': len(topology['inconsistent_edges']),
            'degenerate_faces': len(topology['degenerate_faces']),
        },
    }
