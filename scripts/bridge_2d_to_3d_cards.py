"""Convert verified visible decomposition crops to textured canonical-space cards.

The canvas bottom left is the origin; scale_meters is the canvas height in
metres. Pixels and pivots use source coordinates with Y down, while cards use
Y up and face +Z. This produces geometry and provenance, not a rig or export.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np

from character_decomposition import safe_path
from decomposition_package import _validated
from rig_models import Geometry, Mesh, TextureImage, validate_geometry


@dataclass
class CardConversion:
    geometry: Geometry
    provenance: dict


def cards_from_decomposition(root, *, scale_meters=1.0, layer_spacing=0.01, allow_unreviewed=False):
    """Return verified crop cards and source/review metadata for later rigging.

    Higher z_index means closer to a viewer on +Z. Equal z indices remain
    coplanar. The pivot in each provenance record is in the same global space.
    """
    for value, label, positive in ((scale_meters, 'scale_meters', True),
                                   (layer_spacing, 'layer_spacing', False)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(label + ' must be finite and ' + ('positive' if positive else 'nonnegative'))
    if type(allow_unreviewed) is not bool:
        raise ValueError('allow_unreviewed must be boolean')
    root = Path(root).resolve()
    manifest, _, accepted = _validated(root, require_approved=not allow_unreviewed)
    if manifest['review']['status'] == 'rejected':
        raise ValueError('rejected decomposition must be repaired before conversion')
    height = manifest['canvas']['height']
    factor = scale_meters / height
    geometry = Geometry([])
    records = []
    for component in manifest['components']:
        descriptor = component['asset']
        data = safe_path(root, descriptor['path']).read_bytes()
        if hashlib.sha256(data).hexdigest() != descriptor['sha256']:
            raise ValueError('decomposition component bytes changed during conversion: ' + component['id'])
        x0, y0, x1, y1 = component['bbox']
        z = component['z_index'] * layer_spacing
        positions = np.array([[x0*factor, (height-y1)*factor, z],
                              [x1*factor, (height-y1)*factor, z],
                              [x1*factor, (height-y0)*factor, z],
                              [x0*factor, (height-y0)*factor, z]], dtype=np.float64)
        uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float64)
        index = len(geometry.meshes)
        geometry.meshes.append(Mesh(component['id'], positions, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                                    material=index, attributes={'TEXCOORD_0': uv}, name=component['name']))
        geometry.images.append(TextureImage(component['id'], 'image/png', data))
        geometry.textures.append({'source': index})
        geometry.materials.append({'name': component['name'], 'alphaMode': 'BLEND',
                                   'pbrMetallicRoughness': {'baseColorTexture': {'index': index},
                                                            'metallicFactor': 0, 'roughnessFactor': 1}})
        pivot = component['pivot']
        records.append({'id': component['id'], 'parent_id': component['parent_id'],
                        'bbox': copy.deepcopy(component['bbox']), 'z_index': component['z_index'],
                        'pivot': [pivot[0]*factor, (height-pivot[1])*factor, z] if pivot is not None else None,
                        'asset': copy.deepcopy(descriptor), 'review': copy.deepcopy(component['review']),
                        'provenance': copy.deepcopy(component['provenance'])})
    validate_geometry(geometry)
    return CardConversion(geometry, {'source_sha256': manifest['source']['sha256'],
                                    'source': copy.deepcopy(manifest['source']),
                                    'review': copy.deepcopy(manifest['review']), 'accepted': accepted,
                                    'scale_meters': scale_meters, 'meters_per_pixel': factor,
                                    'layer_spacing': layer_spacing, 'components': records})
