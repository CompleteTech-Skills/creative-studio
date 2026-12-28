"""Constant standard_surface interchange, not shader execution.

Only the explicitly listed surface inputs are translated. Resource identity,
provenance and render policy are not MaterialX shader properties: imports create
new, unvalidated metadata and callers must supply their own provenance. Textures,
OpenPBR, other graphs and non-default unrepresented surface settings are rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import tempfile
import xml.etree.ElementTree as ET

from defusedxml import ElementTree as safe_xml
from defusedxml.common import DefusedXmlException
from atomic_publish import publish_verified_file
from lookdev_contracts import (
    canonical_bytes, default_surface, read_document, read_resource_bytes, validate_resource,
)
from rig_errors import RigError, require

MAX_XML_BYTES = 1024 * 1024
# MaterialX input name, type, surface field. The base weight is explicitly one.
INPUTS = (('base', 'float'), ('base_color', 'color3'), ('metalness', 'float'),
          ('specular', 'float'), ('specular_color', 'color3'),
          ('specular_roughness', 'float'), ('specular_IOR', 'float'),
          ('transmission', 'float'), ('coat', 'float'), ('coat_roughness', 'float'))


def _fail(message):
    raise RigError('MATERIALX_UNSUPPORTED', message)


def _number(value):
    return format(value, '.17g')


def export_material(material):
    """Serialize a self-contained validated material to deterministic UTF-8 XML."""
    validate_resource(material)
    require(material['kind'] == 'material3d', 'MATERIALX_KIND', 'Expected material3d.')
    for key in ('dependencies', 'texture_slots', 'variants'):
        if material[key]:
            _fail('Unsupported material feature: ' + key)
    if 'graph' in material:
        _fail('Unsupported material feature: graph')
    surface = material['surface']
    defaults = default_surface()
    allowed = {'base_color', 'base_color_space', 'metallic', 'roughness', 'ior',
               'transmission', 'clearcoat', 'specular'}
    for key, value in surface.items():
        if key not in allowed and (key not in defaults or value != defaults[key]):
            _fail('Unsupported surface feature: ' + key)
    if surface['base_color'][3] != 1:
        _fail('Unsupported surface feature: base_color alpha')
    coat = surface.get('clearcoat', {'weight': 0, 'roughness': 0})
    if set(coat) != {'weight', 'roughness'}:
        _fail('Unsupported surface feature: clearcoat normal')
    spec = surface.get('specular', {'strength': 1, 'color': [1, 1, 1]})
    values = (1, surface['base_color'][:3], surface['metallic'], spec['strength'],
              spec['color'], surface['roughness'], surface['ior'],
              surface.get('transmission', 0), coat['weight'], coat['roughness'])
    root = ET.Element('materialx', {'version': '1.38'})
    shader = ET.SubElement(root, 'standard_surface', {'name': 'surface', 'type': 'surfaceshader'})
    for (name, kind), value in zip(INPUTS, values):
        encoded = ', '.join(map(_number, value)) if kind == 'color3' else _number(value)
        ET.SubElement(shader, 'input', {'name': name, 'type': kind, 'value': encoded})
    node = ET.SubElement(root, 'surfacematerial', {'name': 'material', 'type': 'material'})
    ET.SubElement(node, 'input', {'name': 'surfaceshader', 'type': 'surfaceshader', 'nodename': 'surface'})
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='utf-8', xml_declaration=True) + b'\n'


def import_material(data):
    """Read a bounded, self-contained MaterialX graph; reject all other features."""
    require(isinstance(data, bytes) and 0 < len(data) <= MAX_XML_BYTES,
            'MATERIALX_SIZE', 'MaterialX document must be nonempty and at most 1 MiB.')
    try:
        root = safe_xml.fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (ET.ParseError, DefusedXmlException, ValueError) as exc:
        raise RigError('MATERIALX_XML', 'Invalid or unsafe MaterialX XML: ' + str(exc)) from exc
    require(root.tag == 'materialx' and root.attrib in ({'version': '1.38'}, {'version': '1.39'}),
            'MATERIALX_GRAPH', 'Expected MaterialX 1.38 or 1.39 without extra attributes.')
    for element in root.iter():
        require(not (element.text or '').strip() and not (element.tail or '').strip(),
                'MATERIALX_GRAPH', 'Unexpected XML text in material graph.')
    children = list(root)
    require(len(children) == 2, 'MATERIALX_GRAPH', 'Expected exactly one shader and one material.')
    shaders = [x for x in children if x.tag == 'standard_surface']
    materials = [x for x in children if x.tag == 'surfacematerial']
    require(len(shaders) == len(materials) == 1, 'MATERIALX_GRAPH', 'Unsupported graph nodes.')
    shader, node = shaders[0], materials[0]
    require(set(shader.attrib) == {'name', 'type'} and shader.get('name') and
            shader.get('type') == 'surfaceshader', 'MATERIALX_GRAPH', 'Invalid standard_surface.')
    require(set(node.attrib) == {'name', 'type'} and node.get('name') and
            node.get('name') != shader.get('name') and node.get('type') == 'material',
            'MATERIALX_GRAPH', 'Invalid surfacematerial.')
    links = list(node)
    require(len(links) == 1 and links[0].tag == 'input' and not list(links[0]) and
            links[0].attrib == {'name': 'surfaceshader', 'type': 'surfaceshader',
                                'nodename': shader.get('name')},
            'MATERIALX_GRAPH', 'Invalid or broken surface shader connection.')
    expected = dict(INPUTS)
    values = {}
    for item in shader:
        name = item.get('name')
        require(item.tag == 'input' and name in expected and name not in values and
                set(item.attrib) == {'name', 'type', 'value'} and
                item.get('type') == expected[name] and not list(item),
                'MATERIALX_INPUT', 'Unsupported, connected, duplicate or invalid input: ' + str(name))
        try:
            parts = item.attrib['value'].split(',')
            require(len(parts) == (3 if expected[name] == 'color3' else 1),
                    'MATERIALX_INPUT', 'Invalid input component count: ' + name)
            numbers = [float(part) for part in parts]
            require(all(math.isfinite(n) for n in numbers), 'MATERIALX_INPUT', 'Nonfinite input: ' + name)
        except ValueError as exc:
            raise RigError('MATERIALX_INPUT', 'Invalid numeric input: ' + name) from exc
        values[name] = numbers if expected[name] == 'color3' else numbers[0]
    require(set(values) == set(expected) and values['base'] == 1,
            'MATERIALX_INPUT', 'All supported inputs are required and base must be one.')
    surface = dict(base_color=values['base_color'] + [1.0], base_color_space='linear-srgb',
                   metallic=values['metalness'], roughness=values['specular_roughness'],
                   ior=values['specular_IOR'], opacity=1.0, alpha_mode='OPAQUE', alpha_cutoff=.5,
                   double_sided=False, normal_orientation='opengl-positive-y',
                   transmission=values['transmission'],
                   specular=dict(strength=values['specular'], color=values['specular_color']),
                   clearcoat=dict(weight=values['coat'], roughness=values['coat_roughness']))
    result = dict(schema_version=1, kind='material3d', id='materialx-import', version='1.0.0',
                  dependencies=[], provenance=dict(origin='import', tool='lookdev_materialx',
                  created_at='1970-01-01T00:00:00Z', source_hashes=[], attribution='Unknown; provide source attribution',
                  license=dict(identifier='unknown', source='unknown')),
                  validation_status='unvalidated', capabilities=[], workflow='metallic-roughness',
                  surface=surface, texture_slots={}, variants={}, render_policy=dict(strict=True,
                  allow_approximations=False, required_features=[], fallback='reject'))
    validate_resource(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('export', 'import'))
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        if args.action == 'export':
            data = export_material(read_document(args.input))
        else:
            xml = read_resource_bytes(args.input, MAX_XML_BYTES)
            data = canonical_bytes(import_material(xml))
        with tempfile.TemporaryFile() as source:
            source.write(data)
            source.flush()
            publish_verified_file(source.fileno(), args.output,
                                  expected_sha256=hashlib.sha256(data).hexdigest(),
                                  expected_size=len(data), max_bytes=len(data))
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
