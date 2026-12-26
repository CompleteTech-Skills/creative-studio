#!/usr/bin/env python3
"""Read COLLADA 1.4/1.5 .dae meshes and skeletons as canonical +Y-up meter geometry.

This importer never writes COLLADA. A document type declaration is refused before
any entity can exist, references outside the document are never followed, and
textures must be local files below the document's own directory. Whatever the
canonical model cannot hold is listed in ``report['loss']`` instead of vanishing.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import unquote
from xml.parsers import expat

import numpy as np

from rig_errors import RigError, atomic_json, open_payload, portable_name, require, sha256, slug
from rig_geometry import analyze_geometry
from rig_gltf import GltfBuilder, _export_geometry, export_geometry
from rig_import import ImportedModel, _decode_texture
from rig_math import axis_angle, decompose, qmatrix, transform_normals, transform_points
from rig_models import Geometry, Mesh, SkinWeights, TextureImage, validate_geometry
from rig_obj import triangulate_polygon
from rig_skeleton import validate_skeleton
from rig_skinning import validate_skin
from rig_source_snapshot import import_limits

NAMESPACES = {'http://www.collada.org/2005/11/COLLADASchema': '1.4',
              'http://www.collada.org/2008/03/COLLADASchema': '1.5'}
# COLLADA fixes the third axis as well: Z_UP content looks along +Y, so source -Y becomes +Z.
UP_AXES = {'Y_UP': np.eye(4),
           'Z_UP': np.array([[1., 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])}
MAX_DEPTH = 1024
MAX_SCENE_NODES = 65536
MAX_MESHES = 4096
MAX_INPUTS = 32
MAX_POLYGON = 256
# Ear clipping is quadratic per polygon; this bounds the sum over every polygon above four corners.
MAX_POLYGON_WORK = 4_000_000
WRAP = {'WRAP': 10497, 'MIRROR': 33648, 'CLAMP': 33071}
SHADERS = ('phong', 'blinn', 'lambert', 'constant')
PRIMITIVES = ('triangles', 'polylist', 'polygons', 'tristrips', 'trifans')
# Whole libraries that the canonical model has no place for, by reported feature.
UNSUPPORTED_LIBRARIES = {
    'library_animations': 'animation', 'library_animation_clips': 'animation-clip',
    'library_cameras': 'camera', 'library_lights': 'light', 'library_formulas': 'formula',
    'library_force_fields': 'physics', 'library_physics_materials': 'physics',
    'library_physics_models': 'physics', 'library_physics_scenes': 'physics',
    'library_joints': 'kinematics', 'library_kinematics_models': 'kinematics',
    'library_kinematics_scenes': 'kinematics', 'library_articulated_systems': 'kinematics'}


class _Element:
    __slots__ = ('tag', 'attrs', 'children', 'text', 'digest')

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.children, self.text, self.digest = tag, attrs, [], '', None

    def all(self, *tags):
        return [child for child in self.children if child.tag in tags]

    def one(self, *tags):
        return next((child for child in self.children if child.tag in tags), None)


class _Loss:
    """Count what each source feature became; one entry per feature and disposition."""
    def __init__(self):
        self.entries = {}

    def add(self, feature, disposition, count=1, reason=None):
        if count:
            entry = self.entries.setdefault((feature, disposition), dict(feature=feature, disposition=disposition, count=0))
            entry['count'] += int(count)
            if reason:entry['reason'] = reason

    def report(self):
        return dict(schema_version=1, direction='import', format='dae',
                    features=[self.entries[key] for key in sorted(self.entries)])


def _need(condition, code, message, **details):
    require(condition, 'RIG_DAE_' + code, message, stage='import', **details)


def _integer(text, message, minimum=0):
    _need(isinstance(text, str) and re.fullmatch(r'\s*\+?[0-9]{1,10}\s*', text) is not None and int(text) >= minimum,
          'NUMBER', message, observed=str(text)[:64])
    return int(text)


def _parse(payload, limits):
    """Build a bounded element tree. Any DTD stops the parse, whatever the encoding."""
    maximum = max(1, limits['memory_bytes'] // 4096)
    root, stack, texts, ids = None, [], [], {}
    elements = skipped = extras = 0
    namespace = None

    def refuse_dtd(*_):
        raise RigError('RIG_DAE_DTD', 'Document type declarations and entities are not allowed in COLLADA input.',
                       stage='import', correction='Remove the DOCTYPE and write entity values in place.')

    def declaration(_version, encoding, _standalone):
        _need(encoding is None or encoding.lower() in ('utf-8', 'utf-16', 'us-ascii', 'iso-8859-1'),
              'ENCODING', 'Save the document as UTF-8 or UTF-16.', observed=encoding)

    def start(name, attrs):
        nonlocal root, elements, skipped, extras, namespace
        if skipped:
            skipped += 1
            return
        uri, _, tag = name.rpartition('\n')
        if root is None:
            _need(tag == 'COLLADA' and uri in NAMESPACES, 'FORMAT', 'Expected a COLLADA 1.4 or 1.5 document.')
            namespace = uri
        elif uri != namespace or tag == 'extra':
            # Vendor data has no portable meaning and must not add IDs or elements.
            extras += 1; skipped = 1
            return
        elements += 1
        _need(elements <= maximum, 'LIMIT_ELEMENTS', 'Document has too many XML elements; triangulate it as <triangles>.',
              expected=maximum)
        _need(len(stack) < MAX_DEPTH, 'LIMIT_DEPTH', f'XML nesting exceeds {MAX_DEPTH} levels.')
        element = _Element(tag, attrs)
        if stack:stack[-1].children.append(element)
        else:root = element
        stack.append(element); texts.append([])

    def end(_name):
        nonlocal skipped
        if skipped:
            skipped -= 1
            return
        element, parts = stack.pop(), texts.pop()
        if not element.children:element.text = ''.join(parts)
        element.digest = hash((element.tag, tuple(sorted(element.attrs.items())), element.text,
                               tuple(child.digest for child in element.children)))
        name = element.attrs.get('id')
        if name is not None:
            # Blender writes an armature twice when its mesh is not parented to it. Identical
            # copies are one thing; different elements make the ID unusable, not the document.
            first = ids.setdefault(name, element)
            if first is not None and first.digest != element.digest:ids[name] = None

    def characters(data):
        if not skipped:texts[-1].append(data)

    parser = expat.ParserCreate(namespace_separator='\n')
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.XmlDeclHandler = declaration
    parser.StartDoctypeDeclHandler = refuse_dtd
    parser.EntityDeclHandler = refuse_dtd
    parser.ExternalEntityRefHandler = refuse_dtd
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = characters
    try:
        parser.Parse(payload, True)
    except (expat.ExpatError, ValueError, LookupError) as exc:
        if isinstance(exc, RigError):raise
        raise RigError('RIG_DAE_XML', 'Invalid XML: ' + str(exc), stage='import') from exc
    return root, ids, NAMESPACES[namespace], extras


def _affine(values, label):
    matrix = np.asarray(values, dtype=float).reshape(4, 4)
    _need(np.array_equal(matrix[3], [0, 0, 0, 1]), 'TRANSFORM', 'Matrices must be affine.', asset=label)
    return matrix


class _Importer:
    def __init__(self, path, scale, limits, rig):
        self.limits, self.rig = import_limits(limits), rig
        require(isinstance(scale, (int, float)) and not isinstance(scale, bool) and 0 < scale <= 10000,
                'RIG_SCALE', 'Import scale must be finite and positive, at most 10000.')
        path = Path(path)
        require(path.suffix.lower() == '.dae' and path.is_file() and not path.is_symlink(),
                'RIG_SOURCE', 'Choose a regular .dae file.')
        self.folder = path.parent.resolve()
        self.path = self.folder / path.name
        self.encoded = self.pixels = self.numbers = self.polygon_work = 0
        self.vertices = self.triangles = 0
        self.dependencies = [self.path]
        payload = self.read(path.name)
        self.source_sha256 = hashlib.sha256(payload).hexdigest()
        self.loss = _Loss()
        self.root, self.ids, self.version, extras = _parse(payload, self.limits)
        self.loss.add('extra', 'unsupported', extras, 'Vendor-specific data has no portable meaning.')
        declared = self.root.attrs.get('version', '')
        _need(declared.startswith(self.version + '.'), 'VERSION', 'Document version does not match its COLLADA namespace.',
              expected=self.version, observed=declared[:64])
        self.basis(scale)
        self.arrays, self.sources, self.images, self.materials, self.scopes = {}, {}, {}, {}, {}
        self.geometry = Geometry([])

    def read(self, name):
        with open_payload(self.folder, name) as (stream, info):
            require(0 < info.st_size <= self.limits['source_bytes'], 'RIG_LIMIT_SOURCE',
                    'Source must hold bytes within its byte budget.', asset=name)
            self.encoded += info.st_size
            require(self.encoded <= min(self.limits['dependency_bytes'], self.limits['memory_bytes'] // 3),
                    'RIG_LIMIT_DEPENDENCIES', 'Source files exceed their combined byte budget.', asset=name)
            data = stream.read(info.st_size + 1)
        require(len(data) == info.st_size, 'RIG_SOURCE_CHANGED', 'Source size changed during reading.', asset=name)
        return data

    # --- shared document access -------------------------------------------------

    def ref(self, url, *tags):
        """Resolve a same-document reference; nothing else is ever opened."""
        url = (url or '').strip()
        require(url.startswith('#'), 'RIG_PATH', 'References must stay inside the document.', stage='import',
                asset=url[:256], correction='Merge the referenced document into this one.')
        return self.by_id(url[1:], *tags)

    def by_id(self, name, *tags):
        if name not in self.ids:name = unquote(name)
        target = self.ids.get(name)
        _need(name not in self.ids or target is not None, 'DUPLICATE_ID', 'A referenced ID belongs to several different elements.', asset=name[:256])
        _need(target is not None and target.tag in tags, 'REFERENCE', 'Reference has no matching ' + '/'.join(tags) + '.', asset=name[:256])
        return target

    def spend(self, count):
        """Charge parsed or copied numbers to one budget, so shared arrays cannot multiply."""
        self.numbers += count
        _need(self.numbers * 32 <= self.limits['memory_bytes'], 'LIMIT_NUMBERS', 'Document holds too many numbers.')

    def values(self, text, label, *, whole=False, count=None):
        """Parse a whitespace-separated number list in bounded pieces."""
        result, start = [], 0
        while start < len(text):
            stop = min(len(text), start + 1048576)
            # Finish the current token so that no number is cut in two.
            while stop < len(text) and not text[stop].isspace():
                stop += 1
                _need(stop - start <= 1048576 + 4096, 'NUMBER', 'Number is too long.', asset=label)
            tokens = text[start:stop].split()
            self.spend(len(tokens))
            try:
                _need('_' not in text[start:stop], 'NUMBER', 'Invalid number.', asset=label)
                result.append(np.fromiter(map(int if whole else float, tokens), np.int64 if whole else np.float64, len(tokens)))
            except (ValueError, OverflowError) as exc:
                if isinstance(exc, RigError):raise
                raise RigError('RIG_DAE_NUMBER', 'Invalid number: ' + str(exc)[:200], stage='import', asset=label) from exc
            start = stop
        result = np.concatenate(result) if result else np.zeros(0, np.int64 if whole else np.float64)
        require(np.isfinite(result).all(), 'RIG_NONFINITE', 'COLLADA numbers must be finite.', asset=label)
        _need(count is None or len(result) == count, 'NUMBER', 'Wrong number of values.', asset=label, expected=count, observed=len(result))
        return result

    def basis(self, scale):
        """Turn the declared unit and up axis into one source-to-canonical matrix."""
        asset = self.root.one('asset')
        def declared(element):
            unit, axis = element.one('unit'), element.one('up_axis')
            try:meter = float(unit.attrs.get('meter', '1')) if unit is not None else 1.
            except ValueError:meter = math.nan
            require(0 < meter <= 10000, 'RIG_SCALE', 'The declared unit must be a positive number of meters, at most 10000.')
            return meter, axis.text.strip() if axis is not None else 'Y_UP'
        self.meter, self.up_axis = declared(asset) if asset is not None else (1., 'Y_UP')
        _need(self.up_axis in UP_AXES, 'UP_AXIS', 'up_axis must be Y_UP or Z_UP.', observed=self.up_axis[:64])
        stack = [child for child in self.root.children if child is not asset]
        while stack:
            element = stack.pop()
            if element.tag == 'asset' and (element.one('unit') or element.one('up_axis')):
                meter, axis = declared(element)
                _need((element.one('unit') is None or meter == self.meter)
                      and (element.one('up_axis') is None or axis == self.up_axis),
                      'MIXED_UNITS', 'Part of the document overrides the unit or up axis.',
                      correction='Export the document with one unit and one up axis.')
            stack.extend(element.children)
        self.factor = self.meter * scale
        require(1e-9 <= self.factor <= 1e6, 'RIG_SCALE', 'Unit and import scale combine to an unusable scale.', observed=self.factor)
        self.convert = UP_AXES[self.up_axis] @ np.diag([self.factor, self.factor, self.factor, 1.])
        self.revert = np.diag([1/self.factor, 1/self.factor, 1/self.factor, 1.]) @ UP_AXES[self.up_axis].T

    def source(self, element):
        """Read the named columns of one <source> accessor as (array kind, names, rows)."""
        if id(element) in self.sources:return self.sources[id(element)]
        label = element.attrs.get('id', 'source')[:256]
        technique = element.one('technique_common')
        accessor = technique.one('accessor') if technique is not None else None
        _need(accessor is not None, 'SOURCE', 'Source has no common accessor.', asset=label)
        array = self.ref(accessor.attrs.get('source'), 'float_array', 'Name_array', 'IDREF_array', 'SIDREF_array')
        if id(array) not in self.arrays:
            size = _integer(array.attrs.get('count'), 'Arrays need a count.')
            if array.tag == 'float_array':data = self.values(array.text, label, count=size)
            else:
                data = array.text.split()
                _need(len(data) == size, 'NUMBER', 'Wrong number of names.', asset=label, expected=size, observed=len(data))
            self.arrays[id(array)] = data
        data = self.arrays[id(array)]
        count = _integer(accessor.attrs.get('count'), 'Accessors need a count.')
        stride = _integer(accessor.attrs.get('stride', '1'), 'Accessor stride must be positive.', 1)
        offset = _integer(accessor.attrs.get('offset', '0'), 'Accessor offset must not be negative.')
        names, columns, position = [], [], 0
        for param in accessor.all('param'):
            width = 16 if param.attrs.get('type') == 'float4x4' else 1
            # An accessor skips the values of a parameter that has no name.
            if width == 16 or 'name' in param.attrs:
                names.append(param.attrs.get('name', '')); columns.extend(range(position, position + width))
            position += width
            _need(position <= stride, 'SOURCE', 'Accessor parameters exceed its stride.', asset=label)
        _need(bool(columns), 'SOURCE', 'Accessor names no parameters.', asset=label)
        _need(count == 0 or offset + (count - 1) * stride + max(columns) < len(data),
              'SOURCE', 'Accessor reads past the end of its array.', asset=label)
        self.spend(count * len(columns))
        if array.tag == 'float_array':
            rows = data[offset + np.arange(count)[:, None] * stride + np.array(columns)[None, :]]
        else:
            rows = [data[offset + i * stride + columns[0]] for i in range(count)]
        self.sources[id(element)] = array.tag, names, rows
        return self.sources[id(element)]

    def vectors(self, element, order, label):
        """Return float columns in the requested order, or in file order when unnamed so."""
        kind, names, rows = self.source(element)
        _need(kind == 'float_array' and rows.shape[1] >= len(order), 'SOURCE', f'Expected {len(order)} float parameters.', asset=label)
        columns = [names.index(name) for name in order] if set(order) <= set(names) else range(len(order))
        return rows[:, list(columns)]

    def inputs(self, element):
        """Return (semantic, set, offset, source element), expanding <vertices>."""
        items = element.all('input')
        _need(len(items) <= MAX_INPUTS, 'INPUT', 'Too many inputs.')
        result = {}
        for item in items:
            offset = _integer(item.attrs.get('offset'), 'Inputs need an offset.')
            _need(offset < MAX_INPUTS, 'INPUT', 'Input offset is too large.')
            entries = [(item.attrs.get('semantic', ''), _integer(item.attrs.get('set', '0'), 'Input set must be a number.'), item)]
            if entries[0][0] == 'VERTEX':
                shared = self.ref(item.attrs.get('source'), 'vertices').all('input')
                _need(len(shared) <= MAX_INPUTS, 'INPUT', 'Too many inputs.')
                entries = [(value.attrs.get('semantic', ''), 0, value) for value in shared]
            for semantic, number, value in entries:
                _need((semantic, number) not in result, 'INPUT', 'An input is given twice.', observed=semantic[:64])
                result[semantic, number] = offset, self.ref(value.attrs.get('source'), 'source')
        return result

    # --- geometry ---------------------------------------------------------------

    def rows(self, element, width, label):
        data = self.values(element.text, label, whole=True)
        _need(len(data) % width == 0, 'INDEX', 'Index list does not match its inputs.', asset=label)
        return data.reshape(-1, width)

    def corners(self, primitive, width, positions, position_offset, label):
        """Return (corner index rows, triangles over those rows)."""
        lists = [self.rows(p, width, label) for p in primitive.all('p')]
        _need(primitive.one('ph') is None, 'POLYGON', 'Triangulate polygons with holes in the source editor.', asset=label)
        count = _integer(primitive.attrs.get('count'), 'Primitives need a count.')
        budget = self.limits['triangles'] - self.triangles
        def admit(number):
            require(number <= budget, 'RIG_LIMIT_TRIANGLES', 'Triangle budget exceeded.')
        rows = np.concatenate(lists) if lists else np.zeros((0, width), np.int64)
        require(not len(rows) or (rows[:, position_offset].min() >= 0 and rows[:, position_offset].max() < len(positions)),
                'RIG_DAE_INDEX', 'Primitive references a missing vertex.', stage='import', asset=label)
        if primitive.tag == 'triangles':
            _need(len(rows) == count * 3, 'INDEX', 'Triangle count does not match its indices.', asset=label)
            admit(count)
            return rows, np.arange(len(rows)).reshape(-1, 3)
        if primitive.tag in ('tristrips', 'trifans'):
            _need(len(lists) == count, 'INDEX', 'Primitive count does not match its index lists.', asset=label)
            admit(sum(max(0, len(item) - 2) for item in lists))
            result, start = [np.zeros((0, 3), np.int64)], 0
            for item in lists:
                _need(len(item) >= 3, 'INDEX', 'Strips and fans need three vertices.', asset=label)
                step = np.arange(len(item) - 2)
                if primitive.tag == 'trifans':triangles = np.stack([np.zeros_like(step), step + 1, step + 2], axis=1)
                else:triangles = np.stack([step + step % 2, step + 1 - step % 2, step + 2], axis=1)
                result.append(triangles + start); start += len(item)
            triangles = np.concatenate(result)
            # Strips repeat vertices to jump between parts; those triangles were never surface.
            used = rows[:, position_offset][triangles]
            return rows, triangles[(used[:, 0] != used[:, 1]) & (used[:, 1] != used[:, 2]) & (used[:, 2] != used[:, 0])]
        if primitive.tag == 'polygons':sizes = np.array([len(item) for item in lists], dtype=np.int64)
        else:
            vcount = primitive.one('vcount')
            sizes = self.values(vcount.text if vcount is not None else '', label, whole=True)
        _need(len(sizes) == count and (not count or (sizes.min() >= 3 and sizes.max() <= MAX_POLYGON)) and sizes.sum() == len(rows),
              'POLYGON', f'Polygons need 3 to {MAX_POLYGON} vertices each and matching counts.', asset=label)
        admit(int((sizes - 2).sum()))
        return rows, self.triangulate(sizes, positions[rows[:, position_offset]], label)

    def triangulate(self, sizes, points, label):
        """Split polygons in file order. Quads may be uneven; larger polygons must be flat."""
        starts, targets = np.cumsum(sizes) - sizes, np.cumsum(sizes - 2) - (sizes - 2)
        result = np.zeros((int((sizes - 2).sum()), 3), np.int64)
        chosen = sizes == 3
        result[targets[chosen]] = starts[chosen][:, None] + np.arange(3)
        chosen = sizes == 4
        if chosen.any():
            a, b, c, d = (points[starts[chosen] + i] for i in range(4))
            def agreement(first, second):
                """Cosine between two triangle normals: positive when both face the same way."""
                scale = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
                return np.divide(np.sum(first * second, axis=1), scale, out=np.zeros(len(scale)), where=scale > 0)
            split_ac = agreement(np.cross(b - a, c - a), np.cross(c - a, d - a))
            split_bd = agreement(np.cross(c - b, d - b), np.cross(d - b, a - b))
            # Concave corners make one diagonal leave the quad; the first one wins whenever it is usable.
            use_bd = (split_ac <= 0) & (split_bd > split_ac)
            pattern = np.where(use_bd[:, None], [[1, 2, 3, 1, 3, 0]], [[0, 1, 2, 0, 2, 3]]) + starts[chosen][:, None]
            result[targets[chosen]], result[targets[chosen] + 1] = pattern[:, :3], pattern[:, 3:]
            self.loss.add('quad', 'approximated', np.sum(np.maximum(split_ac, split_bd) < 1 - 1e-6),
                          'Uneven or folded quads are split along one diagonal, so their exact surface is a choice.')
        for index in np.flatnonzero(sizes > 4):
            size = int(sizes[index]); self.polygon_work += size * size
            _need(self.polygon_work <= MAX_POLYGON_WORK, 'LIMIT_POLYGONS', 'Too many large polygons; triangulate the source.')
            polygon = triangulate_polygon(points[starts[index]:starts[index] + size])
            result[targets[index]:targets[index] + size - 2] = np.asarray(polygon) + starts[index]
        return result

    def primitive(self, primitive, label):
        """Decode one primitive once into source-space arrays, or None when it is empty."""
        inputs = self.inputs(primitive)
        width = max((offset for offset, _ in inputs.values()), default=0) + 1
        _need(('POSITION', 0) in inputs, 'INPUT', 'Primitive has no vertex positions.', asset=label)
        offset, source = inputs['POSITION', 0]
        positions = self.vectors(source, 'XYZ', label)
        rows, triangles = self.corners(primitive, width, positions, offset, label)
        if not len(triangles):return None
        attributes = [('POSITION', offset, positions)]
        sets = sorted(number for semantic, number in inputs if semantic == 'TEXCOORD')
        for (semantic, number), (offset, source) in sorted(inputs.items()):
            if semantic == 'NORMAL' and number == min(n for s, n in inputs if s == 'NORMAL'):
                attributes.append(('NORMAL', offset, self.vectors(source, 'XYZ', label)))
            elif semantic == 'TEXCOORD' and number in sets[:2]:
                data = self.vectors(source, 'ST', label)
                attributes.append((f'TEXCOORD_{sets.index(number)}', offset, np.stack([data[:, 0], 1 - data[:, 1]], axis=1)))
            elif semantic == 'COLOR' and number == min(n for s, n in inputs if s == 'COLOR'):
                names = self.source(source)[1]
                data = self.vectors(source, 'RGBA' if len(names) >= 4 else 'RGB', label)
                attributes.append(('COLOR_0', offset, data if data.shape[1] == 4 else np.c_[data, np.ones(len(data))]))
            elif semantic != 'POSITION':
                self.loss.add('vertex-' + (slug(semantic) if semantic else 'input'), 'unsupported', 1,
                              'The canonical mesh has no place for this input or extra set.')
        used = rows[triangles.ravel()]
        key, size = np.zeros(len(used), np.int64), 1
        for name, offset, data in attributes:
            index = used[:, offset]
            _need(index.min() >= 0 and index.max() < len(data), 'INDEX', 'Primitive references missing vertex data.', asset=label + ':' + name)
            if size * len(data) >= 2**62:
                values, key = np.unique(key, return_inverse=True); size = len(values)
            key = key * len(data) + index; size *= len(data)
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        # Number the shared vertices by first use, so output does not depend on the sort.
        order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
        chosen = used[first[order]]
        arrays = {name: data[chosen[:, offset]] for name, offset, data in attributes}
        if 'NORMAL' in arrays and not np.all(np.linalg.norm(arrays['NORMAL'], axis=1) > 1e-8):
            del arrays['NORMAL']
            self.loss.add('vertex-normal', 'approximated', 1, 'A mesh with zero-length normals gets computed normals.')
        return dict(arrays=arrays, triangles=rank[inverse].reshape(-1, 3), sources=chosen[:, attributes[0][1]],
                    count=len(positions), sets=sets[:2], symbol=primitive.attrs.get('material'))

    def decode(self, element):
        """Decode one <geometry> once; instances then share the arrays."""
        label = element.attrs.get('id', 'geometry')[:256]
        mesh = element.one('mesh')
        if mesh is None:
            self.loss.add('geometry', 'unsupported', 1, 'Splines, convex hulls and B-reps are not triangle meshes.')
            return []
        self.loss.add('line', 'unsupported', sum(_integer(line.attrs.get('count'), 'Primitives need a count.')
                                                 for line in mesh.all('lines', 'linestrips')), 'Line primitives have no surface.')
        return [part for part in (self.primitive(value, label) for value in mesh.all(*PRIMITIVES)) if part is not None]

    # --- materials --------------------------------------------------------------

    def image(self, element):
        """Return a texture image index, or None for a format reported as lost."""
        name = self.image_name(element)
        if name in self.images:return self.images[name]
        if name is None or Path(name).suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            self.loss.add('texture', 'unsupported', 1, 'Only external PNG and JPEG textures can be carried over.')
            self.images[name] = None
            return None
        data = self.read(name)
        mime, pixels = _decode_texture(data, self.limits, self.pixels)
        self.pixels += pixels
        self.dependencies.append(self.folder / name)
        self.geometry.images.append(TextureImage(name, mime, data))
        self.images[name] = len(self.geometry.images) - 1
        return self.images[name]

    @staticmethod
    def image_name(element):
        """Return the portable path below the document, or None for embedded data."""
        source = element.one('init_from')
        if source is not None and source.children:source = source.one('ref')
        if source is None or not source.text.strip():return None
        uri = source.text.strip()
        # A scheme also covers file:, http: and Windows drive letters.
        require(re.match(r'[A-Za-z][A-Za-z0-9+.-]*:|[/\\]', uri) is None, 'RIG_PATH',
                'Textures must be relative paths below the document.', stage='import', asset=uri[:256])
        name = unquote(uri)
        while name.startswith('./'):name = name[2:]
        return portable_name(name)

    def parameter(self, scopes, name):
        return next((item for scope in scopes for item in scope.all('newparam') if item.attrs.get('sid') == name), None)

    def texture(self, element, scopes):
        """Follow <texture> to a glTF texture index through at most two parameters."""
        name = element.attrs.get('texture', '')
        param = self.parameter(scopes, name)
        sampler = param.one('sampler2D') if param is not None else None
        image, wraps = None, {}
        if sampler is not None:
            instance, source = sampler.one('instance_image'), sampler.one('source')
            if instance is not None:image = self.ref(instance.attrs.get('url'), 'image')
            elif source is not None:
                param = self.parameter(scopes, source.text.strip())
                surface = param.one('surface') if param is not None else None
                start = surface.one('init_from') if surface is not None else None
                _need(start is not None, 'REFERENCE', 'Texture sampler has no image.', asset=name[:256])
                image = self.by_id(start.text.strip(), 'image')
            for tag, field in (('wrap_s', 'wrapS'), ('wrap_t', 'wrapT')):
                mode = sampler.one(tag).text.strip() if sampler.one(tag) is not None else 'WRAP'
                if mode not in WRAP:self.loss.add('texture-wrap', 'approximated', 1, 'Border modes become clamp to edge.')
                wraps[field] = WRAP.get(mode, 33071)
        # Older exporters name the image directly instead of a sampler.
        if image is None:image = self.by_id(name, 'image')
        index = self.image(image)
        if index is None:return None
        value = dict(source=index)
        if any(mode != 10497 for mode in wraps.values()):
            if wraps not in self.geometry.samplers:self.geometry.samplers.append(wraps)
            value['sampler'] = self.geometry.samplers.index(wraps)
        if value not in self.geometry.textures:self.geometry.textures.append(value)
        return self.geometry.textures.index(value)

    def color(self, element, label):
        value = element.one('color') if element is not None else None
        if value is None:return None
        color = self.values(value.text, label, count=4)
        require(np.all((color >= 0) & (color <= 1)), 'RIG_MATERIAL', 'Material colors must be in [0, 1].', asset=label)
        return color

    def opacity(self, shader, label):
        """Apply the COLLADA opaque modes to a single alpha value."""
        transparent, amount = shader.one('transparent'), shader.one('transparency')
        if transparent is None and amount is None:return 1.
        factor = 1.
        if amount is not None and amount.one('float') is not None:
            factor = float(self.values(amount.one('float').text, label, count=1)[0])
            require(0 <= factor <= 1, 'RIG_MATERIAL', 'Transparency must be in [0, 1].', asset=label)
        if transparent is not None and transparent.one('texture') is not None:
            self.loss.add('opacity-texture', 'unsupported', 1, 'Opacity textures are not read; the surface stays opaque.')
            return 1.
        mode = transparent.attrs.get('opaque', 'A_ONE') if transparent is not None else 'A_ONE'
        _need(mode in ('A_ONE', 'A_ZERO', 'RGB_ONE', 'RGB_ZERO'), 'MATERIAL', 'Unknown opaque mode.', asset=label)
        color = self.color(transparent, label)
        if color is None:color = np.ones(4)
        level = (color[3] if mode[0] == 'A' else float(color[:3] @ [.212671, .715160, .072169])) * factor
        alpha = float(np.clip(level if mode.endswith('ONE') else 1 - level, 0, 1))
        if alpha <= 1e-6:
            self.loss.add('opacity', 'approximated', 1, 'An invisible material is made opaque, because older exporters write opacity inverted.')
            return 1.
        return alpha

    def material(self, binding, sets):
        """Return the canonical material index for one bound primitive."""
        target = self.ref(binding.attrs.get('target'), 'material') if binding is not None else None
        shader, texture, coordinate, scopes = None, None, None, []
        if target is not None:
            label = target.attrs.get('id', 'material')[:256]
            instance = target.one('instance_effect')
            effect = self.ref(instance.attrs.get('url') if instance is not None else None, 'effect')
            profile = effect.one('profile_COMMON')
            technique = profile.one('technique') if profile is not None else None
            shader = technique.one(*SHADERS) if technique is not None else None
            if shader is not None:
                scopes = [technique, profile, effect]
                diffuse = shader.one('diffuse')
                texture = diffuse.one('texture') if diffuse is not None else None
        if texture is not None:
            wanted = texture.attrs.get('texcoord', '')
            bound = [item for item in binding.all('bind_vertex_input') if item.attrs.get('semantic') == wanted
                     and item.attrs.get('input_semantic') == 'TEXCOORD']
            number = _integer(bound[0].attrs.get('input_set', '0'), 'Input set must be a number.') if bound else None
            if number in sets:coordinate = sets.index(number)
            elif not bound and sets:coordinate = 0
        key = id(target) if target is not None else None, coordinate
        if key in self.materials:return self.materials[key]
        value = dict(name='Default material', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.65))
        if target is not None:
            value['name'] = (target.attrs.get('name') or target.attrs.get('id') or 'material')[:256]
            if shader is None:
                self.loss.add('material', 'unsupported', 1, 'Only the common shading profile is read; a default material is used.')
            else:
                color, emission = self.color(shader.one('diffuse'), label), self.color(shader.one('emission'), label)
                alpha = self.opacity(shader, label)
                if shader.tag == 'constant':color = np.zeros(4)
                pbr = value['pbrMetallicRoughness']
                pbr['baseColorFactor'] = [*(color[:3].tolist() if color is not None else [1., 1., 1.]), alpha]
                if alpha < 1:value['alphaMode'] = 'BLEND'
                if emission is not None and emission[:3].any():value['emissiveFactor'] = emission[:3].tolist()
                self.loss.add('material', 'approximated', 1, 'Diffuse color, opacity and emission are kept; '
                              'ambient, specular and reflective shading become a fixed matte surface.')
                for tag in ('emission', 'ambient', 'specular', 'reflective'):
                    part = shader.one(tag)
                    if part is not None and part.one('texture') is not None:
                        self.loss.add('shading-texture', 'unsupported', 1, 'Only diffuse textures are read.')
                if texture is not None and coordinate is None:
                    self.loss.add('texture-binding', 'unsupported', 1, 'The texture uses coordinates that the mesh does not carry.')
                elif texture is not None:
                    index = self.texture(texture, scopes)
                    if index is not None:
                        pbr['baseColorTexture'] = dict(index=index, texCoord=coordinate)
                        self.loss.add('texture', 'preserved')
        self.geometry.materials.append(value)
        self.materials[key] = len(self.geometry.materials) - 1
        return self.materials[key]

    # --- scene ------------------------------------------------------------------

    def flatten(self):
        """List every scene node in document order, with instanced nodes expanded."""
        scene = self.root.one('scene')
        instance = scene.one('instance_visual_scene') if scene is not None else None
        if instance is not None:selected = self.ref(instance.attrs.get('url'), 'visual_scene')
        else:
            found = [item for library in self.root.all('library_visual_scenes') for item in library.all('visual_scene')]
            _need(len(found) == 1, 'SCENE', 'Document selects no visual scene.')
            selected = found[0]
        self.nodes, self.parents, self.depths, self.worlds = [], [], [], {}
        placed = set()
        stack = [(item, None) for item in reversed(selected.all('node'))]
        while stack:
            element, parent = stack.pop()
            first = self.ids.get(element.attrs.get('id'))
            if first is not None and first is not element and id(first) in placed:
                self.loss.add('repeated-node', 'approximated', 1, 'Identical copies of one node are imported once.')
                continue
            placed.add(id(element))
            _need(len(self.nodes) < MAX_SCENE_NODES, 'LIMIT_NODES', 'Scene expands to too many nodes.', expected=MAX_SCENE_NODES)
            index = len(self.nodes)
            depth = 0 if parent is None else self.depths[parent] + 1
            _need(depth < MAX_DEPTH, 'LIMIT_DEPTH', f'Scene nesting exceeds {MAX_DEPTH} levels.')
            self.nodes.append(element); self.parents.append(parent); self.depths.append(depth)
            children = []
            for child in element.children:
                if child.tag == 'node':children.append((child, index))
                elif child.tag == 'instance_node':
                    target, ancestor = self.ref(child.attrs.get('url'), 'node'), index
                    while ancestor is not None:
                        _need(self.nodes[ancestor] is not target, 'CYCLE', 'A node instances itself.', asset=target.attrs.get('id'))
                        ancestor = self.parents[ancestor]
                    children.append((target, index))
            stack.extend(reversed(children))

    def local(self, element):
        label = (element.attrs.get('id') or element.attrs.get('name') or 'node')[:256]
        result = np.eye(4)
        for item in element.children:
            step = np.eye(4)
            if item.tag == 'matrix':step = _affine(self.values(item.text, label, count=16), label)
            elif item.tag == 'translate':step[:3, 3] = self.values(item.text, label, count=3)
            elif item.tag == 'scale':step[[0, 1, 2], [0, 1, 2]] = self.values(item.text, label, count=3)
            elif item.tag == 'rotate':
                *axis, angle = self.values(item.text, label, count=4)
                if angle:
                    step[:3, :3] = qmatrix(axis_angle(axis, math.radians(angle)))
            else:
                # Only a transform that places a mesh or bone is ever evaluated.
                _need(item.tag not in ('lookat', 'skew'), 'TRANSFORM', f'Bake <{item.tag}> into a matrix before import.', asset=label)
                continue
            result = result @ step
        return result

    def world(self, index):
        chain = []
        while index is not None and index not in self.worlds:
            chain.append(index); index = self.parents[index]
        matrix = self.worlds[index] if index is not None else np.eye(4)
        for index in reversed(chain):
            matrix = matrix @ self.local(self.nodes[index])
            _need(np.isfinite(matrix).all(), 'TRANSFORM', 'Node transform is out of range.')
            self.worlds[index] = matrix
        return matrix

    def canonical(self, index):
        """Express a node's world transform in canonical space without adding unit scale."""
        return self.convert @ self.world(index) @ self.revert

    def controller(self, element):
        """Follow a controller to its base geometry and optional skin."""
        skin = None
        for _ in range(8):
            if element.tag == 'geometry':return element, skin
            value = element.one('skin', 'morph')
            _need(value is not None, 'CONTROLLER', 'Controller holds no skin or morph.')
            if value.tag == 'skin':
                _need(skin is None, 'CONTROLLER', 'Nested skins are not supported.')
                skin = value
            else:self.loss.add('morph', 'unsupported', 1, 'Morph targets are not read; the base shape is imported.')
            element = self.ref(value.attrs.get('source'), 'geometry', 'controller')
        raise RigError('RIG_DAE_CONTROLLER', 'Controllers are nested too deeply.', stage='import')

    def joints(self, instance, names, kind):
        """Match skin joint names to scene nodes below the instance's skeleton roots."""
        roots = [self.ref(item.text, 'node') for item in instance.all('skeleton')]
        key = tuple(id(item) for item in roots), kind
        if key not in self.scopes:
            scope, starts = {}, {id(item) for item in roots}
            inside = -1 if not roots else None
            for index, element in enumerate(self.nodes):
                if roots:
                    if inside is not None and self.depths[index] <= inside:inside = None
                    if inside is None and id(element) in starts:inside = self.depths[index]
                if inside is not None:scope.setdefault(element.attrs.get('sid' if kind == 'Name_array' else 'id'), index)
            self.scopes[key] = scope
        scope = self.scopes[key]
        missing = next((name for name in names if name not in scope), None)
        _need(missing is None, 'JOINT', 'Skin joint is not a node of its skeleton.', asset=(missing or '')[:256])
        result = [scope[name] for name in names]
        require(bool(result) and len(set(result)) == len(result), 'RIG_SKIN_JOINT', 'Skin joints must be nonempty and unique.')
        return result

    def skin(self, instance, element):
        """Read joints, bind matrices and the strongest normalized influences of a skin."""
        joints, weights = element.one('joints'), element.one('vertex_weights')
        _need(joints is not None and weights is not None, 'SKIN', 'Skin needs joints and vertex weights.')
        tables = {item.attrs.get('semantic'): self.ref(item.attrs.get('source'), 'source') for item in joints.all('input')}
        _need('JOINT' in tables and 'INV_BIND_MATRIX' in tables, 'SKIN', 'Skin needs joint names and inverse bind matrices.')
        kind, _, names = self.source(tables['JOINT'])
        _need(kind in ('Name_array', 'IDREF_array'), 'SKIN', 'Skin joints must be a name or ID array.')
        require(len(names) <= self.limits['bones'], 'RIG_LIMIT_BONES', 'Bone budget exceeded.')
        indices = self.joints(instance, names, kind)
        kind, _, binds = self.source(tables['INV_BIND_MATRIX'])
        _need(kind == 'float_array' and binds.shape == (len(names), 16), 'SKIN', 'Every joint needs one inverse bind matrix.')
        shape = element.one('bind_shape_matrix')
        shape = _affine(self.values(shape.text, 'bind_shape_matrix', count=16), 'bind_shape_matrix') if shape is not None else np.eye(4)
        placed = [self.canonical(index) @ self.convert @ _affine(bind, 'INV_BIND_MATRIX') @ self.revert
                  for index, bind in zip(indices, binds)]
        inputs = self.inputs(weights)
        _need(set(inputs) == {('JOINT', 0), ('WEIGHT', 0)}, 'SKIN', 'Vertex weights need one joint and one weight input.')
        joint_offset, joint_source = inputs['JOINT', 0]
        weight_offset, weight_source = inputs['WEIGHT', 0]
        _need(self.source(joint_source)[2] == names, 'SKIN', 'Vertex weights and bind matrices name different joints.')
        kind, _, table = self.source(weight_source)
        _need(kind == 'float_array' and table.shape[1] == 1, 'SKIN', 'Weights must be single float values.')
        count = _integer(weights.attrs.get('count'), 'Vertex weights need a count.')
        vcount, v = weights.one('vcount'), weights.one('v')
        sizes = self.values(vcount.text if vcount is not None else '', 'vcount', whole=True, count=count)
        rows = self.rows(v, max(joint_offset, weight_offset) + 1, 'vertex_weights') if v is not None else np.zeros((0, 2), np.int64)
        _need(count > 0 and sizes.min() >= 0 and sizes.max() <= len(rows) and sizes.sum() == len(rows),
              'SKIN', 'Influence counts do not match their indices.')
        joint, index = rows[:, joint_offset], rows[:, weight_offset]
        _need(len(rows) and joint.min() >= 0 and joint.max() < len(names) and index.min() >= 0 and index.max() < len(table),
              'SKIN', 'Vertex weights reference a missing joint or weight.')
        value = table[index, 0]
        require(np.all(value >= 0), 'RIG_WEIGHTS', 'Weights must be nonnegative.')
        # Merge repeated joints per vertex, then keep the strongest influences.
        pairs, inverse = np.unique(np.repeat(np.arange(count), sizes) * len(names) + joint, return_inverse=True)
        value = np.bincount(inverse, value, len(pairs)); owner, joint = pairs // len(names), pairs % len(names)
        keep = value > 0; owner, joint, value = owner[keep], joint[keep], value[keep]
        order = np.lexsort((joint, -value, owner)); owner, joint, value = owner[order], joint[order], value[order]
        numbers = np.bincount(owner, minlength=count)
        require(numbers.min() > 0, 'RIG_WEIGHTS', 'Every skinned vertex needs a positive weight.',
                correction='Weight the vertex in the source editor or import without the skeleton.')
        rank = np.arange(len(owner)) - np.repeat(np.cumsum(numbers) - numbers, numbers)
        width = 8 if self.limits['influences'] >= 8 else 4
        self.loss.add('skin-influence', 'approximated', np.sum(numbers > width), f'Vertices keep their {width} strongest joints.')
        totals = np.bincount(owner, value, count)
        self.loss.add('skin-weight', 'approximated', np.sum(np.abs(totals - 1) > 1e-3), 'Weights are normalized to a sum of one.')
        joint_table, weight_table = np.zeros((count, width), np.uint16), np.zeros((count, width))
        chosen = rank < width
        joint_table[owner[chosen], rank[chosen]], weight_table[owner[chosen], rank[chosen]] = joint[chosen], value[chosen]
        weight_table /= weight_table.sum(axis=1, keepdims=True)
        return dict(joints=indices, placed=placed, shape=shape, indices=joint_table, weights=weight_table)

    def instances(self):
        """Place every mesh instance; return (mesh, owning node, skin) records."""
        decoded, skins, parts = {}, {}, []
        for index, node in enumerate(self.nodes):
            self.loss.add('camera-instance', 'unsupported', len(node.all('instance_camera')), 'Cameras are not imported.')
            self.loss.add('light-instance', 'unsupported', len(node.all('instance_light')), 'Lights are not imported.')
            for instance in node.all('instance_geometry', 'instance_controller'):
                skin = None
                if instance.tag == 'instance_geometry':element = self.ref(instance.attrs.get('url'), 'geometry')
                else:
                    element, value = self.controller(self.ref(instance.attrs.get('url'), 'controller'))
                    if value is not None:
                        key = id(value), tuple(item.text for item in instance.all('skeleton'))
                        if key not in skins:skins[key] = self.skin(instance, value)
                        skin = skins[key]
                if id(element) not in decoded:decoded[id(element)] = self.decode(element)
                if skin is None:matrix = self.convert @ self.world(index)
                else:
                    placed = np.array(skin['placed'])
                    consistent = np.allclose(placed, placed[0], atol=1e-4)
                    require(consistent or not self.rig, 'RIG_BIND_SHAPE', 'The scene poses this skeleton away from its bind pose.',
                            stage='import', correction='Export in bind pose, or import without the skeleton.')
                    if not consistent:
                        self.loss.add('scene-pose', 'approximated', 1, 'The mesh is imported in its bind pose at the first joint.')
                    matrix = placed[0] @ self.convert @ skin['shape']
                binding = instance.one('bind_material')
                technique = binding.one('technique_common') if binding is not None else None
                symbols = {item.attrs.get('symbol'): item for item in technique.all('instance_material')} if technique is not None else {}
                for part in decoded[id(element)]:
                    parts.append((self.place(element, part, matrix, symbols, skin, index), index, skin, part['sources']))
        return parts

    def place(self, element, part, matrix, symbols, skin, node):
        name = (element.attrs.get('name') or element.attrs.get('id') or 'mesh')[:256]
        self.vertices += len(part['sources']); self.triangles += len(part['triangles'])
        require(len(self.geometry.meshes) < MAX_MESHES, 'RIG_GEOMETRY', f'Expected at most {MAX_MESHES} mesh primitives.')
        require(self.vertices <= self.limits['vertices'], 'RIG_LIMIT_VERTICES', 'Vertex budget exceeded.')
        require(self.triangles <= self.limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'Triangle budget exceeded.')
        _need(skin is None or len(skin['weights']) == part['count'], 'SKIN', 'Skin and mesh have different vertex counts.', asset=name)
        singular = np.linalg.svd(matrix[:3, :3], compute_uv=False)
        require(np.isfinite(matrix).all() and singular[2] > singular[0] * 1e-9 > 0, 'RIG_SINGULAR_TRANSFORM',
                'A mesh is flattened by its node transform.', stage='import', asset=name)
        attributes = {key: value for key, value in part['arrays'].items() if key != 'POSITION'}
        if 'NORMAL' in attributes:
            normals = attributes['NORMAL'] / np.linalg.norm(attributes['NORMAL'], axis=1, keepdims=True)
            attributes['NORMAL'] = transform_normals(matrix / np.append([singular[0]] * 3, 1), normals)
        triangles = part['triangles']
        if np.linalg.det(matrix[:3, :3] / singular[0]) < 0:triangles = triangles[:, [0, 2, 1]]
        symbol = part['symbol']
        if symbol is not None and symbol not in symbols:
            self.loss.add('material-binding', 'unsupported', 1, 'The scene binds no material to this part; a default material is used.')
        positions = transform_points(matrix, part['arrays']['POSITION'])
        _need(np.abs(positions).max() <= 1e9, 'RANGE', 'Vertex positions exceed the canonical range.', asset=name)
        mesh = Mesh(f'{slug(name)}-{len(self.geometry.meshes)}', positions, triangles,
                    self.material(symbols.get(symbol), part['sets']), attributes, name=name, source_node=node)
        self.geometry.meshes.append(mesh)
        self.loss.add('mesh', 'preserved')
        return mesh

    def skeleton(self, parts):
        """Build canonical bones from joints and their ancestors, then bind every mesh."""
        wanted = {index for index, node in enumerate(self.nodes) if node.attrs.get('type') == 'JOINT'}
        skinned = {index for _, _, skin, _ in parts if skin is not None for index in skin['joints']}
        wanted |= skinned
        if not wanted:return None, {}
        if not self.rig:
            self.loss.add('joint', 'unsupported', len(wanted), 'The skeleton was left out on request.')
            return None, {}
        needed = set()
        for index in wanted:
            while index is not None and index not in needed:
                needed.add(index); index = self.parents[index]
            require(len(needed) <= self.limits['bones'], 'RIG_LIMIT_BONES', 'Bone budget exceeded.')
        owners = []
        for _, node, skin, _ in parts:
            while skin is None and node is not None and node not in needed:node = self.parents[node]
            owners.append(node)
        order = sorted(needed)
        virtual = sum(self.parents[index] is None for index in order) > 1 or None in owners
        require(len(order) + virtual <= self.limits['bones'], 'RIG_LIMIT_BONES', 'Bone budget exceeded.')
        world = {index: self.canonical(index) for index in order}
        rigid = {node for (_, _, skin, _), node in zip(parts, owners) if skin is None}
        ids, used, bones = {}, {'import-root'}, []
        for index in order:
            node = self.nodes[index]
            stem = slug(node.attrs.get('name') or node.attrs.get('sid') or node.attrs.get('id') or 'joint')
            name, suffix = stem, index
            while name in used:name, suffix = f'{stem}-{suffix}', suffix + 1
            ids[index] = name; used.add(name)
        def bone(name, role, parent, rest, head, tail, deform, reference):
            bones.append(dict(schema_version=1, id=name, role=role, parent=parent, rest=decompose(rest),
                              head=head.tolist(), tail=tail.tolist(), length=float(np.linalg.norm(tail-head)), roll=0., deform=deform,
                              mirror=None, evidence=dict(source='existing-rig', reference=reference, confidence=1.)))
        if virtual:
            bone('import-root', 'root', None, np.eye(4), np.zeros(3), np.array([0., .01, 0.]), None in rigid, 'Common scene root')
        children = {}
        for index in order:children.setdefault(self.parents[index], []).append(index)
        for index in order:
            head = world[index][:3, 3]
            tail = next((world[child][:3, 3] for child in children.get(index, []) if np.linalg.norm(world[child][:3, 3]-head) > 1e-7), None)
            if tail is None:
                along = world[index][:3, 1]
                tail = head + .05 * along / max(float(np.linalg.norm(along)), 1e-12)
            parent = self.parents[index]
            # A singular parent is reported by its own decompose call before any child is reached.
            rest = np.linalg.inv(world[parent]) @ world[index] if parent is not None else world[index]
            bone(ids[index], 'unmapped-' + str(index), ids[parent] if parent is not None else 'import-root' if virtual else None,
                 rest, head, tail, index in skinned or index in rigid, f'COLLADA node {index}')
        skeleton = dict(schema_version=1, id='imported-skeleton', version='1.0.0', root=bones[0]['id'], bones=bones)
        validate_skeleton(skeleton, self.limits)
        world[None] = np.eye(4); ids[None] = 'import-root'
        weights = {}
        for (mesh, _, skin, sources), owner in zip(parts, owners):
            if skin is None:
                value = SkinWeights(mesh.id, [ids[owner]], np.zeros((len(mesh.positions), 4), np.uint16),
                                    np.tile([1., 0, 0, 0], (len(mesh.positions), 1)), np.linalg.inv(world[owner])[None], method='rigid')
            else:
                value = SkinWeights(mesh.id, [ids[index] for index in skin['joints']], skin['indices'][sources], skin['weights'][sources],
                                    np.array([np.linalg.inv(world[index]) for index in skin['joints']]), method='imported')
                self.loss.add('skin', 'preserved')
            validate_skin(value, mesh, skeleton, self.limits)
            weights[mesh.id] = value
        self.loss.add('joint', 'preserved', len(wanted))
        return skeleton, weights

    def run(self):
        # Every declared texture path is checked, including textures nothing uses.
        for library in self.root.all('library_images'):
            for image in library.all('image'):self.image_name(image)
        for library in self.root.children:
            feature = UNSUPPORTED_LIBRARIES.get(library.tag)
            if feature:
                self.loss.add(feature, 'unsupported', sum(item.tag not in ('asset', 'extra') for item in library.children),
                              'This library has no place in canonical geometry.')
        self.flatten()
        parts = self.instances()
        _need(bool(parts), 'EMPTY', 'The scene holds no triangle or polygon surfaces.')
        validate_geometry(self.geometry, self.limits)
        skeleton, weights = self.skeleton(parts)
        report = analyze_geometry(self.geometry, self.limits)
        report.update(import_format='.dae', scale_conversion=self.factor, preserved_existing_rig=skeleton is not None,
                      preserved_animation_clips=0, source_sha256=self.source_sha256, warnings=[],
                      collada=dict(version=self.root.attrs['version'], unit_meter=self.meter, up_axis=self.up_axis),
                      loss=self.loss.report())
        return ImportedModel(self.geometry, self.dependencies, skeleton, weights, {}, report)


def import_dae(path, *, scale=1., limits=None, rig=True) -> ImportedModel:
    """Import one .dae file. ``scale`` multiplies the declared unit.

    With ``rig=False`` a posed or unsupported skeleton is left out and reported.
    """
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            return _Importer(path, scale, limits, rig).run()
    except np.linalg.LinAlgError as exc:
        raise RigError('RIG_SINGULAR_TRANSFORM', 'Singular transforms are unsupported.', stage='import') from exc


def write_glb(model: ImportedModel, destination) -> dict:
    """Write an imported model, with its skeleton when there is one, as canonical GLB."""
    destination = Path(destination)
    require(destination.suffix.lower() == '.glb', 'RIG_EXPORT_FORMAT', 'Expected a .glb destination.')
    require(destination.resolve() not in {Path(item).resolve() for item in model.source_files},
            'RIG_PATH', 'Destination would replace a source file.')
    source = dict(format='collada', sha256=model.report['source_sha256'], scale_conversion=model.report['scale_conversion'])
    if model.skeleton is None:
        export_geometry(model.geometry, destination, provenance=source)
    else:
        builder, bones = GltfBuilder(), model.skeleton['bones']
        nodes = {bone['id']: index for index, bone in enumerate(bones)}
        for bone in bones:
            builder.json['nodes'].append(dict(name=bone['id'], **deepcopy(bone['rest']), extras=dict(hatchBone={
                key: bone[key] for key in ('id', 'role', 'tail', 'roll', 'mirror', 'deform')})))
        for bone in bones:
            if bone['parent'] is not None:
                builder.json['nodes'][nodes[bone['parent']]].setdefault('children', []).append(nodes[bone['id']])
        root = nodes[model.skeleton['root']]
        meshes = _export_geometry(builder, model.geometry, weights=model.weights, bone_nodes=nodes, root_node=root)
        builder.json['scenes'] = [dict(nodes=[root, *meshes.values()])]
        builder.json['asset']['extras'] = dict(hatchSource=source)
        builder.write(destination)
    return dict(path=destination.name, sha256=sha256(destination), vertices=model.geometry.vertex_count,
                triangles=model.geometry.triangle_count, meshes=len(model.geometry.meshes),
                joints=len(model.skeleton['bones']) if model.skeleton else 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Convert a COLLADA 1.4/1.5 .dae file to canonical +Y-up meter GLB.')
    parser.add_argument('--input', type=Path, required=True, metavar='MODEL.dae')
    parser.add_argument('--output', type=Path, required=True, metavar='MODEL.glb')
    parser.add_argument('--scale', type=float, default=1., help='Extra factor applied on top of the declared unit.')
    parser.add_argument('--geometry-only', action='store_true', help='Leave the skeleton and skin weights out.')
    parser.add_argument('--report', type=Path, metavar='FILE.json', help='Also write the full geometry and loss report.')
    args = parser.parse_args(argv)
    try:
        require(args.report is None or args.report.suffix.lower() == '.json', 'RIG_PATH', 'Expected a .json report destination.')
        model = import_dae(args.input, scale=args.scale, rig=not args.geometry_only)
        result = dict(ok=True, schema_version=1, output=write_glb(model, args.output), collada=model.report['collada'],
                      scale_conversion=model.report['scale_conversion'], dimensions_m=model.report['dimensions_m'],
                      loss=model.report['loss'], network_calls=False)
        if args.report is not None:atomic_json(args.report, model.report)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (RigError, OSError) as exc:
        report = exc.report if isinstance(exc, RigError) else dict(code='RIG_IO', message=str(exc))
        print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
