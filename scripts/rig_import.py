"""Preserve source bytes, decode real geometry and retain compatible existing rigs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
import io
from pathlib import Path
import struct
import warnings
import zlib
import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, require, slug, timestamp
from rig_geometry import analyze_geometry, vertex_normals
from rig_gltf import GltfDocument, _index, extras_object, node_matrix, read_gltf, scene_graph
from rig_math import EPS, IDENTITY_Q, decompose, qmatrix, transform_points
from rig_models import Geometry, Mesh, SkinWeights, TextureImage, validate_geometry
from rig_skeleton import evaluate_fk, validate_skeleton

# Blender builds a bone's axes in float32 and divides by 1 + y, its unit direction's
# Y component, down to 1 + y = 6.1e-3. Rounding there stretches one axis by up to
# 6e-5, and a local scale combines the errors of a bone and its parent. The largest
# spread in 20 million simulated worst-case pairs was 9.2e-5.
SCALE_NOISE = 1e-4
# The most that evening out such scales may move one bone's world axes in total.
# Simulated 12-bone chains made only of worst-case bones reached 1.2e-4.
AXIS_DRIFT = 5e-4
# Maximum additional animated joint displacement from the repair, in meters.
TRANSLATION_DRIFT = 1e-4


@dataclass
class ImportedModel:
    geometry: Geometry
    source_files: list[Path]
    skeleton: dict | None = None
    weights: dict[str, SkinWeights] = field(default_factory=dict)
    clips: dict[str, dict] = field(default_factory=dict)
    report: dict = field(default_factory=dict)


def _png_passes(interlace):
    return ((0, 0, 1, 1),) if not interlace else (
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2))


def _verify_png_raster(data: bytes, size: tuple[int, int], *, filtered=None) -> None:
    """Reject complete-looking PNGs that Pillow repairs with missing black rows.

    Check every chunk CRC (including IEND), the zlib footer and the exact
    filtered raster size for ordinary/Adam7 data. Inflate in bounded chunks;
    only the 16-bit preview decoder requests a copy of the filtered bytes.
    Pixel reconstruction/filter validation still belongs to Pillow's decoder.
    """
    require(data.startswith(b'\x89PNG\r\n\x1a\n'), 'RIG_TEXTURE_DECODE', 'Invalid PNG signature.')
    view = memoryview(data)

    def chunks():
        offset = 8
        while offset < len(view):
            require(len(view) - offset >= 12, 'RIG_TEXTURE_DECODE', 'Truncated PNG chunk.')
            length = struct.unpack_from('>I', view, offset)[0]
            require(length <= len(view) - offset - 12, 'RIG_TEXTURE_DECODE', 'Truncated PNG chunk data or CRC.')
            kind = bytes(view[offset + 4:offset + 8]);end = offset + 8 + length
            yield offset, kind, view[offset + 8:end], end
            offset = end + 4

    seen_data = ended_data = seen_end = seen_palette = False
    expected = None
    for offset, kind, payload, end in chunks():
        require(all(65 <= b <= 90 or 97 <= b <= 122 for b in kind) and not kind[2] & 32,
                'RIG_TEXTURE_DECODE', 'Invalid PNG chunk type.')
        require(zlib.crc32(view[offset + 4:end]) == struct.unpack_from('>I', view, end)[0],
                'RIG_TEXTURE_DECODE', 'PNG chunk CRC does not match.')
        require(kind[0] & 32 or kind in (b'IHDR', b'PLTE', b'IDAT', b'IEND'),
                'RIG_TEXTURE_DECODE', 'Unsupported critical PNG chunk.')
        if offset == 8:
            require(kind == b'IHDR' and len(payload) == 13, 'RIG_TEXTURE_DECODE', 'PNG must begin with one IHDR.')
            width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', payload)
            depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
            require((width, height) == size and color in depths and depth in depths[color]
                    and compression == filtering == 0 and interlace in (0, 1),
                    'RIG_TEXTURE_DECODE', 'Invalid PNG raster parameters.')
            channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
            expected = 0
            for x, y, dx, dy in _png_passes(interlace):
                columns = max(0, (width - x + dx - 1) // dx)
                rows = max(0, (height - y + dy - 1) // dy)
                if columns and rows: expected += rows * (1 + (columns * channels * depth + 7) // 8)
        else:
            require(kind != b'IHDR', 'RIG_TEXTURE_DECODE', 'Duplicate PNG IHDR.')
        if kind == b'PLTE':
            require(not seen_data and not seen_palette and 0 < len(payload) <= 768 and len(payload) % 3 == 0
                    and color not in (0, 4), 'RIG_TEXTURE_DECODE', 'Invalid PNG palette.')
            seen_palette = True
        if kind == b'IDAT':
            require(not ended_data, 'RIG_TEXTURE_DECODE', 'PNG IDAT chunks must be consecutive.')
            seen_data = True
        elif seen_data:
            ended_data = True
        if kind == b'IEND':
            require(len(payload) == 0 and seen_data and end + 4 == len(view),
                    'RIG_TEXTURE_DECODE', 'Invalid PNG end-of-stream.')
            seen_end = True
    require(seen_end and (color != 3 or seen_palette), 'RIG_TEXTURE_DECODE', 'PNG end or palette is missing.')
    inflater = zlib.decompressobj();decoded = 0
    for _, kind, payload, _ in chunks():
        if kind != b'IDAT': continue
        for start in range(0, len(payload), 65536):
            pending = payload[start:start + 65536]
            require(not inflater.eof, 'RIG_TEXTURE_DECODE', 'PNG has data after its zlib stream.')
            while True:
                maximum = min(65536, expected - decoded + 1)
                output = inflater.decompress(pending, maximum)
                decoded += len(output)
                require(decoded <= expected and not inflater.unused_data,
                        'RIG_TEXTURE_DECODE', 'PNG raster has extra decoded or compressed data.')
                if filtered is not None: filtered.extend(output)
                pending = inflater.unconsumed_tail
                if pending: continue
                if len(output) == maximum and not inflater.eof:
                    pending = b'';continue
                break
    require(inflater.eof and decoded == expected, 'RIG_TEXTURE_DECODE', 'PNG raster or zlib footer is incomplete.')


def _decode_texture(data: bytes, limits: dict, total_pixels: int = 0) -> tuple[str, int]:
    """Verify containers and decode pixels before accepting immutable source bytes.

    ``verify`` alone does not decode JPEG entropy data. Keep the existing
    aggregate working-memory bound ahead of either pixel allocation and never
    repair/re-encode a damaged source or change Pillow's process-wide policy.
    """
    from PIL import Image, ImageFile
    require(len(data) <= limits['source_bytes'], 'RIG_LIMIT_TEXTURE', 'Encoded texture exceeds its byte budget.')
    require(not ImageFile.LOAD_TRUNCATED_IMAGES, 'RIG_TEXTURE_POLICY',
            'Strict texture import requires Pillow LOAD_TRUNCATED_IMAGES to remain disabled.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                require(image.format in ('PNG', 'JPEG') and getattr(image, 'n_frames', 1) == 1,
                        'RIG_TEXTURE_FORMAT', 'Portable textures must be static PNG/JPEG images.')
                pixels = image.width * image.height
                require(0 < pixels <= 16_777_216 and (total_pixels + pixels) * 16 <= limits['memory_bytes'] // 2,
                        'RIG_LIMIT_TEXTURE', 'Decoded textures exceed the pixel/memory budget.')
                mime = 'image/png' if image.format == 'PNG' else 'image/jpeg'
                if image.format == 'PNG':
                    _verify_png_raster(data, image.size)
                else:
                    from rig_jpeg import verify_jpeg
                    verify_jpeg(data, max_encoded_bytes=limits['source_bytes'],
                                max_working_bytes=limits['memory_bytes'] // 2 - total_pixels * 16,
                                expected_size=image.size)
                image.verify()
            # Reopen the same immutable bytes: verify invalidates the first
            # parser and does not establish that its actual pixels can decode.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        return mime, pixels
    except RigError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise RigError('RIG_LIMIT_TEXTURE', 'Texture exceeds Pillow decoding safeguards.') from exc
    except MemoryError as exc:
        raise RigError('RIG_LIMIT_TEXTURE', 'Texture working-memory allocation failed.') from exc
    except (OSError, ValueError, SyntaxError, IndexError, zlib.error) as exc:  # IndexError: cut-short iCCP chunk.
        raise RigError('RIG_TEXTURE_DECODE', 'Texture pixels or container cannot be decoded: ' + str(exc)) from exc


def _images(document: GltfDocument) -> list[TextureImage]:
    images = []
    total_pixels = 0
    for i, item in enumerate(document.json.get('images', [])):
        if 'uri' in item:
            data = document.uri(item['uri'])
        else:
            buffer, offset, length, _ = document.view(item['bufferView'])
            data = buffer[offset:offset+length]
        mime, pixels = _decode_texture(data, document.limits, total_pixels)
        total_pixels += pixels
        require(item.get('mimeType', mime) == mime, 'RIG_TEXTURE_FORMAT', 'Texture MIME does not match its actual bytes.')
        images.append(TextureImage(item.get('name', f'image-{i}'), mime, data))
    return images


def skeleton_nodes(document: GltfDocument, parents, world, order):
    """Select and admit native bones before constructing their records."""
    nodes = document.json['nodes']
    skins = document.json.get('skins', [])
    needed, deform = set(), set()
    root_count = 0

    def include(node):
        nonlocal root_count
        while node is not None and node not in needed:
            needed.add(node)
            node = parents.get(node)
            if node is None:
                root_count += 1
            require(len(needed) + (root_count > 1) <= document.limits['bones'],
                    'RIG_LIMIT_BONES', 'Bone budget exceeded.')

    for skin in skins:
        joints = skin.get('joints', [])
        require(bool(joints), 'RIG_SKIN_JOINT', 'Imported skin joints must be nonempty and unique.')
        seen = set()
        for joint in joints:
            _index(joint, len(nodes), 'joint')
            require(joint not in seen, 'RIG_SKIN_JOINT', 'Imported skin joints must be nonempty and unique.')
            require(joint in world, 'RIG_SKIN_SCENE', 'Skin joint is outside the selected scene.')
            seen.add(joint)
            deform.add(joint)
            include(joint)
    for animation in document.json.get('animations', []):
        for channel in animation.get('channels', []):
            target = channel['target']
            if target.get('path') != 'weights' and 'node' in target:
                node = target['node']
                require(node in world, 'RIG_ANIMATION_SCENE', 'Animation targets nodes outside the selected scene.')
                include(node)
    # Unskinned parts get a rigid joint when the scene needs a skeleton.
    if needed:
        for node in order:
            if 'mesh' in nodes[node] and 'skin' not in nodes[node]:
                deform.add(node)
                include(node)
    return needed, deform, root_count > 1


def _scale_is_noise(scales):
    low, high = scales.min(axis=-1, keepdims=True), scales.max(axis=-1, keepdims=True)
    return (low > 0) & (high - low <= SCALE_NOISE*low)


def _even_scales(scales: np.ndarray) -> np.ndarray:
    """Replace each XYZ scale that is uniform within export noise with its mean."""
    return np.where(_scale_is_noise(scales), scales.mean(axis=-1, keepdims=True), scales)


def _cubic_in_bounds(controls, contains, splits_left=8):
    """Prove a cubic stays in a convex region using subdivided Bezier hulls."""
    inside = contains(controls).ravel()
    if inside.all():return True
    if not (splits_left and inside[0] and inside[-1]):return False
    edges = (controls[:-1]+controls[1:])/2
    inner = (edges[:-1]+edges[1:])/2
    middle = (inner[0]+inner[1])/2
    return (_cubic_in_bounds(np.array([controls[0], edges[0], inner[0], middle]), contains, splits_left-1)
            and _cubic_in_bounds(np.array([middle, inner[1], edges[2], controls[3]]), contains, splits_left-1))


def _scale_noise_ancestors(nodes, parents, order, rotations=()):
    """Find near-uniform scale ancestors whose rest or animated descendant rotates.

    Positive XYZ scale spread must be within ``SCALE_NOISE`` of uniformity and
    greater than the existing 1e-6 decomposition tolerance. Descendant rotation
    can turn that difference into shear even when the unbent rest pose still
    decomposes successfully.
    """
    rotated = set(rotations)
    for i in order:
        linear = node_matrix(nodes[i])[:3, :3]
        lengths = np.linalg.norm(linear, axis=0)
        if np.all(lengths > 0):
            axes = linear/lengths
            if not np.allclose(axes, np.eye(3), atol=1e-10, rtol=0):rotated.add(i)
    children = {i: [] for i in order}
    for child in order:
        if child in parents and parents[child] in children:children[parents[child]].append(child)
    has_rotated_descendant, subtree_has_rotation = {}, {}
    for i in reversed(order):
        has_rotated_descendant[i] = any(subtree_has_rotation[child] for child in children[i])
        subtree_has_rotation[i] = i in rotated or has_rotated_descendant[i]
    noisy_ancestors = set()
    for i in order:
        lengths = np.linalg.norm(node_matrix(nodes[i])[:3, :3], axis=0)
        if (has_rotated_descendant[i] and _scale_is_noise(lengths).item()
                and np.ptp(lengths) > 1e-6*lengths.min()):
            noisy_ancestors.add(i)
    return noisy_ancestors


def _rest_worlds(nodes, parents, order, source, repair_nodes=None):
    """Return repaired bone rest worlds and whether any exporter noise was removed.

    Only selected near-uniform scales are averaged; every joint keeps its source
    position. Larger scale differences and reflections stay unchanged.
    """
    result = {};changed = False
    for i in order:
        linear = node_matrix(nodes[i])[:3, :3]
        lengths = np.linalg.norm(linear, axis=0)
        # A root's source world already holds the import unit scale.
        axes = result[parents[i]][:3, :3] @ linear if i in parents else source[i][:3, :3]
        clean = source[i].copy()
        clean[:3, :3] = axes/lengths*(_even_scales(lengths) if repair_nodes is None or i in repair_nodes else lengths)
        moved = np.linalg.norm(clean[:3, :3]-source[i][:3, :3], axis=0)
        # Written so that an overflow to NaN also keeps the source, which is then refused.
        if not np.all(moved <= AXIS_DRIFT*np.linalg.norm(source[i][:3, :3], axis=0)):return source, False
        if (repair_nodes is None or i in repair_nodes) and np.any(moved > 0):changed = True
        result[i] = clean
    return result, changed


def _import_skeleton(document: GltfDocument, parents, world, order, scale, repair=False, repair_nodes=None):
    nodes = document.json['nodes']
    needed, deform, virtual = skeleton_nodes(document, parents, world, order)
    if not needed:return None, {}, world, False
    order = [i for i in order if i in needed]
    ids, used = {}, set()
    for i in order:
        extra = extras_object(nodes[i], 'hatchBone')
        name = extra.get('id', f'node-{i}-'+slug(nodes[i].get('name', 'joint')))
        require(isinstance(name, str) and name not in used, 'RIG_DUPLICATE_BONE', 'Imported bone identity is repeated.')
        ids[i] = name;used.add(name)
    roots = [i for i in order if i not in parents]
    normalized = {i: np.diag([scale, scale, scale, 1.]) @ world[i] for i in order}
    evened = False
    if repair:normalized, evened = _rest_worlds(nodes, parents, order, normalized, repair_nodes)
    bones = []
    if virtual:
        require('import-root' not in used, 'RIG_DUPLICATE_BONE', 'Reserved import root collides with source bone.')
        bones.append(dict(schema_version=1, id='import-root', role='root', parent=None,
                          rest=decompose(np.eye(4)), head=[0., 0., 0.], tail=[0., .01, 0.], length=.01,
                          roll=0., deform=False, mirror=None, evidence=dict(source='existing-rig', reference='Common scene root', confidence=1.)))
    for i in order:
        n = nodes[i];extra = extras_object(n, 'hatchBone')
        head = normalized[i][:3, 3]
        children = [c for c in n.get('children', []) if c in normalized and np.linalg.norm(normalized[c][:3, 3]-head) > 1e-7]
        if 'tail' in extra:tail = np.asarray(extra['tail'], dtype=float)*scale
        elif children:tail = normalized[children[0]][:3, 3]
        else:tail = head+normalized[i][:3, :3] @ [0, .05, 0]
        parent = parents.get(i)
        local = np.linalg.inv(normalized[parent]) @ normalized[i] if parent in normalized else normalized[i]
        mirror = extra.get('mirror')
        bones.append(dict(schema_version=1, id=ids[i], role=extra.get('role', 'unmapped-'+str(i)),
                          parent=ids[parent] if parent in ids else 'import-root' if virtual else None,
                          rest=decompose(local), head=head.tolist(), tail=tail.tolist(),
                          length=float(np.linalg.norm(tail-head)), roll=float(extra.get('roll', 0)),
                          deform=i in deform, mirror=mirror,
                          evidence=dict(source='existing-rig', reference=f'glTF node {i}', confidence=1.)))
    result = dict(schema_version=1, id='imported-skeleton', version='1.0.0',
                  root='import-root' if virtual else ids[roots[0]], bones=bones)
    validate_skeleton(result, document.limits)
    return result, ids, normalized, evened


def _animations(document, ids, node_meshes, geometry, parents, scale):
    clips = {};total_keys = 0
    for index, animation in enumerate(document.json.get('animations', [])):
        require(index < document.limits['clips'], 'RIG_LIMIT_CLIPS', 'Imported animation clip budget exceeded.')
        name = slug(animation.get('name', f'animation-{index}'))
        if name in clips:name += '-'+str(index)
        tracks = [];duration = 0.;seen = set()
        for channel in animation.get('channels', []):
            sampler = animation['samplers'][_index(channel['sampler'], len(animation['samplers']), 'animation sampler')]
            target = channel['target'];node = target['node'];path = target['path']
            require((node, path) not in seen, 'RIG_ANIMATION_DUPLICATE', 'Animation repeats a target channel.')
            seen.add((node, path))
            require(path in ('translation', 'rotation', 'scale', 'weights'), 'RIG_ANIMATION_PATH', 'Unsupported animation target.')
            require('matrix' not in document.json['nodes'][node] or path == 'weights',
                    'RIG_ANIMATION_MATRIX', 'TRS animation cannot target a node with a matrix.')
            times = document.accessor(sampler['input']).ravel().astype(float)
            require(np.all(times >= 0) and np.all(np.diff(times) > 0), 'RIG_ANIMATION_TIME', 'Key times must be nonnegative and strictly increasing.')
            duration = max(duration, float(times[-1]));total_keys += len(times)
            require(total_keys <= document.limits['keyframes'], 'RIG_LIMIT_KEYFRAMES', 'Animation key budget exceeded.')
            interpolation = sampler.get('interpolation', 'LINEAR')
            require(interpolation in ('STEP', 'LINEAR', 'CUBICSPLINE'), 'RIG_INTERPOLATION', 'Unsupported interpolation.')
            raw = document.accessor(sampler['output']).astype(float)
            output = document.json['accessors'][_index(sampler['output'], len(document.json['accessors']), 'accessor')]
            targets = node_meshes.get(node, []) if path == 'weights' else [ids.get(node)]
            require(bool(targets) and all(t is not None for t in targets), 'RIG_ANIMATION_REFERENCE', 'Animation references unavailable geometry or bones.')
            for destination in targets:
                width = len(geometry.by_id()[destination].morphs) if path == 'weights' else 4 if path == 'rotation' else 3
                require(width > 0 and raw.size == len(times)*width*(3 if interpolation == 'CUBICSPLINE' else 1),
                        'RIG_ANIMATION_VALUES', 'Animation output count does not match its target/time base.')
                values = raw.reshape(len(times), 3, width) if interpolation == 'CUBICSPLINE' else raw.reshape(len(times), width)
                component_max = {5120: 127, 5121: 255, 5122: 32767, 5123: 65535}.get(output.get('componentType'))
                if path == 'rotation' and output.get('normalized', False) and component_max:
                    keys = values[:, 1] if interpolation == 'CUBICSPLINE' else values
                    lengths = np.linalg.norm(keys, axis=1)
                    # Four components rounded by at most half a step give a vector
                    # error of at most one step, hence the same bound on its norm.
                    require(np.all(np.abs(lengths-1) <= 1/component_max + 1e-12),
                            'RIG_QUATERNION', 'Rotation keyframes must be unit quaternions within quantization error.')
                    keys /= lengths[:, None]
                if path in ('translation', 'scale') and node not in parents:values = values*scale
                item = dict(schema_version=1, target=destination, path=path, interpolation=interpolation, times=times.tolist())
                if interpolation == 'CUBICSPLINE':
                    if path == 'rotation':item['rotation_signs'] = 'authored'
                    item.update(values=values[:, 1].tolist(), in_tangents=values[:, 0].tolist(), out_tangents=values[:, 2].tolist())
                else:item['values'] = values.tolist()
                tracks.append(item)
        if tracks:
            require(duration <= document.limits['duration'], 'RIG_LIMIT_DURATION', 'Imported animation exceeds the duration limit.')
            clips[name] = dict(schema_version=1, kind='hatch-3d-animation', id=name, version='1.0.0',
                rig_id='imported', skeleton_version='1.0.0', duration=max(duration, 1/24), fps=24,
                loop=False, tracks=tracks, events=[], contacts=[], root_motion='embedded', interruptible=True,
                reduced_motion_pose='neutral', provenance=dict(schema_version=1, tool_version='1.0.0',
                operation='Imported existing glTF animation', created_at=timestamp(),
                input_hashes={'source': document.source_sha256}, ancestry=[]))
    return clips


def _cubic_handles(track, values):
    durations = np.diff(track['times'])[:, None]
    return (values[:-1] + np.asarray(track['out_tangents'])[:-1]*durations/3,
            values[1:] - np.asarray(track['in_tangents'])[1:]*durations/3)


def _curve_controls(track):
    """Bound the whole curve by its keys and any cubic Bezier handles."""
    values = np.asarray(track['values'])
    if track['interpolation'] == 'CUBICSPLINE':
        return np.concatenate((values, *_cubic_handles(track, values)))
    return values


def _repair_scale_track(track):
    values = np.asarray(track['values'])
    clean = _even_scales(values)
    if track['interpolation'] == 'CUBICSPLINE':
        outgoing, incoming = _cubic_handles(track, values)
        for i, dt in enumerate(np.diff(track['times'])):
            controls = np.array([values[i], outgoing[i], incoming[i], values[i+1]])
            uniform_curve = _cubic_in_bounds(controls, _scale_is_noise)
            if uniform_curve or _scale_is_noise(outgoing[i]).item():
                track['out_tangents'][i] = ((outgoing[i].mean()-clean[i])*3/dt).tolist()
            if uniform_curve or _scale_is_noise(incoming[i]).item():
                track['in_tangents'][i+1] = ((clean[i+1]-incoming[i].mean())*3/dt).tolist()
    track['values'] = clean.tolist()


def _axis_drift(name, inherited, minimum, maximum, delta):
    prior, parent_magnitude = inherited
    if minimum <= 0:
        error = float('inf') if prior or delta else 0.
    else:
        error = (prior*maximum + (1+prior)*delta)/minimum
    require(np.isfinite(error) and error <= AXIS_DRIFT, 'RIG_SHEAR',
            'Scale-noise repair may exceed the animation world-axis drift limit in clip '+name+'.')
    return error, parent_magnitude*maximum


def _constant_rotation(track, rest):
    if track is None:return rest
    keys = np.asarray(track['values'])
    if (np.all(keys == keys[0]) and (track['interpolation'] != 'CUBICSPLINE'
            or not (np.any(track['in_tangents']) or np.any(track['out_tangents'])))):
        return qmatrix(keys[0])
    return None


def _animated_axis_shape(name, inherited, rotation, scales, check_shear):
    """Certify orthogonal world axes over the whole clip without pose sampling."""
    # Write the parent linear transform as (Q + F) D, where Q is orthogonal,
    # F is bounded in operator norm, and D is positive diagonal. For each
    # child axis choose a reference parent length. Dividing D R by those
    # lengths gives R plus an error bounded by the parent length ratios.
    ratios, prior = inherited
    if rotation is None:
        reference = np.zeros(3, dtype=int)
        deviation = np.max(np.maximum(ratios[:, 0]-1, 1-1/ratios[0, :]))
    else:
        reference = np.argmax(np.abs(rotation), axis=0)
        spread = np.maximum(ratios[:, reference]-1, 1-1/ratios[reference, :].T)
        deviation = np.linalg.norm(np.abs(rotation)*spread)
    error = prior + (1+prior)*deviation
    # The normalized column dot products are bounded by (2e+e²)/(1-e)².
    # Keep below decompose's 1e-6 tolerance with room for roundoff.
    if check_shear:
        require(error <= 4.9e-7, 'RIG_SHEAR',
                'Scale-noise repair refused because the animation may contain shear in clip '+name+'.')
    require(np.all(scales > EPS), 'RIG_SHEAR', 'Scale-noise repair cannot bound positive animation scales in clip '+name+'.')
    # Positive Bezier controls bound each scale ratio on the entire segment.
    local_ratios = np.max(scales[:, :, None]/scales[:, None, :], axis=0)
    return ratios[np.ix_(reference, reference)]*local_ratios, error


def _repair_animation_clips(clips, skeleton, ids, parents, nodes, world, scale, repair_nodes):
    if not clips:return
    rest = {bone['id']: bone['rest'] for bone in skeleton['bones']}
    repaired_world = evaluate_fk(skeleton)
    units = np.diag([scale, scale, scale, 1.])
    source_world = {bone: units @ world[node] for node, bone in ids.items()}
    source_locals = {node: (node_matrix(nodes[node]) if node in parents else units @ node_matrix(nodes[node]))
                     for node in ids}
    source_ranges = {node: np.linalg.svd(local[:3, :3], compute_uv=False) for node, local in source_locals.items()}
    # A repair can affect its descendants; its ancestors supply the bounds
    # needed to check that branch. Sibling branches retain their original motion.
    relevant = set(ids)
    if repair_nodes is not None:
        affected = set(repair_nodes) & set(ids)
        for node in ids:
            if parents.get(node) in affected:affected.add(node)
        relevant = affected.copy()
        for node in list(affected):
            parent = parents.get(node)
            while parent in ids:
                relevant.add(parent)
                parent = parents.get(parent)
    for name, clip in clips.items():
        tracks = {(t['target'], t['path']): t for t in clip['tracks']}
        axis_bounds, shape_bounds = {}, {}
        moving_axes = set()
        root_shape = (np.ones((3, 3)), 0.)
        for node, bone in ids.items():
            if node not in relevant:continue
            parent = ids.get(parents.get(node))
            source = source_locals[node]
            scale_track = tracks.get((bone, 'scale'))
            rotation_track = tracks.get((bone, 'rotation'))
            rotation = qmatrix(rest[bone]['rotation'])
            if scale_track or rotation_track:
                if scale_track:
                    scale_before = _curve_controls(scale_track)
                    if repair_nodes is None or node in repair_nodes:
                        _repair_scale_track(scale_track)
                    scale_after = _curve_controls(scale_track)
                else:
                    scale_before = np.array([nodes[node].get('scale', [1, 1, 1])], dtype=float)
                    if parent is None:scale_before *= scale
                    scale_after = np.array([rest[bone]['scale']])
                minimum, maximum = float(scale_before.min()), float(np.abs(scale_before).max())
                delta = float(np.max(np.abs(scale_after-scale_before)))
                if rotation_track is None:
                    source_rotation = qmatrix(nodes[node].get('rotation', IDENTITY_Q))
                    delta += np.linalg.norm(rotation-source_rotation, 2)*maximum
            else:
                # Use the complete source linear transform for static axes,
                # including matrix skew below the decomposition tolerance.
                scale_after = np.array([rest[bone]['scale']])
                maximum, _, minimum = source_ranges[node]
                delta = np.linalg.norm(rotation*scale_after[0]-source[:3, :3], 2)
            axis_bounds[bone] = _axis_drift(name, axis_bounds.get(parent, (0., 1.)), minimum, maximum, delta)
            # A local scale override preserves column angles. When parent axes
            # and local rotation stay at rest, skeleton validation covers shear.
            parent_shape_error = shape_bounds.get(parent, root_shape)[1]
            unselected_scale = (scale_track is not None and repair_nodes is not None
                                and node not in repair_nodes)
            check_shear = ((parent in moving_axes or rotation_track is not None)
                           and not (unselected_scale and parent_shape_error == 0))
            shape_bounds[bone] = _animated_axis_shape(name, shape_bounds.get(parent, root_shape),
                                                     _constant_rotation(rotation_track, rotation), scale_after, check_shear)
            if check_shear or scale_track:moving_axes.add(bone)

        displacement = {}
        for node, bone in ids.items():
            if node not in relevant:continue
            parent = ids.get(parents.get(node))
            translation = tracks.get((bone, 'translation'))
            before = _curve_controls(translation) if translation else source_locals[node][None, :3, 3]
            old_axes = source_world[parent][:3, :3] if parent else np.eye(3)
            new_axes = repaired_world[parent][:3, :3] if parent else old_axes
            if translation and parent:
                conversion = np.linalg.solve(new_axes, old_axes)
                for field in ('values', 'in_tangents', 'out_tangents'):
                    if field in translation:
                        translation[field] = (np.asarray(translation[field]) @ conversion.T).tolist()
            after = _curve_controls(translation) if translation else np.array([rest[bone]['translation']])
            if parent in moving_axes:
                error, magnitude = axis_bounds[parent]
                # P' t' - P t = (P' - P)t' + P(t' - t). The parent bound and
                # matching translation controls cover the entire clip.
                offset_error = magnitude*np.max(np.linalg.norm(after-before, axis=1))
                offset_error += magnitude*error*np.max(np.linalg.norm(after, axis=1))
            else:
                offset_error = np.max(np.linalg.norm(after @ new_axes.T-before @ old_axes.T, axis=1))
            displacement[bone] = displacement.get(parent, 0.) + offset_error
            require(np.isfinite(displacement[bone]) and displacement[bone] <= TRANSLATION_DRIFT, 'RIG_SHEAR',
                    'Scale-noise repair may exceed the animation joint displacement limit in clip '+name+'.')


def _halfspaces_intersect(planes):
    """Find a point in 3D halfspaces, reducing violated planes to 2D and 1D."""
    point = np.zeros(3)
    slack = 32 * np.finfo(float).eps
    for i, (normal, bound) in enumerate(planes):
        if normal @ point <= bound + slack:
            continue
        origin = normal * bound
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        u = np.cross(normal, axis)
        u /= np.hypot.reduce(u)
        v = np.cross(normal, u)
        point2 = np.zeros(2)
        prior = []
        for prev_normal, prev_bound in planes[:i]:
            row = np.array([prev_normal @ u, prev_normal @ v])
            limit = prev_bound - prev_normal @ origin
            length = np.hypot.reduce(row)
            if length < slack:
                if limit < -slack:
                    return False
                continue
            row /= length
            limit /= length
            if row @ point2 > limit + slack:
                base = row * limit
                direction = np.array([-row[1], row[0]])
                low, high = -np.inf, np.inf
                for old_row, old_limit in prior:
                    a = old_row @ direction
                    b = old_limit - old_row @ base
                    if abs(a) < slack:
                        if b < -slack:
                            return False
                    elif a > 0:
                        high = min(high, b/a)
                    else:
                        low = max(low, b/a)
                if low > high + slack:
                    return False
                point2 = base + np.clip(0., low, high) * direction
            prior.append((row, limit))
        point = origin + u*point2[0] + v*point2[1]
    return True


def _consistent_bind_translations(translations, joint_worlds, inverses, tolerance):
    if not np.isfinite(tolerance):
        return False
    residual = translations - translations[0]
    if np.all(np.abs(residual) <= tolerance):
        return True
    if inverses is None:
        return False

    # Each stored inverse translation represents the interval between the
    # midpoints to its float32 neighbours. Work in deltas from the stored
    # value so even a large offset never enters the rig-size tolerance.
    stored = inverses[:, :3, 3].astype(np.float32)
    with np.errstate(over='ignore', under='ignore'):
        lower = (np.nextafter(stored, -np.inf).astype(float) - stored) / 2
        upper = (np.nextafter(stored, np.inf).astype(float) - stored) / 2
    # At the finite endpoints use the spacing on the interior side.
    lower = np.where(np.isfinite(lower), lower, -upper)
    upper = np.where(np.isfinite(upper), upper, -lower)

    axes = np.asarray(joint_worlds)[:, :3, :3]

    def fits(candidate):
        local = np.linalg.solve(axes, (candidate - residual)[..., None])[..., 0]
        correction = np.clip(local, lower, upper)
        unexplained = residual + (axes @ correction[..., None])[..., 0] - candidate
        return np.all(np.abs(unexplained) <= tolerance)

    # Try the baked reference and the common identity bind first.
    if fits(np.zeros(3)) or fits(-translations[0]):
        return True

    # Quickly reject disjoint axis-aligned bounds. The actual regions are
    # rotated boxes expanded by the world-space residual tolerance.
    lo = np.minimum(axes * lower[:, None, :], axes * upper[:, None, :]).sum(axis=2)
    hi = np.maximum(axes * lower[:, None, :], axes * upper[:, None, :]).sum(axis=2)
    if np.any((residual + lo).max(axis=0) > (residual + hi).min(axis=0) + 2*tolerance):
        return False

    # Each expanded box is a zonotope with generators from the joint axes
    # and the three tolerance axes. Its facet normals are cross products of
    # pairs of generators. Test the intersection of all such halfspaces.
    center = residual + (axes @ ((lower + upper)/2)[..., None])[..., 0]
    generators = axes * ((upper - lower)/2)[:, None, :]
    scale = np.max([np.max(np.abs(center)), np.max(np.abs(generators)), tolerance])
    if not np.isfinite(scale):
        return False
    if scale == 0:
        return True
    constraints = []
    for c, matrix, gen in zip(center/scale, axes, generators/scale):
        col_lengths = np.hypot.reduce(matrix, axis=0)
        directions = np.column_stack((matrix / np.where(col_lengths > 0, col_lengths, 1.), np.eye(3)))
        for j in range(6):
            for k in range(j):
                normal = np.cross(directions[:, j], directions[:, k])
                length = np.hypot.reduce(normal)
                if length < np.finfo(float).eps:
                    continue
                normal /= length
                radius = np.sum(np.abs(normal @ gen)) + tolerance/scale*np.sum(np.abs(normal))
                midpoint = normal @ c
                constraints.extend(((normal, midpoint + radius), (-normal, -midpoint + radius)))
    return _halfspaces_intersect(constraints)


def _fixed_edges_agree(ab, ac, dab, dac):
    after = np.cross(ab, ac)
    before = np.cross(ab + dab, ac + dac)
    # A face already degenerate in both meshes has no winding to lose.
    unchanged = np.all(before == after, axis=1)
    return np.all(unchanged | (np.einsum('ij,ij->i', before, after) > 0))


def _preserves_winding(triangles, baked, shifts):
    """Compare face normals before any common reflection correction."""
    for start in range(0, len(triangles), 8192):
        a, b, c = triangles[start:start + 8192].T
        ab, ac = baked[b] - baked[a], baked[c] - baked[a]
        if not _fixed_edges_agree(ab, ac, shifts[b] - shifts[a], shifts[c] - shifts[a]):
            return False
    return True


def _single_morph_winding(ab, ac, u, v, sa, sc, su, sv):
    """Certify identical normals or positive agreement on [-2, 2] exactly."""
    # The minimum can be much smaller than roundoff in the expanded
    # quartic. Clear the common binary denominator of the stored edges
    # before forming either normal, including the source corrections.
    values = np.asarray([ab, ac, u, v, sa, sc, su, sv])
    if not np.all(np.isfinite(values)):
        return False
    ratios = [float(x).as_integer_ratio() for x in values.flat]
    scale = max(d for _, d in ratios)
    integers = [n*(scale//d) for n, d in ratios]
    base, shift = integers[:12], integers[12:]
    source = [x+y for x, y in zip(base, shift)]

    def endpoints(data):
        return [[x+t*y for x, y in zip(data[:6], data[6:])] for t in (-2, 2)]

    def cross(a, b):
        return (a[1]*b[5]-a[2]*b[4], a[2]*b[3]-a[0]*b[5], a[0]*b[4]-a[1]*b[3])

    def normals(left, right):
        # Quadratic Bernstein coefficients with the middle factor 2 included.
        mixed = tuple(x+y for x, y in zip(cross(left, right), cross(right, left)))
        return cross(left, left), mixed, cross(right, right)

    def split(left, right):
        # Double both endpoints to keep the midpoint integral.
        mid = [x+y for x, y in zip(left, right)]
        return ([2*x for x in left], mid), (mid, [2*x for x in right])

    def certify(baked, original, depth):
        before, after = normals(*original), normals(*baked)
        # Identical normal polynomials also agree at any shared collapse.
        if before == after:
            return True
        # Positive coefficients prove positivity throughout this interval.
        # The omitted quartic binomial divisors are all positive.
        coefficients = [0]*5
        for i, a in enumerate(after):
            for j, b in enumerate(before):
                coefficients[i+j] += sum(x*y for x, y in zip(a, b))
        if min(coefficients) > 0:
            return True
        if coefficients[0] <= 0 or coefficients[-1] <= 0 or depth == 64:
            return False
        return all(certify(a, b, depth+1) for a, b in zip(split(*baked), split(*original)))

    return certify(endpoints(base), endpoints(source), 0)


def _preserves_morph_winding(triangles, baked, shifts, morph_edges, memory_bytes):
    # Bound the change in each normal over the full independent [-2, 2]
    # weight box. Refuse faces for which that bound cannot prove agreement.
    # Reserve room for temporary arrays and the 20-level subdivision stack.
    def lengths(v):
        return np.hypot.reduce(v, axis=1)

    batch = max(1, min(8192, memory_bytes // (512 * 21 * (1 + len(morph_edges)))))
    for start in range(0, len(triangles), batch):
        a, b, c = triangles[start:start + batch].T
        ab, ac = baked[b] - baked[a], baked[c] - baked[a]
        sa, sc = shifts[b] - shifts[a], shifts[c] - shifts[a]
        with np.errstate(over='ignore', invalid='ignore'):
            normal = lengths(np.cross(ab, ac))
            ea, ec = lengths(sa), lengths(sc)
            ba, bc = lengths(ab), lengths(ac)
            edges = []
            for delta, error in morph_edges:
                u, v = delta[b] - delta[a], delta[c] - delta[a]
                ea += 2 * lengths(error[b] - error[a])
                ec += 2 * lengths(error[c] - error[a])
                ba += 2 * lengths(u)
                bc += 2 * lengths(v)
                normal -= 2 * (lengths(np.cross(ab, v)) + lengths(np.cross(u, ac)))
                edges.append((u, v))
            for u, _ in edges:
                for _, v in edges:
                    normal -= 4 * lengths(np.cross(u, v))
            error = ea * bc + ec * ba + ea * ec
        changed = (ea != 0) | (ec != 0)
        valid = np.isfinite(normal) & np.isfinite(error)
        uncertain = np.flatnonzero(changed & (~valid | (normal <= error)))
        if len(uncertain) and len(morph_edges) != 1:
            def pairs(x, y):
                return np.stack((x[uncertain], y[uncertain]))
            def differences(values):
                return pairs(values[b]-values[a], values[c]-values[a])
            movement = np.stack([pairs(ab, ac)] + [pairs(u, v) for u, v in edges])
            errors = np.stack([pairs(sa, sc)] + [differences(d) for _, d in morph_edges])
            zeros = np.zeros(movement.shape[:-1])
            if not _edge_agreement(movement, errors, zeros, zeros, fixed_linear=np.eye(3)):
                return False
            continue
        for i in uncertain:
            delta, shift_delta = morph_edges[0]
            u, v = delta[b[i]] - delta[a[i]], delta[c[i]] - delta[a[i]]
            su = shift_delta[b[i]] - shift_delta[a[i]]
            sv = shift_delta[c[i]] - shift_delta[a[i]]
            if not _single_morph_winding(ab[i], ac[i], u, v, sa[i], sc[i], su, sv):
                return False
    return True


def _directional_error(vectors, gains):
    """Bound each error through every clip, including the rest pose."""
    lengths = np.hypot.reduce(vectors, axis=1)
    bound = lengths.copy()
    for gain, changes in gains:
        if gain <= 1:
            continue
        limit = lengths*gain
        if changes is not None:
            # Propagate a box around the signed vector, from joint to root.
            # Change basis before applying scale so an unchanged local axis
            # stays unchanged even if the rest parent is rotated.
            center, radius = vectors, np.zeros_like(vectors)
            for inverse, mid, spread, axes in changes:
                center = center @ inverse.T
                radius = radius @ np.abs(inverse.T)
                radius = radius*(np.abs(mid)+spread) + np.abs(center)*spread
                center = (center*mid) @ axes.T
                radius = radius @ np.abs(axes.T)
            limit = np.minimum(limit, np.hypot.reduce(np.abs(center)+radius, axis=1))
        bound = np.maximum(bound, limit)
    return bound


def _directional_drift(differences, positions, skin, morphs, rows, amplification):
    """Refine only vertices whose scalar gain could exceed the mesh limit."""
    indices, weights = skin.indices[rows], skin.weights[rows]
    drift = np.zeros(len(rows))
    for j in np.unique(indices[weights != 0]):
        mass = np.where(indices == j, weights, 0.).sum(axis=1, dtype=float)
        used = mass != 0
        vertices = rows[used]
        linear, offset = differences[j, :, :3], differences[j, :, 3]
        bound = _directional_error(positions[vertices] @ linear.T + offset, amplification[j])
        for values, _ in morphs:
            bound += 2*_directional_error(values[vertices] @ linear.T, amplification[j])
        drift[used] += mass[used]*bound
    return drift


def _bind_bake_preserves_positions(shapes, positions, skin, baked, triangles, morphs, amplification=None, memory_bytes=2**31):
    """Limit weighted bind errors to 0.01% of the transformed base mesh span."""
    require(skin.indices.min() >= 0 and skin.indices.max() < len(shapes),
            'RIG_SKIN_INDEX', 'Joint indices must reference the skin joint array.')
    require(len(triangles) and triangles.min() >= 0 and triangles.max() < len(positions),
            'RIG_TRIANGLES', 'Triangle indices are invalid.', asset=skin.mesh)
    differences = shapes[:, :3] - shapes[0, :3]
    if not np.any(differences):
        return True
    limit = 1e-4 * np.max(np.ptp(baked, axis=0))
    factors = np.ones(len(shapes))
    if amplification:
        for j, gains in enumerate(amplification):
            factors[j] = np.max([1.] + [gain for gain, _ in gains])
    # Add signed weighted errors to the reference edges to recover the
    # source edges without introducing a common world translation.
    shifts = np.zeros_like(baked)
    morph_errors = [np.zeros_like(baked) for _ in morphs]
    default_shifts = np.zeros_like(baked) if any(weight for _, weight in morphs) else None
    for start in range(0, len(positions), 8192):
        batch = slice(start, start + 8192)
        points = positions[batch]
        drift = np.zeros(len(points))
        for k in range(skin.indices.shape[1]):
            weights = skin.weights[batch, k].astype(float, copy=False)
            if not np.any(weights):
                continue
            delta = differences[skin.indices[batch, k]]
            shift = np.einsum('nij,nj->ni', delta[:, :, :3], points) + delta[:, :, 3]
            shifts[batch] += shift * weights[:, None]
            # Independent joint rotations can align errors. Morph weights
            # can independently reach either end of [-2, 2], even when idle.
            bound = np.hypot.reduce(shift, axis=1)
            for index, (values, amount) in enumerate(morphs):
                change = np.einsum('nij,nj->ni', delta[:, :, :3], values[batch])
                morph_errors[index][batch] += change * weights[:, None]
                bound += 2 * np.hypot.reduce(change, axis=1)
                if amount:
                    default_shifts[batch] += change * (weights[:, None] * amount)
            drift += bound * weights * factors[skin.indices[batch, k]]
        failed = np.flatnonzero(~(drift <= limit))
        if len(failed):
            if not amplification or not np.any(factors > 1):
                return False
            refined = _directional_drift(differences, positions, skin, morphs, start+failed, amplification)
            if not np.all(refined <= limit):
                return False
    # Skinning uses the stored weights without renormalizing. Subtract
    # vertex zero *after* weighting, keeping the common origin separate
    # so a large translation cancels exactly for equal weight sums.
    mass = skin.weights.sum(axis=1, dtype=float)[:, None]
    linear = shapes[0, :3, :3]
    origin = linear @ positions[0] + shapes[0, :3, 3]
    baked = baked*mass + (mass-mass[0])*origin
    if not _preserves_winding(triangles, baked, shifts):
        return False
    morph_edges = []
    for (values, _), error in zip(morphs, morph_errors):
        offsets = (values-values[0]) @ linear.T
        delta = offsets*mass + (mass-mass[0])*(linear @ values[0])
        morph_edges.append((delta, error))
    if morphs and not _preserves_morph_winding(triangles, baked, shifts, morph_edges, memory_bytes):
        return False
    if default_shifts is not None:
        default_shifts += shifts
        for (delta, _), (_, amount) in zip(morph_edges, morphs):
            if amount:
                baked += delta * amount
        return _preserves_winding(triangles, baked, default_shifts)
    return True


def _consistent_bind_shapes(shapes, joint_worlds, positions, inverses=None, skin=None, triangles=None, morphs=(), amplification=None, memory_bytes=2**31):
    """Compare in source units, with no tolerance derived from the world origin.

    glTF inverse binds are float32. Allow 64 float32 epsilons for accumulated
    storage and matrix-product rounding. Each linear column uses its own
    reference length; translations use the larger of the joint span
    and the mesh span transformed by the reference linear part. Subtracting
    before transforming the mesh avoids making an offset part of its size.
    A zero extent has zero translation tolerance: with no measurable size
    there is no justified absolute distance to forgive.
    """
    epsilon = 64 * np.finfo(np.float32).eps
    linear = shapes[:, :3, :3]
    # Nearly parallel columns can pass the length tolerance and still flip winding.
    signs = np.linalg.slogdet(linear)[0]
    if not np.all(signs == signs[0]):
        return False
    linear_size = np.hypot.reduce(linear[0], axis=0)
    joint_span = np.ptp(np.array([world[:3, 3] for world in joint_worlds]), axis=0)
    mesh_offsets = (positions - positions[0]) @ linear[0].T
    mesh_span = np.ptp(mesh_offsets, axis=0)
    extent = np.max([np.max(joint_span), np.max(mesh_span)])
    return (np.all(np.hypot.reduce(linear - linear[0], axis=1) <= epsilon * linear_size)
            and _consistent_bind_translations(shapes[:, :3, 3], joint_worlds, inverses, epsilon * extent)
            and np.all(np.abs(shapes[:, 3, :] - shapes[0, 3, :]) <= epsilon)
            and (skin is None or _bind_bake_preserves_positions(shapes, positions, skin, mesh_offsets, triangles, morphs, amplification, memory_bytes)))


def _bind_motion(clips, ids, nodes, parents, world, scale):
    """Express validated tracks in source units, once for all primitives."""
    lookup = {name: i for i, name in ids.items()}
    for clip in clips.values():
        tracks = {}
        for item in clip['tracks']:
            path = item['path']
            if path == 'weights':
                continue
            i = lookup[item['target']]
            track = dict(item)
            for key in ('times', 'values', 'in_tangents', 'out_tangents'):
                if key in track:
                    track[key] = np.asarray(track[key], dtype=float)
                    if key != 'times' and i not in parents and path != 'rotation':
                        track[key] /= scale
            tracks.setdefault(i, {})[path] = track

        # Factor W(t) W(rest)^-1 into local changes conjugated by each
        # rest parent. Static links cancel, including nonuniform scales.
        # Keep a scalar gain and, where possible, the directional
        # changes in joint-to-root order.
        factors = {}
        for i in ids:
            parent = parents.get(i)
            factor, changes = factors.get(parent, (1., ()))
            local = tracks.get(i, {})
            if 'scale' in local or 'rotation' in local:
                ratios = (_curve_controls(local['scale']) / nodes[i].get('scale', [1., 1., 1.])
                          if 'scale' in local else np.ones((1, 3)))
                gain = np.max(np.abs(ratios))
                axes = world[parent][:3, :3] if parent is not None else np.eye(3)
                rest = qmatrix(nodes[i].get('rotation', IDENTITY_Q))
                # Root rotation acts last and preserves length. Retain the
                # inverse rest basis and scale ratios even while it varies.
                rotation = np.eye(3) if parent is None else _constant_rotation(local.get('rotation'), rest)
                if rotation is None:
                    gain *= np.linalg.cond(axes)
                    # If all quaternion controls rotate about one axis,
                    # interpolation and normalization preserve that axis.
                    # A diagonal D equal on the other two axes commutes
                    # with every such R. Bound A R S (A Rrest)^-1 as
                    # (A D^-1) R (D S (A Rrest)^-1) to cancel stretch.
                    controls = _curve_controls(local['rotation'])
                    active = np.any(controls[:, :3] != 0, axis=0)
                    if active.sum() == 1:
                        d = np.hypot.reduce(axes, axis=0)
                        d[~active] = d[~active].max()
                        scaled = (d*ratios)[:, :, None] * np.linalg.inv(axes @ rest)
                        gain = min(gain, np.linalg.norm(axes/d, 2)
                                   * np.linalg.norm(scaled, ord=2, axis=(1, 2)).max())
                    changes = None
                else:
                    inverse = np.linalg.inv(axes @ rest)
                    animated = axes @ rotation
                    if parent is not None and (np.any(ratios != ratios[:, :1])
                                               or not np.array_equal(rest, rotation)):
                        # The norm of an interpolated matrix is bounded by
                        # the largest norm at its Bezier controls.
                        controls = (animated * ratios[:, None, :]) @ inverse
                        gain = np.linalg.norm(controls, ord=2, axis=(1, 2)).max()
                    if changes is not None:
                        mid = (ratios.min(axis=0) + ratios.max(axis=0))/2
                        spread = np.max(np.abs(ratios-mid), axis=0)
                        changes = ((inverse, mid, spread, animated),) + changes
                factor *= gain
            factors[i] = factor, changes
        if tracks:
            # Primitives sharing a skeleton revisit the same time intervals.
            @lru_cache(maxsize=1024)
            def local_motion(i, lo, hi, channels=tracks):
                return _local_motion(nodes[i], channels.get(i), lo, hi)

            yield tracks, factors, local_motion


def _interval_controls(track, lo, hi):
    """Enclose a half-open span, clipping the first and last Bezier segments."""
    from rig_animation import evaluate_track
    times, values = track['times'], track['values']
    first = max(0, times.searchsorted(lo, side='right') - 1)
    stop = max(first + 1, times.searchsorted(hi))
    mode = track['interpolation']
    if lo == hi:
        return evaluate_track(track, lo)[None, :]
    if mode == 'STEP' or hi <= times[0] or lo >= times[-1]:
        return values[first:stop]
    if mode == 'LINEAR':
        return np.vstack((evaluate_track(track, lo), values[first+1:stop], evaluate_track(track, hi)))
    last = min(len(times)-1, stop)
    span = slice(first, last+1)
    part = {k: track[k][span] for k in ('times', 'values', 'in_tangents', 'out_tangents')}
    out, incoming = _cubic_handles(part, values[span])
    controls = np.stack((values[first:last], out, incoming, values[first+1:last+1]), axis=1)
    # de Casteljau subdivision keeps the original (unnormalized) quaternion curve.
    def split(points, u):
        ab, bc, cd = (1-u)*points[:-1] + u*points[1:]
        left, right = (1-u)*ab + u*bc, (1-u)*bc + u*cd
        mid = (1-u)*left + u*right
        return [points[0], ab, left, mid], [mid, right, cd, points[3]]
    if lo > times[first]:
        controls[0] = split(controls[0], (lo-times[first])/(times[first+1]-times[first]))[1]
    if hi < times[last]:
        start = max(lo, times[last-1])
        controls[-1] = split(controls[-1], (hi-start)/(times[last]-start))[0]
    return controls.reshape(-1, values.shape[1])


def _local_motion(node, tracks, lo, hi):
    """Center transform, bounds on linear and translation deviations, and norm."""
    if not tracks:
        matrix = node_matrix(node)
        return matrix[:3, :3], matrix[:3, 3], 0., 0., None, np.linalg.norm(matrix[:3, :3], 2)

    def controls(path, default):
        if path not in tracks:
            return np.asarray(node.get(path, default))[None, :]
        return _interval_controls(tracks[path], lo, hi)

    translations = controls('translation', [0., 0., 0.])
    translation = (translations.min(axis=0) + translations.max(axis=0))/2
    dt = np.hypot.reduce(translations-translation, axis=1).max()
    slide = None
    track = tracks.get('translation')
    if (track is not None and dt and track['times'][0] <= lo and hi <= track['times'][-1]
            and (track['interpolation'], len(translations)) in (('LINEAR', 2), ('CUBICSPLINE', 4))):
        # One segment. Keep its chord as a signed slide over [-1, 1].
        # Subtracting the degree-elevated chord from the cubic controls
        # leaves a Bezier residual with zero endpoints.
        start, end = translations[0], translations[-1]
        translation = (start + end)/2
        slide = (end - start)/2
        dt = 0.
        if len(translations) == 4:
            chord = np.stack((start + (end-start)/3, end - (end-start)/3))
            dt = np.hypot.reduce(translations[1:3] - chord, axis=1).max()
    scales = controls('scale', [1., 1., 1.])
    scale = (scales.min(axis=0) + scales.max(axis=0))/2
    ds = np.max(np.abs(scales-scale), axis=0)
    rotation, dr = node.get('rotation', IDENTITY_Q), 0.
    if 'rotation' in tracks:
        track = tracks['rotation']
        q = _interval_controls(track, lo, hi)
        lengths = np.hypot.reduce(q, axis=1)
        if np.min(lengths) <= EPS:
            dr = 2.
        else:
            q = q / lengths[:, None]
            if track['interpolation'] != 'CUBICSPLINE':
                # SLERP travels in the positive cone of sign-aligned keys.
                signs = np.where(np.sum(q[1:]*q[:-1], axis=1) < 0, -1, 1)
                q[1:] *= np.cumprod(signs)[:, None]
            rotation = q[0]
            # A convex quaternion cone of half-angle theta bounds rotation
            # matrix differences by 2 sin(theta), at most twice the chord.
            dr = min(2., 2*np.max(np.hypot.reduce(q-rotation, axis=1)))
    # Fixed rotation preserves the length of the per-axis scale error.
    # With rotation motion, use the operator norm of each difference.
    deviation = ds if not dr else np.max(ds) + dr*np.max(np.abs(scale))
    if dr:
        active = np.any(q[:, :3] != 0, axis=0)
        if active.sum() == 1 and np.all(np.asarray(rotation)[:3][~active] == 0):
            # The fixed axis and its perpendicular plane remain orthogonal.
            # Only scaling can move the component on the axis.
            deviation = np.where(active, ds, np.max(ds[~active]) + dr*np.max(np.abs(scale[~active])))
    return qmatrix(rotation)*scale, translation, deviation, dt, slide, np.max(np.abs(scales))


def _constant_normals(edges):
    """Check all nonconstant coefficients of the cross product of two affine edges."""
    fixed = np.ones(edges.shape[2], dtype=bool)
    for i in range(1, len(edges)):
        u, v = edges[i]
        fixed &= ~np.any(np.cross(u, v), axis=1)
        for x, y in edges[:i]:
            # Includes the linear term (index zero) and mixed morph terms.
            fixed &= ~np.any(np.cross(x, v) + np.cross(u, y), axis=1)
        if not np.any(fixed):
            break
    return fixed


def _edge_agreement(edges, errors, radii, uncertainty, condition=1., depth=0, slide=None,
                    fixed_linear=None):
    """Certify morph boxes without retaining arrays for every split level."""
    faces = np.arange(edges.shape[2])
    if fixed_linear is not None:
        fixed = ~(np.any(radii, axis=(0, 1)) | np.any(uncertainty, axis=(0, 1)))
        if slide is not None:
            fixed &= ~np.any(slide, axis=(0, 2))
        if len(edges) > 1 and np.any(fixed):
            fixed &= _constant_normals(edges) & _constant_normals(edges + errors)
        if np.any(fixed):
            # Compare in world space because a nonuniform common scale
            # can change the angle between the two normals.
            a, b = edges[0][:, fixed] @ fixed_linear.T
            da, db = errors[0][:, fixed] @ fixed_linear.T
            if not _fixed_edges_agree(a, b, da, db):
                return False
            faces = faces[~fixed]
            if not len(faces):
                return True
    stack = [(faces, ())]
    while stack:
        selected, path = stack.pop()
        current = [array[:, :, selected].copy() for array in (edges, errors, radii, uncertainty)]
        for index, sign in path:
            for number, data in enumerate(current):
                data[0] += (sign if number < 2 else 1)*data[index]
                data[index] *= .5
        result = _edge_agreement_box(*current, condition, depth+len(path),
                                     None if slide is None else slide[:, selected], fixed_linear)
        if result is False:
            return False
        if result is True:
            continue
        uncertain, index = result
        selected = selected[uncertain]
        stack.append((selected, path + ((index, 1),)))
        stack.append((selected, path + ((index, -1),)))
    return True


def _signed_normal_agreement(edges, errors, slide, normal_radii, condition, fixed_linear):
    """Bound both normals in cones around the baked center normal."""
    # Pair the baked and source edges. Express a shared slide as another
    # affine term with a parameter in [-2, 2], like the morphs.
    pairs = np.stack((edges, edges + errors), axis=2)
    if slide is not None:
        pairs = np.concatenate((pairs, np.stack((slide, slide), axis=1)[None] / 2))
    normal_map = None
    if fixed_linear is not None:
        # The cofactor maps cross products through a common linear map.
        columns = fixed_linear.T
        normal_map = np.cross(columns[[1, 2, 0]], columns[[2, 0, 1]])
        normal_radii = normal_radii * np.linalg.norm(normal_map, 2)
        condition = 1.

    def transform(normal):
        return normal if normal_map is None else normal @ normal_map

    a, b = pairs[0]
    center = transform(np.cross(a, b))
    size = np.hypot.reduce(center[0], axis=-1)
    axis = center[0] / np.where(size > 0, size, 1.)[:, None]

    def components(normal):
        return np.sum(normal*axis, axis=-1), np.hypot.reduce(np.cross(axis, normal), axis=-1)

    axial, transverse = components(center)
    for i, (u, v) in enumerate(pairs[1:], 1):
        # Squared weights are nonnegative. Linear and mixed terms can
        # contribute in either direction, so bound their work by magnitude.
        along, across = components(transform(np.cross(u, v)))
        axial += 4*np.minimum(along, 0.)
        transverse += 4*across
        for j, (x, y) in enumerate(pairs[:i]):
            along, across = components(transform(np.cross(x, v) + np.cross(u, y)))
            factor = 2 if j == 0 else 4
            axial -= factor*np.abs(along)
            transverse += factor*across
    axial -= normal_radii
    transverse += normal_radii
    if condition > 1.:
        # A varying common transform can send some transverse deviation
        # along the transformed axis. Its cofactor has the same condition
        # number as the edge transform in three dimensions.
        transverse *= condition
        axial -= transverse
    # The transverse components can oppose each other. Bound that loss
    # by their length product and require the dot product to stay positive.
    valid = np.all(np.isfinite(axial) & (axial > 0) & np.isfinite(transverse), axis=0)
    safe = np.where(axial > 0, axial, 1.)
    with np.errstate(over='ignore', invalid='ignore'):
        return valid & ((transverse[0]/safe[0])*(transverse[1]/safe[1]) < 1.)


def _edge_agreement_box(edges, errors, radii, uncertainty, condition, depth, slide, fixed_linear):
    """Bound normal agreement and unknown deviations in one box."""
    def lengths(v):
        return np.hypot.reduce(v, axis=-1)

    a, b = edges[0]
    da, db = errors[0]
    # Keep the signed cross products of each polynomial coefficient. In
    # particular, a morph parallel to the other edge contributes zero.
    margin = lengths(np.cross(a, b))
    error = lengths(np.cross(da, b) + np.cross(a, db) + np.cross(da, db))
    for i in range(1, len(edges)):
        u, v = edges[i]
        du, dv = errors[i]
        margin -= 2*lengths(np.cross(a, v) + np.cross(u, b))
        error += 2*lengths(np.cross(da, v) + np.cross(a, dv)
                           + np.cross(du, b) + np.cross(u, db)
                           + np.cross(da, dv) + np.cross(du, db))
        for j in range(1, len(edges)):
            x, y = edges[j]
            dx, dy = errors[j]
            margin -= 4*lengths(np.cross(u, y))
            error += 4*lengths(np.cross(du, y) + np.cross(u, dy) + np.cross(du, dy))
    la, lb = lengths(a), lengths(b)
    la += 2*lengths(edges[1:, 0]).sum(axis=0)
    lb += 2*lengths(edges[1:, 1]).sum(axis=0)
    ea, eb = lengths(da), lengths(db)
    ea += 2*lengths(errors[1:, 0]).sum(axis=0)
    eb += 2*lengths(errors[1:, 1]).sum(axis=0)
    ra, rb = radii[0] + 2*radii[1:].sum(axis=0)
    ua, ub = uncertainty[0] + 2*uncertainty[1:].sum(axis=0)
    if slide is not None:
        u, v = slide
        margin -= lengths(np.cross(a, v) + np.cross(u, b)) + lengths(np.cross(u, v))
        error += lengths(np.cross(da, v) + np.cross(u, db))
        for i in range(1, len(edges)):
            margin -= 2*lengths(np.cross(edges[i, 0], v) + np.cross(u, edges[i, 1]))
            error += 2*lengths(np.cross(errors[i, 0], v) + np.cross(u, errors[i, 1]))
        la, lb = la + lengths(u), lb + lengths(v)
    error += ua*(lb+rb) + ub*(la+ra) + ua*ub + ea*(rb+ub) + eb*(ra+ua)
    baked_radius = ra*lb + rb*la + ra*rb
    margin -= baked_radius
    if not (np.isfinite(condition) and np.all(np.isfinite(error) & np.isfinite(margin))):
        return False
    uncertain = (error > 0) & (margin <= condition*error)
    if np.any(uncertain):
        # A large normal correction can increase the signed area. Compare
        # the directions directly before requiring a smaller morph box.
        source_radius = (ra+ua)*(lb+eb) + (rb+ub)*(la+ea) + (ra+ua)*(rb+ub)
        normal_radii = np.stack((baked_radius[uncertain], source_radius[uncertain]))
        uncertain[uncertain] = ~_signed_normal_agreement(
            edges[:, :, uncertain], errors[:, :, uncertain],
            None if slide is None else slide[:, uncertain], normal_radii, condition, fixed_linear)
    if not np.any(uncertain):
        return True
    if len(edges) == 1 or depth >= 20:
        return False
    # Choose using unresolved faces only; the caller stores face indices and
    # split parameters, then reconstructs each box from the original arrays.
    influence = (lengths(edges[1:, :, uncertain]) + lengths(errors[1:, :, uncertain])
                 + radii[1:, :, uncertain] + uncertainty[1:, :, uncertain])
    index = 1 + np.argmax(influence.sum(axis=(1, 2)))
    if not np.any(influence) or np.max(radii[0, :, uncertain]) > 4*np.max(influence):
        return False
    return uncertain, index


def _proportional_scale(track, rest):
    """Prove the root scale stays a positive scalar multiple of its rest scale."""
    def parallel(vectors):
        ratios = vectors / rest
        return np.all(ratios == ratios[:, :1])

    values = track['values']
    if not np.all(values > 0) or not parallel(values):
        return False
    if track['interpolation'] != 'CUBICSPLINE':
        return True
    # Check the active derivatives directly, before adding them to the keys
    # could round away a change of direction. Only one axis needs a sign check.
    if not parallel(track['out_tangents'][:-1]) or not parallel(track['in_tangents'][1:]):
        return False
    out, incoming = _cubic_handles(track, values)
    for i in np.flatnonzero((out[:, 0] <= 0) | (incoming[:, 0] <= 0)):
        controls = np.array([values[i, 0], out[i, 0], incoming[i, 0], values[i+1, 0]])
        if not _cubic_in_bounds(controls, lambda x: x > 0, splits_left=32):
            return False
    return True


def _animated_winding(triangles, positions, morphs, skin, shapes, joints, nodes, parents, world, tracks, local_motion, memory_bytes=2**31):
    """Propagate weighted edge contributions up the animated hierarchy."""
    used = np.unique(skin.indices[skin.weights != 0])
    if not len(used):
        return True  # validate_skin reports the invalid weight sums.
    paths = {}
    for j in used:
        path = []
        i = joints[j]
        while i is not None:
            path.append(i)
            i = parents.get(i)
        paths[j] = path
    ancestors = set().union(*paths.values())
    relevant = ancestors & tracks.keys()
    if not relevant:
        return True
    # Equal weight totals cancel shared translations. A root rotation
    # and proportional scale rotate and stretch both rest normals together.
    # A nested rotation could instead precede a nonuniform parent scale.
    def preserves_rest_angles(i):
        if i in parents:
            return tracks[i].keys() <= {'translation'}
        return ('scale' not in tracks[i] or
                _proportional_scale(tracks[i]['scale'], nodes[i].get('scale', [1., 1., 1.])))

    common = set.intersection(*(set(path) for path in paths.values()))
    if relevant <= common and all(preserves_rest_angles(i) for i in relevant):
        totals = skin.weights.sum(axis=1, dtype=float)
        if np.all(totals == totals[0]):
            return True
    times = np.unique(np.concatenate([t['times'] for i in relevant for t in tracks[i].values()]))
    condition = 1.
    minima = {}
    for i in world:
        if i not in common:
            continue
        local = tracks.get(i, {})
        matrix = node_matrix(nodes[i])
        if 'scale' in local:
            controls = _curve_controls(local['scale'])
            minimum = controls.min()
            if minimum <= 0:
                common.clear()
                condition = 1.
                break
            condition *= np.max(controls.max(axis=1)/controls.min(axis=1))
        else:
            high, _, minimum = np.linalg.svd(matrix[:3, :3], compute_uv=False)
            condition *= high/minimum
        minima[i] = minimum
    order = [i for i in reversed(world) if i in ancestors and i not in common]
    batch = max(1, min(2048 // ((1+len(morphs))*len(used)) or 1,
                       memory_bytes // (512 * 33 * (1+len(morphs)) * len(used)) or 1))
    for start in range(0, len(triangles), batch):
        vertices, faces = np.unique(triangles[start:start+batch], return_inverse=True)
        points = np.stack([positions[vertices]] + [values[vertices] for values, _ in morphs])
        indices, weights_at_vertex = skin.indices[vertices], skin.weights[vertices]
        base = {}
        for j in np.unique(indices[weights_at_vertex != 0]):
            weights = np.where(indices == j, weights_at_vertex, 0.).sum(axis=1, dtype=float)
            i = joints[j]
            inverse = np.linalg.inv(world[i][:3, :3])
            def weighted_edges(matrix):
                data = points @ matrix[:3, :3].T
                data[0] += matrix[:3, 3]
                data = (data @ inverse.T)*weights[None, :, None]
                return np.stack([data[:, k] - data[:, faces[:, 0]] for k in faces.T[1:]], axis=1)
            reference = shapes[0].copy()
            reference[:3, 3] -= world[i][:3, 3]
            edges = weighted_edges(reference)
            error = weighted_edges(shapes[j]-shapes[0])
            mass = np.zeros(edges.shape[:-1])
            mass[0] = (weights[faces[:, 1:]] - weights[faces[:, :1]]).T
            base[i] = edges, error, mass, np.zeros_like(mass), np.zeros_like(mass), np.zeros_like(edges[0])
        if not any(np.any(data[1]) for data in base.values()):
            continue

        # Bound subdivision work even for a curve that follows a nearly
        # collapsed face. Exhaustion means winding could not be certified.
        remaining = 1024 + 16*len(times)

        def check(lo, hi, depth=0):
            nonlocal remaining
            remaining -= 1
            if remaining < 0:
                return False
            pending = base.copy()
            for i in order:
                if i not in pending:
                    continue
                edge, error, mass, radius, uncertainty, slide = pending.pop(i)
                linear, translation, dl, dt, velocity, size = local_motion(i, lo, hi)
                radius = size*radius + np.hypot.reduce(dl*edge, axis=-1) + dt*np.abs(mass)
                uncertainty = size*uncertainty + np.hypot.reduce(dl*error, axis=-1)
                # Only the base has translation mass. A changing parent
                # linear map can also perturb the inherited slide.
                radius[0] += np.hypot.reduce(dl*slide, axis=-1)
                slide = slide @ linear.T
                if velocity is not None:
                    slide += mass[0, ..., None]*velocity
                edge = edge @ linear.T + mass[..., None]*translation
                contribution = edge, error @ linear.T, mass, radius, uncertainty, slide
                parent = parents.get(i)
                if parent in pending:
                    contribution = tuple(a+b for a, b in zip(pending[parent], contribution))
                pending[parent] = contribution
            edge, error, mass, radius, uncertainty, slide = next(iter(pending.values()))
            # Rounded weight sums leave a signed translation in the
            # common frame. Carry its reference value and linear slide
            # through each inverse, bounding only the residual motion.
            center = np.zeros(3)
            velocity = np.zeros(3)
            spread = 0.
            fixed_linear = np.eye(3)
            for i in world:
                if i not in common:
                    continue
                linear, translation, dl, dt, step, _ = local_motion(i, lo, hi)
                if fixed_linear is not None:
                    fixed_linear = None if np.any(dl) else fixed_linear @ linear
                inverse = np.linalg.inv(linear)
                center = inverse @ (center + translation)
                velocity = inverse @ (velocity + (step if step is not None else 0.))
                # A(t)^-1 - A^-1 = A(t)^-1 (A - A(t)) A^-1.
                spread = (spread + dt + np.hypot.reduce(dl*center)
                          + np.hypot.reduce(dl*velocity))/minima[i]
            edge = edge + mass[..., None]*center
            slide = slide + mass[0, ..., None]*velocity
            radius = radius + spread*np.abs(mass)
            moving = np.any(slide)
            if _edge_agreement(edge, error, radius, uncertainty,
                               condition, slide=slide if moving else None, fixed_linear=fixed_linear):
                return True
            if depth >= 32 or lo == hi or not (moving or np.any(radius) or np.any(uncertainty)):
                return False
            left, right = times.searchsorted(lo, side='right'), times.searchsorted(hi)
            mid = times[(left+right)//2] if left < right else (lo+hi)/2
            return check(lo, mid, depth+1) and check(mid, hi, depth+1)

        # STEP tracks can jump at the final key, outside the half-open spans.
        if not check(times[0], times[-1]):
            return False
        has_step = any(t['interpolation'] == 'STEP' for i in relevant for t in tracks[i].values())
        if has_step and not check(times[-1], times[-1]):
            return False
    return True


def _gltf_model(path, *, scale=1., limits=None, source_reader=None, _animation_targets=None) -> ImportedModel:
    document = read_gltf(path, limits, source_reader=source_reader)
    require(np.isfinite(scale) and 0 < scale <= 10000, 'RIG_SCALE', 'Import scale must be finite and positive.')
    parents, world, order = scene_graph(document, import_scale=scale)
    rotations = {channel.get('target', {}).get('node') for animation in document.json.get('animations', [])
                 for channel in animation.get('channels', [])
                 if channel.get('target', {}).get('path') == 'rotation'}
    rotations.discard(None)
    repair_nodes = _scale_noise_ancestors(document.json['nodes'], parents, order, rotations)
    animation_repair_nodes = repair_nodes
    try:
        skeleton, ids, normalized, evened = _import_skeleton(document, parents, world, order, scale)
    except RigError as exc:
        if exc.report['code'] != 'RIG_SHEAR':raise
        # Keep the original failed-rest fallback: it repairs every near-uniform
        # scale candidate, including accumulated noise that caused validation to fail.
        skeleton, ids, normalized, evened = _import_skeleton(document, parents, world, order, scale, repair=True)
        animation_repair_nodes = None
    else:
        if repair_nodes:
            skeleton, ids, normalized, evened = _import_skeleton(document, parents, world, order, scale, repair=True,
                                                                  repair_nodes=repair_nodes)
    geometry = Geometry([], deepcopy(document.json.get('materials', [])), _images(document),
                        deepcopy(document.json.get('textures', [])), deepcopy(document.json.get('samplers', [])),
                        [x for x in document.json.get('extensionsUsed', []) if x in document.json.get('extensionsRequired', []) or x.startswith('KHR_materials') or x == 'KHR_texture_transform'])
    default_material = len(geometry.materials)
    if any('material' not in p for m in document.json.get('meshes', []) for p in m.get('primitives', [])):
        geometry.materials.append(dict(name='Default material'))
    weights, node_meshes = {}, {}
    binds = []
    for node_id in order:
        node = document.json['nodes'][node_id]
        if 'mesh' not in node:continue
        source_mesh = document.json.get('meshes', [])[_index(node['mesh'], len(document.json.get('meshes', [])), 'mesh')]
        for primitive_index, primitive in enumerate(source_mesh.get('primitives', [])):
            require(primitive.get('mode', 4) == 4, 'RIG_PRIMITIVE_MODE', 'Triangulate non-triangle primitives before rigging.')
            require(not primitive.get('extensions'), 'RIG_GLTF_EXTENSION', 'Decode compressed/extended primitives before rigging.')
            attributes = primitive['attributes']
            positions = document.accessor(attributes['POSITION']).astype(float)
            require(positions.shape[1] == 3, 'RIG_VERTICES', 'Positions must have VEC3 components.')
            indices = document.accessor(primitive['indices']).ravel() if 'indices' in primitive else np.arange(len(positions), dtype=np.uint32)
            require(indices.dtype.kind in 'iu' and len(indices) % 3 == 0, 'RIG_TRIANGLES', 'Triangle indices must be unsigned scalar triplets.')
            triangles = indices.reshape(-1, 3).astype(np.int64)
            name = f'mesh-{node_id}-{primitive_index}'
            native_id = extras_object(source_mesh).get('hatchMeshId')
            if native_id and native_id not in geometry.by_id():name = native_id
            region = extras_object(source_mesh).get('hatchRegion', '')
            matrix = np.diag([scale, scale, scale, 1.]) @ world[node_id]
            skin = None
            if 'skin' in node:
                skins = document.json.get('skins', [])
                original = skins[_index(node['skin'], len(skins), 'skin')]
                joints = original['joints']
                matrices = document.accessor(original['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1) if 'inverseBindMatrices' in original else np.tile(np.eye(4), (len(joints), 1, 1))
                require(len(matrices) >= len(joints), 'RIG_BIND_MATRIX', 'Imported inverse bind array is incomplete.')
                matrices = matrices[:len(joints)]
                # Inverse binds belong to the source axes, so compare them before any noise was removed.
                source_shapes = np.array([world[j] @ m for j, m in zip(joints, matrices)])
                sets = sorted(int(k.split('_')[1]) for k in attributes if k.startswith('JOINTS_'))
                require(sets and sets == list(range(len(sets))), 'RIG_MISSING_SKIN', 'Skinned mesh needs consecutive JOINTS/WEIGHTS sets.')
                require(len(sets)*4 <= document.limits['influences'], 'RIG_INFLUENCE_PROFILE', 'Select the explicit eight-influence profile to preserve additional weights.')
                js, ws = [], []
                for i in sets:
                    require('WEIGHTS_'+str(i) in attributes, 'RIG_MISSING_SKIN', 'Joint data are missing paired weights.')
                    ji, we = document.accessor(attributes['JOINTS_'+str(i)]), document.accessor(attributes['WEIGHTS_'+str(i)])
                    require(ji.shape == we.shape == (len(positions), 4) and ji.dtype.kind in 'iu', 'RIG_SKIN_SHAPE', 'Skin attributes must be vertex-aligned VEC4 arrays.')
                    js.append(ji);ws.append(we)
                skin = SkinWeights(name, [ids[j] for j in joints], np.concatenate(js, axis=1), np.concatenate(ws, axis=1),
                                   np.array([np.linalg.inv(normalized[j]) for j in joints]), method='imported')
                matrix = np.diag([scale, scale, scale, 1.]) @ source_shapes[0]
            elif skeleton is not None:
                skin = SkinWeights(name, [ids[node_id]], np.zeros((len(positions), 4), dtype=np.uint16),
                    np.tile([1., 0, 0, 0], (len(positions), 1)), np.array([np.linalg.inv(normalized[node_id])]), method='rigid')
            decoded_attributes = {}
            direction_lengths = {}
            for semantic, accessor in attributes.items():
                if semantic == 'POSITION' or semantic.startswith(('JOINTS_', 'WEIGHTS_')):continue
                require(semantic in ('NORMAL', 'TANGENT', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0'),
                        'RIG_ATTRIBUTE', 'Unsupported attribute must be explicitly adapted: '+semantic)
                values = document.accessor(accessor).astype(float)
                if semantic in ('NORMAL', 'TANGENT'):
                    width = 3 if semantic == 'NORMAL' else 4
                    require(values.shape == (len(positions), width), 'RIG_ATTRIBUTE',
                            'Direction attributes must have the declared vertex-aligned shape.')
                    # Normals are covectors; tangent XYZ is a surface direction.
                    linear = np.linalg.inv(matrix[:3, :3]) if semantic == 'NORMAL' else matrix[:3, :3].T
                    transformed = values[:, :3] @ linear
                    lengths = np.linalg.norm(transformed, axis=1, keepdims=True)
                    require(np.isfinite(lengths).all() and np.all(lengths > 0), 'RIG_ATTRIBUTE',
                            'Direction attributes must have nonzero finite length.')
                    direction_lengths[semantic] = lengths
                    values[:, :3] = transformed/lengths
                    if semantic == 'TANGENT':values[:, 3] *= np.sign(np.linalg.det(matrix[:3, :3]))
                elif semantic == 'COLOR_0' and values.shape[1] == 3:values = np.c_[values, np.ones(len(values))]
                decoded_attributes[semantic] = values
            morphs = {};target_names = extras_object(source_mesh).get('targetNames')
            if not isinstance(target_names, list):target_names = []
            for i, target in enumerate(primitive.get('targets', [])):
                morph_name = slug(target_names[i]) if i < len(target_names) else f'morph-{i}'
                require(morph_name not in morphs, 'RIG_MORPH_NAME', 'Morph names collide after portable normalization.')
                fields = {}
                for semantic, accessor in target.items():
                    values = document.accessor(accessor).astype(float)
                    require(semantic in ('POSITION', 'NORMAL', 'TANGENT') and values.shape == positions.shape,
                            'RIG_MORPH_TOPOLOGY', 'Morph topology differs from source geometry.')
                    if semantic == 'POSITION':
                        # Keep source deltas until the bind replacement has been checked.
                        fields[semantic] = values
                        continue
                    linear = np.linalg.inv(matrix[:3, :3]) if semantic == 'NORMAL' else matrix[:3, :3].T
                    transformed = values @ linear
                    require(semantic in direction_lengths, 'RIG_MORPH_ATTRIBUTE',
                            'Direction morphs require the corresponding base attribute.')
                    # Divide deltas by the SAME base length: normalization of
                    # base + weighted deltas then commutes with this baking.
                    fields[semantic] = transformed/direction_lengths[semantic]
                morphs[morph_name] = fields
            defaults = node.get('weights', source_mesh.get('weights', [0.]*len(morphs)))
            require(len(defaults) == len(morphs), 'RIG_MORPH_TOPOLOGY', 'Default morph weight count is invalid.')
            if 'skin' in node:
                require(all(isinstance(w, (int, float)) and -2 <= w <= 2 for w in defaults),
                        'RIG_MORPH_RANGE', 'Default morph weights must reference targets within [-2, 2].')
                deltas = [(fields['POSITION'], amount) for fields, amount in zip(morphs.values(), defaults)
                          if 'POSITION' in fields]
                binds.append((source_shapes, joints, positions, matrices, skin, triangles, deltas))
            for fields in morphs.values():
                fields['POSITION'] = (fields['POSITION'] @ matrix[:3, :3].T if 'POSITION' in fields
                                      else np.zeros_like(positions))
            if np.linalg.det(matrix[:3, :3]) < 0:triangles = triangles[:, [0, 2, 1]]
            mesh = Mesh(name, transform_points(matrix, positions), triangles,
                        primitive.get('material', default_material), decoded_attributes, morphs,
                        source_mesh.get('name', name), region, node_id, dict(zip(morphs, defaults)))
            geometry.meshes.append(mesh);node_meshes.setdefault(node_id, []).append(name)
            if skin:weights[name] = skin
    validate_geometry(geometry, document.limits)
    clips = _animations(document, ids, node_meshes, geometry, parents, scale)
    nodes = document.json['nodes']
    motion = list(_bind_motion(clips, ids, nodes, parents, world, scale)) if binds else []
    for shapes, joints, positions, matrices, skin, triangles, deltas in binds:
        amplification = [[factors[j] for _, factors, _ in motion] for j in joints]
        require(_consistent_bind_shapes(shapes, [world[j] for j in joints], positions,
                                        matrices, skin, triangles, deltas, amplification, document.limits['memory_bytes'])
                and (np.all(shapes == shapes[0]) or all(
                    _animated_winding(triangles, positions, deltas, skin, shapes, joints,
                                      nodes, parents, world, tracks, local_motion, document.limits['memory_bytes'])
                    for tracks, _, local_motion in motion)),
                'RIG_BIND_SHAPE',
                'Inconsistent source bind shapes need explicit Blender repair; original bytes are preserved.')
    if weights:
        from rig_skinning import validate_skin
        for mesh in geometry.meshes:validate_skin(weights[mesh.id], mesh, skeleton, document.limits)
    if evened:
        _repair_animation_clips(clips, skeleton, ids, parents, document.json['nodes'], world, scale,
                                animation_repair_nodes)
        document.warnings.append('Bone scales whose axes differed only by rounding were evened out.')
    report = analyze_geometry(geometry, document.limits)
    report.update(import_format=Path(path).suffix.lower(), scale_conversion=scale,
                  preserved_existing_rig=skeleton is not None, preserved_animation_clips=len(clips),
                  source_sha256=document.source_sha256, warnings=document.warnings)
    report['fixture'] = any(bool(extras_object(document.json['asset'], key).get('fixture'))
                            for key in ('hatchSource', 'hatchRig'))
    if _animation_targets is not None:
        _animation_targets.update(bones=ids, meshes=node_meshes)
    return ImportedModel(geometry, document.dependencies, skeleton, weights, clips, report)


def load_character_model(path: str | Path, *, scale=1., limits=None, blender=None,
                         source_reader=None, _animation_targets=None) -> ImportedModel:
    """Load a model, optionally exposing the glTF target ID maps to the verifier."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'RIG_SOURCE', 'Choose a regular model file.')
    suffix = path.suffix.lower()
    if suffix == '.obj':
        from rig_obj import import_obj
        return import_obj(path, scale=scale, limits=limits, source_reader=source_reader)
    if suffix == '.blend':
        require(source_reader is None, 'RIG_SOURCE_READER', 'Controlled source readers support GLB, glTF and OBJ only.')
        from rig_blender import import_blend
        return import_blend(path, scale=scale, limits=limits, executable=blender)
    require(suffix in ('.gltf', '.glb'), 'RIG_FORMAT', 'Supported model inputs are GLB, glTF, OBJ and Blender.')
    try:
        return _gltf_model(path, scale=scale, limits=limits, source_reader=source_reader,
                           _animation_targets=_animation_targets)
    except RigError:
        raise
    except (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise RigError('RIG_GLTF_DECODE', 'Malformed glTF data: ' + type(exc).__name__) from None
