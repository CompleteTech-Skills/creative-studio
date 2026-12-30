"""Convert supported top-level SVG layers to pending observed components.

The flattened raster is the source of truth; separate renders propose only
pixel ownership. Pivots and layer names are suggestions requiring review.
"""
import hashlib
import re
import tempfile
from dataclasses import replace
from pathlib import Path

from asset_contracts import sha
from character_decomposition import NoVisiblePixelsError, create_decomposition
from decomposition_masks import MAX_COMPONENTS, MAX_MASK_PIXELS, MAX_TOTAL_RUNS, binary, mask_to_runs
from decomposition_spec import TEXT, check_slug
from vector_svg import _apply, _has_clip, _viewport, load_svg, rasterize


def _identifier(layer_id, used):
    slug = re.sub(r'[^a-z0-9]+', '-', layer_id.lower()).strip('-')[:75] or 'layer'
    try:
        check_slug(slug)
    except ValueError:
        slug = ('layer-' + slug)[:75]
    candidate = slug
    if candidate in used:
        hashed = slug + '-' + hashlib.sha256(layer_id.encode('utf-8')).hexdigest()[:16]
        candidate = hashed
        counter = 0
        while candidate in used:
            counter += 1
            suffix = f'-{counter}'
            candidate = hashed[:96 - len(suffix)] + suffix
    used.add(candidate)
    return candidate


def _component_name(layer, slug):
    for candidate in (layer.label, layer.svg_id, layer.id, slug):
        if candidate and candidate.strip() and len(candidate) <= TEXT['maxLength']:
            return candidate


def convert_svg(source, run_dir, *, width=None, height=None, dpi=None,
                name=None, character_id=None, origin='User supplied SVG'):
    """Create a new faithful decomposition from visible top-level SVG layers.

    SVG provenance is recorded in extensions; the archived raster remains the
    source against which the decomposition's existing validation operates.
    """
    document = load_svg(source)
    layers = [layer for layer in document.layers if layer.visible]
    # Ownership renders must round coverage at the same stage as the composite.
    shared_scanlines = _has_clip(layer.node for layer in layers if layer.node)
    options = dict(width=width, height=height, dpi=dpi, _shared_scanlines=shared_scanlines)
    flattened = rasterize(document, **options)  # Reject unsupported visible features.
    if not layers:
        raise ValueError('SVG has no visible layers')
    if len(layers) > MAX_COMPONENTS or len(layers) * flattened.width * flattened.height > MAX_MASK_PIXELS:
        raise ValueError('SVG layers exceed decomposition mask working-set bounds')
    _, viewport = _viewport(document, width, height, dpi)
    ownership_document = replace(document, opacity=1, _exact_opacity=None)
    components, used, used_runs = [], set(), 0
    for index, layer in enumerate(layers):
        rendered = rasterize(ownership_document, layer.id, **options)
        mask = binary(rendered.getchannel('A'))
        bounds = mask.getbbox()
        if bounds is None:
            raise ValueError(f'SVG visible layer {index + 1} has no rendered pixels')
        pivot = None
        if layer.node and layer.node.transform_origin is not None:
            point = _apply(viewport, _apply(layer.node.matrix, layer.node.transform_origin))
            if 0 <= point[0] <= flattened.width and 0 <= point[1] <= flattened.height:
                pivot = list(point)
        if pivot is None:
            pivot = [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2]
        runs = mask_to_runs(mask, MAX_TOTAL_RUNS - used_runs)
        used_runs += len(runs)
        slug = _identifier(layer.id, used)
        components.append({'id': slug, 'name': _component_name(layer, slug),
                           'category': 'svg/layer', 'z_index': index, 'pivot': pivot,
                           'mask': {'runs': runs}, 'confidence': 0.5,
                           'notes': ['SVG layer identity and pivot are proposals requiring review.']})
    with tempfile.TemporaryDirectory(prefix='svg-decomposition-') as temp:
        raster = Path(temp) / 'flattened.png'
        flattened.save(raster, format='PNG')
        annotation = {'schema_version': 1, 'source_sha256': sha(raster),
                      'author': 'SVG layer conversion',
                      'note': 'Layer masks and pivots are proposals; flattened SVG pixels remain authoritative.',
                      'components': components,
                      'extensions': {'vector_svg': {'sha256': document.sha256}}}
        try:
            return create_decomposition(raster, run_dir, annotations=annotation, background='alpha',
                                        name=name, character_id=character_id, origin=origin)
        except NoVisiblePixelsError as exc:
            raise ValueError(f'SVG visible layer {exc.z_index + 1} has no visible pixels') from None
