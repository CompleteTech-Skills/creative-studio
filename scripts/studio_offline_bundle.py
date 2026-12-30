"""Build an exclusive, deterministic single-file offline rig review page."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import struct
import tempfile


MAX_GLB_BYTES = 64 * 1024 * 1024
MAX_REVIEW_BYTES = 8 * 1024 * 1024
MAX_MODULE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_MODULE_BYTES = 32 * 1024 * 1024
_ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'rig-viewer'
_IMPORT = re.compile(r'(?:(?:import|export)\b[^;]*?\bfrom\s*|import\s*)["\']([^"\']+)["\']')
_UNRESOLVED_RELATIVE_IMPORT = re.compile(
    r'\b(?:from\s*|import\s*)["\'](?:\./|\.\./)[^"\']+["\']'
)


def _safe_json(value: object) -> str:
    """JSON for an inline script string/object; escape HTML script delimiters."""
    return (json.dumps(value, ensure_ascii=True, separators=(',', ':'))
            .replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
            .replace('\u2028', '\\u2028').replace('\u2029', '\\u2029'))


def _glb(data: bytes) -> dict:
    if len(data) < 20 or data[:4] != b'glTF':
        raise ValueError('character.glb is not a valid GLB container.')
    version, length, chunk_length, chunk_type = struct.unpack_from('<IIII', data, 4)
    if version != 2 or length != len(data) or chunk_type != 0x4E4F534A or 20 + chunk_length > len(data):
        raise ValueError('character.glb has an invalid GLB header or JSON chunk.')
    try:
        document = json.loads(data[20:20 + chunk_length].decode('utf-8').rstrip(' \t\r\n\0'))
    except (UnicodeError, ValueError) as error:
        raise ValueError('character.glb has invalid JSON.') from error
    if not isinstance(document, dict):
        raise ValueError('character.glb has an invalid JSON document.')
    for section in ('buffers', 'images'):
        for resource in document.get(section, []):
            uri = resource.get('uri') if isinstance(resource, dict) else None
            if uri is not None and (not isinstance(uri, str) or not uri.startswith('data:')):
                raise ValueError('GLB external resource references are not allowed.')
    return document


def _module_graph(entry: Path) -> tuple[list[tuple[str, str, list[tuple[str, str]]]], int]:
    root = _ASSETS.resolve()
    sources: dict[Path, str] = {}
    edges: dict[Path, list[tuple[str, Path]]] = {}
    order: list[Path] = []
    active: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if not path.is_relative_to(root):
            raise ValueError('Viewer module import escapes the trusted asset directory.')
        if path in sources:
            return
        if path in active:
            raise ValueError('Cyclic viewer module imports are not supported.')
        if not path.is_file() or path.suffix != '.js':
            raise ValueError('Viewer module is missing or not JavaScript.')
        raw = path.read_bytes()
        if len(raw) > MAX_MODULE_BYTES:
            raise ValueError('Viewer module exceeds the size limit.')
        source = raw.decode('utf-8')
        sources[path] = source
        active.add(path)
        links: list[tuple[str, Path]] = []
        for spec in _IMPORT.findall(source):
            if spec == 'three':
                target = root / 'vendor/build/three.module.min.js'
            elif spec.startswith('three/addons/'):
                target = root / 'vendor/examples/jsm' / spec.removeprefix('three/addons/')
            elif spec.startswith(('./', '../')):
                target = path.parent / spec
            else:
                raise ValueError(f'Unsupported or external viewer module import: {spec}')
            target = target.resolve()
            if not target.is_relative_to(root):
                raise ValueError('Viewer module import escapes the trusted asset directory.')
            links.append((spec, target))
            visit(target)
        active.remove(path)
        edges[path] = links
        order.append(path)

    visit(entry)
    total = sum(len(sources[path].encode('utf-8')) for path in order)
    if total > MAX_TOTAL_MODULE_BYTES:
        raise ValueError('Viewer module graph exceeds the total size limit.')
    index = {path: i for i, path in enumerate(order)}
    result = [(path.relative_to(root).as_posix(), sources[path],
               [(spec, str(index[target])) for spec, target in edges[path]]) for path in order]
    return result, total


def bundle_review_ui(viewer_dir: str | os.PathLike[str], destination: str | os.PathLike[str]) -> Path:
    """Bundle a `create_review_ui` directory into one exclusively published HTML file."""
    viewer = Path(viewer_dir)
    target = Path(destination)
    if not viewer.is_dir():
        raise FileNotFoundError('Viewer directory is missing.')
    for name in ('character.glb', 'review.json', 'viewer.js', 'viewer.css', 'index.html'):
        if not (viewer / name).is_file():
            raise FileNotFoundError(f'Required viewer input is missing: {name}')
    if (viewer / 'viewer.js').read_bytes() != (_ASSETS / 'viewer.js').read_bytes():
        raise ValueError('Viewer JavaScript does not match the trusted checkout.')
    if (viewer / 'viewer.css').read_bytes() != (_ASSETS / 'viewer.css').read_bytes():
        raise ValueError('Viewer styles do not match the trusted checkout.')
    if (viewer / 'index.html').read_bytes() != (_ASSETS / 'index.html').read_bytes():
        raise ValueError('Viewer HTML does not match the trusted checkout.')
    glb = (viewer / 'character.glb').read_bytes()
    if len(glb) > MAX_GLB_BYTES:
        raise ValueError('character.glb exceeds the size limit.')
    gltf = _glb(glb)
    review_bytes = (viewer / 'review.json').read_bytes()
    if len(review_bytes) > MAX_REVIEW_BYTES:
        raise ValueError('review.json exceeds the size limit.')
    try:
        review = json.loads(review_bytes)
    except (UnicodeError, ValueError) as error:
        raise ValueError('review.json is invalid JSON.') from error
    if not isinstance(review, dict) or review.get('schema_version') != 1 or not isinstance(review.get('rig'), dict):
        raise ValueError('review.json does not match the supported review contract.')
    rig_review = review['rig'].get('review')
    if not isinstance(rig_review, dict) or not isinstance(rig_review.get('status'), str):
        raise ValueError('review.json has no review status.')
    asset = gltf.get('asset')
    asset_extras = asset.get('extras') if isinstance(asset, dict) else None
    gltf_rig = asset_extras.get('hatchRig') if isinstance(asset_extras, dict) else None
    if (not isinstance(gltf_rig, dict) or gltf_rig.get('sha256') != review.get('rig_sha256')
            or gltf_rig.get('id') != review['rig'].get('id')
            or gltf_rig.get('review_status') != rig_review.get('status')):
        raise ValueError('character.glb and review.json do not describe the same rig revision.')
    modules, _ = _module_graph(_ASSETS / 'viewer.js')
    css = (_ASSETS / 'viewer.css').read_text(encoding='utf-8')
    if re.search(r'url\(\s*["\']?(?:https?:|file:|//)', css, re.I):
        raise ValueError('External CSS resources are not allowed.')
    source = next(text for name, text, _ in modules if name == 'viewer.js')
    old = "const response=await fetch('review.json');if(!response.ok)throw new Error('review.json is missing; serve this folder over local HTTP.');config=await response.json();const gltf=await loader.loadAsync('character.glb');"
    new = "config=window.__hatchReview;const gltf=await loader.parseAsync(window.__hatchGLB,'');"
    if source.count(old) != 1:
        raise ValueError('Trusted viewer startup sequence changed; refusing an unsafe bundle.')
    modules = [(name, text.replace(old, new), links) if name == 'viewer.js' else (name, text, links)
               for name, text, links in modules]
    module_payload = []
    for name, text, links in modules:
        rewritten = text
        for spec, dep_index in links:
            quoted = re.compile(r'(["\'])' + re.escape(spec) + r'\1')
            rewritten = quoted.sub(lambda match: match.group(1) + f'__HATCH_DEP_{dep_index}__' + match.group(1), rewritten)
        if _UNRESOLVED_RELATIVE_IMPORT.search(rewritten):
            raise ValueError(f'Viewer module has an unresolved relative import: {name}')
        module_payload.append({'name': name, 'source': rewritten})
    vendor_license = (_ASSETS / 'vendor/LICENSE').read_text(encoding='utf-8')
    glb64 = base64.b64encode(glb).decode('ascii')
    html = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Hatch · 3D Rig Review</title><style>' + css + '</style></head>'
            '<body>' + (_ASSETS / 'index.html').read_text(encoding='utf-8').split('<body>', 1)[1].split('</body>', 1)[0]
            .replace('<link rel="stylesheet" href="viewer.css">', '')
            .replace('<script type="importmap">{"imports":{"three":"./vendor/build/three.module.min.js"}}</script>', '')
            .replace('<script type="module" src="viewer.js"></script>', '') +
            '<script>/* Three.js MIT License notice: ' + vendor_license.replace('*/', '* /') + ' */\n'
            'window.__hatchReview=' + _safe_json(review) + ';\n'
            'window.__hatchGLB=Uint8Array.from(atob(' + _safe_json(glb64) + '),c=>c.charCodeAt(0)).buffer;\n'
            'const hatchModules=' + _safe_json(module_payload) + ';const hatchUrls=[];\n'
            'for(let i=0;i<hatchModules.length;i++){let s=hatchModules[i].source;'
            's=s.replace(/(["\'])__HATCH_DEP_(\\d+)__\\1/g,(_,q,n)=>JSON.stringify(hatchUrls[Number(n)]));'
            'hatchUrls.push(URL.createObjectURL(new Blob([s],{type:"text/javascript"})));}\n'
            'import(hatchUrls[' + str(len(modules) - 1) + ']).catch(e=>{document.getElementById("errors").textContent=String(e);console.error(e)});'
            '</script></body></html>')
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.hatch-bundle-', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(html.encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)
    except FileExistsError as error:
        raise FileExistsError(f'Destination already exists: {target}') from error
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
    return target
