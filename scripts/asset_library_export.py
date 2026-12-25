"""Export one stored asset version as a checked GLB or glTF folder.

The exported model holds the same glTF document and buffer bytes as the GLB in
the library. Before the folder is published, the library's own importer reads
it back into a throwaway library, with the independent Khronos check.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import errno
import hashlib
import os
from pathlib import Path
import tempfile

from asset_library import AssetLibrary
from asset_library_contracts import MAX_VERSION_BYTES, canonical_bytes, validate
from asset_library_import import ImportPipeline
from atomic_publish import _rename_no_replace
from rig_errors import RigError, decode_json, object_hash
from rig_gltf import read_gltf

VERSION = '1.0.0'
FORMATS = ('glb', 'gltf')
RUNTIME = 'normalized.glb'  # where ImportPipeline stores the runtime model
CAPABILITIES = ('geometry', 'materials', 'textures', 'skins', 'animation', 'morphs')
MAX_CLOSURE = 256
MAX_EXPORT_BYTES = MAX_VERSION_BYTES
MAX_BATCH = 8


def _fail(code, message, **details):
    raise RigError('LIBRARY_EXPORT_' + code, message, stage='asset-export', **details)


@contextmanager
def _private_errors():
    """Keep codes and sizes, but no local path, in what a failure reports."""
    try:
        yield
    except RigError as exc:
        code = exc.report['code']
        if code.startswith('LIBRARY_EXPORT_'):
            raise
        numbers = {key: exc.report[key] for key in ('expected', 'observed') if type(exc.report[key]) is int}
        raise RigError(code, f'Cannot export this asset ({code}). Nothing was published.', stage='asset-export',
                       retryable=exc.report['retryable'], **numbers) from None
    except MemoryError:
        raise RigError('RIG_LIMIT_MEMORY', 'Not enough memory to export this asset. Nothing was published.',
                       stage='asset-export') from None
    except OSError as exc:
        reason = errno.errorcode.get(exc.errno, type(exc).__name__)
        raise RigError('LIBRARY_EXPORT_IO', f'Cannot read or write a file of this export ({reason}).',
                       stage='asset-export') from None
    except (TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError, RecursionError):
        raise RigError('LIBRARY_EXPORT_FORMAT', 'The stored model is not a well-formed GLB. Nothing was published.',
                       stage='asset-export') from None


def _new_destination(destination, library):
    """Follow links in the existing parent folder, never in the new name."""
    try:
        destination = Path(destination).absolute()
        name = destination.name
        parent = Path(os.path.realpath(destination.parent, strict=True))
        if name in ('', '..') or not parent.is_dir():
            raise ValueError
        destination = parent / name
        try:
            os.lstat(destination)
            taken = True
        except FileNotFoundError:
            taken = False
        inside = parent.is_relative_to(os.path.realpath(library.root))
    except (OSError, TypeError, ValueError):
        raise RigError('LIBRARY_EXPORT_DESTINATION', 'The destination needs a valid name in an existing folder.',
                       stage='asset-export') from None
    if taken:
        _fail('DESTINATION', 'The destination already exists. Choose a new name; nothing was changed.')
    if inside:
        _fail('DESTINATION', 'Choose a destination outside the library folder.')
    return destination


def _closure(library, reference):
    """List every version that this one names, each once, itself first."""
    pending, seen = [reference], {}
    while pending:
        current = pending.pop(0)
        validate(current, 'AssetRef')
        key = (current['id'], current['version'], current['sha256'])
        if key in seen:
            continue
        if len(seen) >= MAX_CLOSURE:
            _fail('LIMIT', f'This asset depends on more than {MAX_CLOSURE} versions.', expected=MAX_CLOSURE)
        # _read verifies the stored bytes of each version when it reads the license evidence.
        manifest = library.inspect(current, verify_payloads=False)
        seen[key] = (deepcopy(current), manifest)
        pending += [item['target'] for item in manifest['dependencies']]
        pending += manifest['provenance']['parents'] + manifest['metadata']['style_refs']
    return list(seen.values())


def _capabilities(document):
    present = {name for key, name in (('meshes', 'geometry'), ('materials', 'materials'), ('images', 'textures'),
                                      ('skins', 'skins'), ('animations', 'animation')) if document.get(key)}
    if any(primitive.get('targets') for mesh in document.get('meshes', []) for primitive in mesh['primitives']):
        present.add('morphs')
    return [name for name in CAPABILITIES if name in present]


def _data(document):
    """Hash all glTF data except where the buffer bytes are kept."""
    value = {**document.json, 'buffers': [{key: item for key, item in buffer.items() if key != 'uri'}
                                          for buffer in document.json.get('buffers', [])]}
    return dict(document_sha256=object_hash(value),
                buffer_sha256=[hashlib.sha256(data).hexdigest() for data in document.buffers])


def _record(path, payload):
    return dict(path=path, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _check_files(folder, inventory):
    """Read the staged folder once more: exactly these files, exactly these bytes."""
    found = sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*') if not path.is_dir())
    if (found != sorted(record['path'] for record in inventory)
            or any(_record(record['path'], (folder / record['path']).read_bytes()) != record for record in inventory)):
        _fail('CHANGED', 'The export changed while it was being checked. Nothing was published.')


def _publish(folder, destination):
    try:
        _rename_no_replace(folder, destination)
    except OSError:
        if not os.path.lexists(destination):
            raise
        raise RigError('LIBRARY_EXPORT_DESTINATION', 'The destination was created in the meantime and was left alone.',
                       stage='asset-export') from None


class ExportPipeline:
    """Export exact asset versions from an existing library."""

    def __init__(self, library: AssetLibrary, *, limits=None, cancelled=None):
        if not isinstance(library, AssetLibrary):
            _fail('REQUEST', 'An open AssetLibrary is required.')
        if cancelled is not None and not callable(cancelled):
            _fail('REQUEST', 'Cancellation must be a callable.')
        self.library = library
        self.limits = ImportPipeline(library, limits=limits).limits
        self.cancelled = cancelled

    def capabilities(self):
        return dict(version=VERSION, formats=list(FORMATS), capabilities=list(CAPABILITIES),
                    batch_maximum=MAX_BATCH, production_approval=False)

    def _check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            _fail('CANCELLED', 'Cancelled. Nothing was published.')

    def export(self, reference, destination, *, format='glb', runtime_path=RUNTIME, required_capabilities=()):
        """Publish one new folder with the model, its license evidence and a receipt."""
        if format not in FORMATS:
            _fail('FORMAT', 'Export supports glb and gltf.')
        if (not isinstance(required_capabilities, (list, tuple))
                or any(name not in CAPABILITIES for name in required_capabilities)):
            _fail('REQUEST', 'Required capabilities must be a list of: ' + ', '.join(CAPABILITIES) + '.')
        self._check_cancelled()
        destination = _new_destination(destination, self.library)
        with _private_errors():
            closure = _closure(self.library, reference)
            manifest = closure[0][1]
            runtime, licenses = self._read(closure, runtime_path)
            with tempfile.TemporaryDirectory(prefix='.asset-export-', dir=destination.parent,
                                             ignore_cleanup_errors=True) as temporary:
                stage = Path(temporary)
                _write(stage / 'source.glb', runtime)
                source = read_gltf(stage / 'source.glb', self.limits)
                if any('uri' in item for key in ('buffers', 'images') for item in source.json.get(key, [])):
                    _fail('FORMAT', 'The stored GLB needs files outside itself, so it cannot be exported.')
                capabilities = _capabilities(source.json)
                missing = [name for name in required_capabilities if name not in capabilities]
                if missing:
                    _fail('CAPABILITY', 'The stored model has no ' + ', '.join(missing) + '.')
                folder = stage / 'export'
                folder.mkdir(mode=0o700)
                entry, model = self._model(format, runtime, source)
                for path, payload in {**model, **licenses}.items():
                    _write(folder / path, payload)
                data = _data(source)
                if _data(read_gltf(folder / entry, self.limits)) != data:
                    _fail('LOSS', 'The exported file does not hold the same data as the stored model.')
                self._check_cancelled()
                checks = self._import_again(folder / entry, manifest, model)
                receipt = dict(
                    schema_version=1, kind='asset-library-export', tool_version=VERSION,
                    reference=closure[0][0], format=format, entry=entry,
                    runtime=_record(runtime_path, runtime),
                    inventory=[_record(path, payload) for path, payload in {**model, **licenses}.items()],
                    capabilities=capabilities, checks=dict(same_data=data, **checks),
                    identity=manifest['identity'], metadata=manifest['metadata'],
                    compatibility=manifest['compatibility'], provenance=manifest['provenance'],
                    publication=manifest['publication'],
                    closure=[self._credit(*version) for version in closure],
                    production_approved=False)
                receipt['receipt_sha256'] = object_hash(receipt)
                encoded = canonical_bytes(receipt)
                _write(folder / 'export.json', encoded)
                _check_files(folder, [*receipt['inventory'], _record('export.json', encoded)])
                self._check_cancelled()
                _publish(folder, destination)
                return receipt

    def _read(self, closure, runtime_path):
        """Read the model and the license evidence, and so verify every version in the closure."""
        reference, manifest = closure[0]
        record = next((item for item in manifest['files'] if item['path'] == runtime_path), None)
        if record is None:
            choices = [item['path'] for item in manifest['files'] if item['format'] == 'glb']
            _fail('RUNTIME', 'This version has no such runtime file. Its GLB files: ' + (', '.join(choices) or 'none') + '.')
        wanted = {f'licenses/{item["id"]}-{item["version"]}/{evidence["path"]}': (item, evidence)
                  for item, version in closure for evidence in version['provenance']['license_evidence']}
        total = record['bytes'] + sum(evidence['bytes'] for _, evidence in wanted.values())
        if total > MAX_EXPORT_BYTES:
            _fail('LIMIT', f'The model and its license files are {total} bytes; an export holds at most {MAX_EXPORT_BYTES}.',
                  expected=MAX_EXPORT_BYTES, observed=int(total))
        return (self.library.read_own_file(reference, runtime_path),
                {path: self.library.read_own_file(item, evidence['path']) for path, (item, evidence) in wanted.items()})

    @staticmethod
    def _model(format, runtime, source):
        if format == 'glb':
            return 'asset.glb', {'asset.glb': runtime}
        document, files = dict(source.json), {}
        if source.buffers:
            document['buffers'] = [{**document['buffers'][0], 'uri': 'asset.bin'}]
            files['asset.bin'] = source.buffers[0]
        return 'asset.gltf', {'asset.gltf': canonical_bytes(document), **files}

    @staticmethod
    def _credit(reference, manifest):
        return dict(reference=reference, name=manifest['identity']['name'],
                    attribution=manifest['identity']['attribution'], author=manifest['metadata']['author'],
                    license=manifest['metadata']['license'],
                    license_files=[f'licenses/{reference["id"]}-{reference["version"]}/{item["path"]}'
                                   for item in manifest['provenance']['license_evidence']])

    def _import_again(self, entry, manifest, model):
        """Import the staged files into a throwaway library, as a user would."""
        with tempfile.TemporaryDirectory(prefix='asset-export-check-', ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            note = root / 'license.txt'
            note.write_text('Check of an export. The license evidence is in the export itself.\n', encoding='utf-8')
            library = AssetLibrary(root / 'library', create=True)
            reference = ImportPipeline(library, limits=self.limits).import_asset(
                entry, identity=manifest['identity'], version=manifest['version'],
                metadata={**manifest['metadata'], 'style_refs': []}, license_file=note)
            report = decode_json(library.read_own_file(reference, 'import-report.json'))
            khronos = decode_json(library.read_own_file(reference, 'source-khronos.json'))
        # The importer keeps the main file under a fixed name.
        expected = {('model' + entry.suffix if path == entry.name else path): _record(path, payload)['sha256']
                    for path, payload in model.items()}
        if {item['path']: item['sha256'] for item in report['source_files']} != expected:
            _fail('CHANGED', 'The export changed while it was being checked. Nothing was published.')
        return dict(khronos=dict(validator=khronos['validator'], errors=khronos['issues']['numErrors'],
                                 warnings=khronos['issues']['numWarnings']),
                    imported=report['native_observation'])

    def export_batch(self, requests):
        """Run one to eight exports in order. Finished ones stay when a later one fails."""
        if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_BATCH:
            _fail('REQUEST', f'A batch needs a list of one to {MAX_BATCH} requests.')
        allowed = {'reference', 'destination', 'format', 'runtime_path', 'required_capabilities'}
        for number, request in enumerate(requests, 1):
            if not isinstance(request, dict) or not {'reference', 'destination'} <= set(request) <= allowed:
                _fail('REQUEST', f'Request {number} needs reference and destination, and may add format, '
                      'runtime_path and required_capabilities.')
        receipts = []
        for request in requests:
            try:
                receipts.append(self.export(**request))
            except RigError as exc:
                exc.report['preserved'] = f'{len(receipts)} of {len(requests)} exports were published before this one.'
                raise
        return receipts
