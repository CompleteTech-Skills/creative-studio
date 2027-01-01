"""Opt-in continuity owner for self-contained GLB geometry inspection."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path
import threading
from types import MappingProxyType

from continuity_capabilities import CapabilityRefusal, OwnerAdapter, _peak_memory_bytes, owner_reference_check
from continuity_contracts import VERSION, canonical_bytes, portable_path, verify_references
from continuity_capability_owners import pointer, _write_new


class GLBOwner(OwnerAdapter):
    """Inspect one pinned, self-contained GLB using the native inspector."""

    IMPLEMENTATION = 'independent-geometry-parser'
    LIMITS = MappingProxyType(dict(source_bytes=8 * 1024**2, dependency_bytes=32 * 1024**2,
        vertices=100000, triangles=100000, bones=256, influences=4, morphs=32,
        clips=16, keyframes=100000, memory_bytes=256 * 1024**2))
    VERIFIED = ('geometry', 'skins', 'morphs')

    @property
    def bound(self):
        return dict(self._bound)

    @property
    def root(self):
        return self._root

    def __init__(self, root, glb_path, evidence_folder, *, expiry_seconds=300):
        if type(expiry_seconds) is not int or not 1 <= expiry_seconds <= 3600:
            raise ValueError('CONTINUITY_CAPABILITY_EXPIRY: use 1..3600 seconds')
        self._root = Path(root).resolve(strict=True)
        self.path = portable_path(glb_path)
        if Path(self.path).suffix.lower() != '.glb':
            raise ValueError('CONTINUITY_CAPABILITY_SOURCE: self-contained GLB required')
        self.folder = portable_path(evidence_folder)
        # The shared admission pointer schema treats `kind` as an identifier
        # and rejects MIME strings containing `/`. Use its accepted 3D source
        # reference kind while retaining the GLB media type in the receipt.
        self._bound = MappingProxyType(pointer(self.root, self.root / self.path, kind='hatch-3d-rig', limit=self.LIMITS['source_bytes']))
        self._disk_remaining = 4 * 1024 * 1024
        self._lock = threading.Lock()
        with self.reserve(None):
            result = self._inspect()
        self._probe_evidence = [self._emit(canonical_bytes(result))]
        self._snap = dict(schema_version=VERSION, kind='continuity-capability-snapshot',
            capability_id='geometry-inspection', implementation_id=self.IMPLEMENTATION,
            owner='hatch-rig', backend='native-rig-gltf-inspector',
            backend_version=self._backend_version(), contract_version=VERSION,
            input_types=['model-gltf-binary'], output_types=['native-inspection'],
            operations=['geometry-inspection'], status='available', discovered=True,
            tested_operations=['geometry-inspection'], evidence=self._probe_evidence,
            limits=dict(memory_bytes=self.LIMITS['memory_bytes'], disk_bytes=4 * 1024**2,
                cpu_seconds=60, gpu_bytes=0, concurrency=1), offline=True, asset_rights_required=True,
            expires_at=(datetime.now(timezone.utc)+timedelta(seconds=expiry_seconds)).strftime('%Y-%m-%dT%H:%M:%SZ'),
            limitations=['Self-contained GLB only; external buffers and images are refused.',
                         'Original node hierarchy and animation channels are not verified.',
                         'Material coverage can be partial; no visual approval is implied.'])

    def snapshot(self):
        return deepcopy(self._snap)

    @staticmethod
    def _backend_version():
        from rig_errors import VERSION as native_version
        return native_version

    @contextmanager
    def reserve(self, check):
        if not self._lock.acquire(blocking=False):
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_OWNERSHIP', 'ownership',
                                    'GLB inspection already active')
        reservation = min(self.LIMITS['memory_bytes'], check['resources']['memory_bytes']) if check else self.LIMITS['memory_bytes']
        try:
            peak = _peak_memory_bytes()
            if peak is None or reservation - peak - 32 * 1024**2 <= 0:
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT', 'resource-memory_bytes', 'No inspection memory remains in reservation')
            limits = dict(self.LIMITS, memory_bytes=min(self.LIMITS['memory_bytes'], reservation - peak - 32 * 1024**2))
            with owner_reference_check():
                verify_references(self.root, dict(source=self.bound))
            if check is not None and self.bound not in check['inputs']:
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE', 'canonical-reference', 'Request does not bind the probed GLB bytes')
            self._limits = limits
            self._disk_remaining = min(4 * 1024**2, check['resources']['disk_bytes']) if check else 4 * 1024**2
            yield
            with owner_reference_check():
                verify_references(self.root, dict(source=self.bound))
        finally:
            self._limits = None
            self._lock.release()

    def execute(self, check):
        result = self._inspect()
        evidence = self._emit(canonical_bytes(result))
        fields = list(self.VERIFIED)
        limitations = ['source-hierarchy', 'extensions-and-channels']
        if result['inspection'].get('material_coverage') == 'supported-profile':
            fields.append('materials')
        else:
            limitations.append('partial-material-coverage')
        return dict(outcome='executed', evidence=[evidence], measurements=result,
                    verified_fields=fields, limitations=limitations)

    def _inspect(self):
        from continuity_inspection import inspect_asset
        # The public capability reference keeps its MIME type. The canonical
        # inspector's legacy ref `kind` field is an identifier and accepts
        # `gltf`; path and digest still bind the exact same bytes.
        inspector_source = dict(self.bound, kind='gltf')
        try:
            result = inspect_asset(self.root, inspector_source, dependencies=(), limits=dict(self._limits))
        except ValueError as exc:
            if 'CLOSURE' in str(exc):
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE', 'canonical-reference',
                                        'GLB has external dependencies') from exc
            raise
        dependencies = result.get('inspection', {}).get('dependencies', [])
        if (len(dependencies) != 1 or dependencies[0].get('path') != self.bound['path']
                or dependencies[0].get('sha256') != self.bound['sha256']):
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE', 'canonical-reference',
                                    'GLB has external dependencies')
        return dict(source=self.bound, media_type='model/gltf-binary', inspection=result['inspection'], sha256=result['sha256'],
            backend=dict(id=self.IMPLEMENTATION, version=VERSION,
                         backend='native-rig-gltf-inspector',
                         backend_version=self._backend_version(), contract_version=VERSION,
                         parser_sources=result['inspection']['software']['source_sha256']))

    def _emit(self, payload):
        if len(payload) > self._disk_remaining:
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT', 'resource-disk_bytes', 'inspection evidence exceeds disk reservation')
        try:
            pointer = _write_new(self.root, self.folder, payload)
        except (OSError, ValueError) as exc:
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE', 'evidence', 'caller-owned evidence directory required') from exc
        self._disk_remaining -= len(payload)
        return pointer
