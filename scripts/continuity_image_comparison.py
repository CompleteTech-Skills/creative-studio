"""Source-bound continuity owner for measured local image comparison."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import io
import platform
from pathlib import Path
import tempfile
import threading

from continuity_capabilities import CapabilityRefusal, OwnerAdapter, owner_reference_check
from continuity_contracts import VERSION, canonical_bytes, portable_path, _read_regular_bytes, verify_references
from continuity_capability_owners import _write_new

MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_PIXELS_PER_IMAGE = 4_000_000
# Conservative allowance for the simultaneously live RGBA, delta, local-window,
# and summed-area arrays used by the existing float64 comparator.
DECODED_BYTES_PER_PIXEL = 512


class VisualComparisonOwner(OwnerAdapter):
    """Compare two pinned image masters using visual_regression.compare_images."""
    def __init__(self, root, reference_path, candidate_path, evidence_folder, *, threshold=0, expiry_seconds=300):
        if type(expiry_seconds) is not int or not 1 <= expiry_seconds <= 3600:
            raise ValueError('CONTINUITY_CAPABILITY_EXPIRY: use 1..3600 seconds')
        self._root = Path(root).resolve(strict=True)
        self.folder = portable_path(evidence_folder)
        self._threshold = self._check_threshold(threshold)
        self._sources = (self._bind(reference_path, 'reference-image'), self._bind(candidate_path, 'candidate-image'))
        if self._sources[0]['path'] == self._sources[1]['path']:
            raise ValueError('CONTINUITY_CAPABILITY_SOURCE: image roles must bind distinct paths')
        self._lock = threading.Lock()
        self._resources = {'memory_bytes': 512*1024*1024, 'disk_bytes': 8*1024*1024}
        with self.reserve(None): result = self._execute()
        import numpy as np
        import PIL
        self._snap = dict(schema_version=VERSION, kind='continuity-capability-snapshot',
            capability_id='visual-comparison', implementation_id='measured-image-comparison',
            owner='hatch-visual-comparison', backend='Pillow-NumPy-visual_regression',
            backend_version=PIL.__version__, contract_version=VERSION,
            input_types=['reference-image', 'candidate-image'], output_types=['visual-metrics'],
            operations=['visual-comparison'], status='available', discovered=True,
            tested_operations=['visual-comparison'], evidence=result['evidence'],
            limits=dict(memory_bytes=512*1024*1024, disk_bytes=8*1024*1024,
                        cpu_seconds=60, gpu_bytes=0, concurrency=1), offline=True,
            asset_rights_required=True,
            expires_at=(datetime.now(timezone.utc)+timedelta(seconds=expiry_seconds)).strftime('%Y-%m-%dT%H:%M:%SZ'),
            limitations=['Computed image metrics do not grant visual approval.'])

    @staticmethod
    def _check_threshold(value):
        import math, numbers
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or not 0 <= value <= 255:
            raise ValueError('threshold must be a finite number from 0 to 255')
        return float(value)

    def _bind(self, path, role):
        source = self._root
        for part in portable_path(path).split('/'):
            source /= part
            if source.is_symlink(): raise ValueError('CONTINUITY_PATH: image master symlink is forbidden')
        payload = _read_regular_bytes(source, limit=MAX_SOURCE_BYTES)
        return dict(id=role + '-' + hashlib.sha256(payload).hexdigest()[:24], version=VERSION,
                    path=source.relative_to(self._root).as_posix(), sha256=hashlib.sha256(payload).hexdigest(), kind=role)

    @property
    def root(self): return self._root

    @property
    def bound(self): return {'reference': dict(self._sources[0]), 'candidate': dict(self._sources[1])}

    @property
    def sources(self): return [dict(item) for item in self._sources]

    def snapshot(self): return deepcopy(self._snap)

    @contextmanager
    def reserve(self, check):
        if not self._lock.acquire(blocking=False):
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_OWNERSHIP', 'ownership', 'Image comparison already active')
        try:
            if check is not None and any(source not in check['inputs'] for source in self._sources):
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE', 'canonical-reference',
                                        'Request must bind exact reference and candidate bytes')
            self._resources = check['resources'] if check is not None else {'memory_bytes': 512*1024*1024, 'disk_bytes': 8*1024*1024}
            with owner_reference_check(): verify_references(self.root, dict(sources=self.sources))
            yield
            with owner_reference_check(): verify_references(self.root, dict(sources=self.sources))
        finally: self._lock.release()

    def execute(self, check): return self._execute()

    def _execute(self):
        from PIL import Image
        import numpy as np
        from visual_regression import compare_images
        blobs, dims = [], []
        for source in self._sources:
            with owner_reference_check():
                payload = _read_regular_bytes(self.root/source['path'], limit=MAX_SOURCE_BYTES,
                                              expected_sha256=source['sha256'])
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    width, height = image.size
                    if width < 1 or height < 1 or width*height > MAX_PIXELS_PER_IMAGE:
                        raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT', 'resource-memory_bytes', 'Image dimensions exceed comparison budget')
                    dims.append((width, height))
            except CapabilityRefusal: raise
            except Exception as exc:
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_EXECUTION', 'execution', 'Image master could not be decoded') from exc
            blobs.append(payload)
        if dims[0] != dims[1]:
            measurements = self._measurements(dims, None, comparison_status='rejected-dimension-mismatch')
            evidence = self._write_evidence(measurements)
            return dict(outcome='failed', evidence=[evidence], measurements=measurements,
                        verified_fields=[], limitations=['Images must have equal dimensions.'])
        required = sum(map(len, blobs)) + dims[0][0]*dims[0][1]*DECODED_BYTES_PER_PIXEL
        if required > self._resources['memory_bytes']:
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT', 'resource-memory_bytes', 'Image snapshots exceed comparison memory reservation')
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for index, payload in enumerate(blobs):
                path = Path(temp)/(str(index)+'.img'); path.write_bytes(payload); paths.append(path)
            metrics = compare_images(paths[0], paths[1], threshold=self._threshold)
        measurements = self._measurements(dims, metrics)
        evidence = self._write_evidence(measurements)
        return dict(outcome='needs_visual_review', evidence=[evidence], measurements=measurements,
                    verified_fields=['visual-metrics'], limitations=['Visual approval remains pending reviewer decision.'])

    def _measurements(self, dims, metrics, comparison_status='measured'):
        import numpy as np
        import PIL
        return dict(software=dict(python=platform.python_version(), Pillow=PIL.__version__, numpy=np.__version__,
                                  visual_regression='repository'),
            source_identities=[dict(role=s['kind'], path=s['path'], sha256=s['sha256']) for s in self._sources],
            threshold=self._threshold, dimensions=[dict(width=w, height=h) for w, h in dims],
            comparison_status=comparison_status, metrics=metrics, visual_approval=False)

    def _write_evidence(self, measurements):
        payload = canonical_bytes(dict(schema_version=VERSION, kind='continuity-visual-comparison-evidence', measurements=measurements))
        if len(payload) > self._resources['disk_bytes']:
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT', 'resource-disk_bytes', 'Evidence exceeds disk reservation')
        return _write_new(self.root, self.folder, payload)
