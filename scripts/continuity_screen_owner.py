"""Source-bound calibrated screen-direction check for one native animated rig."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone, timedelta
from pathlib import Path
import math

from continuity_capabilities import CapabilityRefusal, OwnerAdapter, native_input_check, owner_reference_check
from continuity_capability_owners import pointer, _write_new
from continuity_contracts import VERSION, canonical_bytes, portable_path, verify_references


class ScreenDirectionOwner(OwnerAdapter):
    """Measure one joint's projected displacement at two exact clip times.

    Camera matrices use Camera3D canonical right-handed Y-up coordinates, with
    local -Z viewing direction. Placement is a finite affine matrix mapping the
    evaluated joint origin into that calibrated world. A direction is only
    assigned when displacement is at least 1 pixel and the dominant axis exceeds
    the other by at least 1 pixel; diagonal or near-stationary motion is unresolved.
    No image or render is made.
    """
    capability = 'spatial-screen-checks'
    implementation = 'world-camera-math'

    def __init__(self, root, rig_path, evidence_folder, clip_path, joint_id, times, camera, placement,
                 *, expiry_seconds=300):
        import numpy as np
        from camera3d_math import _matrix
        if type(expiry_seconds) is not int or not 1 <= expiry_seconds <= 3600:
            raise ValueError('CONTINUITY_SCREEN_EXPIRY: use 1..3600 seconds')
        if (not isinstance(times, (list, tuple)) or len(times) != 2 or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in times) or times[0] == times[1]):
            raise ValueError('CONTINUITY_SCREEN_TIME: provide two distinct finite nonnegative times')
        calibration_missing = not isinstance(camera, dict) or set(camera) != {'world', 'projection', 'width', 'height'}
        if not calibration_missing and any(type(camera[k]) is not int or camera[k] < 1 for k in ('width', 'height')):
            raise ValueError('CONTINUITY_SCREEN_CALIBRATION: positive integer raster dimensions required')
        self._root = Path(root).resolve(strict=True)
        self._rig_path = portable_path(rig_path)
        self._clip_path = portable_path(clip_path)
        self.folder = portable_path(evidence_folder)
        self.joint_id = joint_id
        self.times = [float(x) for x in times]
        self.camera = deepcopy(camera)
        self.placement = np.asarray(placement, dtype=float)
        if self.placement.shape != (4, 4) or not np.isfinite(self.placement).all() or not np.allclose(self.placement[3], [0,0,0,1]):
            raise ValueError('CONTINUITY_SCREEN_PLACEMENT: finite affine 4x4 matrix required')
        self.camera_world = None if calibration_missing else _matrix(camera['world'], rigid=True).tolist()
        self.projection = None if calibration_missing else _matrix(camera['projection']).tolist()
        self.width = camera.get('width') if not calibration_missing else None
        self.height = camera.get('height') if not calibration_missing else None
        self._rig_pointer = pointer(self._root, self._root/self._rig_path, kind='hatch-3d-rig')
        self._clip_pointer = pointer(self._root, self._root/self._clip_path, kind='hatch-3d-animation')
        self.bound = [self._rig_pointer, self._clip_pointer]
        self._snap = dict(schema_version=VERSION, kind='continuity-capability-snapshot',
            capability_id=self.capability, implementation_id=self.implementation, owner='hatch-rig',
            backend='native-rig-animation-camera3d-math', backend_version='1.0.0', contract_version=VERSION,
            input_types=['hatch-3d-rig','hatch-3d-animation'], output_types=['screen-direction-measurement'],
            operations=[self.capability], status='unavailable' if calibration_missing else 'available',
            discovered=True, tested_operations=[] if calibration_missing else [self.capability],
            evidence=[], limits=dict(memory_bytes=512*1024*1024,disk_bytes=64*1024*1024,cpu_seconds=60,gpu_bytes=0,concurrency=1),
            offline=True, asset_rights_required=True,
            expires_at=(datetime.now(timezone.utc)+timedelta(seconds=expiry_seconds)).strftime('%Y-%m-%dT%H:%M:%SZ'),
            limitations=(['Host calibration is incomplete; supply camera world, projection, width, and height.']
                         if calibration_missing else ['Calibration and coordinate assumptions are supplied by the host.',
                                                      'No image analysis, rendering, or visual approval.']))
        if calibration_missing:
            return
        with self.reserve(None):
            result = self._execute()
        evidence = result['evidence']
        self._snap['evidence'] = evidence

    def snapshot(self): return deepcopy(self._snap)

    @contextmanager
    def reserve(self, check):
        from rig_errors import job_lock
        from rig_models import load_rig
        from continuity_capabilities import _peak_memory_bytes
        rig_root = (self._root/self._rig_path).parent
        with job_lock(rig_root), owner_reference_check():
            verify_references(self._root, dict(rig=self._rig_pointer, clip=self._clip_pointer))
            if check is not None and not all(p in check['inputs'] for p in self.bound):
                raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE','canonical-reference','Request does not bind the probed rig and clip bytes')
            reservation = min(512*1024*1024, check['resources']['memory_bytes']) if check else 512*1024*1024
            self._disk_remaining = check['resources']['disk_bytes'] if check else 64*1024*1024
            baseline = _peak_memory_bytes()
            if baseline is None: raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT','resource-memory_bytes','Process memory measurement unavailable')
            peak = _peak_memory_bytes()
            available = reservation - max(peak, baseline) - 32*1024*1024
            if available <= 0: raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT','resource-memory_bytes','No native load memory remains in reservation')
            with native_input_check():
                rig = load_rig(rig_root, limits=dict(memory_bytes=available,vertices=100000,triangles=100000), expected_manifest_sha256=self._rig_pointer['sha256'])
            clip_id = next((d['id'] for d in rig.manifest['animations']
                            if (rig_root / d['path']).resolve(strict=False) == (self._root / self._clip_path)), None)
            if clip_id is None or clip_id not in rig.clips: raise CapabilityRefusal('CONTINUITY_CAPABILITY_SOURCE','canonical-reference','Clip is not a saved animation in the bound rig')
            self._rig, self._clip = rig, rig.clips[clip_id]
            try:
                yield
                with owner_reference_check(): verify_references(self._root, dict(rig=self._rig_pointer, clip=self._clip_pointer))
            finally: self._rig = self._clip = None

    def execute(self, check): return self._execute()

    def _execute(self):
        import numpy as np
        from rig_animation import evaluate_animation
        from rig_skeleton import evaluate_fk
        from camera3d_math import project
        rig, clip = self._rig, self._clip
        bone_ids = {b['id'] for b in rig.skeleton['bones']}
        if self.joint_id not in bone_ids: raise ValueError('CONTINUITY_SCREEN_JOINT: joint missing from saved rig')
        if any(time > clip['duration'] for time in self.times):
            raise ValueError('CONTINUITY_SCREEN_TIME: sample time exceeds saved clip duration')
        samples = []
        for time in self.times:
            pose = evaluate_animation(rig, clip, time)['pose']
            world = evaluate_fk(rig.skeleton, pose)[self.joint_id]
            point = self.placement @ world @ np.array([0.,0.,0.,1.])
            try:
                result = project(point[:3], self.camera_world, self.projection, self.width, self.height)
                samples.append(dict(time=time, world_position=point[:3].tolist(), pixel=result['pixel'],
                                    depth_m=result['depth_m'], inside=result['inside'], projection_status='measured'))
            except ValueError:
                samples.append(dict(time=time, world_position=point[:3].tolist(), pixel=None,
                                    depth_m=None, inside=False, projection_status='unusable'))
        usable_projection = all(s['projection_status'] == 'measured' for s in samples)
        dx = samples[1]['pixel'][0]-samples[0]['pixel'][0] if usable_projection else None
        dy = samples[1]['pixel'][1]-samples[0]['pixel'][1] if usable_projection else None
        displacement = math.hypot(dx,dy) if usable_projection else None
        usable = all(s['inside'] and s['depth_m'] > 0 for s in samples)
        axis_tolerance_px = 1.0
        if usable and displacement is not None and displacement >= axis_tolerance_px:
            if abs(dx) - abs(dy) >= axis_tolerance_px:
                direction = 'right' if dx > 0 else 'left'
            elif abs(dy) - abs(dx) >= axis_tolerance_px:
                direction = 'down' if dy > 0 else 'up'
            else:
                direction = 'unresolved'
        else:
            direction = 'unresolved'
        measurements = dict(rig=self._rig_pointer, clip=self._clip_pointer, joint_id=self.joint_id,
            calibration=dict(camera_world=self.camera_world, projection=self.projection, width=self.width, height=self.height,
                             placement=self.placement.tolist(), coordinate_system='right-handed Y-up; camera local -Z; raster origin top-left'),
            samples=samples, pixel_displacement=dict(dx=dx,dy=dy,distance=displacement,
                                                     axis_tolerance_px=axis_tolerance_px), direction=direction)
        payload = dict(schema_version=VERSION,kind='continuity-screen-direction-evidence',measurements=measurements)
        encoded = canonical_bytes(payload)
        if len(encoded) > self._disk_remaining:
            raise CapabilityRefusal('CONTINUITY_CAPABILITY_LIMIT','resource-disk_bytes','evidence exceeds disk reservation')
        self._disk_remaining -= len(encoded)
        evidence = [_write_new(self._root,self.folder,encoded)]
        return dict(outcome='executed',evidence=evidence,measurements=measurements,
                    verified_fields=['screen-direction','camera-mapping'] if direction != 'unresolved' else [],limitations=[] if direction != 'unresolved' else ['Projection is unusable or displacement is ambiguous; direction remains unresolved.'])
