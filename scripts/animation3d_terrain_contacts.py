"""Measure evaluated Animation3D foot soles against a Scene3D heightfield."""
import math
from animation3d_contracts import validate_contract
from rig_errors import require
from scene3d_terrain import Heightfield


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def evaluate_foot_contacts(clip, terrain, sole_samples, frame_times):
    """Evaluate inclusive foot intervals from mapped world sole samples.

    Samples map a contact id to records with integer ``frame``, XYZ meter
    ``position`` and explicit ``space``. ``frame_times`` maps frames to seconds.
    Results contain status, contacts, and issue lists; incomplete input never
    passes. Drift is measured from the first valid sole; signed separation is
    projected onto Heightfield.sample's exact triangle normal.
    """
    require(isinstance(terrain, Heightfield), 'TERRAIN_TYPE', 'Expected Heightfield.', stage='animation3d')
    validate_contract(clip)
    require(clip.get('kind') == 'animation_clip_3d', 'ANIMATION_KIND', 'Expected an Animation3D clip.', stage='animation3d')
    require(isinstance(sole_samples, dict) and len(sole_samples) <= 4096, 'CONTACT_SAMPLES', 'Invalid sole sample mapping.', stage='animation3d')
    require(isinstance(frame_times, dict) and len(frame_times) <= 1_000_000, 'CONTACT_TIMES', 'Invalid frame time mapping.', stage='animation3d')
    times = {}
    for frame, seconds in frame_times.items():
        require(type(frame) is int and frame >= 0 and _finite_number(seconds),
                'CONTACT_TIME', 'Frame times need integer frames and finite seconds.', stage='animation3d')
        times[frame] = float(seconds)
    ordered_times = [times[frame] for frame in sorted(times)]
    require(all(a < b for a, b in zip(ordered_times, ordered_times[1:])),
            'CONTACT_TIME_ORDER', 'Frame times must increase strictly with frame numbers.', stage='animation3d')
    contacts = [c for c in clip['contacts'] if c.get('kind') == 'foot']
    known = {c['id'] for c in contacts}
    global_issues = [{'code': 'unknown_contact', 'contact_id': cid} for cid in set(sole_samples) - known]
    output = []
    for c in contacts:
        cid, start, end = c['id'], c['start_frame'], c['end_frame']
        require(end >= start and end - start < 1_000_000, 'CONTACT_INTERVAL', 'Contact interval too large.', stage='animation3d')
        tolerance = c.get('position_tolerance_m', .01)
        records = sole_samples.get(cid, [])
        issues, by_frame = [], {}
        if c.get('coordinate_space', 'world') != 'world':
            issues.append({'code': 'unsupported_contact_space', 'space': c.get('coordinate_space')})
        if not isinstance(records, (list, tuple)):
            records = []; issues.append({'code': 'invalid_sample_collection'})
        for rec in records:
            if not isinstance(rec, dict):
                issues.append({'code': 'invalid_sample_record'}); continue
            frame = rec.get('frame')
            if type(frame) is not int or frame < 0:
                issues.append({'code': 'invalid_frame', 'frame': frame}); continue
            if frame in by_frame:
                issues.append({'code': 'duplicate_sample', 'frame': frame}); continue
            by_frame[frame] = rec
            if not start <= frame <= end:
                issues.append({'code': 'sample_outside_interval', 'frame': frame})
        frames, first = [], None
        wd = {'frame': None, 'meters': 0., 'tolerance_m': tolerance, 'exceeded': False}
        ws = {'frame': None, 'meters': 0., 'tolerance_m': tolerance, 'exceeded': False}
        incomplete, failed = bool(issues), False
        for frame in range(start, end + 1):
            rec = by_frame.get(frame)
            if rec is None:
                issues.append({'code': 'missing_sample', 'frame': frame}); incomplete = True; continue
            if rec.get('space') != 'world':
                issues.append({'code': 'unsupported_space', 'frame': frame, 'space': rec.get('space')}); incomplete = True; continue
            p = rec.get('position')
            if not isinstance(p, (list, tuple)) or len(p) != 3 or any(not _finite_number(v) for v in p):
                issues.append({'code': 'invalid_position', 'frame': frame}); incomplete = True; continue
            if frame not in times:
                issues.append({'code': 'missing_frame_time', 'frame': frame}); incomplete = True; continue
            x, y, z = map(float, p)
            try: terrain_point = terrain.sample(x, z)
            except (ValueError, OverflowError):
                issues.append({'code': 'outside_heightfield', 'frame': frame}); incomplete = True; continue
            normal = terrain_point['normal']
            sep = (y - terrain_point['height']) * normal[1]
            if first is None: first = (x, y, z)
            drift = math.dist((x, y, z), first)
            de, se = drift > tolerance, abs(sep) > tolerance
            failed = failed or de or se
            if drift > wd['meters']: wd = {'frame': frame, 'meters': drift, 'tolerance_m': tolerance, 'exceeded': de}
            if abs(sep) > abs(ws['meters']): ws = {'frame': frame, 'meters': sep, 'tolerance_m': tolerance, 'exceeded': se}
            frames.append({'frame': frame, 'time_seconds': times[frame], 'drift_m': drift,
                           'signed_separation_m': sep, 'terrain_normal': list(normal)})
        status = 'incomplete' if incomplete else ('fail' if failed else 'pass')
        output.append({'id': cid, 'status': status, 'tolerance_m': tolerance, 'worst_drift': wd,
                       'worst_separation': ws, 'frames': frames, 'issues': issues})
    status = ('incomplete' if global_issues or any(c['status'] == 'incomplete' for c in output)
              else ('fail' if any(c['status'] == 'fail' for c in output) else 'pass'))
    return {'status': status, 'contacts': output, 'issues': global_issues}
