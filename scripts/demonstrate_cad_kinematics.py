"""Run an offline, authored-sample demonstration of a four-joint CAD arm.

This fixture exercises the CAD assembly contract, revolute constraint compiler,
native FK and sampled oriented-box clearance. It does not solve IK or render.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from atomic_publish import _rename_no_replace
from cad_kinematics_contracts import validate_contract
from cad_kinematics_clearance import check_clearance
from cad_kinematics_rig import compile_revolute_constraints
from rig_contracts import COORDINATES
from rig_math import axis_angle, qmul, transform_points
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads, validate_skeleton


_LENGTHS = (.72, .66, .52, .34)
_JOINT_IDS = ('shoulder', 'elbow', 'wrist', 'tool-roll')
_LINK_IDS = ('base', 'link1', 'link2', 'link3', 'link4')
_AUTHORED_SAMPLES = (
    ('pickup', (0.0, .25, -.15, 0.0)),
    ('lift', (.42, -.38, .32, -.12)),
    ('placement', (-.28, .48, -.42, .18)),
)


def build_demo() -> dict:
    """Return a deterministic assembly, matching native skeleton and boxes."""
    evidence = {'source': 'procedural-fixture', 'reference': 'authored arm fixture', 'confidence': 1.0}
    links = [dict(id='base', name='Arm base', part_id='base',
                  source={'format': 'STEP', 'sha256': '0' * 64}, mass_kg=2.0,
                  center_of_mass_m=[0.0, 0.0, 0.0])]
    for index, link_id in enumerate(_LINK_IDS[1:], 1):
        links.append(dict(id=link_id, name=f'Arm link {index}', part_id=link_id,
                          source={'format': 'STEP', 'sha256': f'{index:064x}'}, mass_kg=1.0,
                          center_of_mass_m=[0.0, _LENGTHS[index - 1] / 2, 0.0]))

    joints = []
    for index, joint_id in enumerate(_JOINT_IDS):
        parent, child = _LINK_IDS[index], _LINK_IDS[index + 1]
        offset = .28 if index == 0 else _LENGTHS[index - 1]
        joints.append(dict(schema_version=1, kind='cad-joint', id=joint_id,
                           type='revolute', parent=parent, child=child,
                           origin_m=[0.0, offset, 0.0], axis=[0.0, 0.0, 1.0],
                           limits={'angular_rad': [-1.0, 1.0]}, evidence=evidence))

    assembly = dict(schema_version=1, kind='cad-assembly', id='offline-four-joint-arm',
                    name='Offline four-joint arm', coordinate_system=COORDINATES,
                    links=links, joints=joints, couplers=[],
                    review={'status': 'pending', 'evidence': [],
                            'uncertainties': ['Synthetic geometry has not received visual review.']})

    # The first child pivot is 0.28 m above the base; each later pivot is at
    # the preceding link's tip. All rest frames face the same +Y direction.
    specs = [dict(id='base', role='root', parent=None, head=[0, 0, 0], tail=[0, .28, 0])]
    cursor = .28
    for index, (link_id, length) in enumerate(zip(_LINK_IDS[1:], _LENGTHS)):
        specs.append(dict(id=link_id, role='arm', parent=_LINK_IDS[index],
                          head=[0, cursor, 0], tail=[0, cursor + length, 0]))
        cursor += length
    skeleton = skeleton_from_heads(specs, identifier='offline-four-joint-arm',
                                   source='procedural-fixture', reference='authored arm fixture',
                                   confidence=1.0)
    mapping = dict(zip(_LINK_IDS, _LINK_IDS))
    # The hinge compiler consumes origins in the immediate parent's rest frame.
    for joint, child_id in zip(joints, _LINK_IDS[1:]):
        bone = next(item for item in skeleton['bones'] if item['id'] == child_id)
        joint['origin_m'] = list(bone['rest']['translation'])

    link_boxes = {'base': {'center': [0, .14, 0], 'half_extents': [.20, .14, .16]}}
    link_vertices = {'base': _box_vertices(link_boxes['base'])}
    for link_id, length in zip(_LINK_IDS[1:], _LENGTHS):
        box = {'center': [0.0, length / 2, 0.0], 'half_extents': [.065, length / 2, .065]}
        link_boxes[link_id] = box
        link_vertices[link_id] = _box_vertices(box)

    fixture = dict(assembly=assembly, skeleton=skeleton, mapping=mapping,
                   link_boxes=link_boxes, link_vertices=link_vertices,
                   socket_local=[0.0, _LENGTHS[-1], 0.0],
                   authored_samples=[dict(name=name, joint_angles=dict(zip(_JOINT_IDS, angles)))
                                     for name, angles in _AUTHORED_SAMPLES])
    validate_contract(assembly, 'cad-assembly')
    validate_skeleton(skeleton)
    fixture['constraints'] = compile_revolute_constraints(assembly, skeleton, mapping)
    return fixture


def _box_vertices(box: dict) -> list[list[float]]:
    center = np.asarray(box['center'], dtype=float)
    half = np.asarray(box['half_extents'], dtype=float)
    return [(center + half * np.asarray(signs)).tolist()
            for signs in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]


def evaluate_sample(fixture: dict, joint_angles: dict) -> dict:
    """Evaluate one complete set of bounded authored joint angles."""
    expected = {joint['id'] for joint in fixture['assembly']['joints']}
    if not isinstance(joint_angles, dict) or set(joint_angles) != expected:
        raise ValueError('joint_angles must provide each revolute joint exactly once')
    pose = neutral_pose(fixture['skeleton'], 'authored-sample')
    constraints = {item['id']: item for item in fixture['constraints']}
    joints = {item['id']: item for item in fixture['assembly']['joints']}
    for joint_id in _JOINT_IDS:
        angle = float(joint_angles[joint_id])
        lower, upper = joints[joint_id]['limits']['angular_rad']
        if not np.isfinite(angle) or not lower <= angle <= upper:
            raise ValueError(f'{joint_id} angle is outside its authored limits')
        constraint = constraints[joint_id]
        bone_id = constraint['bone']
        bone = next(item for item in fixture['skeleton']['bones'] if item['id'] == bone_id)
        pose['bones'][bone_id] = {'rotation': qmul(bone['rest']['rotation'],
                                                   axis_angle(constraint['axis'], angle)).tolist()}

    world = evaluate_fk(fixture['skeleton'], pose)
    transforms = {link_id: world[fixture['mapping'][link_id]].tolist() for link_id in _LINK_IDS}
    rest_world = evaluate_fk(fixture['skeleton'])
    drift = 0.0
    posed_vertices = {}
    for link_id in _LINK_IDS:
        vertices = np.asarray(fixture['link_vertices'][link_id], dtype=float)
        posed = transform_points(world[fixture['mapping'][link_id]], vertices)
        baseline = transform_points(rest_world[fixture['mapping'][link_id]], vertices)
        # Rigid links preserve every pairwise vertex distance, independent of pose.
        for left in range(len(vertices)):
            for right in range(left + 1, len(vertices)):
                drift = max(drift, abs(float(np.linalg.norm(posed[left] - posed[right]) -
                                            np.linalg.norm(baseline[left] - baseline[right]))))
        posed_vertices[link_id] = posed.tolist()

    end_effector = world[fixture['mapping']['link4']]
    socket = transform_points(end_effector, np.asarray([fixture['socket_local']], dtype=float))[0]
    return dict(transforms=transforms, socket_position=socket.tolist(),
                link_vertices_world=posed_vertices, max_rigid_distance_drift_m=drift)


def check_sample_clearance(fixture: dict, joint_angles: dict) -> dict:
    """Return sampled box contacts for a pose, excluding explicit hinge contacts."""
    result = evaluate_sample(fixture, joint_angles)
    allowed_pairs = [(left, right) for left, right in zip(_LINK_IDS, _LINK_IDS[1:])]
    return check_clearance(fixture['link_boxes'],
                           [{'frame': 0, 'transforms': result['transforms']}],
                           allowed_pairs=allowed_pairs)


def run_demo(destination) -> dict:
    """Write a fresh destination with numerical evidence for authored samples."""
    requested = Path(destination).absolute()
    parent = requested.parent.resolve(strict=True)
    target = parent / requested.name
    if target.exists() or target.is_symlink():
        raise FileExistsError('demonstration destination must be new')
    stage = Path(tempfile.mkdtemp(prefix='.cad-kinematics-demo-', dir=parent))
    try:
        fixture = build_demo()
        evaluated = []
        collision_samples = []
        allowed_pairs = [(left, right) for left, right in zip(_LINK_IDS, _LINK_IDS[1:])]
        for frame, sample in enumerate(fixture['authored_samples']):
            result = evaluate_sample(fixture, sample['joint_angles'])
            evaluated.append(dict(name=sample['name'], frame=frame,
                                  joint_angles=sample['joint_angles'],
                                  socket_position=result['socket_position'],
                                  max_rigid_distance_drift_m=result['max_rigid_distance_drift_m']))
            collision_samples.append(dict(frame=frame, transforms=result['transforms']))
        clearance = check_clearance(fixture['link_boxes'], collision_samples,
                                    allowed_pairs=allowed_pairs)
        report = dict(schema_version=1, fixture=True, motion_label='authored samples',
                      assembly_validation='passed', skeleton_validation='passed',
                      revolute_constraints_compiled=len(fixture['constraints']),
                      sample_count=len(evaluated), samples=evaluated,
                      maximum_rigid_distance_drift_m=max(item['max_rigid_distance_drift_m'] for item in evaluated),
                      socket_trajectory=[item['socket_position'] for item in evaluated],
                      clearance=dict(passed=not clearance['penetrations'], report=clearance,
                                     allowed_contacts=[list(pair) for pair in allowed_pairs]),
                      exclusions=['Hydraulic couplers are not included.', 'IK solving is not included.',
                                  'Interchange and rendering are not included.',
                                  'Clearance reports cover authored samples only, not continuous motion.'],
                      approval='not-reviewed')
        (stage / 'acceptance.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        _rename_no_replace(stage, target)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True, help='New local evidence directory')
    args = parser.parse_args(argv)
    try:
        report = run_demo(args.destination)
        print(json.dumps(dict(ok=True, samples=report['sample_count'],
                              clearance=report['clearance']['passed'])))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
