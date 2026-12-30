"""Compile a solved flange/shaft mate pair into a CAD kinematic assembly.

The bridge consumes the explicit solver result and caller-owned link metadata;
it does not detect geometry or infer manufacturing properties.
"""
import numpy as np

from opencad_mates_solver import mate_residuals, _rotation
from cad_kinematics_contracts import validate_contract
from rig_errors import require
from rig_contracts import COORDINATES


def _unit_direction(datum):
    value = np.asarray(datum, dtype=float)
    norm = np.linalg.norm(value)
    require(value.shape == (3,) and np.isfinite(value).all() and norm > 1e-12,
            'RIG_CAD_MATE_DATUM', 'Mate datum direction is degenerate.')
    return value / norm


def compile_solved_mates(graph: dict, datum_sets: list[dict], solved: dict, *,
                                  assembly_id: str, assembly_name: str,
                                  link_metadata: dict[str, dict], provenance: dict,
                                  joint_limits: dict):
    """Compile exactly one grounded two-part concentric/coplanar hinge.

    ``solved`` is the return value of :func:`solve_mates`. ``link_metadata``
    maps each part ID to a complete cad-assembly link record. ``provenance``
    is caller supplied evidence; ``joint_limits`` supplies ``angular_rad``.
    The returned joint origin and axis are in the grounded parent frame.
    The child origin must lie on the hinge axis and its solved orientation
    must match the parent: the CAD joint cannot encode a rest rotation.
    """
    require(isinstance(solved, dict) and solved.get('diagnostic') == 'CONVERGED',
            'RIG_CAD_MATE_UNSOLVED', 'Mate solver did not converge.')
    parts = {item['part_id'] for item in datum_sets}
    parent = graph.get('grounded_part_id')
    require(len(parts) == 2 and parent in parts, 'RIG_CAD_MATE_PARTS',
            'A flange/shaft bridge requires exactly two parts and a grounded parent.')
    mates = graph.get('mates', [])
    require(len(mates) == 2 and {mate['type'] for mate in mates} == {'concentric', 'coplanar'},
            'RIG_CAD_MATE_COMBINATION', 'Only one concentric and one coplanar mate are supported.')
    require(all({mate['part_a'], mate['part_b']} == parts for mate in mates),
            'RIG_CAD_MATE_PARTS', 'Both mates must connect the same two parts.')
    transforms = solved.get('transforms')
    require(isinstance(transforms, dict) and set(transforms) == parts,
            'RIG_CAD_MATE_UNSOLVED', 'Solved poses must cover both mate parts.')
    residual_vector, residuals = mate_residuals(graph, datum_sets, transforms)
    require(np.all(np.isfinite(residual_vector)) and all(r['position_m'] <= 1e-5 and r['angle_rad'] <= 1e-4 for r in residuals),
            'RIG_CAD_MATE_RESIDUAL', 'Solved mate residuals exceed bridge tolerances.')
    sets = {item['part_id']: {d['id']: d for d in item['datums']} for item in datum_sets}
    concentric = next(m for m in mates if m['type'] == 'concentric')
    coplanar = next(m for m in mates if m['type'] == 'coplanar')
    def endpoint(mate, part):
        suffix = 'a' if mate['part_a'] == part else 'b'
        return sets[part][mate['datum_' + suffix]]
    axis_parent = endpoint(concentric, parent)
    plane_parent = endpoint(coplanar, parent)
    require(axis_parent.get('direction') is not None and plane_parent.get('direction') is not None,
            'RIG_CAD_MATE_DATUM', 'Concentric and coplanar datums need directions.')
    # Datums are part-local. The grounded link is the assembly parent frame, so
    # its local datum coordinates are already the joint coordinates. Evaluating
    # the world datum and pulling it back through the grounded pose gives these
    # same values, including for translated or rotated grounded parts.
    axis = _unit_direction(axis_parent['direction'])
    plane_normal = _unit_direction(plane_parent['direction'])
    require(abs(float(axis @ plane_normal)) >= 1 - 1e-4,
            'RIG_CAD_MATE_NORMAL', 'Coplanar normal must be parallel to the concentric axis.')
    child = next(iter(parts - {parent}))
    parent_pose, child_pose = transforms[parent], transforms[child]
    parent_rotation = _rotation(parent_pose['quaternion'])
    child_rotation = _rotation(child_pose['quaternion'])
    relative_rotation = parent_rotation.T @ child_rotation
    require(np.allclose(relative_rotation, np.eye(3), rtol=0, atol=1e-6),
            'RIG_CAD_MATE_POSE', 'Child rest orientation cannot be represented by a CAD joint.')
    origin = parent_rotation.T @ (np.asarray(child_pose['translation'], dtype=float) -
                                  np.asarray(parent_pose['translation'], dtype=float))
    axis_point = np.asarray(axis_parent['point_m'], dtype=float)
    displacement = origin - axis_point
    require(np.linalg.norm(displacement - axis * (displacement @ axis)) <= 1e-6,
            'RIG_CAD_MATE_POSE', 'Child origin must lie on the hinge axis.')

    require(isinstance(link_metadata, dict) and set(link_metadata) == parts,
            'RIG_CAD_LINK_METADATA', 'Caller must supply metadata for both links.')
    links = []
    for part in sorted(parts):
        link = dict(link_metadata[part])
        require(all(key in link for key in ('name', 'source', 'mass_kg', 'center_of_mass_m')),
                'RIG_CAD_LINK_METADATA', 'Caller link metadata is incomplete.')
        link.setdefault('id', part)
        link['part_id'] = part
        links.append(link)
    require(isinstance(provenance, dict) and all(k in provenance for k in ('source', 'reference', 'confidence')),
            'RIG_CAD_PROVENANCE', 'Caller must supply complete provenance evidence.')
    require(isinstance(joint_limits, dict) and set(joint_limits) == {'angular_rad'},
            'RIG_CAD_JOINT_LIMITS', 'A revolute joint requires angular_rad limits.')
    joint_id = 'flange-shaft-hinge'
    assembly = dict(schema_version=1, kind='cad-assembly', id=assembly_id, name=assembly_name,
                    coordinate_system=COORDINATES, links=links,
                    joints=[dict(schema_version=1, kind='cad-joint', id=joint_id,
                                 type='revolute', parent=parent, child=child,
                                 origin_m=origin.tolist(), axis=axis.tolist(),
                                 limits={'angular_rad': list(joint_limits['angular_rad'])},
                                 evidence=dict(provenance))],
                    couplers=[], review=dict(status='pending', evidence=[dict(provenance)], uncertainties=[]))
    return validate_contract(assembly, 'cad-assembly')
