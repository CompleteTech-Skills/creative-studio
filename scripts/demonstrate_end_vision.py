#!/usr/bin/env python3
"""Offline mechanical and animated GLB slice of the end-vision fixture.

The washer recipe is validated by the OpenCAD recipe contract. Its bounded
primitive dimensions are tessellated locally because this offline slice has no
CAD kernel. The resulting meshes then pass through the native CAD-to-rig,
skinning, animation, MaterialX and GLB paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from cad_kinematics_contracts import validate_contract as validate_assembly
from cad_kinematics_rig import compile_revolute_constraints
from opencad_recipes import validate_recipe
from lookdev_contracts import default_surface
from lookdev_materialx import export_material
from rig_animation import clip_from_poses, evaluate_animation
from rig_constraints import apply_constraints
from rig_errors import timestamp
from rig_gltf import export_gltf
from rig_geometry import vertex_normals
from rig_math import axis_angle
from rig_contracts import COORDINATES, DEFAULT_LIMITS
from rig_models import Geometry, Mesh, RigAsset
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone, skeleton_from_heads
from rig_skinning import evaluate_deformation, generate_skin_weights
from rig_import import load_character_model


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh(identifier, positions, triangles, material, *, region):
    positions = np.asarray(positions, dtype=float)
    triangles = np.asarray(triangles, dtype=np.uint32)
    return Mesh(identifier, positions, triangles, material,
                {'NORMAL': vertex_normals(positions, triangles)}, name=identifier, region=region)


def washer_mesh(outer: float, inner: float, half: float, segments=32):
    """Build a closed washer surface from validated recipe dimensions."""
    points = []
    for z, radius in ((-half, outer), (-half, inner), (half, outer), (half, inner)):
        points.extend([[radius * math.cos(2 * math.pi * i / segments),
                        radius * math.sin(2 * math.pi * i / segments), z]
                       for i in range(segments)])
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        # Outside, bore, top and bottom annulus.
        faces.extend(([i, j, 2 * segments + j], [i, 2 * segments + j, 2 * segments + i],
                      [segments + i, 3 * segments + i, 3 * segments + j],
                      [segments + i, 3 * segments + j, segments + j],
                      [2 * segments + i, 2 * segments + j, 3 * segments + j],
                      [2 * segments + i, 3 * segments + j, 3 * segments + i],
                      [i, segments + j, j], [i, segments + i, segments + j]))
    return mesh('washer', points, faces, 0, region='base')


def asymmetric_link_mesh(length=0.18, width=0.026, half=0.006):
    # A four-sided asymmetric profile, extruded in Z, with its pivot at origin.
    outline = [(0.018, -width * .55), (length, -width * .32),
               (length * .78, width), (0.038, width * .45)]
    points = [(x, y, z) for z in (-half, half) for x, y in outline]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for i in range(4):
        j = (i + 1) % 4
        faces.extend(((i, j, j + 4), (i, j + 4, i + 4)))
    return mesh('moving-link', points, faces, 1, region='link')


def material(identifier, name, surface):
    return dict(schema_version=1, kind='material3d', id=identifier, version='1.0.0',
                name=name, description='Constant PBR finish for the end-vision fixture.',
                dependencies=[], provenance=dict(origin='procedural-fixture', tool='demonstrate_end_vision',
                    created_at=timestamp(), source_hashes=[], attribution='Original synthetic fixture; Apache-2.0 repository code.',
                    license=dict(identifier='Apache-2.0', source='Repository license')),
                validation_status='structurally-valid', tags=[], capabilities=['metallic-roughness'],
                workflow='metallic-roughness', surface=surface, texture_slots={}, variants={},
                render_policy=dict(strict=False, allow_approximations=False,
                                   required_features=[], fallback='reject'))


def pose_at(skeleton, constraint, angle):
    pose = neutral_pose(skeleton)
    pose = rotate_bone(skeleton, pose, 'link', axis_angle(constraint['axis'], angle))
    constrained, _ = apply_constraints(skeleton, pose, [constraint], ordered=True)
    return constrained


def run(destination: Path):
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise SystemExit('destination must be a new directory')
    destination.mkdir(parents=True)
    try:
        return build(destination)
    except Exception:
        # Preserve evidence of failures for diagnosis, but never publish a
        # success receipt for a partially completed run.
        raise


def build(destination: Path):
    recipe = dict(schema_version=1, kind='opencad-recipe', id='end-vision-washer',
                  parameters={}, operations=[
                      dict(id='outer', op='cylinder', radius=.04, height=.012),
                      dict(id='bore', op='cylinder', radius=.018, height=.014),
                      dict(id='washer', op='cut', left='outer', right='bore')], result='washer')
    validated_recipe = validate_recipe(recipe)
    recipe_path = destination / 'washer.recipe.json'
    recipe_path.write_text(json.dumps(validated_recipe, indent=2) + '\n', encoding='utf-8')
    geometry = Geometry([washer_mesh(.04, .018, .006), asymmetric_link_mesh()], materials=[
        dict(name='brushed steel', pbrMetallicRoughness=dict(baseColorFactor=[.42, .48, .54, 1], metallicFactor=.88, roughnessFactor=.28)),
        dict(name='anodized amber', pbrMetallicRoughness=dict(baseColorFactor=[.91, .31, .055, 1], metallicFactor=.72, roughnessFactor=.36)),
    ])
    skeleton = skeleton_from_heads([
        dict(id='base', role='root', parent=None, head=[0, 0, 0], tail=[0, .012, 0]),
        dict(id='link', role='mechanical-link', parent='base', head=[0, 0, 0], tail=[.18, 0, 0]),
    ], identifier='hinged-prop', source='procedural-fixture', reference='Validated OpenCAD washer and explicit link dimensions', confidence=1.)
    assembly = dict(schema_version=1, kind='cad-assembly', id='hinged-prop', name='Hinged washer and link',
        coordinate_system=COORDINATES,
        links=[dict(id='base', name='OpenCAD washer', part_id='washer', source={'format':'GLB','sha256':'0'*64}, mass_kg=.02, center_of_mass_m=[0,0,0]),
               dict(id='link', name='Asymmetric moving link', part_id='moving-link', source={'format':'GLB','sha256':'0'*64}, mass_kg=.01, center_of_mass_m=[.09,0,0])],
        joints=[dict(schema_version=1, kind='cad-joint', id='hinge', type='revolute', parent='base', child='link',
                     origin_m=[0,0,0], axis=[0,0,1], limits={'angular_rad':[-.6,.6]},
                     evidence={'source':'procedural-fixture','reference':'washer bore center','confidence':1.})],
        couplers=[], review={'status':'pending','evidence':[],'uncertainties':['Synthetic fixture; no owner review']})
    validate_assembly(assembly, 'cad-assembly')
    constraints = compile_revolute_constraints(assembly, skeleton, {'base':'base','link':'link'})
    hinge = next(item for item in constraints if item['type'] == 'hinge')
    rig = RigAsset(dict(schema_version=1, kind='hatch-3d-rig', id='end-vision-hinged-prop', version='1.0.0',
        source=dict(fixture=True, sha256=digest(recipe_path)), review=dict(status='pending'),
        skeleton=skeleton, controllers={'ik':[],'constraints':constraints}, limits=DEFAULT_LIMITS), geometry)
    rig.weights = generate_skin_weights(geometry, skeleton, method='rigid',
                                        regions={'washer':['base'], 'moving-link':['link']})
    poses = [pose_at(skeleton, hinge, angle) for angle in (0., .35, -.25)]
    clip = clip_from_poses(rig, 'hinge-sweep', [0., .5, 1.], poses, fps=24, loop=False)
    rig.clips = {clip['id']: clip}

    surfaces = []
    for color, metallic, roughness in (([.42,.48,.54,1],.88,.28), ([.91,.31,.055,1],.72,.36)):
        surface = default_surface()
        surface.update(base_color=color, metallic=metallic, roughness=roughness)
        surfaces.append(surface)
    mtlx_files = []
    for index, (label, surface) in enumerate(zip(('steel','amber'), surfaces)):
        resource = material('end-vision-' + label, label.title() + ' finish', surface)
        path = destination / (label + '.mtlx')
        path.write_bytes(export_material(resource))
        mtlx_files.append(path)

    glb_path = destination / 'hinged-prop.glb'
    export_gltf(rig, glb_path)
    reopened = load_character_model(glb_path)
    reopened_rig = RigAsset(dict(id='imported', skeleton=reopened.skeleton,
        controllers={'ik':[],'constraints':[]}, limits=DEFAULT_LIMITS), reopened.geometry,
        reopened.weights, reopened.clips)
    keyed_times = [0., .5, 1.]
    deformation = [evaluate_deformation(reopened_rig,
        evaluate_animation(reopened_rig, 'hinge-sweep', time, constraints=False)['pose'])
        for time in keyed_times]
    link_mesh = reopened.geometry.by_id()['moving-link']
    moving_index = int(np.argmax(np.linalg.norm(link_mesh.positions, axis=1)))
    moving_positions = [item['moving-link']['positions'][moving_index].tolist() for item in deformation]
    displacement = float(np.linalg.norm(np.asarray(moving_positions[-1]) - np.asarray(moving_positions[0])))
    washer_reopened = reopened.geometry.by_id()['washer']
    pivot_positions = [evaluate_fk(reopened.skeleton,
        evaluate_animation(reopened_rig, 'hinge-sweep', time, constraints=False)['pose'])['link'][:3, 3].tolist()
        for time in keyed_times]
    pivot_error = max(float(np.linalg.norm(np.asarray(point)-np.asarray(pivot_positions[0])))
                      for point in pivot_positions)
    material_slots = {mesh.id: mesh.material for mesh in reopened.geometry.meshes}

    mismatch = dict(assembly)
    mismatch['joints'] = [dict(assembly['joints'][0], origin_m=[0, .002, 0])]
    try:
        compile_revolute_constraints(mismatch, skeleton, {'base':'base','link':'link'})
        rejected = False
        rejection_code = None
    except Exception as error:
        rejected = True
        rejection_code = getattr(error, 'report', {}).get('code', type(error).__name__)
    if not rejected:
        raise RuntimeError('mismatched pivot negative case was not rejected')

    artifacts = {}
    for path in [recipe_path, *mtlx_files, glb_path]:
        artifacts[path.name] = {'path':path.name, 'sha256':digest(path), 'bytes':path.stat().st_size}
    stage_evidence = lambda filename, note: dict(artifact=filename, sha256=artifacts[filename]['sha256'], note=note)
    evidence = {
        'schema_version':1,
        'stages':{
            'opencad':{'status':'passed','evidence':stage_evidence('washer.recipe.json','Validated washer cylinder-cut recipe; locally tessellated offline.')},
            'cad_kinematics':{'status':'passed','evidence':stage_evidence('washer.recipe.json','Validated two-link assembly and compiled one revolute hinge.')},
            'rig':{'status':'passed','evidence':stage_evidence('hinged-prop.glb','Mapped assembly links to base/link bones and rigidly weighted both parts.')},
            'lookdev':{'status':'passed','evidence':[stage_evidence(path.name,'Constant standard_surface finish.') for path in mtlx_files]},
            'animated_glb':{'status':'passed','evidence':stage_evidence(glb_path.name,'Native animated GLB exported and reopened by the native glTF reader.')},
            'reopen_measurement':{'status':'passed','evidence':stage_evidence(glb_path.name,'Measured actual reopened skinned vertices and joint pivot at every keyed time.')},
            'negative_case':{'status':'passed','rejected':True,'code':rejection_code,'evidence':{'note':'A 2 mm pivot mismatch was rejected.','observed_code':rejection_code}}},
        'artifacts':artifacts,
        'measurements':{'moving_vertex':{'mesh':'moving-link','index':moving_index,'positions':moving_positions,'displacement':displacement},
                        'stationary_pivot':{'bone':'link','positions':pivot_positions,'max_error':pivot_error},
                        'keyed_times':keyed_times,'material_slots':material_slots},
        'commands':['python scripts/demonstrate_end_vision.py --destination output/end-vision-demo',
                    'python -m unittest discover -s tests -p "test_rig_end_vision_integration.py" -v'],
        'capabilities':{'usd':{'available':False,'reason':'USD export is outside this slice.'},
                        'sprite_production':{'available':False,'reason':'2D sprite production is outside this slice.'},
                        'external_verification':{'available':False,'reason':'No external Khronos or application verifier was run.'}},
        'limits':['OpenCAD recipe validation is offline; a CAD kernel did not produce the washer mesh.',
                  'USD, sprite production and external GLB verification remain unavailable.',
                  'The fixture is synthetic and has no owner or artistic approval.']}
    receipt = destination / 'acceptance.json'
    receipt.write_text(json.dumps(evidence, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(receipt)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, type=Path)
    args = parser.parse_args(argv)
    run(args.destination)


if __name__ == '__main__':
    main()
