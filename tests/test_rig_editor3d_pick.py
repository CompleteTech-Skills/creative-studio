"""Tests for Editor3D triangle-mesh picking over Camera3D screen_ray."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import camera3d_math
import editor3d_contracts
import editor3d_pick
import editor3d_selection
from rig_errors import RigError
import scene3d_geometry

EXAMPLES = ROOT / 'examples/editor3d-contracts'


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    ).hexdigest()


def example(name):
    return json.loads((EXAMPLES / (name + '.json')).read_text(encoding='utf-8'))


def rehash_bundle(project, scenes, nodes, assets, animations):
    for scene in scenes:
        scene['nodes'] = [
            {'id': node['id'], 'sha256': canonical_hash(node)}
            for node in nodes if node['scene_id'] == scene['id']
        ]
    for field, resources in [('scenes', scenes), ('shared_assets', assets), ('animation_clips', animations)]:
        project[field] = [{'id': item['id'], 'sha256': canonical_hash(item)} for item in resources]
    return project, scenes, nodes, assets, animations


def make_scene(node_specs):
    """Build a valid Editor3D project, scene, node list, and session."""
    project = example('project')
    scene = example('scene')
    base_node = example('node')
    asset = example('asset')
    animation = example('animation')
    session = example('session')

    scene['animations'] = []
    nodes = []
    for index, spec in enumerate(node_specs):
        node = deepcopy(base_node)
        node['id'] = spec['id']
        node['scene_id'] = scene['id']
        node['native_node_id'] = spec['native_node_id']
        node['node_type'] = spec.get('node_type', 'mesh')
        node['parent'] = spec.get('parent', None)
        node['sibling_order'] = spec.get('sibling_order', index)
        node['selectable'] = spec.get('selectable', True)
        node['locked'] = spec.get('locked', False)
        node['collections'] = list(spec.get('collections', []))
        node['asset_id'] = spec.get('asset_id', None)
        node['rig_id'] = spec.get('rig_id', None)
        node['editor_metadata'] = {'label': spec['id'], 'notes': ''}
        nodes.append(node)

    assets = [asset]
    rig_ids = sorted({spec['rig_id'] for spec in node_specs if spec.get('rig_id')})
    for rig_id in rig_ids:
        rig_asset = deepcopy(asset)
        rig_asset['id'] = rig_id
        rig_asset['asset_type'] = 'rig'
        rig_asset['native']['owner'] = 'rig'
        rig_asset['native']['native_kind'] = 'Rig'
        assets.append(rig_asset)

    project, scenes, nodes, assets, animations = rehash_bundle(
        project, [scene], nodes, assets, []
    )
    session['project_id'] = project['id']
    session['base_revision'] = project['revision']
    session['base_project_sha256'] = canonical_hash(project)
    session['active_scene'] = scene['id']
    session['selection'] = []
    session['playhead'] = scene['timeline']['start']
    editor3d_contracts.validate_project_bundle(project, scenes, nodes, assets, animations)
    editor3d_contracts.validate_runtime_state(session, project, scenes, nodes)
    return project, scenes, nodes, session


def make_camera(projection_type='perspective', *, position=(0.0, 0.0, 10.0),
                target=(0.0, 0.0, 0.0), near=0.5, far=50.0,
                width=400, height=300, ortho_height=6.0, focal_length_mm=35.0):
    if projection_type == 'perspective':
        projection = {
            'type': 'perspective',
            'focal_length_mm': focal_length_mm,
            'sensor_width_mm': 36.0,
            'sensor_height_mm': 24.0,
            'sensor_fit': 'horizontal',
            'near_clip_m': near,
            'far_clip_m': far,
            'shift_x': 0.0,
            'shift_y': 0.0,
        }
    else:
        projection = {
            'type': 'orthographic',
            'orthographic_height_m': ortho_height,
            'near_clip_m': near,
            'far_clip_m': far,
            'shift_x': 0.0,
            'shift_y': 0.0,
        }
    optics = {
        'schema_version': 1,
        'kind': 'camera3d-optics',
        'id': 'pick-test-optics',
        'version': '1.0.0',
        'projection': projection,
        'depth_of_field': {
            'enabled': False,
            'focus_distance_m': 10.0,
            'f_stop': 2.8,
            'aperture_blades': 0,
            'aperture_rotation_rad': 0.0,
            'anamorphic_ratio': 1.0,
        },
    }
    render = {
        'schema_version': 1,
        'kind': 'camera3d-render',
        'id': 'pick-test-render',
        'version': '1.0.0',
        'width': width,
        'height': height,
        'pixel_aspect': {'numerator': 1, 'denominator': 1},
        'gate_fit': 'crop',
        'overscan': 1.0,
        'max_pixels': width * height,
        'transparent': False,
        'color_space': 'srgb',
        'output': 'png',
    }
    rotation = camera3d_math.look_at(position, target, (0.0, 1.0, 0.0))
    world = camera3d_math.world_transform({
        'translation': list(position),
        'rotation': rotation.tolist(),
        'scale': [1.0, 1.0, 1.0],
    })
    view = np.linalg.inv(world)
    proj = camera3d_math.projection_matrix(optics, render)
    return {
        'world_matrix': world.tolist(),
        'view_matrix': view.tolist(),
        'projection_matrix': proj.tolist(),
        'near_clip_m': near,
        'far_clip_m': far,
    }


def make_translation(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = [x, y, z]
    return m.tolist()


def make_box_mesh(width=2.0, height=2.0, depth=2.0):
    mesh = scene3d_geometry.box(width, height, depth)
    return mesh.vertices, mesh.triangles


def make_quad(z=0.0, half=1.0):
    vertices = [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]]
    triangles = [[0, 1, 2], [0, 2, 3]]
    return vertices, triangles


class Editor3DPickTests(unittest.TestCase):
    def test_overlapping_boxes_pick_nearest_visible_triangle(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-back', 'native_node_id': 'native-back'},
            {'id': 'node-front', 'native_node_id': 'native-front'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_box_mesh(2.0, 2.0, 2.0)
        back = editor3d_pick.bind_mesh(
            'native-back', 'mesh-back', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 0),
            project_id=project['id'], scene_id=scenes[0]['id'],
            base_revision=project['revision'], base_project_sha256=canonical_hash(project),
        )
        front = editor3d_pick.bind_mesh(
            'native-front', 'mesh-front', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 3),
            project_id=project['id'], scene_id=scenes[0]['id'],
            base_revision=project['revision'], base_project_sha256=canonical_hash(project),
        )

        # Put back before front to ensure distance, not order, decides.
        result = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [back, front]
        )
        self.assertTrue(result['hit'])
        self.assertEqual(result['status'], 'hit')
        self.assertEqual(result['selected_node'], 'node-front')
        self.assertEqual(result['native_node_id'], 'native-front')
        self.assertEqual(result['mesh_id'], 'mesh-front')
        self.assertIsInstance(result['triangle_index'], int)
        self.assertEqual(result['session']['selection'], ['node-front'])
        # Front box centered at z=3 with depth=2 has front face at z=4.
        self.assertAlmostEqual(result['hit_point'][0], 0.0, places=5)
        self.assertAlmostEqual(result['hit_point'][1], 0.0, places=5)
        self.assertAlmostEqual(result['hit_point'][2], 4.0, places=5)
        self.assertEqual(session['selection'], [])

    def test_transformed_instance_applies_world_matrix_once(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'inst-node', 'native_node_id': 'native-inst', 'node_type': 'instance'},
        ])
        camera = make_camera('perspective', position=(0, 0, 12), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_box_mesh(1.0, 1.0, 1.0)
        # Rotate 90 degrees about Z, scale 2x on X, then translate to (3, 0, 0).
        rot = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        scale = np.diag([2.0, 1.0, 1.0, 1.0])
        trans = np.array(make_translation(3.0, 0.0, 0.0))
        world = trans @ rot @ scale

        binding = editor3d_pick.bind_mesh(
            'native-inst', 'mesh-inst', verts, tris,
            positions_space='local', world_matrix=world.tolist(),
        )
        # Project the transformed front-face center (3, 0, 0.5) to get its pixel.
        projected = camera3d_math.project([3.0, 0.0, 0.5], camera['world_matrix'],
                                          camera['projection_matrix'], 400, 300)
        result = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, projected['pixel'], camera, 400, 300, [binding]
        )
        self.assertTrue(result['hit'])
        self.assertEqual(result['selected_node'], 'inst-node')
        self.assertAlmostEqual(result['hit_point'][0], 3.0, places=4)
        self.assertAlmostEqual(result['hit_point'][2], 0.5, places=4)

        # Passing world_matrix with positions_space='world' must be rejected (prevents double transform).
        with self.assertRaises(RigError):
            editor3d_pick.bind_mesh(
                'native-inst', 'mesh-inst', verts, tris,
                positions_space='world', world_matrix=world.tolist(),
            )

    def test_nonselectable_node_is_not_selected_and_blocks_node_behind(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-blocker', 'native_node_id': 'native-blocker', 'selectable': False},
            {'id': 'node-behind', 'native_node_id': 'native-behind', 'selectable': True},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_box_mesh(2.0, 2.0, 2.0)
        blocker = editor3d_pick.bind_mesh(
            'native-blocker', 'mesh-blocker', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 3),
        )
        behind = editor3d_pick.bind_mesh(
            'native-behind', 'mesh-behind', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, -2),
        )

        # Pre-select node-behind to verify replace clears it on nonselectable hit.
        session = editor3d_selection.select(project, scenes, nodes, session, 'replace', ['node-behind'])
        result = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [behind, blocker]
        )
        self.assertFalse(result['hit'])
        self.assertEqual(result['status'], 'miss')
        self.assertEqual(result['miss_reason'], 'nonselectable')
        self.assertEqual(result['blocked_by_node'], 'node-blocker')
        self.assertIsNone(result['selected_node'])
        self.assertEqual(result['session']['selection'], [])

        # With operation='add', existing selection stays intact.
        result_add = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [behind, blocker],
            operation='add',
        )
        self.assertFalse(result_add['hit'])
        self.assertEqual(result_add['session']['selection'], ['node-behind'])

    def test_perspective_and_orthographic_views(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-target', 'native_node_id': 'native-target'},
        ])
        verts, tris = make_quad(z=0.0, half=1.0)
        binding = editor3d_pick.bind_mesh(
            'native-target', 'mesh-quad', verts, tris, positions_space='world'
        )
        for kind in ('perspective', 'orthographic'):
            with self.subTest(projection=kind):
                camera = make_camera(kind, position=(0, 0, 10), target=(0, 0, 0),
                                     width=400, height=300, ortho_height=6.0)
                hit_pixel = camera3d_math.project([0.5, 0.25, 0.0], camera['world_matrix'],
                                                  camera['projection_matrix'], 400, 300)['pixel']
                result = editor3d_pick.pick_and_select(
                    project, scenes, nodes, session, hit_pixel, camera, 400, 300, [binding]
                )
                self.assertTrue(result['hit'])
                self.assertEqual(result['selected_node'], 'node-target')
                self.assertAlmostEqual(result['hit_point'][0], 0.5, places=4)
                self.assertAlmostEqual(result['hit_point'][1], 0.25, places=4)
                self.assertAlmostEqual(result['hit_point'][2], 0.0, places=4)

        # Verify orthographic rays stay parallel: same screen offset hits same X/Y at different depths.
        ortho = make_camera('orthographic', position=(0, 0, 10), target=(0, 0, 0),
                            width=400, height=300, ortho_height=6.0)
        px = camera3d_math.project([1.0, 0.0, 0.0], ortho['world_matrix'],
                                   ortho['projection_matrix'], 400, 300)['pixel']
        far_verts, far_tris = make_quad(z=-5.0, half=1.5)
        far_binding = editor3d_pick.bind_mesh(
            'native-target', 'mesh-far', far_verts, far_tris, positions_space='world'
        )
        far_hit = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, px, ortho, 400, 300, [far_binding]
        )
        self.assertTrue(far_hit['hit'])
        self.assertAlmostEqual(far_hit['hit_point'][0], 1.0, places=4)
        self.assertAlmostEqual(far_hit['hit_point'][2], -5.0, places=4)

    def test_miss_returns_explicit_miss_result(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-a', 'native_node_id': 'native-a'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_box_mesh(1.0, 1.0, 1.0)
        binding = editor3d_pick.bind_mesh(
            'native-a', 'mesh-a', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 0),
        )
        session = editor3d_selection.select(project, scenes, nodes, session, 'replace', ['node-a'])

        miss = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [10, 10], camera, 400, 300, [binding]
        )
        self.assertEqual(miss['status'], 'miss')
        self.assertFalse(miss['hit'])
        self.assertEqual(miss['miss_reason'], 'no-hit')
        self.assertIsNone(miss['hit_point'])
        self.assertIsNone(miss['triangle_index'])
        self.assertIsNone(miss['distance_m'])
        self.assertIsNone(miss['selected_node'])
        self.assertIsNone(miss['native_node_id'])
        self.assertIsNone(miss['mesh_id'])
        self.assertEqual(miss['session']['selection'], [])

        kept = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [10, 10], camera, 400, 300, [binding],
            operation='toggle',
        )
        self.assertEqual(kept['session']['selection'], ['node-a'])

    def test_moved_mesh_updates_hit_result(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-mover', 'native_node_id': 'native-mover'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_box_mesh(1.0, 1.0, 1.0)
        at_origin = editor3d_pick.bind_mesh(
            'native-mover', 'mesh-mover', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 0),
        )
        moved = editor3d_pick.bind_mesh(
            'native-mover', 'mesh-mover', verts, tris,
            positions_space='local', world_matrix=make_translation(2.0, 0.0, 0.0),
        )

        # Center pixel hits at origin, misses after mesh moves to x=2.
        self.assertTrue(editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [at_origin]
        )['hit'])
        self.assertFalse(editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [moved]
        )['hit'])

        moved_px = camera3d_math.project([2.0, 0.0, 0.5], camera['world_matrix'],
                                         camera['projection_matrix'], 400, 300)['pixel']
        hit = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, moved_px, camera, 400, 300, [moved]
        )
        self.assertTrue(hit['hit'])
        self.assertEqual(hit['selected_node'], 'node-mover')
        self.assertAlmostEqual(hit['hit_point'][0], 2.0, places=4)

    def test_clipping_planes_exclude_near_and_far_geometry(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-too-near', 'native_node_id': 'native-too-near'},
            {'id': 'node-inside', 'native_node_id': 'native-inside'},
            {'id': 'node-too-far', 'native_node_id': 'native-too-far'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0),
                             near=2.0, far=12.0, width=400, height=300)
        verts, tris = make_quad(z=0.0, half=2.0)
        # Camera is at z=10 looking toward -Z:
        #   depth 1 -> z=9 (clipped: < near=2)
        #   depth 10 -> z=0 (visible)
        #   depth 15 -> z=-5 (clipped: > far=12)
        too_near = editor3d_pick.bind_mesh(
            'native-too-near', 'mesh-near', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 9.0),
        )
        inside = editor3d_pick.bind_mesh(
            'native-inside', 'mesh-mid', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 0.0),
        )
        too_far = editor3d_pick.bind_mesh(
            'native-too-far', 'mesh-far', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, -5.0),
        )

        result = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300,
            [too_near, too_far, inside],
        )
        self.assertTrue(result['hit'])
        self.assertEqual(result['selected_node'], 'node-inside')

        far_only = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [too_far]
        )
        self.assertFalse(far_only['hit'])
        self.assertEqual(far_only['miss_reason'], 'no-hit')

    def test_equal_distance_tie_breaking_is_stable_across_order(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-alpha', 'native_node_id': 'native-alpha'},
            {'id': 'node-beta', 'native_node_id': 'native-beta'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_quad(z=0.0, half=1.0)
        alpha = editor3d_pick.bind_mesh('native-alpha', 'mesh-1', verts, tris, positions_space='world')
        beta = editor3d_pick.bind_mesh('native-beta', 'mesh-1', verts, tris, positions_space='world')

        first = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [alpha, beta]
        )
        second = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [beta, alpha]
        )
        self.assertEqual(first['selected_node'], 'node-alpha')
        self.assertEqual(second['selected_node'], 'node-alpha')
        self.assertEqual(first['triangle_index'], second['triangle_index'])

    def test_rejects_mismatched_geometry_stale_bindings_budgets_and_bones(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-a', 'native_node_id': 'native-a'},
            {'id': 'bone-a', 'native_node_id': 'native-bone', 'node_type': 'bone', 'rig_id': 'rig-test'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_quad(z=0.0, half=1.0)

        # Out-of-range triangle index.
        with self.assertRaises(RigError):
            editor3d_pick.bind_mesh('native-a', 'm', verts, [[0, 1, 99]], positions_space='world')

        # Non-finite vertex coordinate.
        bad_verts = [[float('nan'), 0, 0], [1, 0, 0], [0, 1, 0]]
        with self.assertRaises(RigError):
            editor3d_pick.bind_mesh('native-a', 'm', bad_verts, [[0, 1, 2]], positions_space='world')

        # Boolean/float triangle indices.
        with self.assertRaises(RigError):
            editor3d_pick.bind_mesh('native-a', 'm', verts, [[0.0, 1.0, 2.0]], positions_space='world')

        # Stale geometry digest.
        stale_geom = editor3d_pick.bind_mesh('native-a', 'm', verts, tris, positions_space='world')
        stale_geom['geometry_sha256'] = '0' * 64
        with self.assertRaises(RigError) as raised:
            editor3d_pick.pick_and_select(
                project, scenes, nodes, session, [200, 150], camera, 400, 300, [stale_geom]
            )
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_STALE')

        # Stale scene revision.
        stale_rev = editor3d_pick.bind_mesh(
            'native-a', 'm', verts, tris, positions_space='world',
            base_revision=project['revision'] + 1,
        )
        with self.assertRaises(RigError) as raised:
            editor3d_pick.pick_and_select(
                project, scenes, nodes, session, [200, 150], camera, 400, 300, [stale_rev]
            )
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_STALE')

        # Bone handles are explicitly excluded.
        bone_binding = editor3d_pick.bind_mesh('native-bone', 'm', verts, tris, positions_space='world')
        with self.assertRaises(RigError) as raised:
            editor3d_pick.pick_and_select(
                project, scenes, nodes, session, [200, 150], camera, 400, 300, [bone_binding]
            )
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_PICK_UNSUPPORTED')

        # Candidate budget exceeded.
        b1 = editor3d_pick.bind_mesh('native-a', 'm1', verts, tris, positions_space='world')
        b2 = editor3d_pick.bind_mesh('native-a', 'm2', verts, tris, positions_space='world')
        with self.assertRaises(RigError) as raised:
            editor3d_pick.pick_and_select(
                project, scenes, nodes, session, [200, 150], camera, 400, 300, [b1, b2],
                max_candidates=1,
            )
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_PICK_LIMIT')

        # Total triangle budget exceeded.
        with self.assertRaises(RigError) as raised:
            editor3d_pick.pick_and_select(
                project, scenes, nodes, session, [200, 150], camera, 400, 300, [b1],
                max_total_triangles=1,
            )
        self.assertEqual(raised.exception.report['code'], 'EDITOR3D_PICK_LIMIT')

    def test_selection_operations_and_hidden_binding(self):
        project, scenes, nodes, session = make_scene([
            {'id': 'node-hidden', 'native_node_id': 'native-hidden'},
            {'id': 'node-back', 'native_node_id': 'native-back'},
        ])
        camera = make_camera('perspective', position=(0, 0, 10), target=(0, 0, 0), width=400, height=300)
        verts, tris = make_quad(z=0.0, half=1.0)
        hidden = editor3d_pick.bind_mesh(
            'native-hidden', 'm-hidden', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 3), visible=False,
        )
        back = editor3d_pick.bind_mesh(
            'native-back', 'm-back', verts, tris,
            positions_space='local', world_matrix=make_translation(0, 0, 0), visible=True,
        )
        res = editor3d_pick.pick_and_select(
            project, scenes, nodes, session, [200, 150], camera, 400, 300, [hidden, back]
        )
        self.assertTrue(res['hit'])
        self.assertEqual(res['selected_node'], 'node-back')

        # Toggle removes when clicked again.
        toggled = editor3d_pick.pick_and_select(
            project, scenes, nodes, res['session'], [200, 150], camera, 400, 300, [hidden, back],
            operation='toggle',
        )
        self.assertTrue(toggled['hit'])
        self.assertEqual(toggled['session']['selection'], [])


if __name__ == '__main__':
    unittest.main()
