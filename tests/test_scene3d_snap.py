"""Grid snapping edits through the existing SceneGraph transform contract."""
from math import pi, radians
from pathlib import Path
import unittest

import numpy as np

from rig_errors import RigError
from rig_math import axis_angle, qmatrix
from scene3d_contracts import read_document
from scene3d_example import node
from scene3d_graph import SceneGraph
from scene3d_snap import apply_snap, preview_snap


ROOT = Path(__file__).resolve().parents[1]


class Scene3DSnapTests(unittest.TestCase):
    def graph(self):
        scene = read_document(ROOT / 'examples/scene3d-contracts/example-scene.json')
        return SceneGraph(scene)

    def test_local_translation_snaps_from_origin_with_negative_half_away_from_zero(self):
        graph = self.graph()
        transform = graph.transform('mesh')
        transform.update(translation=[-1.5, 2.5, -2.49], pivot=[.2, -.3, .4],
                         scale=[2, 3, 4], rotation=axis_angle([1, 0, 0], .37).tolist())
        graph.set_transform('mesh', transform)
        original = graph.transform('mesh')
        preview = preview_snap(graph, 'mesh', operation='translation', step=1,
                               origin=[0, 0, 0], space='local')
        self.assertEqual(preview['transform']['translation'], [-2, 3, -2])
        apply_snap(graph, preview)
        snapped = graph.transform('mesh')
        self.assertEqual(snapped['translation'], [-2, 3, -2])
        self.assertEqual(snapped['pivot'], original['pivot'])
        self.assertEqual(snapped['rotation'], original['rotation'])
        self.assertEqual(snapped['scale'], original['scale'])

    def test_nested_rotated_parent_world_translation_preserves_other_components(self):
        graph = self.graph()
        outer = node('outer')
        outer['transform'].update(translation=[3, -2, 1], rotation=axis_angle([0, 0, 1], pi / 2).tolist())
        graph.create(outer)
        inner = node('inner', parent='outer')
        inner['transform'].update(translation=[1, 2, 0], rotation=axis_angle([1, 0, 0], .2).tolist())
        graph.create(inner)
        graph.reparent('mesh', 'inner', preserve_world=False)
        transform = graph.transform('mesh')
        transform.update(translation=[.2, .2, .2], pivot=[.4, .5, .6], scale=[1.5, 2, 2.5])
        graph.set_transform('mesh', transform)
        before = np.asarray(graph.transform('mesh', space='world'))
        preview = preview_snap(graph, 'mesh', operation='translation', step=1,
                               origin=[0, 0, 0], space='world')
        expected_position = np.floor(before[:3, 3] + .5)
        expected_position = np.where(before[:3, 3] < 0, np.ceil(before[:3, 3] - .5), expected_position)
        apply_snap(graph, preview)
        after = np.asarray(graph.transform('mesh', space='world'))
        np.testing.assert_allclose(after[:3, 3], expected_position, atol=1e-7)
        self.assertEqual(graph.transform('mesh')['pivot'], transform['pivot'])

    def test_nonuniform_parent_scale_and_repeated_snap_are_stable(self):
        graph = self.graph()
        parent = node('scaled-parent')
        parent['transform']['scale'] = [2, 3, 4]
        graph.create(parent)
        graph.reparent('mesh', 'scaled-parent', preserve_world=False)
        transform = graph.transform('mesh')
        transform.update(scale=[1.24, 2.26, 3.74], pivot=[.1, .2, .3])
        graph.set_transform('mesh', transform)
        preview = preview_snap(graph, 'mesh', operation='scale', step=.5, space='local')
        self.assertEqual(preview['transform']['scale'], [1.0, 2.5, 3.5])
        apply_snap(graph, preview)
        first = graph.transform('mesh')
        revision = graph.revision
        second = preview_snap(graph, 'mesh', operation='scale', step=.5, space='local')
        self.assertEqual(second['transform']['scale'], first['scale'])
        apply_snap(graph, second)
        self.assertEqual(graph.transform('mesh'), first)
        self.assertEqual(graph.revision, revision + 1)

    def test_rotation_step_handles_values_on_both_sides_of_half_step(self):
        graph = self.graph()
        transform = graph.transform('mesh')
        transform['rotation'] = axis_angle([0, 0, 1], radians(44.999)).tolist()
        graph.set_transform('mesh', transform)
        lower = preview_snap(graph, 'mesh', operation='rotation', step=90, axis='z', space='local')
        np.testing.assert_allclose(lower['transform']['rotation'], [0, 0, 0, 1], atol=1e-7)
        transform = graph.transform('mesh')
        transform['rotation'] = axis_angle([0, 0, 1], radians(45.001)).tolist()
        graph.set_transform('mesh', transform)
        upper = preview_snap(graph, 'mesh', operation='rotation', step=90, axis='z', space='local')
        np.testing.assert_allclose(upper['transform']['rotation'], axis_angle([0, 0, 1], pi / 2), atol=1e-7)
        transform = graph.transform('mesh')
        transform['rotation'] = axis_angle([0, 0, 1], radians(359.999)).tolist()
        graph.set_transform('mesh', transform)
        wrapped = preview_snap(graph, 'mesh', operation='rotation', step=90, axis='z', space='local')
        np.testing.assert_allclose(qmatrix(wrapped['transform']['rotation']), np.eye(3), atol=1e-7)

    def test_stale_preview_and_locked_node_fail_without_partial_change(self):
        graph = self.graph()
        preview = preview_snap(graph, 'mesh', operation='translation', step=1, space='local')
        graph.set_transform('camera', graph.transform('camera'))
        changed = graph.document()
        with self.assertRaises(RigError):
            apply_snap(graph, preview)
        self.assertEqual(graph.document(), changed)
        graph.set_node_flags('mesh', locked=True)
        locked = graph.document()
        with self.assertRaises(RigError):
            preview_snap(graph, 'mesh', operation='translation', step=1, space='local')
        self.assertEqual(graph.document(), locked)

    def test_invalid_steps_and_unrepresentable_world_shear_fail_atomically(self):
        graph = self.graph()
        before = graph.document()
        invalid_steps = (0, -1, float('nan'), float('inf'), True)
        for operation in ('translation', 'scale', 'rotation'):
            for step in invalid_steps:
                with self.subTest(operation=operation, step=step), self.assertRaises(ValueError):
                    preview_snap(graph, 'mesh', operation=operation, step=step, space='local')
                self.assertEqual(graph.document(), before)
        parent = node('nonuniform')
        parent['transform']['scale'] = [2, 1, 1]
        graph.create(parent)
        graph.reparent('mesh', 'nonuniform', preserve_world=False)
        transform = graph.transform('mesh')
        transform['rotation'] = axis_angle([0, 0, 1], .6).tolist()
        graph.set_transform('mesh', transform)
        before = graph.document()
        with self.assertRaises(RigError):
            preview_snap(graph, 'mesh', operation='rotation', step=30, axis='z', space='world')
        self.assertEqual(graph.document(), before)


if __name__ == '__main__':
    unittest.main()
