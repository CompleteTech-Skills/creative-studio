import json
from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / 'assets' / 'rig-viewer'


@unittest.skipUnless(shutil.which('node'), 'Node.js is required for local Three.js camera math')
class QuadViewTests(unittest.TestCase):
    def run_node(self, script):
        result = subprocess.run(
            [shutil.which('node'), '--experimental-default-type=module', '--input-type=module', '-e', script],
            cwd=ROOT, capture_output=True, text=True, check=True, timeout=30)
        return json.loads(result.stdout)

    def test_layout_covers_odd_dimensions_without_overlap_and_resizes(self):
        script = f"""
import {{ layoutQuadViews }} from './assets/rig-viewer/viewer-quad.js';
const dimensions = [[801, 603], [997, 511], [640, 480]];
console.log(JSON.stringify(dimensions.map(([width, height]) => ({{width,height,panes:layoutQuadViews(width,height)}}))));
"""
        cases = self.run_node(script)
        for case in cases:
            width, height, panes = case['width'], case['height'], case['panes']
            self.assertEqual(len(panes), 4)
            self.assertEqual(sum(p['width'] * p['height'] for p in panes), width * height)
            self.assertTrue(all(p['width'] > 0 and p['height'] > 0 for p in panes))
            for pane in panes:
                self.assertGreaterEqual(pane['x'], 0)
                self.assertGreaterEqual(pane['y'], 0)
                self.assertLessEqual(pane['x'] + pane['width'], width)
                self.assertLessEqual(pane['y'] + pane['height'], height)
            for index, a in enumerate(panes):
                for b in panes[index + 1:]:
                    overlap_x = max(0, min(a['x'] + a['width'], b['x'] + b['width']) - max(a['x'], b['x']))
                    overlap_y = max(0, min(a['y'] + a['height'], b['y'] + b['height']) - max(a['y'], b['y']))
                    self.assertEqual(overlap_x * overlap_y, 0)

    def test_cameras_frame_landmarks_and_orthographic_aspect(self):
        script = """
import * as THREE from './assets/rig-viewer/vendor/build/three.module.min.js';
import { createQuadCameras, layoutQuadViews, resizeQuadCamera } from './assets/rig-viewer/viewer-quad.js';
const box = new THREE.Box3(new THREE.Vector3(-2,-1,-3),new THREE.Vector3(2,3,1));
const views = createQuadCameras(THREE, box);
const landmarks = [new THREE.Vector3(-2,-1,-3),new THREE.Vector3(2,3,1),new THREE.Vector3(0,1,-1)];
const panes = layoutQuadViews(801,603);
const projected = views.map(({id,camera},index) => {
  resizeQuadCamera(camera,panes[index].width,panes[index].height);
  resizeQuadCamera(camera,panes[index].height,panes[index].width);
  camera.updateMatrixWorld(); camera.updateProjectionMatrix();
  return {id,points:landmarks.map(point=>point.clone().project(camera).toArray()),
    aspect:camera.aspect,frustumAspect:camera.isOrthographicCamera?(camera.right-camera.left)/(camera.top-camera.bottom):camera.aspect,
    up:camera.up.toArray(),isOrthographic:camera.isOrthographicCamera};
});
console.log(JSON.stringify({projected,layouts:panes}));
"""
        result = self.run_node(script)
        views = result['projected']
        self.assertEqual(len(views), 4)
        self.assertEqual({view['id'] for view in views}, {'perspective', 'front', 'right', 'top'})
        for view in views:
            pane = result['layouts'][next(i for i, item in enumerate(result['layouts']) if item['id'] == view['id'])]
            self.assertAlmostEqual(view['frustumAspect'], pane['height'] / pane['width'], places=6)
            for point in view['points']:
                self.assertTrue(all(-1.001 <= value <= 1.001 for value in point), (view['id'], point))
        ortho = {view['id']: view for view in views if view['id'] != 'perspective'}
        self.assertTrue(all(view['isOrthographic'] for view in ortho.values()))
        self.assertNotEqual(ortho['top']['up'], [0, 1, 0])
        self.assertNotEqual(ortho['top']['up'], [0, 0, 0])
        self.assertEqual(len(result['layouts']), 4)

    def test_viewer_keeps_existing_playback_api(self):
        source = (VIEWER / 'viewer.js').read_text(encoding='utf-8')
        for name in ('sample', 'evaluate', 'selectClip', 'solveIK'):
            self.assertIn(name, source)
        self.assertIn('window.hatchReview', source)


if __name__ == '__main__':
    unittest.main()
