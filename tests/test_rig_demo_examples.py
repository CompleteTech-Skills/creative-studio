"""The committed winged-creature example must match the engine that ships with it."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
import zipfile

import numpy as np

from rig_animation import evaluate_animation
from rig_errors import sha256
from rig_import import load_character_model
from rig_models import RigAsset, load_rig, rig_signature
from rig_skinning import evaluate_deformation

EXAMPLES = Path(__file__).resolve().parents[1]/'examples/rig-3d'
ARCHIVE = EXAMPLES/'packages/winged-creature.zip'
LIMIT_M = .001


def read_report(path):
    return json.loads(path.read_text(encoding='utf-8'))


class WingedCreatureExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = EXAMPLES/'winged-creature'
        cls.rig = load_rig(cls.root)
        cls.walk = cls.rig.clips['walk']

    def largest_difference(self, first, second):
        """Largest distance between matching vertices of two evaluated (rig, clip, time, options)."""
        shapes = [evaluate_deformation(rig, evaluate_animation(rig, clip, time, **options)['pose'])
                  for rig, clip, time, options in (first, second)]
        self.assertEqual(shapes[0].keys(), shapes[1].keys())
        return max(float(np.linalg.norm(shapes[0][name]['positions']-shapes[1][name]['positions'], axis=1).max())
                   for name in shapes[0])

    def test_exported_walk_matches_the_live_walk(self):
        # Play only the channels of the file, as any other program would.
        imported = load_character_model(self.root/'exports/character.glb')
        manifest = deepcopy(self.rig.manifest)
        manifest['skeleton'] = imported.skeleton
        manifest['controllers'] = dict(ik=[], constraints=[])
        exported = RigAsset(manifest, imported.geometry, imported.weights, imported.clips)
        for fraction in (0., .37, .73):  # the times of the browser comparison
            time = self.walk['duration']*fraction
            with self.subTest(time=time):
                self.assertLess(self.largest_difference((self.rig, self.walk, time, {}),
                                                        (exported, exported.clips['walk'], time, {})), LIMIT_M)

    def test_walk_keys_match_its_live_contacts(self):
        # A difference here is a jump of the knees whenever a foot plants or lifts.
        self.assertTrue(self.walk['contacts'])
        times = sorted({time for track in self.walk['tracks'] for time in track['times']})
        worst = max(self.largest_difference((self.rig, self.walk, time, {}),
                                            (self.rig, self.walk, time, dict(contacts=False))) for time in times)
        self.assertLess(worst, LIMIT_M)

    def test_viewer_archive_and_reports_belong_to_the_current_export(self):
        current = rig_signature(self.rig.manifest)
        model = (self.root/'exports/character.glb').read_bytes()
        self.assertEqual((self.root/'review-ui/character.glb').read_bytes(), model)
        with zipfile.ZipFile(ARCHIVE) as package:
            self.assertEqual(package.read('exports/character.glb'), model)
            self.assertEqual(json.loads(package.read('inventory.json'))['rig_sha256'], current)
        for name in ('job.json', 'review-ui/review.json', 'validation/export.json', 'validation/blender.json',
                     'validation/blender-preview.json', 'preview/frames/frames.json'):
            with self.subTest(file=name):
                self.assertEqual(read_report(self.root/name)['rig_sha256'], current)
        blender = read_report(self.root/'validation/blender.json')
        self.assertEqual(blender['sha256'], sha256(self.root/'exports/character.blend'))
        self.assertEqual(blender['roundtrip_sha256'], sha256(self.root/'exports/character.roundtrip.glb'))
        entry, = [item for item in read_report(EXAMPLES/'acceptance.json')['fixtures']
                  if item['name'] == 'winged-creature']
        self.assertEqual(entry['rig_sha256'], current)
        self.assertEqual(entry['archive']['sha256'], sha256(ARCHIVE))


if __name__ == '__main__':
    unittest.main()
