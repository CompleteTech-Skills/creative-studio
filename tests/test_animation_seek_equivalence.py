"""Native rig playback must be independent of seek order and reloads."""
from copy import deepcopy
import tempfile
import unittest

import numpy as np
from rig_animation import clip_from_poses, evaluate_animation
from rig_models import load_rig
from rig_skeleton import evaluate_fk, neutral_pose
from rig_skinning import evaluate_deformation
from rig_animation import blend_poses
from rig_test_helpers import fixture


class AnimationSeekEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name, name="seek-fixture")
        rest = neutral_pose(self.rig.skeleton)
        moved = deepcopy(rest)
        moved["bones"][self.rig.skeleton["root"]] = {"translation": [0., 0., 1.]}
        smiling = deepcopy(rest)
        smiling["morphs"] = {"strip": {"blink": .8}}
        clip = clip_from_poses(
            self.rig, "seek-loop", [0., .25, .5, .75, 1.],
            [rest, moved, moved, moved, moved], fps=24, loop=True,
            contacts=[dict(schema_version=1, id="plant", chain="arm", start=.25,
                           end=.75, target=[0., 1., 0.], kind="hand")],
            events=[dict(schema_version=1, type="foot_contact", target="foot.left", time=.25),
                    dict(schema_version=1, type="release", target="foot.left", time=.75)])
        face = clip_from_poses(self.rig, "face-overlay", [0., .5, 1.],
                               [rest, smiling, smiling], fps=24, loop=True)
        self.rig.clips[clip["id"]] = clip
        self.rig.clips[face["id"]] = face
        from rig_jobs import save_rig
        save_rig(self.rig, operation="seek-equivalence-fixture")

    def _sample(self, rig, time):
        base = evaluate_animation(rig, "seek-loop", time, loop=True)
        face = evaluate_animation(rig, "face-overlay", time, loop=True)["pose"]
        pose = blend_poses(rig, base["pose"], face, .5)
        return dict(world=evaluate_fk(rig.skeleton, pose),
                    vertices=evaluate_deformation(rig, pose)["strip"]["positions"],
                    weights=pose["morphs"], contacts=base["contacts"],
                    events=base["events"], root=base["root_motion"])

    def _assert_same(self, expected, actual):
        self.assertEqual(expected["weights"], actual["weights"])
        self.assertEqual(expected["contacts"], actual["contacts"])
        self.assertEqual(expected["events"], actual["events"])
        np.testing.assert_allclose(expected["root"], actual["root"], atol=1e-10, rtol=0)
        self.assertEqual(expected["world"].keys(), actual["world"].keys())
        for joint in expected["world"]:
            np.testing.assert_allclose(expected["world"][joint], actual["world"][joint], atol=1e-9, rtol=0)
        np.testing.assert_allclose(expected["vertices"], actual["vertices"], atol=1e-9, rtol=0)

    def test_sequential_scrub_and_reload_match_native_playback(self):
        # Include both sides of the loop seam and the exact contact boundaries.
        schedule = [0., .249, .25, .251, .5, .749, .75, .751, .999, 1., 1.001]
        expected = {time: self._sample(self.rig, time) for time in schedule}
        self.assertGreater(np.linalg.norm(np.asarray(expected[.5]["root"])), .1)
        self.assertAlmostEqual(expected[.5]["weights"]["strip"]["blink"], .4)
        self.assertEqual(expected[.25]["contacts"][0]["id"], "plant")
        self.assertEqual(expected[.75]["contacts"], [])
        self.assertEqual([event["type"] for event in expected[.25]["events"]], ["foot_contact"])
        self.assertEqual([event["type"] for event in expected[.75]["events"]], ["release"])

        for time in schedule:
            self._assert_same(expected[time], self._sample(self.rig, time))
        order = [1., .75, .25, .999, .5, .25, 1.001, 0., .75, .251, .749]
        for time in order:
            self._assert_same(expected[time], self._sample(self.rig, time))

        # Reload after a partial pass and continue with the same exact schedule.
        for time in schedule[:5]:
            self._sample(self.rig, time)
        reloaded = load_rig(self.rig.root)
        for time in schedule[5:]:
            self._assert_same(expected[time], self._sample(reloaded, time))


if __name__ == "__main__":
    unittest.main()
