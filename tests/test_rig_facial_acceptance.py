"""Offline WAV-to-GLB morph displacement acceptance on a small rig fixture."""
import math
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from rig_test_helpers import fixture
from rig_animation import evaluate_animation
from rig_facial import VISEMES, create_morph_target
from rig_gltf import export_gltf, read_gltf
from rig_jobs import save_rig
from rig_lipsync import generate_lipsync
from rig_models import load_rig
from rig_skinning import evaluate_deformation


class FacialAcceptanceTests(unittest.TestCase):
    def test_wav_to_animated_glb_mouth_displacement(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = fixture(directory, animated=False)
            mesh = rig.geometry.meshes[0]
            # The existing blink is not part of the speech fixture.
            mesh.morphs.clear()
            mesh.morph_defaults.clear()
            for index, name in enumerate((*('viseme_' + v for v in VISEMES), 'jawOpen')):
                delta = np.zeros_like(mesh.positions)
                if name != 'viseme_sil':
                    delta[0] = [.002 * (index + 1), -.015 * (index + 1), .003 * (index + 1)]
                mesh = create_morph_target(mesh, name, deltas=delta)
            rig.geometry.meshes[0] = mesh
            # Reload the persisted morph order before creating an ordered weights track.
            save_rig(rig, operation='facial-fixture')
            rig = load_rig(rig.root)

            rate = 8000
            time = np.arange(rate) / rate
            tone = np.where((time >= .2) & (time < .6),
                            .7 * np.sin(2 * math.pi * 300 * time), 0.)
            wav = Path(directory) / 'speech.wav'
            with wave.open(str(wav), 'wb') as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(rate)
                audio.writeframes((tone * 32767).astype('<i2').tobytes())

            clip = generate_lipsync(rig, wav, fps=24)
            rig.clips[clip['id']] = clip
            save_rig(rig, operation='facial-acceptance')
            rig = load_rig(rig.root)
            glb = Path(directory) / 'speech.glb'
            export_gltf(rig, glb)
            doc = read_gltf(glb)
            data = doc.json
            animation = next(a for a in data['animations'] if a['name'] == clip['id'])
            matching = [c for c in animation['channels'] if c['target']['path'] == 'weights'
                        and data['nodes'][c['target']['node']]['name'] == mesh.id]
            self.assertEqual(len(matching), 1)
            channel = matching[0]
            node = data['nodes'][channel['target']['node']]
            gltf_mesh = data['meshes'][node['mesh']]
            names = gltf_mesh['extras']['targetNames']
            self.assertEqual(set(names), set(rig.geometry.meshes[0].morphs))
            primitive = gltf_mesh['primitives'][0]
            base = doc.accessor(primitive['attributes']['POSITION'])
            deltas = {name: doc.accessor(target['POSITION'])
                      for name, target in zip(names, primitive['targets'])}
            sampler = animation['samplers'][channel['sampler']]
            self.assertEqual(sampler['interpolation'], 'LINEAR')
            times = doc.accessor(sampler['input']).ravel()
            weights = doc.accessor(sampler['output']).reshape(len(times), len(names))
            self.assertEqual(len(names), len(primitive['targets']))

            displacements = []
            for seconds in (0., .4, .95):
                with self.subTest(seconds=seconds):
                    sample = {name: np.interp(seconds, times, weights[:, i])
                              for i, name in enumerate(names)}
                    reconstructed = base + sum(sample[name] * deltas[name] for name in names)
                    pose = evaluate_animation(rig, clip['id'], seconds)['pose']
                    native = evaluate_deformation(rig, pose)[mesh.id]['positions']
                    np.testing.assert_allclose(reconstructed, native, atol=2e-6, rtol=1e-6)
                    np.testing.assert_allclose(reconstructed[1], base[1], atol=2e-6)
                    displacements.append(np.linalg.norm(reconstructed[0] - base[0]))
            self.assertLess(displacements[0], 1e-6)
            self.assertGreater(displacements[1], .01)
            self.assertLess(displacements[2], .001)
