"""Actual native skinned geometry and pure timeline checks for Director #29."""
import json
from pathlib import Path
import tempfile
import unittest
import shutil
from unittest.mock import patch
from asset_library import read_source_bytes
from rig_demo import create_demo
from rig_errors import sha256
import numpy as np
from director_assets import build_assets, LAB_PARTS, _bundle_inventory
from director_scene import author_clip, scene_document, evaluate_frame, validate_visibility, _copy_assets, build_performance
from rig_animation import evaluate_animation
from rig_models import load_rig


class DirectorSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        build_assets(cls.root/'assets')
        cls.rigs={actor:load_rig(cls.root/'assets'/('rig-'+actor)) for actor in ['aster','moss']}
        for actor,rig in cls.rigs.items():author_clip(rig,actor)
        cls.scene=scene_document()

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_nonsequential_actual_vertex_evaluation_is_deterministic(self):
        expected={frame:evaluate_frame(self.rigs,self.scene,frame) for frame in [0,60,72,119]}
        for frame in [119,0,72,60]:self.assertEqual(evaluate_frame(self.rigs,self.scene,frame),expected[frame])
        for actor in self.rigs:
            left=np.concatenate([np.asarray(v) for v in expected[0]['actors'][actor]['vertices'].values()])
            right=np.concatenate([np.asarray(v) for v in expected[119]['actors'][actor]['vertices'].values()])
            self.assertGreater(float(np.linalg.norm(right-left,axis=1).max()),.02)

    def test_exact_pickup_to_single_owner_and_camera_visibility(self):
        before=evaluate_frame(self.rigs,self.scene,71)
        pickup=evaluate_frame(self.rigs,self.scene,72)
        after=evaluate_frame(self.rigs,self.scene,96)
        self.assertIsNone(before['key_owner']);self.assertEqual(pickup['key_owner'],'aster')
        self.assertEqual(pickup['key_matrix'],pickup['actors']['aster']['bones']['hand.right'])
        self.assertEqual(after['key_matrix'],after['actors']['aster']['bones']['hand.right'])
        for frame in [0,59,60,72,119]:validate_visibility(evaluate_frame(self.rigs,self.scene,frame))
        self.assertEqual(before['camera'],'investigation')

    def test_shot_segments_match_continuous_native_motion(self):
        for actor,rig in self.rigs.items():
            for segment,offset in [('establish',0),('discovery',2.5)]:
                for time in [0.,.5,2.5]:
                    full=evaluate_animation(rig,actor+'-investigation',time+offset,contacts=False,constraints=False)
                    part=evaluate_animation(rig,actor+'-'+segment,time,contacts=False,constraints=False)
                    self.assertEqual(full['pose']['bones'],part['pose']['bones'])

    def test_bad_frame_and_source_links_rejected(self):
        for frame in [-1,121,True,.5]:
            with self.assertRaises(ValueError):evaluate_frame(self.rigs,self.scene,frame)
        link=self.root/'linked';link.symlink_to(self.root/'assets',target_is_directory=True)
        with self.assertRaises(ValueError):_copy_assets(link,self.root/'copy')

    def test_actual_asset_copy_preserves_source_identities_and_bytes(self):
        destination=self.root/'snapshot'
        _copy_assets(self.root/'assets',destination)
        expected={p.relative_to(self.root/'assets'):p.read_bytes() for p in (self.root/'assets').rglob('*')
                  if p.is_file() and p.name not in {'.rig-aster.rig.lock','.rig-moss.rig.lock'}}
        actual={p.relative_to(destination):p.read_bytes() for p in destination.rglob('*') if p.is_file()}
        self.assertEqual(actual,expected)

    def test_hips_clear_bench_and_pickup_is_over_tabletop(self):
        _, center, size, _ = next(part for part in LAB_PARTS if part[0] == 'workbench-top')
        low, high = np.array(center) - np.array(size)/2, np.array(center) + np.array(size)/2
        for frame in (0, 60, 72, 96, 120):
            sample = evaluate_frame(self.rigs, self.scene, frame)
            hips = np.asarray(sample['actors']['aster']['vertices']['hips'])
            self.assertGreater(hips[:, 2].min(), high[2])
            if frame == 72:
                key = np.asarray(sample['key_matrix'])[:3, 3]
                self.assertTrue(np.all(low[[0, 2]] < key[[0, 2]]))
                self.assertTrue(np.all(key[[0, 2]] < high[[0, 2]]))
                self.assertLess(abs(key[1] - 1.10), .01)

    def test_replaced_rig_rejected_even_with_updated_inventory(self):
        source = self.root / 'replaced'
        shutil.copytree(self.root / 'assets', source)
        shutil.rmtree(source / 'rig-aster')
        create_demo(source / 'rig-aster', 'humanoid', identifier='aster', animate=False)
        with self.assertRaisesRegex(ValueError, 'inventory'):
            build_performance(source, self.root / 'bad-inventory')
        report = json.loads((source / 'assets.json').read_bytes())
        report['inventory'] = [item for item in _bundle_inventory(source)
                               if item['path'] != 'assets.json' and not item['path'].startswith('library/')]
        (source / 'assets.json').write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, 'original actor GLB'):
            build_performance(source, self.root / 'bad-source')

    def test_growth_after_enumeration_spends_actual_budget(self):
        source = self.root / 'growth'
        source.mkdir()
        for name in ('a', 'b'):
            (source / name).write_bytes(b'x')
        limits = []

        def grow(path, limit):
            limits.append(limit)
            path.write_bytes(b'123456')
            return read_source_bytes(path, limit)

        with patch('director_scene.SNAPSHOT_BYTES', 10), patch('asset_library.read_source_bytes', grow):
            with self.assertRaisesRegex(ValueError, 'bounded regular file'):
                _copy_assets(source, self.root / 'bounded')
        self.assertEqual(limits, [10, 4])

    @unittest.skipUnless(shutil.which('blender'), 'Requires Blender for create and reopen')
    def test_build_preserves_inventory_and_captured_receipt(self):
        source = self.root / 'live'
        shutil.copytree(self.root / 'assets', source)
        target = self.root / 'performance'

        def capture(original, destination):
            report = _copy_assets(original, destination)
            (original / 'assets.json').write_bytes(b'{}')
            return report

        with patch('director_scene._copy_assets', capture):
            report = build_performance(source, target)
        snapshot = target / 'assets'
        self.assertEqual(report['source_assets_sha256'], sha256(snapshot / 'assets.json'))
        inventory = json.loads((snapshot / 'assets.json').read_bytes())['inventory']
        for item in inventory:
            if item['path'] not in {'.rig-aster.rig.lock', '.rig-moss.rig.lock'}:
                path = snapshot / item['path']
                self.assertEqual(path.stat().st_size, item['bytes'])
                self.assertEqual(sha256(path), item['sha256'])
        for actor in self.rigs:
            self.assertIn(actor+'-discovery', load_rig(target / ('rig-'+actor)).clips)
