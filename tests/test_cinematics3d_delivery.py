"""Synthetic opaque PNG admission from composited cinematic frames."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import cinematics3d_delivery as delivery
from rig_errors import RigError

FPS = {'numerator': 24000, 'denominator': 1001}


def time(frame, ticks=0):
    return {'frame': frame, 'ticks': ticks, 'ticks_per_frame': 1000000}


def shot(identifier, start, end):
    value = json.loads((ROOT / 'examples/cinematics3d/shot.json').read_text())
    value.update(id=identifier, fps=FPS, start=start, end=end)
    return value


class CinematicPngDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cinematics3d-delivery-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inventory = []
        for index in range(8):
            name = 'frame-%02d.png' % index
            path = self.root / name
            image = Image.new('RGB', (64, 48), (20 + index * 19, 70, 110))
            image.paste((220, 180, 40), (index * 5, 10, index * 5 + 10, 30))
            image.save(path)
            self.inventory.append({'global_frame': index, 'path': name,
                                   'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})

    def deliver(self, kind, inventory=None):
        if kind == 'cut':
            outgoing, incoming = shot('shot-a', time(0), time(4)), shot('shot-b', time(4), time(8))
            transition = {'type': 'cut', 'duration': time(0)}
        else:
            outgoing = shot('shot-a', time(0), time(5, 500000))
            incoming = shot('shot-b', time(2, 500000), time(8))
            transition = {'type': 'dissolve', 'duration': time(3)}
        ranges = [(time(2), time(20)), (time(3), time(20))]
        return delivery.build_delivery(self.root, outgoing, incoming, transition, ranges,
                                       self.inventory if inventory is None else inventory)

    def test_fractional_rate_cut_and_dissolve_keep_exact_rate_and_mapping(self):
        for kind in ('cut', 'dissolve'):
            with self.subTest(kind=kind):
                mapping, request = self.deliver(kind)
                self.assertEqual(request['source']['fps'], FPS)
                self.assertEqual(request['source']['origin'], 'synthetic')
                self.assertEqual(len(request['source']['frames']), 8)
                self.assertEqual([item['global_frame'] for item in mapping], list(range(8)))
                self.assertEqual([item['shot_id'] for item in mapping[0]['contributors']], ['shot-a'])
                self.assertEqual([item['shot_id'] for item in mapping[-1]['contributors']], ['shot-b'])
                if kind == 'dissolve':
                    overlap = next(item for item in mapping if item['global_frame'] == 3)
                    self.assertEqual([item['shot_id'] for item in overlap['contributors']], ['shot-a', 'shot-b'])

    def test_rejects_omitted_reordered_duplicated_and_changed_inventory_frames(self):
        variants = {}
        variants['omitted'] = self.inventory[:-1]
        variants['reordered'] = [self.inventory[1], self.inventory[0], *self.inventory[2:]]
        variants['duplicated'] = [*self.inventory[:4], self.inventory[3], *self.inventory[4:]]
        changed = deepcopy(self.inventory)
        changed[3]['sha256'] = '0' * 64
        variants['changed'] = changed
        for label, inventory in variants.items():
            with self.subTest(label=label), self.assertRaises((RigError, ValueError)):
                self.deliver('dissolve', inventory)
