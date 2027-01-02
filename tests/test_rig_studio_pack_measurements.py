"""Native inventory coverage for measured studio pack rows."""
import tempfile
import unittest
from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import studio_pack_measurements as measurements
import studio_provenance_ledger as provenance
from rig_models import load_rig


class StudioPackRigMeasurements(unittest.TestCase):
    def test_native_inventory_is_loaded_from_a_real_rig_workspace(self):
        rig_root = ROOT / 'examples' / 'rig-3d' / 'quadruped'
        rig = load_rig(rig_root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provenance_root = root / 'lineage'
            provenance_root.mkdir()
            (provenance_root / 'source.bin').write_bytes(b'source')
            (provenance_root / 'artifact.bin').write_bytes(b'output')
            ledger = root / 'ledger.jsonl'
            provenance.record(ledger, provenance_root, request={'task': 'pack'}, seed=1,
                              references=[{'path': 'source.bin', 'origin': 'fixture'}],
                              transforms={}, outputs=['artifact.bin'])
            image = Image.new('RGBA', (24, 16))
            ImageDraw.Draw(image).rectangle((1, 1, 4, 4), fill=(255, 0, 0, 255))
            ImageDraw.Draw(image).rectangle((9, 1, 12, 4), fill=(255, 0, 0, 255))
            ImageDraw.Draw(image).rectangle((1, 9, 4, 12), fill=(255, 0, 0, 255))
            ImageDraw.Draw(image).rectangle((9, 9, 12, 12), fill=(255, 0, 0, 255))
            ImageDraw.Draw(image).rectangle((17, 9, 20, 12), fill=(255, 0, 0, 255))
            profile = {'schema_version': 1, 'id': 'pack-test',
                       'layout': {'columns': 3, 'cell_width': 8, 'cell_height': 8},
                       'states': [{'id': 'idle', 'frames': 2,
                                   'durations': [100, 100], 'purpose': 'still'},
                                  {'id': 'once', 'frames': 3,
                                   'durations': [100, 100, 100], 'purpose': 'one shot',
                                   'playback': {'mode': 'once'}}]}
            character = {'identity': 'fox', 'atlas': image, 'profile': profile,
                         'reference_palette': [(255, 0, 0)], 'rig_root': rig_root,
                         'ledger': ledger, 'provenance_root': provenance_root}
            measured = measurements.measure_pack([character])[0]['metrics']
        self.assertEqual(measured['mesh_count'], len(rig.geometry.meshes))
        self.assertEqual(measured['bone_count'], len(rig.skeleton['bones']))


if __name__ == '__main__':
    unittest.main()
