"""Director two-shot admission into the existing silent-video source contract."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from director_mvp_frames import build_director_mvp_request
from render3d_contracts import frame_times, rational


def png_bytes(color):
    import io
    stream = io.BytesIO()
    Image.new('RGB', (640, 360), color).save(stream, format='PNG')
    return stream.getvalue()


class DirectorMVPFramesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.shots = []
        self.expected = []
        backend = dict(id='blender-cpu', adapter_version='1.0.0', application_version='fixture',
                       executable_sha256='a' * 64, worker_sha256='b' * 64,
                       platform='fixture', engine='cycles', device='cpu')
        for shot_number, color in enumerate(('red', 'blue')):
            shot_id = f'shot-{shot_number + 1}'
            shot_root = self.root / shot_id
            shot_root.mkdir()
            snapshot = hashlib.sha256(f'snapshot-{shot_id}'.encode()).hexdigest()
            request = dict(schema_version=1, kind='render3d-request', id=f'req-{shot_number + 1}',
                project={'id':'project','version':'1.0.0'}, scene={'id':'scene','version':'1.0.0'},
                shot={'id':shot_id,'version':'1.0.0'}, mode='3d',
                snapshot={'path':'snapshot.json','sha256':snapshot,'bytes':17},
                fps={'numerator':24,'denominator':1}, frame_range={'start':0,'end':60},
                source_start={'numerator':0,'denominator':1}, playback_rate={'numerator':1,'denominator':1},
                camera=f'camera-{shot_number + 1}', settings=dict(engine='cycles',device_policy='cpu',device=None,
                allow_cpu_fallback=False,resolution=[640,360],samples=1,seed=0,denoise=False,
                output={'format':'png','bit_depth':8,'passes':['combined'],'alpha':'opaque','color_space':'srgb'},
                exposure=0,view_transform='standard',resources={'memory_bytes':1024**3,'storage_bytes':1024**3,
                'timeout_seconds':60,'workers':1,'max_frames':60}), priority=0,max_attempts=1,
                cache_policy='verify-reuse',destination={'path':'frames','owner_token':f'owner-{shot_number}'})
            images = []
            inventory = {}
            for local in range(60):
                path = f'{shot_id}/{local:06d}.png'
                payload = png_bytes(color if local < 30 else ('white' if color == 'red' else 'black'))
                (self.root / path).write_bytes(payload)
                inventory[local] = path
                images.append({'frame':local,'path':path,'bytes':len(payload),
                    'sha256':hashlib.sha256(payload).hexdigest(),
                    'presentation_time':rational(frame_times(request, local)[0]),
                    'resolution':[640,360],'format':'png','pass_name':'combined'})
            report = {'kind':'render3d-verification','status':'passed',
                'request_sha256':__import__('rig_errors').object_hash(request),
                'snapshot_sha256':snapshot,'settings_sha256':__import__('rig_errors').object_hash(request['settings']),
                'backend':copy.deepcopy(backend),'images':images,
                'decoded_frames':60,'decoded_images':60}
            self.shots.append({'request':request,'report':report,
                'expected_snapshot_sha256':snapshot,'expected_backend':copy.deepcopy(backend),
                'inventory':inventory})
            self.expected.append((request, report))

    def admit(self, shots=None):
        return build_director_mvp_request(self.shots if shots is None else shots, self.root)

    def test_admits_exact_ordered_120_frame_cut_and_silent_h264_request(self):
        request = self.admit()
        self.assertEqual(request['profile'], 'h264-mp4')
        self.assertEqual(request['audio'], {'policy':'forbidden'})
        source = request['source']
        self.assertEqual(source['fps'], {'numerator':24,'denominator':1})
        self.assertEqual((source['width'],source['height'],len(source['frames'])), (640,360,120))
        self.assertEqual([item['index'] for item in source['frames']], list(range(120)))
        self.assertEqual(source['frames'][0]['path'], 'shot-1/000000.png')
        self.assertEqual(source['frames'][59]['path'], 'shot-1/000059.png')
        self.assertEqual(source['frames'][60]['path'], 'shot-2/000000.png')
        self.assertEqual(source['frames'][119]['path'], 'shot-2/000059.png')
        self.assertNotEqual(source['frames'][59]['sha256'], source['frames'][60]['sha256'])

    def test_rejects_swapped_shots_and_inventory_index_errors(self):
        shots = copy.deepcopy(self.shots)
        shots[0]['inventory'], shots[1]['inventory'] = shots[1]['inventory'], shots[0]['inventory']
        with self.assertRaises(ValueError):
            self.admit(shots)
        for change in ('duplicate', 'missing'):
            shots = copy.deepcopy(self.shots)
            if change == 'duplicate':
                shots[0]['inventory'][1] = shots[0]['inventory'][0]
            else:
                del shots[0]['inventory'][1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.admit(shots)

    def test_rejects_report_binding_timing_and_changed_bytes(self):
        mutations = ('foreign_snapshot', 'wrong_request', 'wrong_settings', 'wrong_backend',
                     'wrong_timing', 'extra_pass', 'changed_bytes')
        for mutation in mutations:
            shots = copy.deepcopy(self.shots)
            if mutation == 'foreign_snapshot':
                shots[1]['report']['snapshot_sha256'] = 'c' * 64
            elif mutation == 'wrong_request':
                shots[0]['report']['request_sha256'] = 'd' * 64
            elif mutation == 'wrong_settings':
                shots[0]['report']['settings_sha256'] = 'e' * 64
            elif mutation == 'wrong_backend':
                shots[1]['report']['backend']['device'] = 'gpu'
            elif mutation == 'wrong_timing':
                shots[1]['report']['images'][0]['presentation_time'] = {'numerator':1,'denominator':1}
            elif mutation == 'extra_pass':
                shots[1]['report']['images'][0]['pass_name'] = 'depth'
            else:
                path = self.root / shots[0]['inventory'][0]
                path.write_bytes(path.read_bytes() + b'altered')
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.admit(shots)


if __name__ == '__main__':
    unittest.main()
