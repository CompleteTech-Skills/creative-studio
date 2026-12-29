"""Acceptance coverage for streamed mesh production and cache recovery."""
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from rig_gltf import read_gltf
from streaming_media_io import write_glb
from studio_artifact_cache import ArtifactCache, cache_key


class StreamedCacheAcceptanceTests(unittest.TestCase):
    def test_interrupted_rebuild_and_lru_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            cache_dir = work / 'cache'
            meshes = {
                'a': ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], b'A'),
                'b': ([[2, 0, 0], [3, 0, 0], [2, 1, 0]], [2, 0, 1], b'B'),
                'c': ([[4, 0, 0], [5, 0, 0], [4, 1, 0]], [1, 2, 0], b'C'),
            }
            keys = {name: cache_key('mesh.build', {}, {'mesh': name}, '1') for name in meshes}
            document = {
                'asset': {'version': '2.0'},
                'buffers': [{'byteLength': 41}],
                'bufferViews': [
                    {'buffer': 0, 'byteOffset': 0, 'byteLength': 36, 'target': 34962},
                    {'buffer': 0, 'byteOffset': 36, 'byteLength': 3, 'target': 34963},
                    {'buffer': 0, 'byteOffset': 40, 'byteLength': 1},
                ],
                'accessors': [
                    {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
                    {'bufferView': 1, 'componentType': 5121, 'count': 3, 'type': 'SCALAR'},
                ],
                'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
            }

            def segments(name):
                positions, indices, marker = meshes[name]
                return [struct.pack('<9f', *(value for point in positions for value in point)),
                        bytes(indices), marker]

            def build(name, path):
                offsets = []
                size = write_glb(path, document, iter(segments(name)), on_segment=offsets.append)
                self.assertEqual(offsets, [0, 36, 40])
                self.assertEqual(size, path.stat().st_size)
                return path.read_bytes()

            def verify(name, path, expected):
                self.assertEqual(path.read_bytes(), expected)
                parsed = read_gltf(path)
                primitive = parsed.json['meshes'][0]['primitives'][0]
                self.assertEqual(parsed.accessor(primitive['attributes']['POSITION']).tolist(), meshes[name][0])
                self.assertEqual(parsed.accessor(primitive['indices']).ravel().tolist(), meshes[name][1])
                parts = segments(name)
                self.assertEqual(parsed.buffers[0], parts[0] + parts[1] + b'\0' + parts[2])
                self.assertTrue(expected.endswith(parsed.buffers[0] + b'\0' * 3))

            cache = ArtifactCache(cache_dir, max_bytes=100000, max_entries=2)
            originals = {}
            for name in 'ab':
                path = work / (name + '.glb')
                originals[name] = build(name, path)
                self.assertTrue(cache.put(keys[name], {'mesh.glb': path}))

            cache = ArtifactCache(cache_dir, max_bytes=100000, max_entries=2)
            published = work / 'published'
            self.assertIsNotNone(cache.fetch(keys['a'], published))  # Touch a after reopening.
            verify('a', published / 'mesh.glb', originals['a'])
            c_path = work / 'c.glb'
            originals['c'] = build('c', c_path)
            self.assertTrue(cache.put(keys['c'], {'mesh.glb': c_path}))
            missing = work / 'missing'
            self.assertIsNone(cache.fetch(keys['b'], missing))
            self.assertFalse(missing.exists())
            self.assertEqual(cache.stats()['entries'], 2)
            for name in 'ac':
                target = work / ('restored-' + name)
                self.assertIsNotNone(cache.fetch(keys[name], target))
                verify(name, target / 'mesh.glb', originals[name])

            seen = []
            def broken():
                yield segments('b')[0]
                raise RuntimeError('interrupted producer')

            with self.assertRaisesRegex(RuntimeError, 'interrupted producer'):
                write_glb(published / 'mesh.glb', document, broken(), on_segment=seen.append)
            self.assertEqual(seen, [0])
            verify('a', published / 'mesh.glb', originals['a'])
            self.assertIsNone(cache.fetch(keys['b'], missing))
            self.assertFalse(missing.exists())

            retry = work / 'retry.glb'
            self.assertEqual(build('b', retry), originals['b'])
            self.assertTrue(cache.put(keys['b'], {'mesh.glb': retry}))
            records = cache.fetch(keys['b'], missing)
            self.assertIsNotNone(records)
            self.assertEqual(records['mesh.glb']['bytes'], len(originals['b']))
            self.assertEqual(records['mesh.glb']['sha256'], hashlib.sha256(originals['b']).hexdigest())
            verify('b', missing / 'mesh.glb', originals['b'])
            verify('a', published / 'mesh.glb', originals['a'])


if __name__ == '__main__':
    unittest.main()
