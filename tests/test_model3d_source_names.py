"""Source copies whose names Windows or macOS cannot keep apart, through the native importers."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from rig_errors import RigError
from rig_jobs import create_run
from rig_source_snapshot import import_snapshot

POSITIONS = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)


class SourceNameTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def write(self, folder, names):
        """Write a triangle whose buffers have these names; OSError if this disk can't hold them."""
        root = self.root/folder
        root.mkdir()
        payloads = [POSITIONS] + [b'\0'*4]*(len(names)-1)
        for name, data in zip(names, payloads):
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as output:
                output.write(data)
        entry = root/'model.gltf'
        entry.write_text(json.dumps(dict(
            asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=0))])],
            accessors=[dict(bufferView=0, componentType=5126, count=3, type='VEC3', min=[0, 0, 0], max=[1, 1, 0])],
            bufferViews=[dict(buffer=0, byteLength=36)],
            buffers=[dict(uri=name, byteLength=len(data)) for name, data in zip(names, payloads)])))
        return entry

    def refused(self, entry, kept, other, name):
        with self.assertRaises(RigError) as caught:
            import_snapshot(entry)
        report = caught.exception.report
        self.assertEqual((report['code'], report['expected'], report['observed'], report['asset']),
                         ('RIG_PATH', kept, other, name))
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_folders_with_two_spellings_are_refused_on_every_system(self):
        cases = [(('Dir/a', 'dir/b'), 'Dir', 'dir'),
                 (('dir/b', 'Dir/a'), 'dir', 'Dir'),
                 (('x/Dir/y/a', 'x/dir/y/b'), 'x/Dir', 'x/dir'),
                 (('\u00e9/a', 'e\u0301/b'), '\u00e9', 'e\u0301'),
                 (('Stra\u00dfe/a', 'STRASSE/b'), 'Stra\u00dfe', 'STRASSE')]
        for index, (names, kept, other) in enumerate(cases):
            with self.subTest(names=names):
                self.refused(self.write(str(index), names), kept, other, names[1])

    def test_files_and_folders_with_two_spellings_are_refused(self):
        cases = [(('T.bin', 't.bin'), 'T.bin', 't.bin'),
                 (('A', 'a/b'), 'A', 'a'),
                 (('a/b', 'A'), 'a', 'A'),
                 (('x/y/A', 'x/y/a/b'), 'x/y/A', 'x/y/a'),
                 (('MODEL.gltf/a',), 'model.gltf', 'MODEL.gltf')]
        for index, (names, kept, other) in enumerate(cases):
            with self.subTest(names=names):
                try:
                    entry = self.write(str(index), names)
                except OSError:
                    self.skipTest('This disk cannot hold both names.')
                self.refused(entry, kept, other, names[-1])

    def test_refused_names_leave_no_run(self):
        entry = self.write('source', ('Dir/a', 'dir/b'))
        with self.assertRaises(RigError) as caught:
            create_run(entry, self.root/'run')
        self.assertEqual(caught.exception.report['code'], 'RIG_PATH')
        self.assertFalse((self.root/'run').exists())

    def test_obj_material_files_are_covered(self):
        (self.root/'Maps').mkdir()
        (self.root/'Maps/skin.mtl').write_text('newmtl skin\nKd 1 0 0\n')
        (self.root/'maps').mkdir(exist_ok=True)
        (self.root/'maps/eye.mtl').write_text('newmtl eye\nKd 0 1 0\n')
        entry = self.root/'mesh.obj'
        entry.write_text('mtllib Maps/skin.mtl\nmtllib maps/eye.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        self.refused(entry, 'Maps', 'maps', 'maps/eye.mtl')

    def test_ordinary_names_are_kept(self):
        for index, names in enumerate([('dir/a', 'dir/b', 'dir/sub/a'),
                                       ('p/T.bin', 'q/t.bin'),
                                       ('A/a/x', 'A/b/A'),
                                       ('a/a/a', 'a/a/b', 'a/b'),
                                       ('tex/a', 'tex.bin', 'textures/a'),
                                       ('\u00e9/a', '\u00e9/b', 'e/a')]):
            with self.subTest(names=names):
                entry = self.write(str(index), names)
                with import_snapshot(entry) as snapshot:
                    self.assertEqual({record['path'] for record in snapshot.source_records}, {'model.gltf', *names})
                    self.assertEqual((snapshot.root/names[0]).read_bytes(), POSITIONS)

    def test_one_file_read_twice_is_kept_once(self):
        entry = self.write('source', ('dir/a', 'dir/b'))
        document = json.loads(entry.read_text())
        document['buffers'].append(document['buffers'][1])
        entry.write_text(json.dumps(document))
        with import_snapshot(entry) as snapshot:
            self.assertEqual(sorted(record['path'] for record in snapshot.source_records),
                             ['dir/a', 'dir/b', 'model.gltf'])


if __name__ == '__main__':
    unittest.main()
