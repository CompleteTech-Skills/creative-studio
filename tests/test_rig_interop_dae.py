import tempfile
import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from interop_dae import read_dae
from rig_errors import RigError


def document(values='0 0 0 100 0 0 0 0 100', unit='0.01', axis='Z_UP',
             stride='3', count='1', indices='0 4 1 4 2 4', extra=''):
    return f'''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
    <asset><unit meter="{unit}"/><up_axis>{axis}</up_axis></asset>
    <library_geometries><geometry id="g"><mesh>
    <source id="pos"><float_array id="array" count="9">{values}</float_array>
    <technique_common><accessor source="#array" count="3" stride="{stride}">
    <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
    </accessor></technique_common></source>
    <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles count="{count}"><input semantic="VERTEX" source="#verts" offset="0"/>
    <input semantic="NORMAL" source="#normal" offset="1"/><p>{indices}</p></triangles>
    </mesh></geometry></library_geometries>{extra}</COLLADA>'''


class DaeTests(unittest.TestCase):
    def read(self, text, **kwargs):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mesh.dae'
            path.write_text(text, encoding='utf-8')
            return read_dae(path, **kwargs)

    def test_units_axes_and_winding(self):
        a = self.read(document()).meshes[0]
        b = self.read(document(values='0 0 0 1 0 0 0 1 0', unit='1', axis='Y_UP')).meshes[0]
        np.testing.assert_allclose(a.positions, b.positions)
        np.testing.assert_array_equal(a.triangles, [[0, 1, 2]])
        np.testing.assert_array_equal(a.triangles, b.triangles)

    def test_reject_invalid_mesh(self):
        for text in (document(stride='2'), document(indices='0 0 1 0'),
                     document(count='999999999'), document(indices='0 0 1 0 9 0'),
                     document().replace('#pos', '../other.dae#pos')):
            with self.subTest(text=text), self.assertRaises((ValueError, RigError)):
                self.read(text)

    def test_reject_unsafe_xml_and_scene(self):
        for text in ('<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><COLLADA>&e;</COLLADA>',
                     document(extra='<library_visual_scenes><visual_scene><node><translate>1 2 3</translate></node></visual_scene></library_visual_scenes>'),
                     document(extra='<library_controllers/>')):
            with self.subTest(text=text), self.assertRaises((ValueError, RigError)):
                self.read(text)

    def test_accessor_offset_stride_and_millimetres(self):
        text = document(values='9 0 0 0 8 1000 0 0 8 0 0 1000 8', unit='0.001')
        text = text.replace('count="9"', 'count="13"').replace('count="3" stride="3"', 'count="3" offset="1" stride="4"')
        mesh = self.read(text).meshes[0]
        np.testing.assert_allclose(mesh.positions, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])

    def test_reject_external_resources_and_size_limit(self):
        for text in (document(extra='<library_images><image id="i"><init_from>../image.png</init_from></image></library_images>'),
                     document().replace('source="#normal"', 'source="other.dae#normal"')):
            with self.assertRaises((ValueError, RigError)):
                self.read(text)
        with self.assertRaises((ValueError, RigError)):
            self.read(document(), limits={'source_bytes': 8})
