"""Offline tests for the deliberately limited MaterialX interchange."""
import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from lookdev_contracts import validate_resource, canonical_bytes
from rig_errors import RigError
from test_lookdev_contracts import material
from lookdev_materialx import export_material, import_material, MAX_XML_BYTES


class MaterialXTests(unittest.TestCase):
    def fixture(self):
        value = material()
        value['surface'].update(base_color=[0.13, 0.42, 0.91, 1], metallic=.37,
                                roughness=.19, ior=1.72, transmission=.31,
                                clearcoat={'weight': .62, 'roughness': .27},
                                specular={'strength': .8, 'color': [.9, .8, .7]})
        return value

    def test_roundtrip_and_stable_xml(self):
        value = self.fixture()
        xml = export_material(value)
        self.assertEqual(xml, export_material(copy.deepcopy(value)))
        self.assertIn(b'<surfacematerial', xml)
        self.assertIn(b'type="surfaceshader" nodename="surface"', xml)
        result = import_material(xml)
        validate_resource(result)
        for key in ('base_color', 'metallic', 'roughness', 'ior', 'transmission', 'clearcoat', 'specular'):
            self.assertEqual(result['surface'][key], value['surface'][key])
        self.assertEqual(xml, export_material(result))

    def test_reject_broken_or_unsupported_graph(self):
        xml = export_material(self.fixture())
        mutations = [xml.replace(b'nodename="surface"', b'nodename="missing"'),
                     xml.replace(b'name="metalness" type="float" value=', b'name="metalness" type="float" nodename="image" value='),
                     xml.replace(b'name="metalness"', b'name="unknown"'),
                     xml.replace(b'type="color3"', b'type="float"', 1),
                     xml.replace(b'</materialx>', b'<image name="tex" type="color3"/></materialx>'),
                     xml.replace(b'</materialx>', b'unexpected</materialx>'),
                     xml.replace(b'name="base" type="float" value="1"', b'name="base" type="float" value="7"')]
        for data in mutations:
            with self.subTest(data=data), self.assertRaises(RigError): import_material(data)

    def test_document_size_boundary(self):
        xml = export_material(self.fixture())
        padded = xml + b' ' * (MAX_XML_BYTES - len(xml))
        self.assertEqual(import_material(padded)['surface']['roughness'], .19)
        for data in (b'', padded + b' '):
            with self.subTest(size=len(data)), self.assertRaises(RigError) as error:
                import_material(data)
            self.assertEqual(error.exception.report['code'], 'MATERIALX_SIZE')

    def test_reject_unsafe_xml(self):
        xml = export_material(self.fixture())
        dtd = b'<!DOCTYPE materialx [<!ENTITY weight "1">]>\n'
        unsafe = xml.replace(b'<materialx ', dtd + b'<materialx ', 1)
        unsafe = unsafe.replace(b'name="base" type="float" value="1"',
                                b'name="base" type="float" value="&weight;"', 1)
        with self.assertRaises(RigError) as error:
            import_material(unsafe)
        self.assertEqual(error.exception.report['code'], 'MATERIALX_XML')

        include = (b'<xi:include xmlns:xi="http://www.w3.org/2001/XInclude" '
                   b'href="../x"/>')
        unsafe = xml.replace(b'</standard_surface>', include + b'</standard_surface>', 1)
        with self.assertRaises(RigError) as error:
            import_material(unsafe)
        self.assertEqual(error.exception.report['code'], 'MATERIALX_INPUT')

    def test_unsupported_material_features_rejected(self):
        for change in (lambda m: m['surface'].update(opacity=.5, alpha_mode='BLEND'),
                       lambda m: m['surface'].update(sheen={'weight': .4, 'color': [1,1,1], 'roughness': .5}),
                       lambda m: m['surface']['clearcoat'].update(normal={}),
                       lambda m: m.update(variants={'x': {}})):
            value = self.fixture(); change(value)
            with self.assertRaises(RigError): export_material(value)

    def run_cli(self, action, src, dst):
        return subprocess.run([sys.executable, str(ROOT / 'scripts/lookdev_materialx.py'), action,
                               '--input', str(src), '--output', str(dst)],
                              capture_output=True, text=True, timeout=10)

    def test_cli_preserves_existing_outputs(self):
        value = self.fixture()
        for action, payload in [('export', canonical_bytes(value)), ('import', export_material(value))]:
            for target in ('existing', 'source', 'hardlink', 'symlink'):
                with self.subTest(action=action, target=target), tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / 'source'
                    dst = Path(tmp) / target
                    src.write_bytes(payload)
                    if target == 'existing':
                        dst.write_bytes(b'previous output')
                    elif target == 'hardlink':
                        dst.hardlink_to(src)
                    elif target == 'symlink':
                        try:
                            dst.symlink_to(src)
                        except OSError as exc:
                            if os.name == 'nt' and exc.winerror == 1314:
                                self.skipTest('Creating symbolic links requires privileges')
                            raise
                    original = dst.read_bytes()
                    run = self.run_cli(action, src, dst)
                    self.assertEqual(src.read_bytes(), payload)
                    self.assertEqual(dst.read_bytes(), original)
                    self.assertEqual(run.returncode, 1)
                    self.assertNotIn('Traceback', run.stderr)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'Named pipes require mkfifo')
    def test_cli_rejects_fifo_without_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'pipe'
            dst = Path(tmp) / 'result.json'
            os.mkfifo(src)
            run = self.run_cli('import', src, dst)
            self.assertEqual(run.returncode, 1)
            self.assertIn('regular', run.stderr)
            self.assertFalse(dst.exists())

    def test_cli_xml_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.mtlx'
            dst = Path(tmp) / 'result.json'
            xml = export_material(self.fixture()).ljust(MAX_XML_BYTES)
            src.write_bytes(xml + b' ')
            run = self.run_cli('import', src, dst)
            self.assertEqual(run.returncode, 1)
            self.assertFalse(dst.exists())
            src.write_bytes(xml)
            run = self.run_cli('import', src, dst)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(dst.read_bytes(), canonical_bytes(import_material(xml)))

    def test_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'source.json'; xml = root/'material.mtlx'; result = root/'result.json'
            source.write_bytes(canonical_bytes(self.fixture()))
            for action, src, dst in [('export', source, xml), ('import', xml, result)]:
                run = self.run_cli(action, src, dst)
                self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(import_material(xml.read_bytes())['surface']['roughness'], .19)
