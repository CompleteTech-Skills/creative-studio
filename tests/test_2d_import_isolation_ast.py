"""Static import-time isolation checks for the 2D entry points."""
import ast
from pathlib import Path
import runpy
import sys
import tokenize
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = frozenset(('numpy', 'scipy', 'bpy', 'OCP', 'cadquery',
                       'build123d', 'manifold3d', 'trimesh', 'pxr', 'pygltflib'))
CORE_NAMES = ('hatch.py', 'compose_atlas.py', 'validate_atlas.py', 'production.py',
              'character_decomposition.py', 'state_catalog.py', 'style_registry.py')


def core_scripts():
    scripts = ROOT / 'scripts'
    return [scripts / name for name in CORE_NAMES] + sorted(scripts.glob('decomposition_*.py'))


def scan_source(source, filename):
    findings = []

    class Visitor(ast.NodeVisitor):
        def generic_visit(self, node):
            # Import statements only occur in statement lists, never expressions.
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                    self.visit(child)

        def visit_Import(self, node):
            for alias in node.names:
                package = alias.name.split('.')[0]
                if package in FORBIDDEN:
                    findings.append((filename, node.lineno, package))

        def visit_ImportFrom(self, node):
            if not node.level and node.module:
                package = node.module.split('.')[0]
                if package in FORBIDDEN:
                    findings.append((filename, node.lineno, package))

        # Function bodies are deferred; class bodies and control-flow blocks are not.
        def visit_FunctionDef(self, node):
            pass

        visit_AsyncFunctionDef = visit_FunctionDef

    Visitor().visit(ast.parse(source, filename=str(filename)))
    return findings


def scan_file(path):
    with tokenize.open(path) as source:
        return scan_source(source.read(), path.name)


class ImportIsolationTests(unittest.TestCase):
    def test_synthetic_module_scope_imports(self):
        self.assertEqual(scan_source('import numpy\n', 'fixture.py'),
                         [('fixture.py', 1, 'numpy')])
        source = '''import numpy as np, os
from scipy.linalg import solve as solver
if True:
    import bpy.types as types
try:
    from pxr import Usd
except ImportError:
    from OCP.TopAbs import TopAbs_FACE
class Eager:
    import cadquery as cq
'''
        self.assertEqual(scan_source(source, 'fixture.py'), [
            ('fixture.py', 1, 'numpy'), ('fixture.py', 2, 'scipy'),
            ('fixture.py', 4, 'bpy'), ('fixture.py', 6, 'pxr'),
            ('fixture.py', 8, 'OCP'), ('fixture.py', 10, 'cadquery'),
        ])

    def test_deferred_and_unrelated_imports(self):
        source = '''import numpy_helpers
from .numpy import local
from pathlib import Path

def optional():
    import numpy
    class Deferred:
        from scipy import linalg

async def later():
    import bpy
'''
        self.assertEqual(scan_source(source, 'fixture.py'), [])

    def test_all_forbidden_packages_and_aliases(self):
        for package in ('numpy', 'scipy', 'bpy', 'OCP', 'cadquery',
                        'build123d', 'manifold3d', 'trimesh', 'pxr', 'pygltflib'):
            with self.subTest(package=package):
                self.assertEqual(scan_source(f'import os, {package}.sub as alias\n', 'x.py'),
                                 [('x.py', 1, package)])
                self.assertEqual(scan_source(f'from {package}.sub import thing as alias\n', 'x.py'),
                                 [('x.py', 1, package)])

    def test_real_scripts(self):
        paths = core_scripts()
        self.assertTrue(any(path.name.startswith('decomposition_') for path in paths))
        findings = []
        for path in paths:
            findings.extend(scan_file(path))
        self.assertFalse(findings, '\n'.join(f'{name}:{line}: {package}' for name, line, package in findings))

    def test_clean_scan_does_not_depend_on_cpu_time(self):
        with mock.patch('time.process_time', side_effect=[0.0, 1.0]), \
             mock.patch.dict(self.test_real_scripts.__globals__, {
                 'core_scripts': lambda: [Path('decomposition_fixture.py')],
                 'scan_file': lambda path: [],
             }):
            self.test_real_scripts()

    def test_compatibility_gate_discovers_this_filename(self):
        gate = runpy.run_path(str(ROOT / 'scripts' / 'test_rig_gate.py'))
        with mock.patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
             mock.patch.object(unittest.defaultTestLoader, 'discover', return_value=unittest.TestSuite()) as discover, \
             mock.patch.object(unittest, 'TextTestRunner') as runner:
            runner.return_value.run.return_value.wasSuccessful.return_value = True
            self.assertEqual(gate['main'](), 0)
        self.assertIn(Path(__file__).name, [call.kwargs['pattern'] for call in discover.call_args_list])


if __name__ == '__main__':
    unittest.main()
