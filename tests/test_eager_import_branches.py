"""Cover eager import branches with AST containers of different shapes."""
import unittest

from test_2d_import_isolation_ast import scan_source


class EagerImportBranchTests(unittest.TestCase):
    def test_eager_branches_and_deferred_method_bodies(self):
        lines = ['class Branches:']
        expected = []

        def add(text, eager_package=None):
            lines.append(text)
            if eager_package is not None:
                expected.append(('fixture.py', len(lines), eager_package))

        def suites(indent, packages, eager):
            add(indent + 'match object():')
            add(indent + '    case _:')
            add(indent + '        import ' + packages[0] + '.types as branch_alias',
                packages[0] if eager else None)
            add(indent + '        import json')
            add(indent + 'try:')
            add(indent + '    raise ExceptionGroup("branches", [ValueError()])')
            add(indent + 'except* ValueError:')
            add(indent + '    from ' + packages[1] + '.linalg import item as branch_alias',
                packages[1] if eager else None)
            add(indent + '    import os')
            add(indent + 'finally:')
            add(indent + '    import ' + packages[2] + '.types as branch_alias',
                packages[2] if eager else None)
            add(indent + '    import pathlib')
            add(indent + 'for item in ():')
            add(indent + '    pass')
            add(indent + 'else:')
            add(indent + '    from ' + packages[3] + '.core import item as branch_alias',
                packages[3] if eager else None)
            add(indent + '    import math')

        suites('    ', ('numpy', 'scipy', 'bpy', 'cadquery'), True)
        add('    def ordinary(self):')
        suites('        ', ('OCP', 'build123d', 'manifold3d', 'trimesh'), False)
        add('    async def asynchronous(self):')
        suites('        ', ('pxr', 'pygltflib', 'numpy', 'scipy'), False)

        findings = scan_source('\n'.join(lines) + '\n', 'fixture.py')
        self.assertEqual(findings, expected)
        self.assertEqual(len(findings), 4)


if __name__ == '__main__':
    unittest.main()
