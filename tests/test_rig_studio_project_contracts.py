"""Standalone studio project structure and in-memory graph checks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from jsonschema import Draft202012Validator
from studio_project_contracts import schemas, validate_project


def target(name, stage, deps=()):
    return dict(id=name, stage=stage, depends_on=list(deps), inputs=['source/' + name],
                outputs=['output/' + name], resources=dict(max_memory_bytes=1024, max_seconds=60))


def project():
    return dict(schema_version=1, kind='studio-project', project_id='sample', targets=[
        target('export', 'export_bundle', ('rig', 'paint')),
        target('rig', 'rig', ('base',)), target('paint', 'production2d', ('base',)),
        target('base', 'production2d'), target('independent', 'opencad')])


class StudioProjectTests(unittest.TestCase):
    def setUp(self):
        self.schema = schemas()['studio-project.schema.json']
        Draft202012Validator.check_schema(self.schema)

    def reject(self, value, structural=False):
        if structural:
            self.assertFalse(Draft202012Validator(self.schema).is_valid(value))
        with self.assertRaises(ValueError):
            validate_project(value)

    def test_diamond_and_order_are_deterministic_and_nonmutating(self):
        value = project()
        original = deepcopy(value)
        Draft202012Validator(self.schema).validate(value)
        order = validate_project(value)
        self.assertEqual(order, ['base', 'independent', 'paint', 'rig', 'export'])
        self.assertEqual(value, original)
        value['targets'].reverse()
        self.assertEqual(validate_project(value), order)

    def test_all_stages(self):
        value = project()
        for stage in ('opencad', 'geonodes', 'rig', 'lookdev', 'scene3d',
                      'bridge_2d3d', 'production2d', 'export_bundle'):
            value['targets'][0]['stage'] = stage
            validate_project(value)
        value['targets'][0]['stage'] = 'unknown'
        self.reject(value, structural=True)

    def test_invalid_budgets(self):
        for field in ('max_memory_bytes', 'max_seconds'):
            for bad in (0, -1, True, 1.5, 10**30):
                value = project(); value['targets'][0]['resources'][field] = bad
                with self.subTest(field=field, bad=bad): self.reject(value, structural=True)
        value = project(); del value['targets'][0]['resources']
        self.reject(value, structural=True)
        value = project(); value['targets'][0]['resources']['max_seconds'] = 1.0
        self.reject(value)

    def test_paths(self):
        for field in ('inputs', 'outputs'):
            for bad in ('', '/abs', '../up', 'dir/../up', 'C:/drive', r'dir\file', 'x//y', 'NUL.txt'):
                value = project(); value['targets'][0][field] = [bad]
                with self.subTest(field=field, bad=bad): self.reject(value)
            value = project(); del value['targets'][0][field]
            self.reject(value, structural=True)

    def test_relative_path_utf8_byte_limit(self):
        path = '/'.join(['é' * 100] * 5) + 'a' * 19
        self.assertEqual(len(path.encode('utf-8')), 1023)
        for field in ('inputs', 'outputs'):
            with self.subTest(field=field):
                value = project()
                value['targets'][0][field] = [path]
                validate_project(value)
                value['targets'][0][field] = [path + 'a']
                with self.assertRaisesRegex(ValueError, '1023 UTF-8 bytes'):
                    validate_project(value)

    def test_path_component_utf8_byte_limit(self):
        for field in ('inputs', 'outputs'):
            for pattern in ('dir/{}', '{}/file'):
                with self.subTest(field=field, pattern=pattern):
                    value = project()
                    value['targets'][0][field] = [pattern.format('é' * 127 + 'a')]
                    validate_project(value)
                    value['targets'][0][field] = [pattern.format('é' * 128)]
                    self.reject(value)

    def test_hfs_component_limit(self):
        # U+1F82 expands to four BMP characters on HFS+.
        prefix = '\u1f82' * 63
        for field in ('inputs', 'outputs'):
            for pattern in ('dir/{}', '{}/file'):
                with self.subTest(field=field, pattern=pattern):
                    value = project()
                    for suffix in ('', 'abc', '≠≠≠', '😀a'):
                        value['targets'][0][field] = [pattern.format(prefix + suffix)]
                        validate_project(value)
                    for suffix in ('\u1f82', '😀aa'):
                        value['targets'][0][field] = [pattern.format(prefix + suffix)]
                        with self.assertRaisesRegex(ValueError, '255 UTF-16'):
                            validate_project(value)

    def test_graph_errors(self):
        value = project(); value['targets'].append(deepcopy(value['targets'][0])); self.reject(value)
        value = project(); value['targets'][0]['depends_on'].append('missing'); self.reject(value)
        value = project(); value['targets'][3]['depends_on'] = ['export']; self.reject(value)
        value = project(); value['targets'][3]['depends_on'] = ['base']; self.reject(value)
        for output in ('output/rig', 'OUTPUT/RIG', 'output/rig/child', 'output'):
            value = project(); value['targets'][0]['outputs'] = [output]
            with self.subTest(output=output): self.reject(value)
        value = project()
        value['targets'][0]['outputs'] = ['a', 'a-', 'a/child']
        self.reject(value)

    def test_hfs_ignorable_path_characters(self):
        ignorables = (*range(0x200c, 0x2010), *range(0x202a, 0x202f),
                      *range(0x206a, 0x2070), 0xfeff)
        for codepoint in ignorables:
            for field in ('inputs', 'outputs'):
                for pattern in ('dir/a{}b', 'a{}b/file'):
                    with self.subTest(codepoint=codepoint, field=field, pattern=pattern):
                        value = project()
                        value['targets'][0][field] = [pattern.format(chr(codepoint))]
                        with self.assertRaisesRegex(ValueError, 'HFS\\+ ignorable'):
                            validate_project(value)

    def test_hfs_ignorable_output_aliases(self):
        left, right = 'out/ab', 'out/a\u200cb'
        for first, second in ((left, right), (left, right + '/child'),
                              (left + '/child', right)):
            with self.subTest(first=first, second=second):
                value = project()
                value['targets'][0]['outputs'] = [first]
                value['targets'][1]['outputs'] = [second]
                with self.assertRaises(ValueError):
                    validate_project(value)

    def test_casefolded_canonical_output_conflicts(self):
        for left, right in (('out/ß\u0301', 'out/sś'),
                            ('out/\u1fb3\u0323', 'out/\u03b1\u0323\u03b9'),
                            ('out/\u1fb3\u0323', 'out/\u03b1\u03b9\u0323')):
            for first, second in ((left, right), (left, right + '/child'), (left + '/child', right)):
                with self.subTest(first=first, second=second):
                    value = project()
                    value['targets'][0]['outputs'] = [first]
                    value['targets'][1]['outputs'] = [second]
                    with self.assertRaisesRegex(ValueError, 'conflicting output ownership'):
                        validate_project(value)


if __name__ == '__main__':
    unittest.main()
