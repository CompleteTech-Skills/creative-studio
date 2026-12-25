"""The documented environments, tools and gate commands match this checkout."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ('README.md', 'CONTRIBUTING.md')
ANCHOR = re.compile(r'\]\((?!\w+://)([^)#\s]*)#([^)\s]+)\)')
# Tools that no command or gate runs yet; the matrix must not present it as usable.
PLANNED = ('OpenSCAD', 'FreeCAD', 'CadQuery/OCP', '`usd-core`')


def read(relative):
    return (ROOT / relative).read_text(encoding='utf-8')


def section(document, heading):
    """Return the text from a heading to the next one of the same or a higher level."""
    level = len(heading) - len(heading.lstrip('#'))
    _, found, rest = read(document).partition('\n' + heading + '\n')
    if not found:
        raise AssertionError(document + ' has no section ' + heading)
    return re.split(r'(?m)^#{1,%d} ' % level, rest, maxsplit=1)[0]


def anchors(text):
    """Name each heading the way GitHub does; these headings are all different."""
    text = re.sub(r'(?ms)^```.*?^```$', '', text)
    return {re.sub(r'[^\w\- ]', '', title.strip().lower()).replace(' ', '-')
            for title in re.findall(r'(?m)^#{1,6} (.+)$', text)}


def pins(relative):
    return dict(re.findall(r'(?m)^([A-Za-z0-9_.-]+)==(\S+)$', read(relative)))


def usage(script):
    environment = dict(os.environ, COLUMNS='1000')
    return subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--help'], check=True,
                          capture_output=True, text=True, env=environment).stdout


class DependencyDocumentTests(unittest.TestCase):
    def setUp(self):
        self.matrix = section('README.md', '### Environments and optional tools')
        self.gates = section('CONTRIBUTING.md', '## Test environments and gates')

    def test_links_to_sections_resolve(self):
        # tests/test_markdown_links.py checks that the linked files exist, but not their sections.
        for document in DOCUMENTS:
            links = ANCHOR.findall(read(document))
            self.assertTrue(links, document)
            for path, anchor in links:
                with self.subTest(document=document, anchor=anchor):
                    self.assertIn(anchor, anchors(read(path or document)))

    def test_named_environments_exist_and_stay_separate(self):
        named = set(re.findall(r'requirements[\w-]*\.txt', self.matrix + self.gates))
        self.assertLessEqual({'requirements-delivery.txt', 'requirements-rig.txt',
                              'requirements-rig-test.txt'}, named)
        for name in sorted(named):
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())
        minimal, full = pins('requirements-delivery.txt'), pins('requirements-rig-test.txt')
        self.assertFalse({'numpy', 'pygltflib', 'simplejpeg'} & set(minimal))
        self.assertTrue([name for name in minimal if full.get(name, minimal[name]) != minimal[name]],
                        'the pins agree now, so README.md can stop keeping these environments apart')

    def test_every_gate_and_scope_is_documented_as_it_runs(self):
        gates = set(re.search(r'\{([^}]+)\}', usage('test_rig_gate.py')).group(1).split(','))
        self.assertEqual(set(re.findall(r'`python scripts/test_rig_gate\.py ([\w-]+)`', self.gates)), gates)
        help_text = usage('verify_public_delivery.py')
        scopes = set(re.search(r'--test-scope \{([^}]+)\}', help_text).group(1).split(','))
        commands = re.findall(r'`python scripts/verify_public_delivery\.py ([^`]+)`', self.gates)
        self.assertEqual({re.search(r'--test-scope (\w+)', command).group(1) for command in commands}, scopes)
        for option in set(re.findall(r'--[a-z-]+', ' '.join(commands))) | {'--render', '--video'}:
            with self.subTest(option=option):
                self.assertIn(option, help_text)

    def test_documented_switches_are_read_by_the_tests(self):
        sources = '\n'.join(path.read_text(encoding='utf-8') for path in (ROOT / 'tests').glob('test_*.py')
                            if path != Path(__file__).resolve())
        switches = set(re.findall(r'HATCH_\w+_TEST\b', self.gates))
        self.assertTrue(switches)
        for switch in sorted(switches):
            with self.subTest(switch=switch):
                self.assertRegex(sources, re.escape(switch) + r"'\)\s*==\s*'1'")

    def test_external_tool_versions_match_the_pinned_setup(self):
        workflow = read('.github/workflows/rig-3d.yml')
        blender = re.search(r'blender-(\d+\.\d+\.\d+)-linux', workflow).group(1)
        node = re.search(r"node-version: '(\d+)", workflow).group(1)
        validator = json.loads(read('tools/rig/package.json'))['dependencies']['gltf-validator']
        self.assertIn(f'| Blender | {blender} LTS |', self.matrix)
        self.assertIn(f'| Node {node}, validator {validator} |', self.matrix)

    def test_planned_tools_are_not_presented_as_usable(self):
        rows = [line for line in self.matrix.splitlines() if any(name in line for name in PLANNED)]
        self.assertEqual(len(rows), 1)
        for name in PLANNED:
            self.assertIn(name, rows[0])
        self.assertIn('no command or gate here runs them', rows[0])


if __name__ == '__main__':
    unittest.main()
