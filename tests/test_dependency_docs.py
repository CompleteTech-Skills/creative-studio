"""The documented environments, tools and gate commands match this checkout."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ('README.md', 'CONTRIBUTING.md', 'docs/setup.md')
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
        self.matrix = section('docs/setup.md', '## Environments and optional tools')
        self.gates = section('CONTRIBUTING.md', '## Test environments and gates')

    def test_end_vision_python_versions_match_environments(self):
        intro = read('references/end-vision-index.md').split('## ', 1)[0]
        text = ' '.join(intro.split())
        self.assertIn('Python 3.12', text)
        self.assertIn('Python 3.11+', text)
        self.assertIn('Python 3.10+', text)
        self.assertRegex(text, r'Python 3\.10\+[^.]*2D')
        self.assertRegex(text, r'Python 3\.11\+[^.]*requirements-rig\.txt')

    def test_links_to_sections_resolve(self):
        # tests/test_markdown_links.py checks that the linked files exist, but not their sections.
        for document in DOCUMENTS:
            links = ANCHOR.findall(read(document))
            self.assertTrue(links, document)
            for path, anchor in links:
                with self.subTest(document=document, anchor=anchor):
                    target = (Path(document).parent / path) if path else Path(document)
                    self.assertIn(anchor, anchors((ROOT / target).read_text(encoding='utf-8')))

    def test_spine_export_links_to_its_guide_from_decomposition(self):
        table = section('docs/capabilities.md', '## Decomposition')
        rows = [row for row in table.splitlines() if '`export_spine_json.py`' in row]
        self.assertEqual(len(rows), 1)
        guide = '../references/character-decomposition.md'
        anchor = 'export-to-spine-compatible-json'
        self.assertIn((guide, anchor), ANCHOR.findall(rows[0]))
        self.assertIn(anchor, anchors(read(Path('docs') / guide)))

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
                        'the pins agree now, so docs/setup.md can stop keeping these environments apart')

    def test_every_gate_and_scope_is_documented_as_it_runs(self):
        gates = set(re.search(r'\{([^}]+)\}', usage('test_rig_gate.py')).group(1).split(','))
        self.assertEqual(set(re.findall(r'python scripts/test_rig_gate\.py ([\w-]+)', self.gates)), gates)
        help_text = usage('verify_public_delivery.py')
        scopes = set(re.search(r'--test-scope \{([^}]+)\}', help_text).group(1).split(','))
        commands = re.findall(r'`python scripts/verify_public_delivery\.py ([^`]+)`', self.gates)
        self.assertEqual({re.search(r'--test-scope (\w+)', command).group(1) for command in commands}, scopes)
        for option in set(re.findall(r'--[a-z-]+', ' '.join(commands))) | {'--render', '--video'}:
            with self.subTest(option=option):
                self.assertIn(option, help_text)

    def test_documented_switches_are_read_by_the_tests(self):
        sources = '\n'.join(path.read_text(encoding='utf-8') for path in (ROOT / 'tests').rglob('test_*.py')
                            if path != Path(__file__).resolve())
        switches = set(re.findall(r"(?:environ\.get|os\.getenv)\(\s*['\"](HATCH_\w+)['\"]\s*\)\s*==\s*['\"]1['\"]", sources))
        documented = set(re.findall(r'`(HATCH_\w+)`', self.gates))
        self.assertTrue(switches)
        self.assertLessEqual(switches, documented)
        # Only the first two cells of switch rows name switches, not their auxiliary variables.
        rows = [line.split('|') for line in self.gates.splitlines() if line.startswith('| `HATCH_')]
        listed = set(re.findall(r'HATCH_\w+', ' '.join(row[1] for row in rows)))
        self.assertEqual(listed, switches)

    def test_lookdev_style_switch_documents_native_setup(self):
        workflow = ".github/workflows/lookdev-styles.yml"
        row = next((line for line in self.gates.splitlines()
                    if line.startswith("| `HATCH_LOOKDEV_STYLE_TEST` |")), "")
        self.assertIn(f"]({workflow})", row)
        setup = row.split("|")[3]
        decoder = re.search(r"OpenEXR==[0-9.]+", read(workflow)).group()
        for requirement in ("HATCH_BLENDER", "HATCH_LOOKDEV_BLENDER_PYTHONPATH", decoder):
            self.assertIn(f"`{requirement}`", setup)

    def test_foreground_switch_documents_native_setup(self):
        workflow = '.github/workflows/decomposition-foreground.yml'
        row = next((line for line in self.gates.splitlines()
                    if line.startswith('| `HATCH_FOREGROUND_BACKEND_TEST` |')), '')
        self.assertIn(f']({workflow})', row)
        setup = row.split('|')[3]
        self.assertIn('Linux', setup)
        self.assertIn('procfs', setup)
        self.assertIn('`requirements-foreground.txt`', setup)
        for name in ('HATCH_FOREGROUND_WEIGHTS', 'HATCH_FOREGROUND_PENNFUDAN',
                     'HATCH_FOREGROUND_EVIDENCE_DIRECTORY'):
            self.assertIn(f'`{name}`', setup)
        self.assertIn('`-r requirements-foreground.txt`', self.matrix)

    def test_gate_environments_and_required_options(self):
        rows = [line.split('|') for line in self.gates.splitlines() if line.startswith('|')]
        for gate in ('compatibility', 'schema-math', 'skinning', 'animation-ik',
                     'interoperability', 'operations-archive'):
            row = next(row for row in rows if len(row) > 3 and
                       'python scripts/test_rig_gate.py ' + gate in row[3])
            expected = 'requirements-delivery.txt' if gate == 'compatibility' else 'requirements-rig-test.txt'
            self.assertIn(expected, row[2])
        for scope, requirement in [('2d', 'requirements-delivery.txt'), ('all', 'requirements-render3d-test.txt')]:
            row = next(row for row in rows if '--test-scope ' + scope in '|'.join(row))
            self.assertIn(requirement, row[2])
            self.assertIn('--tests', row[3])
            self.assertIn('--destination', row[3])
        self.assertIn('-r requirements-rig-test.txt', read('requirements-render3d-test.txt'))
        model = next(row for row in rows if 'test_model3d_' in '|'.join(row))
        self.assertIn('requirements-rig-test.txt', model[2])
        self.assertIn('test_model3d_*.py', model[3])
        self.assertIn('test_model3d_*.py', read('.github/workflows/model3d-contracts.yml'))
        self.assertRegex(self.matrix, r'Python (?:is )?3\.12')
        self.assertIn('Python\n3.12', self.gates)
        self.assertIn("python-version: '3.12'", read('.github/workflows/rig-3d.yml'))

    def test_compatibility_browser_instructions(self):
        self.assertIn('python -m playwright install --with-deps chromium', self.gates)
        self.assertIn('HATCH_DECOMPOSITION_BROWSER_TEST=1 python scripts/test_rig_gate.py compatibility', self.gates)
        self.assertRegex(self.gates, r'(?i)component editor skips with its switch off')
        self.assertRegex(self.gates, r'(?i)missing Chromium is an error')
        self.assertNotRegex(read('README.md') + read('docs/setup.md'), r'python -m unittest discover -s tests(?: -v)?\s*\n```')

    def test_all_scope_and_optional_workflows(self):
        self.assertIn('`tests/test_*.py` file directly in `tests/`', self.gates)
        self.assertIn('`tests/optional/`', self.gates)
        for workflow in ('rig-3d.yml', 'lookdev-pbr.yml', 'physics-backends.yml',
                         'scene3d-service.yml', 'silent-video.yml', 'decomposition-analysis.yml',
                         'render3d-verification.yml', 'filesystem-publication.yml'):
            self.assertIn('.github/workflows/' + workflow, self.gates)
        for command in ('generate_schemas.py', 'generate_rig_templates.py'):
            self.assertIn('python scripts/' + command + ' --check', self.gates)
        all_row = next(line for line in self.gates.splitlines() if '--test-scope all' in line)
        self.assertIn('/usr/bin/prlimit', all_row)
        self.assertRegex(self.gates, r'AssetLibrary check[\s\S]*?/usr/bin/prlimit')

    def test_external_tool_versions_match_the_pinned_setup(self):
        workflow = read('.github/workflows/rig-3d.yml')
        blender = re.search(r'blender-(\d+\.\d+\.\d+)-linux', workflow).group(1)
        node = re.search(r"node-version: '(\d+)", workflow).group(1)
        validator = json.loads(read('tools/rig/package.json'))['dependencies']['gltf-validator']
        blender_row = next(line.split('|') for line in self.matrix.splitlines() if line.startswith('| Blender |'))
        node_row = next(line.split('|') for line in self.matrix.splitlines() if line.startswith('| Node.js '))
        self.assertIn(blender, blender_row[2])
        self.assertIn('Node ' + node, node_row[2])
        self.assertIn('validator ' + validator, node_row[2])

    def test_planned_tools_are_not_presented_as_usable(self):
        for name in PLANNED:
            rows = [line.split('|') for line in self.matrix.splitlines() if line.startswith('|') and name in line]
            self.assertTrue(rows, name)
            for row in rows:
                self.assertRegex(' '.join(row[3:]), r'(?i)planned|not (?:yet )?(?:used|available|supported)')



if __name__ == '__main__':
    unittest.main()
