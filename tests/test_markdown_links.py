"""Every relative link in the repository's Markdown resolves in a fresh clone."""
from pathlib import Path
import posixpath
import re
import subprocess
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?(?:^ {0,3}\1[`~]*[ \t]*$|\Z)', re.S | re.M)
CODE_SPAN = re.compile(r'(?<!`)(`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)\1(?!`)', re.S)
TITLE = r'''(?:\s+(?:"[^"]*"|'[^']*'))?'''
INLINE = re.compile(r'\]\(\s*(?:<([^<>\n]*)>|((?:[^\s()<>]|\([^\s()]*\))+))' + TITLE + r'\s*\)')
REFERENCE = re.compile(r'^ {0,3}\[[^\]\n]+\]:[ \t]*(?:<([^<>\n]*)>|(\S+))', re.M)
SCHEME = re.compile(r'[a-z][a-z0-9+.-]*:|//', re.I)


def _blank(match):
    return re.sub(r'[^\n]', ' ', match[0])


def dead_links(name, text, files):
    """Return (line, target) for each relative link that names no listed file or folder."""
    folders = {'.'}
    for path in files:
        while path := posixpath.dirname(path):
            folders.add(path)
    # Blank out code, keeping offsets, so that examples are not read as links.
    text = CODE_SPAN.sub(_blank, FENCE.sub(_blank, text))
    dead = []
    for pattern in (INLINE, REFERENCE):
        for match in pattern.finditer(text):
            target = match[1] if match[1] is not None else match[2]
            path = unquote(re.split('[#?]', target, maxsplit=1)[0])
            if not path or SCHEME.match(target):
                continue
            base = '' if path.startswith('/') else posixpath.dirname(name)
            resolved = posixpath.normpath(posixpath.join(base, path.lstrip('/')))
            if resolved not in folders and (path.endswith('/') or resolved not in files):
                dead.append((text.count('\n', 0, match.start()) + 1, target))
    return sorted(dead)


class MarkdownLinkTests(unittest.TestCase):
    maxDiff = None

    def test_repository_links_resolve_without_ignored_local_files(self):
        if not (ROOT / '.git').exists():
            self.skipTest('Git checkout unavailable; tracked files cannot be listed')
        names = subprocess.run(
            ['git', '-C', str(ROOT), 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
            check=True, capture_output=True,
        ).stdout.decode('utf-8').split('\0')
        files = {name for name in names if name and (ROOT / name).is_file()}
        documents = sorted(name for name in files if name.lower().endswith('.md'))
        self.assertIn('SKILL.md', documents)
        dead = [f'{name}:{line}: {target}' for name in documents
                for line, target in dead_links(name, (ROOT / name).read_text(encoding='utf-8'), files)]
        self.assertEqual(dead, [], 'links to files that a fresh clone does not have')

    def test_dead_and_live_targets_are_told_apart(self):
        files = {'README.md', 'docs/guide.md', 'docs/a file.md', 'docs/part(1).md'}
        live = ('[a](guide.md)', '[a](guide.md#part "Title")', '[a](../README.md)', '[a](/README.md)',
                '[a](./)', '[a](../docs/)', '[a](..)', '[a](a%20file.md)', '[a](<a file.md>)',
                '[a](part(1).md)', '[a](#here)',
                '[a](https://example.invalid/x)', '[a](mailto:a@example.invalid)', '[a]: guide.md',
                '`[a](gone.md)`', '```\n[a](gone.md)\n```', '~~~md\n[a](gone.md)\n~~~')
        for text in live:
            with self.subTest(text=text):
                self.assertEqual(dead_links('docs/index.md', text, files), [])
        for text, target in (('[a](gone.md)', 'gone.md'), ('![a](gone.png)', 'gone.png'),
                             ('[a](Guide.md)', 'Guide.md'), ('[a](guide.md/)', 'guide.md/'),
                             ('[a](../output/run/)', '../output/run/'), ('[a](../../README.md)', '../../README.md'),
                             ('[a]: gone.md', 'gone.md'), ('[`a`](gone.md)', 'gone.md'),
                             ('[a](gone.md#x)', 'gone.md#x'), ('[![a](guide.md)](gone.md)', 'gone.md')):
            with self.subTest(text=text):
                self.assertEqual(dead_links('docs/index.md', '\n' + text, files), [(2, target)])


if __name__ == '__main__':
    unittest.main()
