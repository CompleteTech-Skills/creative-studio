"""The rig viewer's four views, unit grid and wireframe overlay, and the browser check that measures them."""
import base64
from copy import deepcopy
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_browser import verify_views
from rig_errors import RigError
from rig_test_helpers import fixture
from rig_viewer import create_review_ui

VIEWER = ROOT / 'assets/rig-viewer'
VIEWS = ('perspective', 'front', 'right', 'top')


class ViewerPageTests(unittest.TestCase):
    def test_viewer_in_a_simulated_page(self):
        """Needs Node.js, which the interoperability gate installs. A missing one is a failure, not a skip."""
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary) / 'viewer'
            create_review_ui(fixture(temporary), bundle)
            three = bundle / 'node_modules/three'
            three.mkdir(parents=True)
            for name in ('three.module.min.js', 'three.core.min.js'):
                shutil.copy(bundle / 'vendor/build' / name, three / name)
            # Everything is the vendored three.js except the renderer, which needs a graphics context.
            (three / 'index.js').write_text("export * from './three.module.min.js';\nexport const WebGLRenderer = globalThis.StandInRenderer;\n")
            (three / 'package.json').write_text('{"name": "three", "type": "module", "main": "index.js"}')
            (bundle / 'package.json').write_text('{"type": "module"}')
            run = subprocess.run(['node', str(ROOT / 'tests/studio_ui_quadview_page.mjs'), str(bundle)],
                                 capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        self.assertEqual(json.loads(run.stdout)['tests'], 12)

    def test_page_offers_every_control_offline(self):
        page = (VIEWER / 'index.html').read_text(encoding='utf-8')
        source = (VIEWER / 'viewer-quadview.js').read_text(encoding='utf-8')
        self.assertEqual(tuple(re.findall(r"\{id: '(\w+)'", source)), VIEWS)
        for name, key in zip(('quad', *VIEWS), 'Q1234', strict=True):
            self.assertRegex(page, rf'<button id="view-{name}" aria-keyshortcuts="{key}" aria-pressed="(true|false)">')
        self.assertEqual(re.findall(r'<option value="(\w+)"', page.partition('id="grid-unit"')[2].partition('</select>')[0]), ['auto', 'm', 'cm', 'mm'])
        self.assertIn('id="wire-overlay"', page)
        for name in re.findall(r'(?:href|src)="([^"]+)"', page):
            self.assertTrue((VIEWER / name).is_file(), name)
        for text in (source, (VIEWER / 'viewer-quadview.css').read_text(encoding='utf-8')):
            self.assertNotRegex(text, r'https?://')


class FakePage:
    """Draws a box the way the viewer should, so the browser check itself can be checked without a browser."""
    size = (203, 151)

    def __init__(self, low, high, spoil):
        self.low, self.high, self.spoil = np.array(low), np.array(high), spoil
        self.layout, self.shown, self.contacts = 'single', ['perspective'], True
        self.keyboard = SimpleNamespace(press=self.press)

    def is_checked(self, selector):
        return self.contacts

    def check(self, selector):
        self.contacts = True

    def uncheck(self, selector):
        self.contacts = False

    def click(self, selector):
        self.layout, self.shown = 'quad', list(VIEWS)

    def press(self, key):
        self.layout, self.shown = 'single', [VIEWS[int(key) - 1]]

    def evaluate(self, expression, model):
        assert not self.contacts, 'Markers would count as part of the model.'
        width, height = self.size
        picture = np.zeros((height, width, 4), np.uint8)
        target, views = (self.low + self.high) / 2, []
        cells = dict(top=(0, 0, 100, 74), perspective=(102, 0, 101, 74), front=(0, 76, 100, 75), right=(102, 76, 101, 75))
        axes = dict(front=((1, 0, 0), (0, 1, 0)), right=((0, 0, -1), (0, 1, 0)), top=((1, 0, 0), (0, 0, -1)))
        for name in self.shown:
            x, y, w, h = cells[name] if self.layout == 'quad' else (0, 0, width, height)
            view = dict(id=name, rect=dict(x=x, y=y, width=w, height=h), meters=None)
            scale = 20 if self.layout == 'quad' else 40
            box = [w / 4, h / 4, w / 2, h / 2]
            if name in axes:
                view['meters'] = w / scale
                corners = np.array([[self.low[0], self.low[1], self.low[2]], [self.high[0], self.high[1], self.high[2]]]) - target
                across, up = (np.sort(corners @ np.array(axis)) * scale for axis in axes[name])
                box = [w / 2 + across[0], h / 2 - up[1], w / 2 + across[1], h / 2 - up[0]]
            view['box'] = box
            views.append(view)
        state = dict(layout=self.layout, target=target.tolist(), size=[width, height], views=views)
        self.spoil(self, state)
        for view in views:
            box = view.pop('box')
            if model and box:
                left, top, right, bottom = (round(value) for value in box)
                x, y = view['rect']['x'], view['rect']['y']
                picture[max(0, y + top):y + bottom, max(0, x + left):x + right] = (90, 120, 200, 255)
        stream = io.BytesIO()
        Image.fromarray(picture).save(stream, format='PNG')
        return deepcopy(dict(state, picture='data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()))


def view(state, name):
    return next((item for item in state['views'] if item['id'] == name), dict(rect={}, box=[0, 0, 0, 0], meters=1))


class BrowserCheckTests(unittest.TestCase):
    # Different on every axis, and off center, so that a swapped or mirrored view cannot pass.
    low, high = (-1., 0., -.3), (.6, 2., .5)

    def check(self, spoil=lambda page, state: None):
        positions = np.array([self.low, self.high, (0., 1., 0.)])
        page = FakePage(self.low, self.high, spoil)
        return page, verify_views(page, positions)

    def test_true_views_pass_and_the_page_is_left_as_it_was(self):
        page, error = self.check()
        self.assertLess(error, 1.01)
        self.assertEqual((page.layout, page.shown, page.contacts), ('single', ['perspective'], True))

    def test_each_fault_is_refused(self):
        def stretched(page, state):
            box = view(state, 'front')['box']
            box[2] += 4
        def swapped(page, state):
            view(state, 'front')['box'], view(state, 'right')['box'] = view(state, 'right')['box'], view(state, 'front')['box']
        def moved(page, state):
            state['target'][1] += .3
        def overlapping(page, state):
            if page.layout == 'quad':
                view(state, 'perspective')['rect']['x'] -= 4
        def outside(page, state):
            if page.layout == 'quad':
                view(state, 'right')['rect']['width'] += 1
        def spilled(page, state):
            if page.layout == 'quad':
                view(state, 'perspective')['box'][0] = -2
        def scaled(page, state):
            if page.layout == 'quad':
                item = view(state, 'top')
                item['meters'] /= 1.05
                middle = (item['rect']['width'] / 2, item['rect']['height'] / 2) * 2
                item['box'] = [center + (value - center) * 1.05 for value, center in zip(item['box'], middle, strict=True)]
        def empty(page, state):
            view(state, 'top')['box'] = None
        def missing(page, state):
            state['views'][:] = [item for item in state['views'] if item['id'] != 'right' or page.layout == 'single']
        def stuck(page, state):
            state['layout'] = 'quad'
        for spoil in (stretched, swapped, moved, overlapping, outside, spilled, scaled, empty, missing, stuck):
            with self.subTest(fault=spoil.__name__), self.assertRaises(RigError) as caught:
                self.check(spoil)
            self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_VIEWS')


if __name__ == '__main__':
    unittest.main()
