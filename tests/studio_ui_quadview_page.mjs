/* Runs the complete viewer.js on a real bundle in a simulated page. Cameras, controls and scene are the real three.js;
   only the renderer is a stand-in, which records what it is asked to draw and where.
   Usage: node studio_ui_quadview_page.mjs VIEWER_DIRECTORY (prepared by test_rig_studio_ui_quadview.py) */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const directory = path.resolve(process.argv[2]);
let size = [1001, 511], ratio = 1, frames = [], relayout, draws = [], clears = 0;

/* Events bubble to the parent, as in a page. Percentages in style give an overlay its size. */
class Element extends EventTarget {
  constructor(tag) {
    super();
    Object.assign(this, {tagName: tag.toUpperCase(), children: [], style: {}, attributes: {}, value: '', textContent: '', checked: false, hidden: false,
      classes: new Set(), classList: {toggle: (name, on) => { this.classes[on ? 'add' : 'delete'](name); }}});
  }
  part(name, whole) { return this.style[name]?.endsWith('%') ? parseFloat(this.style[name]) / 100 * whole : whole; }
  get clientWidth() { return this.part('width', size[0]); }
  get clientHeight() { return this.part('height', size[1]); }
  get firstChild() { return this.children[0]; }
  getBoundingClientRect() { return {left: 40, top: 100, width: size[0], height: size[1]}; }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...items) { for (const item of items) if (typeof item === 'object') item.parent = this; this.children.push(...items); }
  appendChild(item) { this.append(item); }
  add(item) { this.append(item); }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  getRootNode() { return document; }
  setPointerCapture() {}
  releasePointerCapture() {}
  dispatchEvent(event) { super.dispatchEvent(event); return this.parent?.dispatchEvent(new Again(event)); }
}
class Again extends Event { constructor(event) { super(event.type); Object.assign(this, event.values, {values: event.values}); } }

/* Rounds like three.js. Its areas are measured from the bottom left. */
globalThis.StandInRenderer = class {
  domElement = Object.assign(new Element('canvas'), {width: 300, height: 150, toBlob: done => done('blob')});
  autoClear = true;
  clipped = false;
  getPixelRatio() { return ratio; }
  setPixelRatio(value) { assert.equal(value, ratio); }
  setClearColor() {}
  setSize(width, height) { Object.assign(this.domElement, {width: Math.floor(width * ratio), height: Math.floor(height * ratio)}); }
  getDrawingBufferSize(target) { return target.set(this.domElement.width, this.domElement.height); }
  setViewport(...area) { this.viewport = area.map(value => Math.round(value * ratio)); }
  setScissor(...area) { this.scissor = area.map(value => Math.round(value * ratio)); }
  setScissorTest(on) { this.clipped = on; }
  clear() { assert.equal(this.clipped, false, 'A clear must reach the whole canvas.'); clears++; draws = []; }
  render(scene, camera) {
    assert.deepEqual([this.autoClear, this.clipped], [false, true], 'A view must not clear or cover the others.');
    assert.deepEqual(this.viewport, this.scissor);
    scene.updateMatrixWorld();
    camera.updateMatrixWorld();
    const seen = [];
    scene.traverseVisible(item => { if (camera.layers.test(item.layers)) seen.push(item); });
    draws.push({area: this.viewport, camera, projection: camera.projectionMatrix.clone(), seen, override: scene.overrideMaterial,
      offset: seen.filter(item => item.isMesh).map(item => item.material.polygonOffset)});
  }
};

const elements = {}, $ = id => elements[id] ??= new Element(id);
const page = new EventTarget(), saved = [];
Object.assign(globalThis, {window: globalThis, self: globalThis, devicePixelRatio: 1, Option: class { constructor(text, value) { Object.assign(this, {text, value}); } },
  document: Object.assign(new EventTarget(), {getElementById: $, createElementNS: (_, tag) => new Element(tag),
    createElement: tag => Object.assign(new Element(tag), {click() { saved.push(this.download); }})}),
  addEventListener: page.addEventListener.bind(page), requestAnimationFrame: callback => frames.push(callback), cancelAnimationFrame() {},
  ResizeObserver: class { constructor(callback) { relayout = callback; } observe() {} },
  Request: class { constructor(url) { this.url = url; } }, ProgressEvent: class extends Event {},
  fetch: async request => new Response(readFileSync(path.join(directory, request.url ?? request)))});
URL.createObjectURL = () => 'blob:picture';
URL.revokeObjectURL = () => {};
$('contacts').checked = true;
$('timeline').max = '2';
$('grid-unit').value = 'auto';

const load = name => import(pathToFileURL(path.join(directory, name)));
await load('viewer.js');
const THREE = await load('node_modules/three/index.js'), {gridStep, lengthText} = await load('viewer-quadview.js');
const frame = (count = 1) => { while (count--) for (const callback of frames.splice(0)) callback(performance.now()); };
for (let i = 0; i < 200 && !window.hatchReady; i++) { frame(); await new Promise(done => setTimeout(done, 10)); }
assert.equal(window.hatchReady, true, $('errors').textContent);

const {views, scene, renderer} = window.hatchReview, pane = id => views.panes.find(item => item.id === id), ids = () => views.shown.map(item => item.id);
const near = (actual, expected, tolerance = 1e-9) => {
  assert.equal(actual.length, expected.length);
  assert.ok(actual.every((value, i) => Math.abs(value - expected[i]) <= tolerance), `${actual} is not ${expected}`);
};
const event = (type, values) => Object.assign(new Event(type, {cancelable: true}), values, {values});
const press = (key, values = {}) => {
  const {target = {tagName: 'BODY'}, ...keys} = values;
  page.dispatchEvent(Object.assign(Object.defineProperty(new Event('keydown'), 'target', {value: target}), {key, ...keys}));
  frame();
};
const resize = (width, height, pixelRatio = 1) => { size = [width, height]; ratio = pixelRatio; relayout(); frame(); };
const meter = (id, point) => new THREE.Vector3(...point).project(pane(id).camera);
/* Where a world point is drawn, in page pixels. */
const spot = (id, point) => {
  const {rect} = pane(id), at = meter(id, point);
  return [40 + (rect.x + (at.x + 1) / 2 * rect.width) / ratio, 100 + (rect.y + (1 - at.y) / 2 * rect.height) / ratio];
};
const input = id => id === 'perspective' ? renderer.domElement : pane(id).overlay;
const pointer = (id, type, [clientX, clientY], button = 0) => input(id).dispatchEvent(event(type,
  {pointerId: 1, pointerType: 'mouse', button, clientX, clientY, pageX: clientX, pageY: clientY}));
const drag = (id, from, to, button) => {
  pointer(id, 'pointerdown', from, button);
  for (const t of [.25, .5, 1]) pointer(id, 'pointermove', from.map((value, i) => value + t * (to[i] - value)), button);
  pointer(id, 'pointerup', to, button);
  frame();
};
const click = (id, at) => { pointer(id, 'pointerdown', at); pointer(id, 'pointerup', at); };
const model = scene.children.find(item => { let mesh; item.traverse(part => { mesh ||= part.isSkinnedMesh; }); return mesh; });
const bounds = new THREE.Box3().setFromObject(model), center = bounds.getCenter(new THREE.Vector3());
const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(n => ['x', 'y', 'z'].map((axis, i) => bounds[n >> i & 1 ? 'max' : 'min'][axis]));
const FLAT = {front: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], right: [[0, 0, -1], [0, 1, 0], [1, 0, 0]], top: [[1, 0, 0], [0, 0, -1], [0, 1, 0]]};
const add = (a, b, scale = 1) => a.map((value, i) => value + scale * b[i]);
const home = pane('perspective').camera.position.clone();
const reset = () => {
  resize(1001, 511);
  views.gridUnit = 'auto';
  views.show('perspective');
  frame(400);   // lets the perspective controls coast to a stop
  pane('front').controls.target.copy(center);
  for (const {camera} of views.flat) camera.zoom = 1;
  frame();
  pane('perspective').camera.position.copy(home);
  frame();
};

const tests = {
  'the viewer opens in one perspective view that fills the canvas'() {
    resize(1001, 511);
    assert.deepEqual([views.layout, views.active, ids()], ['single', 'perspective', ['perspective']]);
    assert.deepEqual(draws.map(draw => draw.area), [[0, 0, 1001, 511]]);
    near([pane('perspective').camera.aspect], [1001 / 511]);
    assert.deepEqual([renderer.autoClear, renderer.clipped], [true, false]);
    assert.equal($('view-perspective').attributes['aria-pressed'], 'true');
  },
  'four views never overlap, leave the canvas or stretch the model'() {
    for (const [width, height, pixelRatio] of [[1001, 511, 1], [1000, 510, 2], [777, 410, 1.5], [333, 421, 1.25], [1600, 300, 1.1]]) {
      reset();
      press('q');
      resize(width, height, pixelRatio);
      const before = clears;
      frame();
      assert.equal(clears, before + 1);
      assert.deepEqual(ids(), ['perspective', 'front', 'right', 'top']);
      assert.equal(draws.length, 4);
      const across = renderer.domElement.width, down = renderer.domElement.height, used = new Uint8Array(across * down), scales = [];
      for (const {area: [x, y, w, h], camera, projection} of draws) {
        const {rect} = views.shown.find(item => item.camera === camera);
        assert.deepEqual([x, down - y - h, w, h], [rect.x, rect.y, rect.width, rect.height]);
        assert.ok([0, across - w].includes(x) && [0, down - h].includes(y), 'A view must touch the corner of the canvas.');
        assert.ok(x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= across && y + h <= down);
        for (let row = y; row < y + h; row++) for (let column = x; column < x + w; column++) used[row * across + column]++;
        const [horizontal, vertical] = [projection.elements[0] * w, projection.elements[5] * h];
        near([horizontal / vertical], [1]);
        if (camera.isOrthographicCamera) scales.push(horizontal);
      }
      assert.ok(used.every(count => count <= 1), 'Two views share a pixel.');
      assert.ok(used.reduce((sum, count) => sum + count) >= used.length - 2 * (across + down), 'The views leave a hole.');
      near(scales, scales.map(() => scales[0]));
      for (const id of Object.keys(FLAT)) for (const corner of corners) {
        const at = meter(id, corner);
        assert.ok(Math.abs(at.x) < 1 && Math.abs(at.y) < 1 && Math.abs(at.z) < 1, `${id} cuts the model off`);
      }
    }
    /* Top is above front and right is beside it, so the shared axes line up on screen. */
    resize(1001, 511);
    const point = corners[5];
    near([spot('top', point)[0]], [spot('front', point)[0]], 1e-6);
    near([spot('right', point)[1]], [spot('front', point)[1]], 1e-6);
    assert.ok(spot('top', point)[1] < spot('front', point)[1] && spot('right', point)[0] > spot('front', point)[0]);
  },
  'front, right and top look along the world axes'() {
    for (const layout of ['single', 'quad']) for (const [id, [right, up, back]] of Object.entries(FLAT)) {
      reset();
      views.show(id);
      if (layout === 'quad') views.toggle();
      frame();
      const origin = meter(id, center.toArray()), step = axis => meter(id, add(center.toArray(), axis, .1)).sub(origin).toArray();
      near([origin.x, origin.y], [0, 0]);
      const [x, y, z] = [right, up, back].map(step);
      assert.ok(x[0] > 0 && y[1] > 0 && z[2] < 0, `${id} is mirrored or turned`);
      near([x[1], x[2], y[0], y[2], z[0], z[1]], [0, 0, 0, 0, 0, 0], 1e-12);
    }
  },
  'a pan in any view moves its content with the pointer and carries over to every view'() {
    for (const [id, [right, up]] of Object.entries(FLAT)) {
      reset();
      press('q');
      const {camera} = pane('perspective'), offset = camera.position.clone().sub(views.target), point = corners[2];
      const before = Object.fromEntries(Object.keys(FLAT).map(name => [name, spot(name, point)])), target = views.target.clone();
      const start = spot(id, center.toArray()), pixels = pane(id).rect.width / (pane(id).camera.right - pane(id).camera.left);
      drag(id, start, add(start, [31, -17]));
      near(spot(id, point), add(before[id], [31, -17]), 1e-6);
      near(views.target.clone().sub(target).toArray(), add(add([0, 0, 0], right, -31 / pixels), up, -17 / pixels));
      for (const [name, [across, upward]] of Object.entries(FLAT)) {
        const moved = views.target.clone().sub(target), expected = [-moved.dot(new THREE.Vector3(...across)), moved.dot(new THREE.Vector3(...upward))];
        near(spot(name, point), add(before[name], expected, pixels), 1e-6);
      }
      near(camera.position.clone().sub(views.target).toArray(), offset.toArray());
      frame(50);
      near(camera.position.clone().sub(views.target).toArray(), offset.toArray());
    }
    for (const layout of ['single', 'quad']) {
      reset();
      if (layout === 'quad') press('q');
      const start = spot('perspective', views.target.toArray()), held = views.target.toArray();
      drag('perspective', start, add(start, [24, 12]), 2);
      frame(400);
      near(spot('perspective', held), add(start, [24, 12]), .3);
      for (const {controls} of views.flat) near(controls.target.toArray(), views.target.toArray(), 0);
    }
  },
  'zoom is shared by the flat views and keeps the perspective view'() {
    reset();
    press('q');
    const {camera} = pane('perspective'), position = camera.position.toArray(), before = pane('front').camera.projectionMatrix.elements[0];
    pane('right').overlay.dispatchEvent(event('wheel', {deltaY: -500, deltaMode: 0, clientX: 1, clientY: 1}));
    frame();
    const zoom = pane('right').camera.zoom;
    assert.ok(zoom > 1.1);
    for (const {camera: flat} of views.flat) assert.equal(flat.zoom, zoom);
    near([pane('front').camera.projectionMatrix.elements[0]], [before * zoom]);
    near(camera.position.toArray(), position);
    renderer.domElement.dispatchEvent(event('wheel', {deltaY: 500, deltaMode: 0, clientX: 1, clientY: 1}));
    frame(60);
    assert.ok(camera.position.distanceTo(views.target) > new THREE.Vector3(...position).distanceTo(views.target) * 1.1);
    assert.equal(pane('front').camera.zoom, zoom);
  },
  'orbiting never turns a flat view'() {
    reset();
    press('q');
    const {camera} = pane('perspective'), start = spot('perspective', center.toArray()), position = camera.position.toArray();
    drag('perspective', start, add(start, [60, 20]));
    frame(200);
    assert.ok(new THREE.Vector3(...position).distanceTo(camera.position) > .1);
    drag('front', spot('front', center.toArray()), [90, 420], 0);
    for (const [id, [right, up, back]] of Object.entries(FLAT)) {
      const {elements: e} = pane(id).camera.matrixWorld;
      near([...e.slice(0, 3), ...e.slice(4, 7), ...e.slice(8, 11)], [...right, ...up, ...back], 1e-12);
    }
  },
  'keys, buttons, a click and a double click choose the view'() {
    reset();
    for (const [key, id] of [['2', 'front'], ['3', 'right'], ['4', 'top'], ['1', 'perspective']]) {
      press(key);
      assert.deepEqual([views.layout, ids()], ['single', [id]]);
      assert.deepEqual(views.panes.filter(item => $('view-' + item.id).attributes['aria-pressed'] === 'true').map(item => item.id), [id]);
      assert.deepEqual(views.panes.filter(item => !item.overlay.hidden).map(item => item.id), [id]);
      assert.equal($('view-hint').textContent.startsWith(id === 'perspective' ? 'Drag to orbit' : 'Drag to pan'), true);
    }
    press('Q');
    assert.equal(views.layout, 'quad');
    assert.deepEqual([$('view-quad').attributes['aria-pressed'], $('view-hint').hidden], ['true', true]);
    click('right', spot('right', center.toArray()));
    assert.deepEqual([views.layout, views.active], ['quad', 'right']);
    assert.deepEqual(views.panes.filter(item => item.overlay.classes.has('active')).map(item => item.id), ['right']);
    press('q');
    assert.deepEqual([ids(), $('view-hint').hidden, pane('right').overlay.classes.has('active')], [['right'], false, false]);
    press('q');
    const [clientX, clientY] = spot('top', center.toArray());
    pane('top').overlay.dispatchEvent(event('dblclick', {clientX, clientY}));
    assert.deepEqual([views.layout, ids()], ['single', ['top']]);
    $('view-quad').onclick();
    assert.equal(views.layout, 'quad');
    $('view-front').onclick();
    assert.deepEqual(ids(), ['front']);
    /* A key belongs to the field being typed in, to the browser, or to one press. */
    for (const values of [{target: {tagName: 'TEXTAREA'}}, {target: {tagName: 'SELECT'}}, {target: {tagName: 'INPUT', type: 'text'}},
      {target: {tagName: 'DIV', isContentEditable: true}}, {ctrlKey: true}, {metaKey: true}, {altKey: true}, {repeat: true}]) {
      press('q', values);
      assert.equal(views.layout, 'single', JSON.stringify(values));
    }
    press('q', {target: {tagName: 'INPUT', type: 'checkbox'}});
    assert.equal(views.layout, 'quad');
    assert.throws(() => views.show('left'), /Unknown view/);
    assert.equal(views.layout, 'quad');
  },
  'grid spacing follows the unit and the zoom, on multiples of the world origin'() {
    const cases = [[.05, 'auto', -3], [.05, 'cm', -2], [.05, 'm', -1], [.12, 'mm', -3], [.13, 'mm', -2], [2, 'auto', -1], [12, 'mm', -1], [12.1, 'm', 0], [5000, 'cm', 2]];
    for (const [meters, unit, exponent] of cases) assert.equal(gridStep(meters, unit), exponent, `${meters} ${unit}`);
    const texts = [[1, -3, 'auto', '1 mm'], [1, -2, 'auto', '1 cm'], [-3, -1, 'auto', '-30 cm'], [2, 0, 'auto', '2 m'], [1, -1, 'm', '0.1 m'], [7, -1, 'mm', '700 mm'], [-0, 1, 'cm', '0 cm']];
    for (const [count, exponent, unit, text] of texts) assert.equal(lengthText(count, exponent, unit), text);
    reset();
    press('q');
    const widest = pane('right').camera.right * 2, moves = [[3.217, -1.84, .456], [0, 0, 0]];
    /* The last zoom shows 119.9 lines, with the target halfway between two bold ones: the grid's worst case. */
    for (const unit of ['auto', 'm', 'cm', 'mm']) for (const zoom of [1, 37, .02, widest / 11.99]) for (const move of moves) {
      reset();
      press('q');
      if (zoom === widest / 11.99) pane('front').controls.target.set(...move).addScalar(.4999);
      else pane('front').controls.target.add(new THREE.Vector3(...move));
      pane('front').camera.zoom = zoom;
      $('grid-unit').value = unit;
      $('grid-unit').onchange();
      frame();
      for (const {id, camera, grid, label, ticks, rect} of views.shown) {
        const draw = draws.find(item => item.camera === camera), shown = grid.children.filter(item => draw.seen.includes(item));
        assert.ok(shown.length >= 2 && !views.panes.some(other => other.id !== id && other.grid.children.some(item => draw.seen.includes(item))), 'Each view has its own grid.');
        const step = grid.scale.x, [minor, bold] = grid.children, p = new THREE.Vector3(), names = [], low = [Infinity, Infinity], high = [-Infinity, -Infinity];
        for (const [lines, every] of [[minor, 1], [bold, 10]]) for (let i = 0; i < lines.geometry.attributes.position.count; i += 2) {
          const ends = [i, i + 1].map(n => p.fromBufferAttribute(lines.geometry.attributes.position, n).applyMatrix4(lines.matrixWorld).toArray());
          const fixed = [0, 1, 2].filter(axis => Math.abs(ends[0][axis] - ends[1][axis]) < step / 1e3 && Math.abs(new THREE.Vector3(...grid.axes[2])
            .getComponent(axis)) < .5);
          assert.equal(fixed.length, 1);
          near([ends[0][fixed[0]] / step / every], [Math.round(ends[0][fixed[0]] / step / every)], 1e-5);
          if (id !== 'perspective') for (const end of ends) for (const k of [0, 1]) {
            const at = end.reduce((sum, value, n) => sum + (value - views.target.getComponent(n)) * grid.axes[k].getComponent(n), 0);
            low[k] = Math.min(low[k], at);
            high[k] = Math.max(high[k], at);
          }
        }
        /* The colored axes run through the world origin, and are left out where the grid does not reach it. */
        grid.lines.forEach((line, k) => {
          const across = p.set(0, 0, 0).applyMatrix4(line.matrixWorld).dot(grid.axes[1 - k]);
          near([across / step], [0], 1e-4);
          assert.equal(line.visible, Math.abs(grid.position.dot(grid.axes[1 - k])) <= 70.5 * step);
        });
        const exponent = Math.round(Math.log10(step));
        assert.equal(label.textContent, `${pane(id).view.name} · grid ${lengthText(1, exponent, unit)}, bold ${lengthText(1, exponent + 1, unit)}`);
        if (id === 'perspective') continue;
        const visible = [(camera.right - camera.left) / camera.zoom, (camera.top - camera.bottom) / camera.zoom];
        visible.forEach((length, k) => assert.ok(low[k] <= -length / 2 && high[k] >= length / 2 && length <= 120.001 * step, 'The grid must fill the view.'));
        /* Each number stands where that world coordinate is drawn. */
        const inMeters = {m: 1, cm: .01, mm: .001};
        for (const mark of ticks.children) {
          const [value, name] = mark.textContent.split(' '), k = mark.className === 'tick-left' ? 0 : 1, axis = grid.axes[k].toArray().findIndex(Boolean);
          const world = views.target.toArray();
          world[axis] = value * inMeters[name];
          const at = meter(id, world);
          near([parseFloat(mark.style[k ? 'bottom' : 'left'])], [50 * ((k ? at.y : at.x) + 1)], .006);
          names.push(name);
        }
        if (unit !== 'auto') assert.ok(names.every(name => name === unit));
        assert.ok(names.length <= 26);
        if (visible[0] > 25 * step) assert.ok(names.length > 1);
      }
    }
  },
  'the wireframe is a second pass over the shading, on the model alone'() {
    reset();
    press('q');
    const meshes = draws[0].seen.filter(item => item.isSkinnedMesh);
    assert.ok(meshes.length && draws.every(draw => draw.override === null && draw.offset.every(on => !on)));
    $('wire-overlay').checked = true;
    $('wire-overlay').onchange();
    frame(3);
    assert.equal(draws.length, 8);
    for (let i = 0; i < 8; i += 2) {
      const [shaded, lines] = [draws[i], draws[i + 1]];
      assert.equal(shaded.override, null);
      assert.ok(shaded.offset.some(Boolean));
      assert.equal(lines.override.wireframe, true);
      assert.equal(lines.camera, shaded.camera);
      assert.deepEqual(lines.area, shaded.area);
      assert.deepEqual(lines.seen.filter(item => !item.isLight), meshes);
      assert.equal(lines.seen.filter(item => item.isLight).length, 2);
      assert.ok(shaded.seen.length > meshes.length + 2);
    }
    assert.equal(scene.overrideMaterial, null);
    $('wire-overlay').checked = false;
    $('wire-overlay').onchange();
    frame();
    assert.equal(draws.length, 4);
    assert.ok(draws.every(draw => draw.offset.every(on => !on)));
  },
  'a posed limb is drawn even where the first pose was out of view'() {
    reset();
    model.traverse(item => { if (item.isSkinnedMesh) assert.equal(item.frustumCulled, false); });
  },
  'a click picks the bone under it in every view'() {
    reset();
    press('q');
    $('skeleton').checked = true;
    const bones = [];
    model.traverse(item => { if (item.isBone) bones.push(item); });
    for (const id of ids()) for (const bone of bones) {
      const at = bone.getWorldPosition(new THREE.Vector3()).toArray(), here = spot(id, at);
      const twins = bones.filter(other => Math.hypot(...add(spot(id, other.getWorldPosition(new THREE.Vector3()).toArray()), here, -1)) < 1);
      $('bone').value = '';
      click(id, here);
      assert.ok(twins.some(other => (other.userData.hatchBone?.id || other.name) === $('bone').value), `${id}: ${$('bone').value}`);
    }
    $('skeleton').checked = false;
    $('bone').value = '';
    click('front', spot('front', bones[0].getWorldPosition(new THREE.Vector3()).toArray()));
    assert.equal($('bone').value, '');
    /* The strip between the views belongs to none of them. */
    assert.equal(views.paneAt(40 + 500, 100 + 20), null);
    assert.equal(views.paneAt(10, 10), null);
  },
  'a hidden viewport keeps its layout, and the saved picture holds every view'() {
    reset();
    press('q');
    const before = views.shown.map(item => ({...item.rect})), aspect = pane('perspective').camera.aspect;
    resize(0, 0);
    assert.deepEqual(views.shown.map(item => ({...item.rect})), before);
    assert.equal(pane('perspective').camera.aspect, aspect);
    resize(1001, 511);
    draws = [];
    $('screenshot').onclick();
    assert.equal(draws.length, 4);
    assert.match(saved.at(-1), /-viewport\.png$/);
  },
};
for (const [name, test] of Object.entries(tests)) {
  try { test(); } catch (error) { error.message = `${name}: ${error.message}`; throw error; }
}
assert.equal($('errors').textContent, '');
process.stdout.write(JSON.stringify({tests: Object.keys(tests).length}));
process.exit(0);
