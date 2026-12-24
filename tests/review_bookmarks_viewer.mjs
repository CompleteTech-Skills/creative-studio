/* Runs the viewer's camera and bookmark code with the vendored three.js, without a browser.
   Usage: node review_bookmarks_viewer.mjs VIEWER_DIRECTORY < cases.json
   Prints which cases the viewer accepts, after its own checks pass. */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const load = name => import(pathToFileURL(path.join(process.argv[2], name)));
const THREE = await load('node_modules/three/three.module.min.js');
const {ReviewCamera, BookmarkList, checkBookmarks, setupBookmarks} = await load('viewer-bookmarks.js');
const {schema, sample, cases} = JSON.parse(readFileSync(0, 'utf8'));
const subject = sample.subject;

/* Just enough of the DOM for the controls and the panel. Text and markup stay apart on purpose. */
class Element extends EventTarget {
  constructor(tag) { super(); Object.assign(this, {tag, children: [], style: {}, attributes: {}, value: '', textContent: ''}); }
  get clientWidth() { return 800; }
  get clientHeight() { return 400; }
  get firstChild() { return this.children[0]; }
  get options() { return this.children; }
  set innerHTML(_) { throw new Error('Reviewed text must never become markup.'); }
  getRootNode() { return document; }
  setAttribute(name, value) { this.attributes[name] = value; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children = items; }
  focus() { document.activeElement = this; }
}
const elements = {};
globalThis.document = Object.assign(new EventTarget(), {
  createElement: tag => new Element(tag), getElementById: id => elements[id] ??= new Element(id)});
document.getElementById('lens').append(new Element('option'));

const near = (actual, expected, tolerance = 1e-9) => assert.ok(
  actual.flat().every((value, i) => Math.abs(value - expected.flat()[i]) <= tolerance), `${actual} is not ${expected}`);
const parts = view => [view.position, view.target, view.up, [view.fov_deg]];
const project = (camera, point) => {
  camera.camera.updateMatrixWorld(true);
  return new THREE.Vector3(...point).project(camera.camera).toArray();
};
const spin = (camera, frames = 5) => { for (let i = 0; i < frames; i++) camera.update(1 / 60); };
const wheel = (camera, deltaY) => camera.element.dispatchEvent(Object.assign(new Event('wheel'), {deltaY, deltaMode: 0, clientX: 1, clientY: 1}));
const newCamera = () => { const camera = new ReviewCamera(new Element('canvas')); camera.resize(800, 400); return camera; };

const views = [
  {position: [1, 2, 3], target: [0, 1, 0], up: [0, 1, 0], fov_deg: 36, projection: 'perspective'},
  {position: [-4, 0.5, -2], target: [0.25, 1, 0], up: [0, 0, 1], fov_deg: 85, projection: 'orthographic'},
  {position: [0, -3, 1e-3], target: [0, 1, 0], up: [Math.SQRT1_2, 0, Math.SQRT1_2], fov_deg: 1, projection: 'perspective'},
  {position: [5000.1, 20, 7], target: [4999, 20, 7], up: [0, -1, 0], fov_deg: 170, projection: 'orthographic'},
];

const tests = {
  'a view comes back exactly, whatever came before and however long it is shown'() {
    const camera = newCamera();
    for (const before of views) for (const after of views) {
      camera.set(before);
      wheel(camera, 300);
      spin(camera, 2);
      camera.set(structuredClone(after));
      spin(camera, 200);
      near(parts(camera.view), parts(after));
      assert.equal(camera.view.projection, after.projection);
      assert.equal(camera.camera.isOrthographicCamera === true, after.projection === 'orthographic');
    }
  },
  'inertia left over from orbiting does not move a restored view'() {
    const camera = newCamera(), pointer = (type, x) => camera.element.dispatchEvent(Object.assign(new Event(type), {
      pointerId: 1, pointerType: 'mouse', button: 0, clientX: x, clientY: 50, pageX: x, pageY: 50}));
    Object.assign(camera.element, {setPointerCapture() {}, releasePointerCapture() {}});
    camera.set(views[0]);
    pointer('pointerdown', 10);
    pointer('pointermove', 200);
    pointer('pointerup', 200);
    spin(camera, 1);
    const [x] = camera.view.position;
    assert.ok(Math.abs(x - 1) > .01, 'the drag should orbit');
    spin(camera, 1);
    assert.ok(Math.abs(camera.view.position[0] - x) > .01, 'and coast after it ends');
    camera.set(views[0]);
    spin(camera, 100);
    near(parts(camera.view), parts(views[0]));
  },
  'a flight passes between the views and lands exactly'() {
    const camera = newCamera();
    camera.set(views[0]);
    camera.flyTo(views[1], 1);
    assert.deepEqual(camera.view, views[1]);
    assert.equal(camera.camera.isPerspectiveCamera, true);
    near(parts(camera.shown()), parts(views[0]));
    camera.update(.5);
    const half = camera.shown(), distance = view => new THREE.Vector3(...view.position).distanceTo(new THREE.Vector3(...view.target));
    near([distance(half)], [Math.sqrt(distance(views[0]) * distance(views[1]))]);
    near([half.target], [[.125, 1, 0]]);
    /* The camera keeps looking at its target on the way. */
    near([project(camera, half.target).slice(0, 2)], [[0, 0]], 1e-6);
    camera.update(.6);
    near(parts(camera.view), parts(views[1]));
    assert.equal(camera.flight, null);
    camera.flyTo(views[0], 1);
    camera.update(.3);
    camera.flyTo(views[2], 1);
    camera.update(2);
    near(parts(camera.view), parts(views[2]));
    camera.flyTo(views[0], 0);
    near(parts(camera.view), parts(views[0]));
  },
  'lenses lock the field of view and keep the target the same size'() {
    const camera = newCamera(), edge = [0, 1.5, 0];
    camera.set({...views[0], position: [0, 1, 3]});
    const height = project(camera, edge)[1];
    assert.equal(camera.lens, '');
    for (const [name, fov] of [['35mm', 37.8493], ['50mm', 26.9915], ['85mm', 16.0714], ['ortho', 16.0714], ['50mm', 26.9915]]) {
      camera.lens = name;
      assert.equal(camera.lens, name);
      near([[camera.view.fov_deg]], [[fov]], 1e-4);
      near([[project(camera, edge)[1]]], [[height]], 1e-9);
      near([camera.view.target], [[0, 1, 0]]);
      wheel(camera, 100);
      spin(camera);
      assert.ok(project(camera, edge)[1] < height, 'the wheel should zoom out');
      near([[camera.view.fov_deg]], [[fov]], 1e-4);
      camera.set({...camera.view, position: [0, 1, .5 / (height * Math.tan(camera.view.fov_deg * Math.PI / 360))]});
    }
    camera.lens = 'ortho';
    camera.lens = '';
    assert.equal(camera.view.projection, 'perspective');
  },
  'orthographic zoom is part of the saved view'() {
    const camera = newCamera(), point = [.3, 1.2, .1];
    camera.set({...views[0], projection: 'orthographic'});
    wheel(camera, -240);
    spin(camera);
    assert.equal(camera.camera.zoom, 1);
    const seen = project(camera, point), saved = camera.view;
    camera.set(views[2]);
    camera.set(saved);
    near([project(camera, point)], [seen]);
    camera.resize(400, 400);
    near([[project(camera, point)[1]]], [[seen[1]]]);
    near([[project(camera, point)[0]]], [[2 * seen[0]]]);
  },
  'the opening view applies every node transform'() {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1)), scaled = new THREE.Group(), root = new THREE.Group(), scene = new THREE.Scene();
    scaled.scale.setScalar(.01);
    scaled.rotation.z = Math.PI / 2;
    mesh.position.set(100, 0, 0);
    mesh.scale.set(400, 1, 1);
    scene.position.set(5, 0, 0);
    scene.add(root.add(scaled.add(mesh)));
    const camera = newCamera(), box = camera.frame(root);
    near([box.min.toArray(), box.max.toArray()], [[4.995, -1, -.005], [5.005, 3, .005]], 1e-6);
    near([camera.view.target, camera.view.position], [[5, 1, 0], [10.2, 3.2, 9.2]], 1e-6);
    camera.set(views[0]);
    camera.set(camera.home);
    near([camera.view.target], [[5, 1, 0]], 1e-6);
  },
  'a list changes only when the result is valid'() {
    const list = new BookmarkList(schema, subject), view = views[0];
    assert.equal(list.add('', view, 'shaded'), 'View 1');
    assert.equal(list.add('  Hands ', view, 'weights'), 'Hands');
    assert.equal(list.add('', view, 'wireframe'), 'View 2');
    const before = list.document;
    assert.throws(() => list.add('Hands', view, 'shaded'), /Hands/);
    assert.throws(() => list.add('new', view, 'x-ray'), /active_mode/);
    assert.throws(() => list.add('new', {...view, position: view.target}, 'shaded'), /target/);
    assert.throws(() => list.load({...before, bookmarks: [{}]}), /bookmarks/);
    assert.throws(() => list.find('missing'), /missing/);
    assert.deepEqual(list.document, before);
    list.move('View 2', -1);
    assert.deepEqual(list.labels, ['View 1', 'View 2', 'Hands']);
    list.move('Hands', 1);
    list.move('View 1', -1);
    list.move('missing', 1);
    assert.deepEqual(list.labels, ['View 1', 'View 2', 'Hands']);
    list.remove('View 1');
    assert.equal(list.add('', view, 'shaded'), 'View 1');
    list.document.bookmarks.length = 0;
    assert.equal(list.labels.length, 3);
  },
  'a document survives loading and saving, and names the rig it was changed on'() {
    const list = new BookmarkList(schema, subject);
    const file = {namespace: 'studio.notes', payload: {path: 'notes.json', sha256: 'a'.repeat(64), bytes: 1}};
    const value = {...sample, id: 'shoulders', version: '2.0.1', extensions: [file]};
    assert.equal(list.load(value), true);
    assert.deepEqual(list.document, value);
    const other = {...value, subject: {id: 'other', sha256: 'b'.repeat(64)}};
    assert.equal(list.load(other), false);
    assert.equal(list.load({...value, subject: null}), false);
    list.load(other);
    assert.deepEqual(list.document, other);
    list.add('', views[0], 'shaded');
    assert.deepEqual(list.document.subject, subject);
    assert.deepEqual(list.document.extensions, [file]);
  },
  async 'the panel saves, restores, reorders and loads, and shows labels as text'() {
    const $ = document.getElementById, camera = newCamera(), downloads = [];
    let mode = 'weights', reduced = false;
    const panel = setupBookmarks({camera, schema, subject, getMode: () => mode, setMode: value => { mode = value; },
      reducedMotion: () => reduced, download: (...item) => downloads.push(item)});
    const rows = () => $('bookmarks').children.map(row => row.children[0].textContent), said = () => $('bookmark-status').textContent;
    const press = async (row, button) => $('bookmarks').children[row].children[button].onclick();
    const choose = async text => {
      const bytes = typeof text === 'string' ? new TextEncoder().encode(text) : text;
      $('bookmark-file').files = [{size: bytes.length, arrayBuffer: async () => bytes.buffer}];
      await $('bookmark-file').onchange();
    };
    const hostile = '<img src=x onerror=alert(1)>';
    camera.set(views[0]);
    $('bookmark-label').value = hostile;
    await $('save-bookmark').onclick();
    assert.equal($('bookmark-label').value, '');
    camera.set(views[1]);
    mode = 'shaded';
    await $('save-bookmark').onclick();
    assert.deepEqual(rows(), [hostile, 'View 1']);
    $('bookmark-label').value = 'View 1';
    await $('save-bookmark').onclick();
    assert.match(said(), /named: View 1/);
    assert.equal($('bookmark-label').value, 'View 1');

    await press(0, 0);
    assert.equal(mode, 'weights');
    assert.ok(camera.flight);
    camera.update(1);
    near(parts(camera.view), parts(views[0]));
    reduced = true;
    await press(1, 0);
    assert.equal(camera.flight, null);
    near(parts(camera.view), parts(views[1]));
    assert.equal($('lens').value, 'ortho');
    $('lens').value = '85mm';
    $('lens').onchange();
    assert.equal(camera.lens, '85mm');

    assert.deepEqual($('bookmarks').children.map(row => [row.children[1].disabled, row.children[2].disabled]), [[true, false], [false, true]]);
    await press(1, 1);
    assert.deepEqual(rows(), ['View 1', hostile]);
    assert.equal(document.activeElement.textContent, 'View 1');

    $('export-bookmarks').onclick();
    assert.equal(downloads[0][0], 'review-bookmarks.json');
    checkBookmarks(schema, downloads[0][1]);
    await press(1, 3);
    assert.deepEqual(rows(), ['View 1']);
    await choose(JSON.stringify(downloads[0][1]));
    assert.deepEqual(rows(), ['View 1', hostile]);
    assert.equal($('bookmark-file').value, '');
    for (const [text, message] of [['{', /not JSON/], [new Uint8Array([34, 255, 34]), /not JSON/], ['[]', /valid bookmark file/],
      [JSON.stringify({...sample, bookmarks: [{label: hostile}]}), /valid bookmark file/]]) {
      await choose(text);
      assert.match(said(), message);
      assert.deepEqual(rows(), ['View 1', hostile]);
    }
    $('bookmark-file').files = [{size: 2 ** 25 + 1, arrayBuffer() { throw new Error('read an oversized file'); }}];
    await $('bookmark-file').onchange();
    assert.match(said(), /32 MiB/);
    panel.load({...sample, subject: null});
    assert.match(said(), /another model or revision/);
    assert.throws(() => panel.go('missing'), /missing/);
  },
  'an unknown schema keyword is refused, not ignored'() {
    assert.throws(() => checkBookmarks({...schema, uniqueItems: true}, sample), /Unsupported schema keyword/);
  },
};
for (const [name, test] of Object.entries(tests)) {
  try { await test(); } catch (error) { error.message = name + ': ' + error.message; throw error; }
}
const accepts = value => { try { checkBookmarks(schema, value); return true; } catch { return false; } };
console.log(JSON.stringify({tests: Object.keys(tests).length, accepted: cases.map(text => accepts(JSON.parse(text)))}));
