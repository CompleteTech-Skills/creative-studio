/* Runs the complete viewer.js on a real bundle in a simulated page. three.js, its WebGL renderer and its GLB loader are
   the real ones. Only the graphics card is a stand-in, which keeps a list of what the renderer asked for and gave back.
   Usage: node rig_viewer_comparison.mjs VIEWER_DIRECTORY COMPARISON_GLB (prepared by test_rig_interop.py) */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const directory = path.resolve(process.argv[2]), source = readFileSync(process.argv[3]);

/* The graphics card. Every texture that three.js binds counts as used, whatever the shader would do with it. */
const SAMPLERS = {map: 'SAMPLER_2D', normalMap: 'SAMPLER_2D', boneTexture: 'SAMPLER_2D', morphTargetsTexture: 'SAMPLER_2D_ARRAY'};
const TYPES = {SAMPLER_2D: 0x8B5E, SAMPLER_2D_ARRAY: 0x8DC1};   // three.js knows these two by number
const card = {}, numbers = new Map();
const constant = name => TYPES[name] ?? (numbers.has(name) || numbers.set(name, 0x10000 + numbers.size), numbers.get(name));
const commands = {
  getContextAttributes: () => ({alpha: true}), getExtension: name => name.startsWith('EXT_color_buffer') ? {} : null, getError: () => 0, isContextLost: () => false,
  getShaderPrecisionFormat: () => ({precision: 23, rangeMin: 127, rangeMax: 127}), getProgramInfoLog: () => '', getShaderInfoLog: () => '',
  getParameter: name => name === constant('VERSION') ? 'WebGL 2.0' : [constant('VIEWPORT'), constant('SCISSOR_BOX')].includes(name) ? [0, 0, 1, 1] : 4096,
  getProgramParameter: (_, name) => name === constant('ACTIVE_UNIFORMS') ? Object.keys(SAMPLERS).length : name !== constant('ACTIVE_ATTRIBUTES') && 1,
  getActiveUniform: (_, i) => ({name: Object.keys(SAMPLERS)[i], type: constant(Object.values(SAMPLERS)[i]), size: 1}),
  getUniformLocation: (_, name) => ({name}), checkFramebufferStatus: () => constant('FRAMEBUFFER_COMPLETE'),
};
const context = new Proxy({}, {get(_, name) {
  if (/^[A-Z]/.test(name)) return constant(name);
  if (commands[name]) return commands[name];
  const [, verb, kind] = /^(create|delete)(\w+)$/.exec(name) ?? [];
  if (verb === 'create') return () => { const item = {kind}; (card[kind] ??= new Set()).add(item); return item; };
  if (verb === 'delete') return item => { if (item) assert.ok(card[kind].delete(item), `This ${kind} was not on the graphics card.`); };
  return () => {};
}});

/* The page. */
class Element extends EventTarget {
  constructor(tag) {
    super();
    Object.assign(this, {tagName: tag.toUpperCase(), children: [], style: {}, value: '', textContent: '', checked: false, hidden: false,
      width: 640, height: 480, clientWidth: 640, clientHeight: 480, classList: {add() {}, remove() {}, toggle() {}}});
  }
  get firstChild() { return this.children[0]; }
  get options() { return this.children; }
  getContext(kind) { return kind === 'webgl2' ? context : null; }
  getBoundingClientRect() { return {left: 0, top: 0, width: 640, height: 480}; }
  setAttribute() {}
  append(...items) { this.children.push(...items); }
  appendChild(item) { this.append(item); }
  add(item) { this.append(item); }
  replaceChildren(...items) { this.children = items; }
  getRootNode() { return document; }
}
const elements = {}, $ = id => elements[id] ?? null, pictures = new Set(), addresses = new Set();
/* The controls of the page, with the state that it gives them. */
const html = readFileSync(path.join(directory, 'index.html'), 'utf-8');
const read = (text, name) => new RegExp(`\\b${name}="([^"]*)"`).exec(text)?.[1];
for (const {index, 0: text, 1: tag} of html.matchAll(/<(\w+)[^>]*\bid="[^>]*>/g)) {
  const element = elements[read(text, 'id')] = new Element(tag);
  Object.assign(element, {checked: /\bchecked\b/.test(text), max: read(text, 'max'), value: read(text, 'value') ?? ''});
  if (tag !== 'select') continue;
  const options = html.slice(index, html.indexOf('</select>', index)).match(/<option[^>]*>/g) ?? [];
  element.append(...options.map(option => ({value: read(option, 'value') ?? ''})));
  element.value = read(options.find(option => /\bselected\b/.test(option)) ?? options[0] ?? '', 'value') ?? '';
}
let frames = [], relayout = () => {}, spoiled = false;
Object.assign(globalThis, {window: globalThis, self: globalThis, devicePixelRatio: 1, location: {search: ''}, addEventListener() {},
  Option: class { constructor(text, value) { Object.assign(this, {text, value}); } },
  document: Object.assign(new EventTarget(), {getElementById: $, createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag)}),
  requestAnimationFrame: callback => frames.push(callback), cancelAnimationFrame() {}, matchMedia: () => ({matches: false}),
  ResizeObserver: class { constructor(callback) { relayout = callback; } observe() {} }, ProgressEvent: class extends Event {},
  createImageBitmap: async () => {
    if (spoiled) throw new Error('This image cannot be read.');
    const picture = {width: 2, height: 2, close() { pictures.delete(picture); }};
    pictures.add(picture);
    return picture;
  }});
const {createObjectURL, revokeObjectURL} = URL, fetchAddress = globalThis.fetch;
URL.createObjectURL = blob => { const url = createObjectURL(blob); addresses.add(url); return url; };
URL.revokeObjectURL = url => { addresses.delete(url); revokeObjectURL(url); };
class PageRequest { constructor(url) { this.url = url; } }
globalThis.Request = PageRequest;
globalThis.fetch = async (request, options) => {
  const url = request.url ?? request;
  return url.startsWith('blob:') ? fetchAddress(url, {signal: options?.signal}) : new Response(readFileSync(path.join(directory, url)));
};
console.error = () => {};   // fail() repeats each error there; the tests read the page instead.
console.warn = (...parts) => { throw new Error('Unexpected warning: ' + parts.join(' ')); };

const settle = () => new Promise(done => setTimeout(done, 5));
const frame = () => { for (const callback of frames.splice(0)) callback(performance.now()); };
await import(pathToFileURL(path.join(directory, 'viewer.js')));
for (let i = 0; i < 1000 && !window.hatchReady; i++) await settle();
assert.equal(window.hatchReady, true, $('errors').textContent);
relayout();
frame();
const {scene, renderer} = window.hatchReview;
const {loadModel, freeModel} = await import(pathToFileURL(path.join(directory, 'viewer-comparison.js')));

/* What is held now, on the graphics card and beside it. three.js keeps its own counts, so both are compared. */
function held() {
  frame();
  return {...Object.fromEntries(Object.entries(card).map(([kind, items]) => [kind, items.size])), ...renderer.info.memory,
    programs: renderer.info.programs.length, pictures: pictures.size, addresses: addresses.size, children: scene.children.length};
}
/* The same GLB with another JSON part. */
function edited(change) {
  const length = source.readUInt32LE(12), json = JSON.parse(source.subarray(20, 20 + length));
  change(json);
  let text = Buffer.from(JSON.stringify(json));
  text = Buffer.concat([text, Buffer.alloc(-text.length & 3, ' ')]);
  const head = Buffer.from(source.subarray(0, 20)), rest = source.subarray(20 + length);
  head.writeUInt32LE(20 + text.length + rest.length, 8);
  head.writeUInt32LE(text.length, 12);
  return Buffer.concat([head, text, rest]);
}
const named = name => edited(json => { json.scenes[0].name = name; });
/* A file whose bytes arrive when the test says so. */
function late(bytes) {
  let deliver;
  const arrived = new Promise(done => { deliver = done; });
  return {size: bytes.length, deliver, arrayBuffer: async () => { await arrived; return Uint8Array.from(bytes).buffer; }};
}
const choose = file => { $('compare-file').files = [file]; return $('compare-file').onchange(); };
const load = bytes => { const file = late(bytes); file.deliver(); return choose(file); };
const clear = () => $('clear-comparison').onclick();
const shown = () => scene.children.filter(item => item.position.x === 2.2 && item.isGroup);
const names = () => shown().map(item => item.name);
const bend = root => { let bone; root.traverse(item => { if (item.name === 'b1') bone = item; }); return bone.quaternion.toArray(); };
const model = scene.children.find(item => item.getObjectByName('b1'));
const fails = async (bytes, message) => {
  const file = late(bytes);
  if (bytes.pretend) file.size = bytes.pretend;
  file.deliver();
  const before = $('errors').textContent;
  await choose(file);
  assert.match($('errors').textContent.slice(before.length), message);
};

const empty = held();
const tests = {
  async 'the loader does not retain the parser or its input bytes'() {
    const file = late(source); file.deliver();
    const loaded = await loadModel(file);
    assert.deepEqual(Object.keys(loaded).sort(), ['animations', 'scene', 'scenes']);
    freeModel(loaded);
    assert.deepEqual(held(), empty);
  },
  async 'material extras are not textures and clearing permits the same file again'() {
    const metadata = edited(json => { for (const material of json.materials) material.extras = {isTexture: true}; });
    for (let i = 0; i < 3; i++) { await load(metadata); held(); }
    $('compare-file').value = 'comparison.glb';
    clear();
    assert.equal($('compare-file').value, '');
    assert.deepEqual(held(), empty);
    await load(metadata); clear();
    assert.deepEqual(held(), empty);
  },
  async 'a disposal failure forgets the old model and allows the next load'() {
    await load(source); held();
    const old = shown()[0], mesh = old.getObjectByProperty('isMesh', true);
    const broken = () => { throw new Error('disposal failed'); };
    mesh.geometry.addEventListener('dispose', broken);
    await load(source);
    assert.match($('errors').textContent, /disposal failed/);
    assert.deepEqual(shown(), []);
    mesh.geometry.removeEventListener('dispose', broken);
    freeModel({scenes: [old]});
    await load(source);
    assert.equal(shown().length, 1);
    clear();
    assert.deepEqual(held(), empty);
  },
  async 'the card sees everything that a comparison brings, or the other counts mean nothing'() {
    await load(source);
    const full = held();
    for (const kind of ['Buffer', 'Texture', 'VertexArray', 'geometries', 'textures', 'pictures', 'children']) assert.ok(full[kind] > empty[kind], `${kind}: ${full[kind]}`);
    assert.equal(full.textures - empty.textures, 3);   // its image, bones and morph targets
    clear();
    assert.deepEqual(held(), empty);
  },
  async 'thirty swaps hold no more than one model, and Clear gives all of it back'() {
    await load(source);
    const one = held();
    for (let i = 0; i < 30; i++) {
      await load(source);
      assert.deepEqual(held(), one, `after swap ${i + 1}`);
    }
    clear();
    assert.deepEqual(held(), empty);
    clear();
    assert.deepEqual(held(), empty);
  },
  async 'the reviewed model keeps everything, also when it is its own comparison'() {
    const own = readFileSync(path.join(directory, 'character.glb'));
    const kept = Object.fromEntries(Object.entries(card).map(([kind, items]) => [kind, [...items]]));
    for (let i = 0; i < 5; i++) { await load(own); held(); }
    clear();
    assert.deepEqual(held(), empty);
    /* The markers at contacts and sockets are made anew for each pose. The fixture has none. */
    for (const [kind, items] of Object.entries(kept)) for (const item of items) assert.ok(card[kind].has(item), `The reviewed model lost a ${kind}.`);
    assert.ok(scene.children.includes(model));
  },
  async 'a swap during playback keeps playing, and the new model is in step'() {
    window.hatchReview.selectClip('bend');
    $('clip').value = 'bend';
    await load(named('first'));
    $('play').onclick();
    const file = late(named('second')), done = choose(file);
    for (let i = 0; i < 5; i++) { frame(); await settle(); }
    assert.deepEqual(names(), ['first']);
    const {time} = window.hatchReview;
    assert.ok(time > 0);
    file.deliver();
    await done;
    assert.deepEqual(names(), ['second']);
    for (let i = 0; i < 5; i++) {
      frame();
      await settle();
      for (const [n, value] of bend(shown()[0]).entries()) assert.ok(Math.abs(value - bend(model)[n]) < 1e-6);
    }
    assert.ok(window.hatchReview.time > time);
    assert.equal($('play').textContent, 'Pause');
    clear();
    frame();
    assert.equal($('play').textContent, 'Pause');
    $('play').onclick();
    /* Paused, the new model takes the pose at the slider's time at once. */
    window.hatchReview.evaluate(.25);
    await load(source);
    assert.ok(Math.abs(bend(model)[2]) > .1);
    for (const [n, value] of bend(shown()[0]).entries()) assert.ok(Math.abs(value - bend(model)[n]) < 1e-6);
    clear();
    const end = Number($('timeline').max);
    window.hatchReview.evaluate(end);
    assert.ok(Math.abs(bend(model)[2]) > .1);
    await load(source);
    for (const [n, value] of bend(shown()[0]).entries()) assert.ok(Math.abs(value - bend(model)[n]) < 1e-6, 'load at endpoint');
    for (const t of [0, end, .25, end]) {
      window.hatchReview.evaluate(t);
      for (const [n, value] of bend(shown()[0]).entries()) assert.ok(Math.abs(value - bend(model)[n]) < 1e-6, `seek to ${t}`);
    }
    clear();
    window.hatchReview.evaluate(0);
  },
  async 'a load that fails leaves the comparison as it was and holds nothing'() {
    await load(named('kept'));
    const before = held(), [root] = shown(), known = new Set(pictures);
    await fails(Buffer.from('not a model'), /JSON|Unexpected/);
    await fails(edited(json => { delete json.scenes; delete json.scene; }), /has no scene/);
    await fails(edited(json => { json.buffers.push({uri: 'other.bin', byteLength: 4}); json.bufferViews[json.accessors[0].bufferView].buffer = 1; }), /embed all resources/);
    await fails(Object.assign(Buffer.from(source), {pretend: 256 * 1024 * 1024 + 1}), /256 MiB/);
    /* The loader gives no hold of what it read before it failed. Nothing refers to it, so the browser collects it. */
    for (const picture of pictures) if (!known.has(picture)) pictures.delete(picture);
    assert.deepEqual(held(), before);
    assert.equal(shown()[0], root);
    spoiled = true;
    await load(named('unpainted'));
    spoiled = false;
    assert.deepEqual(names(), ['unpainted']);
    assert.equal(held().addresses, empty.addresses);
    clear();
    assert.deepEqual(held(), empty);
  },
  async 'only the newest choice is shown, in whatever order the files are ready'() {
    const start = held(), errors = $('errors').textContent;
    const slow = late(named('slow')), quick = late(named('quick')), first = choose(slow), second = choose(quick);
    quick.deliver();
    await second;
    assert.deepEqual(names(), ['quick']);
    const one = held();
    slow.deliver();
    await first;
    assert.deepEqual([names(), held()], [['quick'], one]);
    const [a, b] = [late(named('a')), late(named('b'))], both = [choose(a), choose(b)];
    a.deliver();
    await both[0];
    assert.deepEqual([names(), held()], [['quick'], one]);
    b.deliver();
    await both[1];
    assert.deepEqual([names(), held()], [['b'], one]);
    /* A file that nobody waits for any more has nothing to report. */
    const bad = late(Buffer.from('not a model')), overtaken = choose(bad);
    await load(named('c'));
    bad.deliver();
    await overtaken;
    assert.deepEqual([names(), held(), $('errors').textContent], [['c'], one, errors]);
    /* Closing the file window without a choice changes nothing. */
    const waiting = late(named('d')), chosen = choose(waiting);
    $('compare-file').files = [];
    await $('compare-file').onchange();
    waiting.deliver();
    await chosen;
    assert.deepEqual([names(), held()], [['d'], one]);
    const never = late(named('never')), cleared = choose(never);
    clear();
    never.deliver();
    await cleared;
    assert.deepEqual([names(), held()], [[], start]);
  },
  async 'copies placed by the card, a moved texture, a lamp and a second scene are freed too'() {
    const rich = edited(json => {
      const {material} = json.meshes[0].primitives[0], texture = json.materials[material].pbrMetallicRoughness.baseColorTexture;
      json.materials.push({...json.materials[material], normalTexture: {...texture, extensions: {KHR_texture_transform: {offset: [.5, 0]}}}});
      json.extensionsUsed = ['EXT_mesh_gpu_instancing', 'KHR_texture_transform', 'KHR_lights_punctual'];
      json.extensions = {KHR_lights_punctual: {lights: [{type: 'directional'}]}};
      const {attributes} = json.meshes[0].primitives[0], plain = {POSITION: attributes.POSITION, NORMAL: attributes.NORMAL, TEXCOORD_0: attributes.TEXCOORD_0};
      json.meshes.push({primitives: [{attributes: plain, material: json.materials.length - 1}]});
      json.nodes.push({mesh: json.meshes.length - 1, extensions: {EXT_mesh_gpu_instancing: {attributes: {TRANSLATION: attributes.POSITION}}}},
        {extensions: {KHR_lights_punctual: {light: 0}}}, {mesh: json.meshes.length});
      json.scenes[0].nodes.push(json.nodes.length - 3, json.nodes.length - 2);
      /* The second scene is never drawn, but its image is decoded. */
      json.bufferViews.push({...json.bufferViews[json.images[0].bufferView]});
      json.images.push({...json.images[0], bufferView: json.bufferViews.length - 1});
      json.textures.push({source: 1});
      json.materials.push({pbrMetallicRoughness: {baseColorTexture: {index: 1}}});
      json.meshes.push({primitives: [{attributes: plain, material: json.materials.length - 1}]});
      json.scenes.push({nodes: [json.nodes.length - 1]});
    });
    await load(rich);
    const one = held();
    assert.ok(shown()[0].getObjectByProperty('isInstancedMesh', true) && shown()[0].getObjectByProperty('isLight', true));
    for (let i = 0; i < 5; i++) await load(rich);
    assert.deepEqual(held(), one);
    clear();
    /* A lamp lights the reviewed model too, so three.js builds that a second program, once, and keeps it. */
    const after = held();
    assert.deepEqual({...after, programs: 0, Program: 0, VertexArray: 0}, {...empty, programs: 0, Program: 0, VertexArray: 0});
    await load(rich);
    held();
    clear();
    assert.deepEqual(held(), after);
  },
};
for (const [name, test] of Object.entries(tests)) {
  try { await test(); } catch (error) { error.message = `${name}: ${error.message}`; throw error; }
}
process.stdout.write(JSON.stringify({tests: Object.keys(tests).length}));
process.exit(0);
