/* Runs the viewer's renderer choice without a browser or a GPU.
   Usage: node studio_ui_backend_viewer.mjs VIEWER_DIRECTORY */
import assert from 'node:assert/strict';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const {BACKENDS, DEFAULT_BACKEND, requestedBackend, probeWebGPU, createRenderer} =
  await import(pathToFileURL(path.join(process.argv[2], 'renderer-backend.js')));
const warnings = [];
console.warn = (...parts) => warnings.push(parts.map(String).join(' '));
console.error = (...parts) => { throw new Error('Console error: ' + parts.join(' ')); };

const LIMITS = {maxTextureDimension2D: 16384, maxTextureArrayLayers: 256, maxUniformBufferBindingSize: 65536};
const adapterFor = (info = {isFallbackAdapter: false, vendor: 'acme', architecture: 'x1'}, limits = LIMITS) =>
  ({info, limits, features: new Set(), requestDevice: async () => { throw new Error('secret-device-detail'); }});
const gpuWith = adapter => ({calls: 0, async requestAdapter() { this.calls++; return adapter; }, getPreferredCanvasFormat: () => 'bgra8unorm'});
const never = name => () => { throw new Error(name + ' must not run.'); };

class Classic {
  constructor(options) { this.options = options; }
  capabilities = {maxTextureSize: 4096};
  info = {render: {calls: 3, triangles: 12}, memory: {geometries: 2, textures: 1}};
  drawn = [];
  render(...scene) { this.drawn.push(scene); }
}
/* Counts like three.js: WebGPU totals grow until reset, while `calls` counts something else. */
class Modern {
  constructor(options, {start = () => {}, backend = true} = {}) { Object.assign(this, {options, start, backend: {isWebGPUBackend: backend, device: Object.assign(new EventTarget(), {limits: options.requiredLimits})}}); }
  info = {render: {calls: 99, drawCalls: 7, triangles: 70}, memory: {geometries: 2, textures: 1}, reset() { Object.assign(this.render, {drawCalls: 0, triangles: 0}); }};
  disposed = 0;
  lost = [];
  onDeviceLost(info) { this.lost.push(info); }
  async init() { await this.start(); this.started = true; }
  hasInitialized() { return this.started === true; }
  dispose() { assert.ok(this.started); this.disposed++; }
  render() { this.info.render.drawCalls += 7; this.info.render.triangles += 70; }
}
const classicOptions = {antialias: true, alpha: true, preserveDrawingBuffer: true};
const create = options => createRenderer({createWebGL2: o => new Classic(o), createWebGPU: never('WebGPU'), onFailure: never('onFailure'), ...options});

async function fallsBack(options, reason) {
  const result = await create(options);
  assert.ok(result.renderer instanceof Classic);
  assert.deepEqual(result.renderer.options, classicOptions);
  assert.equal(result.backend, 'webgl2');
  assert.equal(result.requested, options.requested);
  assert.match(result.fallbackReason, reason);
  assert.equal(result.label, `WebGL 2 (${result.fallbackReason})`);
  assert.equal(result.capabilities.maxTextureSize, 4096);
  return result;
}

const tests = {
  'the address wins over the bundle, which wins over the default'() {
    assert.deepEqual(BACKENDS, ['auto', 'webgpu', 'webgl2']);
    assert.equal(requestedBackend('', undefined), DEFAULT_BACKEND);
    assert.equal(requestedBackend('?other=1', undefined), DEFAULT_BACKEND);
    for (const name of BACKENDS) {
      assert.equal(requestedBackend('', name), name);
      assert.equal(requestedBackend(`?x=1&backend=${name}`, 'webgl2'), name);
    }
  },
  'any other value is refused without repeating it'() {
    const refused = /^Unknown renderer backend\. Use auto, webgpu, webgl2\.$/;
    for (const value of ['', 'WebGPU', 'webgl', 'auto ', '<img src=x>', '__proto__', 'constructor', '0'])
      assert.throws(() => requestedBackend('?' + new URLSearchParams({backend: value}), 'auto'), {message: refused});
    for (const search of ['?backend', '?backend=auto&backend=webgl2', '?backend=auto&backend=auto', '?backend=%ff'])
      assert.throws(() => requestedBackend(search, 'auto'), {message: refused});
    for (const value of [null, '', 0, true, ['auto'], {}, 'gpu']) assert.throws(() => requestedBackend('', value), {message: refused});
  },
  async 'the probe reports the adapter, and why it cannot be used'() {
    const usable = await probeWebGPU(gpuWith(adapterFor()));
    assert.deepEqual(usable, {available: true, reason: null, software: false, vendor: 'acme', architecture: 'x1', limits: LIMITS});
    // Older browsers put the flag on the adapter, or say nothing.
    assert.equal((await probeWebGPU(gpuWith({limits: LIMITS, isFallbackAdapter: true}))).software, true);
    assert.equal((await probeWebGPU(gpuWith({limits: LIMITS}))).software, null);
    const failing = {async requestAdapter() { throw new Error('secret-driver-path'); }};
    for (const [gpu, reason] of [[undefined, /does not offer/], [null, /does not offer/], [gpuWith(null), /No WebGPU adapter/], [failing, /request failed/]]) {
      const result = await probeWebGPU(gpu);
      assert.equal(result.available, false);
      assert.match(result.reason, reason);
      assert.doesNotMatch(result.reason, /secret/);
      assert.equal(result.limits, null);
    }
    for (const name of Object.keys(LIMITS)) for (const value of [1, undefined]) {
      const result = await probeWebGPU(gpuWith(adapterFor({}, {...LIMITS, [name]: value})));
      assert.equal(result.available, false);
      assert.match(result.reason, /limits are too low/);
    }
  },
  async 'WebGL 2 by request never looks for WebGPU'() {
    const gpu = gpuWith(adapterFor()), result = await create({requested: 'webgl2', gpu});
    assert.equal(gpu.calls, 0);
    assert.deepEqual(result.renderer.options, classicOptions);
    assert.deepEqual([result.backend, result.fallbackReason, result.label, result.capabilities.webgpu], ['webgl2', null, 'WebGL 2', null]);
    result.draw('scene', 'camera');
    assert.deepEqual(result.renderer.drawn, [['scene', 'camera']]);
    assert.deepEqual(result.telemetry(), {drawCalls: 3, triangles: 12, geometries: 2, textures: 1});
  },
  async 'without a usable adapter both WebGPU requests fall back, every time'() {
    for (const requested of ['auto', 'webgpu']) for (let i = 0; i < 2; i++) {
      await fallsBack({requested, gpu: undefined}, /does not offer/);
      const {capabilities} = await fallsBack({requested, gpu: gpuWith(null)}, /No WebGPU adapter/);
      assert.equal(capabilities.webgpu.available, false);
    }
  },
  async 'a software adapter is used only when WebGPU is asked for by name'() {
    const gpu = gpuWith(adapterFor({isFallbackAdapter: true}));
    await fallsBack({requested: 'auto', gpu}, /software/);
    assert.equal((await create({requested: 'webgpu', gpu, createWebGPU: options => new Modern(options)})).backend, 'webgpu');
  },
  async 'WebGPU starts with the adapter\'s texture size and counts each picture once'() {
    for (const requested of ['auto', 'webgpu']) {
      const result = await create({requested, gpu: gpuWith(adapterFor()), createWebGL2: never('WebGL 2'), createWebGPU: options => new Modern(options)});
      assert.deepEqual(result.renderer.options, {antialias: true, alpha: true, requiredLimits: {maxTextureDimension2D: 16384}});
      assert.deepEqual([result.backend, result.fallbackReason, result.label, result.capabilities.maxTextureSize], ['webgpu', null, 'WebGPU', 16384]);
      result.draw(); result.draw();
      assert.deepEqual(result.telemetry(), {drawCalls: 7, triangles: 70, geometries: 2, textures: 1});
    }
  },
  async 'a renderer that does not start is discarded'() {
    const made = [], start = () => { throw new Error('secret-device-detail'); };
    for (const options of [{start}, {backend: false}]) {
      const {fallbackReason} = await fallsBack({requested: 'webgpu', gpu: gpuWith(adapterFor()),
        createWebGPU: o => made[made.push(new Modern(o, options)) - 1]}, /did not start/);
      assert.doesNotMatch(fallbackReason, /secret/);
    }
    assert.deepEqual(made.map(renderer => renderer.disposed), [0, 1]);
    await fallsBack({requested: 'webgpu', gpu: gpuWith(adapterFor()), createWebGPU: async () => { throw new Error('No file.'); }}, /did not start/);
  },
  async 'a lost device and the first drawing fault reach the page'() {
    const failures = [], {renderer} = await create({requested: 'webgpu', gpu: gpuWith(adapterFor()),
      createWebGPU: options => new Modern(options), onFailure: error => failures.push(error.message)});
    for (let i = 0; i < 3; i++) renderer.backend.device.dispatchEvent(new Event('uncapturederror'));
    assert.equal(failures.length, 1);
    renderer.onDeviceLost({reason: 'unknown'});
    assert.deepEqual(renderer.lost, [{reason: 'unknown'}]);
    assert.equal(failures.length, 2);
    for (const message of failures) assert.match(message, /\?backend=webgl2/);
  },
  async 'the vendored WebGPU build loads, and its failed device ends in the classic renderer'() {
    let asked = 0;
    const canvas = () => Object.assign(new EventTarget(), {style: {}, width: 300, height: 150, setAttribute() {}, getContext: () => null});
    globalThis.document = {createElementNS: canvas, createElement: canvas};
    globalThis.self ??= globalThis;
    const adapter = adapterFor(), {requestDevice} = adapter;
    adapter.requestDevice = descriptor => { asked = descriptor.requiredLimits.maxTextureDimension2D; return requestDevice(); };
    const gpu = gpuWith(adapter);
    Object.defineProperty(globalThis, 'navigator', {value: {gpu}, configurable: true});
    await fallsBack({requested: 'auto', gpu, createWebGPU: undefined}, /did not start/);
    assert.equal(asked, 16384);
    assert.ok(warnings.some(text => text.includes('secret-device-detail')) || warnings.some(text => text.includes('WebGPU is not available')));
  },
};

for (const [name, test] of Object.entries(tests)) {
  try { await test(); } catch (error) { error.message = `${name}: ${error.message}`; throw error; }
}
// Rejections that nobody handles would stop the page. Node reports them after this turn.
await new Promise(done => setTimeout(done, 50));
process.stdout.write(JSON.stringify({tests: Object.keys(tests).length}));
