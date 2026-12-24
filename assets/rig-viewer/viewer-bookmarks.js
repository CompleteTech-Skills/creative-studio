/* Review camera and saved views. scripts/review_bookmarks.py defines and owns the file format. */
import * as THREE from 'three';
import {OrbitControls} from './vendor/examples/jsm/controls/OrbitControls.js';

const radians = Math.PI / 180;
const OPENING_FOV = 36;
/* Vertical field of view behind a full-frame gate, 24 mm high. */
const LENSES = Object.fromEntries([35, 50, 85].map(mm => [mm + 'mm', 2 * Math.atan(12 / mm) / radians]));
const vector = values => new THREE.Vector3().fromArray(values);

/** One perspective and one orthographic camera that share a view: position, target, up, fov_deg, projection.
    The orthographic camera shows what fov_deg covers at the target, so both frame the target alike. */
export class ReviewCamera {
  constructor(element) {
    this.element = element;
    this.aspect = 1;
    this.near = .01;
    this.depth = 1000;
    this.cameras = {perspective: new THREE.PerspectiveCamera(), orthographic: new THREE.OrthographicCamera()};
    this.home = {position: [0, 0, 1], target: [0, 0, 0], up: [0, 1, 0], fov_deg: OPENING_FOV, projection: 'perspective'};
    this.set(this.home);
  }

  /** The view on screen or, during a flight, the view it is heading for. */
  get view() { return this.flight ? structuredClone(this.flight.view) : this.shown(); }

  shown() {
    const camera = this.camera;
    return {position: camera.position.toArray(), target: this.orbit.target.toArray(), up: camera.up.toArray(),
      fov_deg: this.fov, projection: camera.isOrthographicCamera ? 'orthographic' : 'perspective'};
  }

  set(view) {
    this.flight = null;
    /* New controls drop any leftover inertia and read the up axis, which they only do once.
       They also move the camera while they are built, so place it afterwards. */
    this.orbit?.dispose();
    this.camera = this.cameras[view.projection];
    this.camera.up.fromArray(view.up);
    this.orbit = new OrbitControls(this.camera, this.element);
    this.orbit.enableDamping = true;
    this.camera.position.fromArray(view.position);
    this.orbit.target.fromArray(view.target);
    this.fov = view.fov_deg;
    this.update(0);
  }

  /** Move to a view along an arc around the target. Orbiting waits until it arrives. */
  flyTo(view, seconds = .7) {
    if (!(seconds > 0)) return this.set(view);
    const from = this.shown(), pose = value => {
      const position = vector(value.position), target = vector(value.target);
      return {target, distance: position.distanceTo(target), fov: value.fov_deg, rotation:
        new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(position, target, vector(value.up)))};
    };
    this.set(from.projection === view.projection ? from : {...from, projection: 'perspective'});
    this.orbit.enabled = false;
    this.flight = {from: pose(from), to: pose(view), view: structuredClone(view), seconds, elapsed: 0};
  }

  /** Call once per frame, before rendering with this.camera. */
  update(seconds) {
    const camera = this.camera, target = this.orbit.target, flight = this.flight;
    if (flight) {
      flight.elapsed += seconds;
      if (flight.elapsed >= flight.seconds) return this.set(flight.view);
      const {from, to} = flight, t = THREE.MathUtils.smoothstep(flight.elapsed / flight.seconds, 0, 1);
      camera.quaternion.slerpQuaternions(from.rotation, to.rotation, t);
      target.lerpVectors(from.target, to.target, t);
      camera.position.set(0, 0, from.distance ** (1 - t) * to.distance ** t).applyQuaternion(camera.quaternion).add(target);
      camera.up.set(0, 1, 0).applyQuaternion(camera.quaternion);
      this.fov = THREE.MathUtils.lerp(from.fov, to.fov, t);
    } else {
      this.orbit.update();
      /* The wheel changes an orthographic camera's zoom. Keep it as distance instead, so one view describes both cameras. */
      if (camera.zoom !== 1) {
        camera.position.sub(target).divideScalar(camera.zoom).add(target);
        camera.zoom = 1;
      }
    }
    const distance = camera.position.distanceTo(target), half = distance * Math.tan(this.fov * radians / 2);
    camera.far = distance + this.depth;
    if (camera.isOrthographicCamera) {
      /* Distance only sets the scale here, so it must not clip: also draw what is behind the camera. */
      camera.near = -camera.far;
      Object.assign(camera, {top: half, bottom: -half, right: half * this.aspect, left: -half * this.aspect});
    } else Object.assign(camera, {near: this.near, fov: this.fov, aspect: this.aspect});
    camera.updateProjectionMatrix();
  }

  resize(width, height) {
    if (!(width > 0 && height > 0)) return;
    this.aspect = width / height;
    this.update(0);
  }

  /** Open on everything under object, with every node transform applied. */
  frame(object) {
    object.updateWorldMatrix(true, true);
    const box = new THREE.Box3().setFromObject(object), size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3()), span = Math.max(size.x, size.y, size.z);
    this.near = Math.max(.001, span * .005);
    this.depth = span * 100;
    this.home = {...this.home, target: center.toArray(),
      position: center.add(new THREE.Vector3(span * 1.3, span * .55, span * 2.3)).toArray()};
    this.set(this.home);
    return box;
  }

  /** '35mm', '50mm', '85mm', 'ortho', or '' for a perspective view through any other lens. */
  get lens() {
    const view = this.view;
    if (view.projection === 'orthographic') return 'ortho';
    return Object.keys(LENSES).find(name => Math.abs(LENSES[name] - view.fov_deg) < 1e-6) || '';
  }

  /** Change the lens and move the camera so that the target keeps its size on screen. */
  set lens(name) {
    const view = this.view, fov = LENSES[name] ?? view.fov_deg, target = vector(view.target);
    const scale = Math.tan(view.fov_deg * radians / 2) / Math.tan(fov * radians / 2);
    this.set({...view, fov_deg: fov, projection: name === 'ortho' ? 'orthographic' : 'perspective',
      position: vector(view.position).sub(target).multiplyScalar(scale).add(target).toArray()});
  }
}

const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const TYPES = {string: value => typeof value === 'string', number: Number.isFinite, integer: Number.isInteger,
  boolean: value => typeof value === 'boolean', null: value => value === null, array: Array.isArray, object: isObject};
/* Length in code points, as Python counts it. */
const length = text => [...text].length;
const RULES = {
  type: (name, value) => TYPES[name](value),
  const: (expected, value) => value === expected,
  enum: (allowed, value) => allowed.includes(value),
  pattern: (source, value) => typeof value !== 'string' || new RegExp(source, 'u').test(value),
  minLength: (limit, value) => typeof value !== 'string' || length(value) >= limit,
  maxLength: (limit, value) => typeof value !== 'string' || length(value) <= limit,
  minimum: (limit, value) => typeof value !== 'number' || value >= limit,
  maximum: (limit, value) => typeof value !== 'number' || value <= limit,
  minItems: (limit, value) => !Array.isArray(value) || value.length >= limit,
  maxItems: (limit, value) => !Array.isArray(value) || value.length <= limit,
  required: (names, value) => !isObject(value) || names.every(name => Object.hasOwn(value, name)),
};

/** Return the path of the first value that breaks the schema, or null. Handles only the keywords
    that review_bookmarks.py uses and refuses any other. */
export function schemaProblem(schema, value, root = schema, path = '') {
  for (const [key, rule] of Object.entries(schema)) {
    if (['$schema', '$defs', 'title', 'description', 'additionalProperties'].includes(key)) continue;
    let problem = null;
    if (key === '$ref') problem = schemaProblem(root.$defs[rule.replace('#/$defs/', '')], value, root, path);
    else if (key === 'anyOf') problem = rule.some(option => schemaProblem(option, value, root, path) === null) ? null : path || '/';
    else if (key === 'items') {
      if (Array.isArray(value)) for (let i = 0; i < value.length && problem === null; i++) problem = schemaProblem(rule, value[i], root, `${path}/${i}`);
    } else if (key === 'properties') {
      if (isObject(value)) for (const name of Object.keys(value)) {
        if (Object.hasOwn(rule, name)) problem = schemaProblem(rule[name], value[name], root, `${path}/${name}`);
        else if (schema.additionalProperties === false) problem = `${path}/${name}`;
        if (problem !== null) break;
      }
    } else if (!Object.hasOwn(RULES, key)) throw new Error('Unsupported schema keyword: ' + key);
    else if (!RULES[key](rule, value)) problem = path || '/';
    if (problem !== null) return problem;
  }
  return null;
}

/** Throw unless value is a usable review-bookmarks document. */
export function checkBookmarks(schema, value) {
  const problem = schemaProblem(schema, value);
  if (problem !== null) throw new Error('Not a valid bookmark file. Check ' + problem.slice(0, 200));
  const labels = new Set();
  for (const {label, position, target, up} of value.bookmarks) {
    if (labels.has(label)) throw new Error('Two bookmarks are named: ' + label);
    labels.add(label);
    const offset = vector(position).sub(vector(target)), distance = offset.length();
    if (Math.abs(Math.hypot(...up) - 1) > 1e-6) throw new Error('The up direction is not a unit vector: ' + label);
    if (!(distance >= 1e-6 && offset.divideScalar(distance).cross(vector(up)).length() >= 1e-7))
      throw new Error('The camera is on its target or looks along its up direction: ' + label);
  }
  return value;
}

/** The ordered list behind the panel. Every change is checked first, so a refused one changes nothing. */
export class BookmarkList {
  constructor(schema, subject) {
    this.schema = schema;
    this.subject = subject;
    this.value = {schema_version: 1, kind: 'review-bookmarks', id: 'review-bookmarks', version: '1.0.0', subject, bookmarks: []};
  }

  get document() { return structuredClone(this.value); }
  get labels() { return this.value.bookmarks.map(item => item.label); }

  find(label) {
    const found = this.value.bookmarks.find(item => item.label === label);
    if (!found) throw new Error('No bookmark is named: ' + label);
    return structuredClone(found);
  }

  /** Replace the list with a loaded document. Returns whether it was saved for this same subject. */
  load(value) {
    this.value = structuredClone(checkBookmarks(this.schema, value));
    return value.subject?.sha256 === this.subject.sha256;
  }

  change(bookmarks) { this.value = checkBookmarks(this.schema, {...this.value, subject: this.subject, bookmarks}); }

  /** Add a view and return its label. Without one, use the first free "View N". */
  add(label, view, active_mode) {
    const used = new Set(this.labels);
    let name = label.trim();
    for (let n = 1; !name; n++) if (!used.has('View ' + n)) name = 'View ' + n;
    this.change([...this.value.bookmarks, structuredClone({label: name, ...view, active_mode})]);
    return name;
  }

  remove(label) { this.change(this.value.bookmarks.filter(item => item.label !== label)); }

  /** Move a bookmark step places; past either end it stays where it is. */
  move(label, step) {
    const items = [...this.value.bookmarks], from = items.findIndex(item => item.label === label), to = from + step;
    if (from < 0 || to < 0 || to >= items.length) return;
    items.splice(to, 0, ...items.splice(from, 1));
    this.change(items);
  }
}

/** Connect the Camera panel. Returns the calls that window.hatchReview.bookmarks offers. */
export function setupBookmarks({camera, schema, subject, getMode, setMode, reducedMotion, download}) {
  const $ = id => document.getElementById(id), list = new BookmarkList(schema, subject);
  const say = text => { $('bookmark-status').textContent = text; };
  /* A bad file or name is the reviewer's to correct. It is not a viewer failure. */
  const attempt = action => async () => { try { await action(); } catch (error) { say(error.message); } };
  const showLens = () => {
    $('lens').value = camera.lens;
    $('lens').options[0].textContent = `Other lens (${camera.view.fov_deg.toFixed(1)}° vertical)`;
  };
  const button = (text, name, action) => {
    const element = document.createElement('button');
    element.textContent = text;
    element.setAttribute('aria-label', name);
    element.onclick = attempt(action);
    return element;
  };
  function render() {
    const {labels} = list;
    $('bookmarks').replaceChildren(...labels.map((label, i) => {
      const row = document.createElement('li');
      /* Rebuilding the list drops the focus, so give it back to the bookmark that moved. */
      const move = step => () => { list.move(label, step); render(); $('bookmarks').children[i + step].firstChild.focus(); };
      const up = button('↑', 'Move up: ' + label, move(-1)), down = button('↓', 'Move down: ' + label, move(1));
      up.disabled = i === 0;
      down.disabled = i === labels.length - 1;
      row.append(button(label, 'Go to: ' + label, () => go(label)), up, down,
        button('×', 'Delete: ' + label, () => { list.remove(label); render(); say('Deleted ' + label); }));
      return row;
    }));
  }
  function save(label = '') {
    const name = list.add(label, camera.view, getMode());
    render();
    say('Saved ' + name);
    return name;
  }
  function go(label, {seconds = .7} = {}) {
    const {active_mode, label: name, ...view} = list.find(label);
    setMode(active_mode);
    camera.flyTo(view, reducedMotion() ? 0 : seconds);
    showLens();
    say('Showing ' + name);
  }
  function load(value) {
    const same = list.load(value);
    render();
    say(same ? `Loaded ${list.labels.length} bookmarks.`
      : `Loaded ${list.labels.length} bookmarks saved for another model or revision. Check that each view still fits.`);
  }
  $('lens').onchange = () => { camera.lens = $('lens').value; showLens(); };
  $('reset-view').onclick = () => { camera.set(camera.home); showLens(); };
  $('save-bookmark').onclick = attempt(() => { save($('bookmark-label').value); $('bookmark-label').value = ''; });
  $('export-bookmarks').onclick = () => download('review-bookmarks.json', list.document);
  $('bookmark-file').onchange = attempt(async () => {
    const file = $('bookmark-file').files[0];
    if (!file) return;
    try {
      if (file.size > 32 * 1024 * 1024) throw new Error('The bookmark file exceeds 32 MiB.');
      let value;
      try { value = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(await file.arrayBuffer())); }
      catch { throw new Error('This file is not JSON.'); }
      load(value);
    } finally { $('bookmark-file').value = ''; }
  });
  showLens();
  render();
  return {save, go, load, move: (label, step) => { list.move(label, step); render(); },
    remove: label => { list.remove(label); render(); }, get document() { return list.document; }};
}
