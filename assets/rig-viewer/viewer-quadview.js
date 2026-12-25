/* One or four views of the scene on one canvas: perspective, front, right and top, with a grid in real units. */
import * as THREE from 'three';
import {OrbitControls} from './vendor/examples/jsm/controls/OrbitControls.js';

/* The scene is +Y up, +Z forward and +X right. Each flat view names the world axes that point right and up on screen.
   The four-view cells follow third-angle projection: top above front, right beside front, so features line up. */
export const VIEWS = [
  {id: 'perspective', name: 'Perspective', cell: [1, 0]},
  {id: 'front', name: 'Front (+Z)', cell: [0, 1], right: [1, 0, 0], up: [0, 1, 0]},
  {id: 'right', name: 'Right (+X)', cell: [1, 1], right: [0, 0, -1], up: [0, 1, 0]},
  {id: 'top', name: 'Top (+Y)', cell: [0, 0], right: [1, 0, 0], up: [0, 0, -1]},
];
const GAP = 2;             // canvas pixels between two views
const MARGIN = 1.15;       // space around the model in the flat views
const WIRE_LAYER = 5;      // layers 1 to 4 hold the grid of each view
const UNITS = {m: 0, cm: -2, mm: -3};                   // powers of ten, in meters
const FINEST = {auto: -3, mm: -3, cm: -2, m: -1};       // finest line of each choice
const MAX_LINES = 120;     // most lines across a view, so that they never merge
const REACH = 70;          // lines on each side of the grid's middle: half of MAX_LINES plus the snapping
const AXIS_COLORS = [0xe0605e, 0x7fc25b, 0x5b93e6];     // X, Y, Z

const power = exponent => Number('1e' + exponent);
const vector = values => new THREE.Vector3().fromArray(values);

/** The exponent of the finest power-of-ten spacing that a view of this many meters can show in this unit. */
export function gridStep(meters, unit) {
  let exponent = FINEST[unit];
  while (meters > MAX_LINES * power(exponent) && exponent < 12) exponent++;
  return exponent;
}

/** count × 10^exponent meters as text. 'auto' picks the unit from the size. */
export function lengthText(count, exponent, unit) {
  const name = unit === 'auto' ? exponent >= 0 ? 'm' : exponent >= -2 ? 'cm' : 'mm' : unit;
  return `${Number(`${count}e${exponent - UNITS[name]}`)} ${name}`;
}

/** Width and height in meters that a camera of either kind shows at this distance. */
function visibleSize(camera, distance) {
  const e = camera.projectionMatrix.elements, w = e[15] - e[11] * distance;
  return [2 * w / e[0], 2 * w / e[5]];
}

/* Two parallel sets of lines, one unit apart, in the local XY plane. Every tenth line is a bold one. */
function gridLines(bold) {
  const points = [];
  for (let i = -REACH; i <= REACH; i++) if ((i % 10 === 0) === bold) points.push(i, -REACH, 0, i, REACH, 0, -REACH, i, 0, REACH, i, 0);
  return new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
}

class UnitGrid extends THREE.Group {
  constructor(axes, layer) {
    super();
    this.axes = axes;
    const lines = (geometry, color, opacity) => {
      const object = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({color, opacity, transparent: true, depthWrite: false}));
      object.layers.set(layer);
      object.renderOrder = this.children.length - 4;   // the lines share a plane: draw bold ones and axes last
      this.add(object);
      return object;
    };
    lines(gridLines(false), 0x6f97a3, .16);
    lines(gridLines(true), 0x8fb4bf, .42);
    /* The two world axes in this plane, so that the ground line and the center line stay recognizable. */
    this.lines = [[-REACH, 0, 0, REACH, 0, 0], [0, -REACH, 0, 0, REACH, 0]].map((points, i) => lines(
      new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(points, 3)),
      AXIS_COLORS[axes[i].toArray().findIndex(value => value !== 0)], .8));
    this.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(...axes));
  }

  /** Center the grid near a point, height meters along its normal, with lines 10^exponent meters apart. */
  update(center, height, exponent) {
    const step = power(exponent), [right, up, back] = this.axes;
    /* Moving by whole bold lines keeps every line on a multiple of the step from the world origin. */
    const middle = [right, up].map(axis => Math.round(center.dot(axis) / (10 * step)) * 10);
    this.scale.setScalar(step);
    this.position.copy(back).multiplyScalar(height).addScaledVector(right, middle[0] * step).addScaledVector(up, middle[1] * step);
    this.lines[0].position.y = -middle[1];
    this.lines[1].position.x = -middle[0];
    this.lines[0].visible = Math.abs(middle[1]) <= REACH;
    this.lines[1].visible = Math.abs(middle[0]) <= REACH;
  }
}

/** Draws the views and keeps them together. The perspective camera and its controls stay the viewer's own.
    resizeCamera(width, height) must give that camera the shape of its view; subjects() lists the models. */
export class ReviewViews {
  constructor({renderer, scene, element, resizeCamera, subjects}) {
    Object.assign(this, {renderer, scene, resizeCamera, subjects, layout: 'single', active: 'perspective', gridUnit: 'auto',
      target: new THREE.Vector3(), zoom: 1, size: new THREE.Vector3(1, 1, 1), depth: 20, floor: 0});
    this.wire = new THREE.MeshBasicMaterial({color: 0x06121a, wireframe: true, transparent: true, opacity: .5, depthWrite: false});
    this.offsetMaterials = new Set();
    this.panes = VIEWS.map((view, i) => {
      const overlay = document.createElement('div'), label = document.createElement('div'), ticks = document.createElement('div');
      overlay.className = 'view';
      label.className = 'view-label';
      ticks.className = 'view-ticks';
      ticks.setAttribute('aria-hidden', 'true');
      overlay.append(label, ticks);
      element.append(overlay);
      const flat = i > 0, {right, up} = flat ? view : VIEWS[3];
      const axes = [vector(right), vector(up), vector(right).cross(vector(up))];
      const pane = {id: view.id, view, overlay, label, ticks, axes, rect: null, camera: null, controls: null, grid: new UnitGrid(axes, i + 1)};
      scene.add(pane.grid);
      if (!flat) return pane;
      pane.camera = new THREE.OrthographicCamera();
      pane.camera.up.copy(axes[1]);
      pane.camera.layers.enable(i + 1);
      pane.controls = new OrbitControls(pane.camera, overlay);
      Object.assign(pane.controls, {enableRotate: false, minZoom: 1e-3, maxZoom: 1e4,
        mouseButtons: {LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN},
        touches: {ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN}});
      return pane;
    });
    /* The perspective view takes its input from the canvas underneath, where the viewer's own controls listen. */
    this.panes[0].overlay.style.pointerEvents = 'none';
    this.flat = this.panes.slice(1);
    this.wireOverlay = false;
    this.onchange = () => {};
    this.resize();
  }

  get shown() { return this.panes.filter(pane => pane.rect); }

  /** Aim every view at the model in this box. The caller places the perspective camera. */
  frame(box) {
    box.getCenter(this.target);
    box.getSize(this.size);
    this.zoom = 1;
    this.floor = box.min.y - .005;
    this.depth = Math.max(10, 20 * Math.max(...this.size));
    for (const {camera, controls} of this.flat) { camera.zoom = 1; controls.target.copy(this.target); }
    this.resize();
  }

  /** Show one view alone. */
  show(id) {
    this.focus(id);
    this.layout = 'single';
    this.resize();
    this.onchange();
  }

  /** Switch between all four views and the active one. */
  toggle() {
    this.layout = this.layout === 'quad' ? 'single' : 'quad';
    this.resize();
    this.onchange();
  }

  focus(id) {
    if (!VIEWS.some(view => view.id === id)) throw new Error('Unknown view.');
    this.active = id;
    this.onchange();
  }

  /** Lay the views out again, after the canvas or the layout changed. */
  resize() {
    const canvas = this.renderer.getDrawingBufferSize(new THREE.Vector2()), {width, height} = canvas;
    /* A hidden canvas has no size. Keep the last layout until it is shown again. */
    if (width < 8 || height < 8) return;
    this.canvas = canvas;
    const column = Math.floor((width - GAP) / 2), row = Math.floor((height - GAP) / 2);
    for (const pane of this.panes) {
      const [right, low] = pane.view.cell;
      if (this.layout === 'quad') pane.rect = {x: right && column + GAP, y: low && row + GAP,
        width: right ? width - column - GAP : column, height: low ? height - row - GAP : row};
      else pane.rect = pane.id === this.active ? {x: 0, y: 0, width, height} : null;
      pane.overlay.hidden = !pane.rect;
      if (pane.rect) Object.assign(pane.overlay.style, {left: `${100 * pane.rect.x / width}%`, top: `${100 * pane.rect.y / height}%`,
        width: `${100 * pane.rect.width / width}%`, height: `${100 * pane.rect.height / height}%`});
    }
    const flat = this.flat.filter(pane => pane.rect);
    /* One scale for the flat views, in which each of the three would show the whole model. */
    const {x, y, z} = this.size, least = key => Math.min(...flat.map(pane => pane.rect[key]));
    const scale = MARGIN * Math.max(Math.max(x, z) / least('width'), Math.max(y, z) / least('height'), 1e-9);
    for (const {camera, rect} of flat) {
      Object.assign(camera, {right: rect.width * scale / 2, left: -rect.width * scale / 2, top: rect.height * scale / 2, bottom: -rect.height * scale / 2});
      camera.updateProjectionMatrix();
    }
    const [{rect}] = this.panes;
    if (rect) this.resizeCamera(rect.width, rect.height);
  }

  /** Carry a pan or zoom in any view over to the others. */
  sync(camera, orbit) {
    /* Add up what each view's controls did since the last frame. A perspective pan may still be coasting. */
    const controls = [orbit, ...this.flat.map(pane => pane.controls)], target = this.target.clone();
    for (const item of controls) target.add(item.target).sub(this.target);
    camera.position.add(target.clone().sub(orbit.target));
    this.target.copy(target);
    this.zoom = this.flat.find(pane => pane.camera.zoom !== this.zoom)?.camera.zoom ?? this.zoom;
    for (const item of controls) item.target.copy(target);
    for (const {camera: flat, axes, grid} of this.flat) {
      /* Set from the axes, not from the controls' angles, so that the views stay exactly square to the model. */
      flat.position.copy(target).addScaledVector(axes[2], this.depth);
      flat.quaternion.copy(grid.quaternion);
      flat.near = 0;
      flat.far = 2 * this.depth;
      flat.zoom = this.zoom;
      flat.updateProjectionMatrix();
      flat.updateMatrixWorld();
    }
  }

  /** Match a view's grid, caption and numbers to what it shows. */
  measure(pane) {
    const {camera, axes, view} = pane, unit = this.gridUnit, flat = pane.controls !== null;
    const size = visibleSize(camera, camera.position.distanceTo(this.target)), exponent = gridStep(Math.max(...size), unit);
    pane.grid.update(this.target, flat ? this.target.dot(axes[2]) - .9 * this.depth : this.floor, exponent);
    const caption = `${view.name} · grid ${lengthText(1, exponent, unit)}, bold ${lengthText(1, exponent + 1, unit)}`;
    if (pane.label.textContent !== caption) pane.label.textContent = caption;
    if (!flat) return;
    /* Number the bold lines along the lower and right edges with their world coordinates. */
    const bold = power(exponent + 1), marks = [];
    for (const [i, edge] of ['left', 'bottom'].entries()) {
      const middle = this.target.dot(axes[i]), sign = Math.sign(axes[i].x + axes[i].y + axes[i].z);
      for (let n = Math.ceil((middle - size[i] / 2) / bold); n * bold <= middle + size[i] / 2; n++) {
        const place = 100 * ((n * bold - middle) / size[i] + .5);
        if (place > 6 && place < 94) marks.push([edge, place.toFixed(2) + '%', lengthText(n * sign, exponent + 1, unit)]);
      }
    }
    const key = JSON.stringify(marks);
    if (key === pane.marks) return;
    pane.marks = key;
    pane.ticks.replaceChildren(...marks.map(([edge, place, text]) => {
      const mark = document.createElement('span');
      mark.className = 'tick-' + edge;
      mark.style[edge] = place;
      mark.textContent = text;
      return mark;
    }));
  }

  /** Draw every shown view. Call after the perspective controls have moved their camera. */
  draw(camera, orbit) {
    const {renderer, canvas} = this, [main] = this.panes, ratio = renderer.getPixelRatio(), {autoClear} = renderer;
    main.camera = camera;
    camera.layers.enable(1);
    /* The controls measure the whole canvas. Without this, a pan in a smaller view would lag behind the pointer. */
    orbit.panSpeed = main.rect ? canvas.height / main.rect.height : 1;
    this.sync(camera, orbit);
    camera.updateMatrixWorld();
    for (const pane of this.shown) this.measure(pane);
    this.prepareModels();
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.autoClear = false;
    renderer.setScissorTest(true);
    for (const pane of this.shown) {
      const {x, y, width, height} = pane.rect, area = [x, canvas.height - y - height, width, height].map(value => value / ratio);
      renderer.setViewport(...area);
      renderer.setScissor(...area);
      renderer.render(this.scene, pane.camera);
      if (this.wireOverlay) this.drawWire(pane.camera);
    }
    renderer.setScissorTest(false);
    renderer.autoClear = autoClear;
  }

  get wireOverlay() { return this.wireShown; }

  set wireOverlay(shown) {
    this.wireShown = shown;
    if (shown) return;
    for (const material of this.offsetMaterials) material.polygonOffset = false;
    this.offsetMaterials.clear();
  }

  prepareModels() {
    /* Lights join the second pass, or three.js would set up every lit material again in each frame. */
    if (this.wireOverlay) for (const item of this.scene.children) if (item.isLight) item.layers.enable(WIRE_LAYER);
    for (const subject of this.subjects()) subject.traverse(item => {
      if (!item.isMesh) return;
      /* three.js keeps the bounds of the first pose it draws, and would drop a limb that has moved into a view since. */
      if (item.isSkinnedMesh) item.frustumCulled = false;
      if (!this.wireOverlay) return;
      item.layers.enable(WIRE_LAYER);
      /* Push the shading back a little, so that the lines on it stay visible. */
      for (const material of [item.material].flat()) {
        Object.assign(material, {polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1});
        this.offsetMaterials.add(material);
      }
    });
  }

  /** Draw the model's edges over the shading that is already there. */
  drawWire(camera) {
    const {mask} = camera.layers;
    camera.layers.set(WIRE_LAYER);
    this.scene.overrideMaterial = this.wire;
    this.renderer.render(this.scene, camera);
    this.scene.overrideMaterial = null;
    camera.layers.mask = mask;
  }

  /** The view under a point of the page, with its place on the page. */
  paneAt(clientX, clientY) {
    const page = this.renderer.domElement.getBoundingClientRect();
    const across = page.width / this.canvas.width, down = page.height / this.canvas.height;
    for (const {id, camera, rect} of this.shown) {
      const area = {id, camera, left: page.left + rect.x * across, top: page.top + rect.y * down, width: rect.width * across, height: rect.height * down};
      const x = clientX - area.left, y = clientY - area.top;
      if (x >= 0 && y >= 0 && x < area.width && y < area.height) return area;
    }
    return null;
  }
}

/* Keys go to a text field or list that has the focus. Sliders, check boxes and buttons do not use these keys. */
const typing = ({tagName = '', type, isContentEditable}) => isContentEditable || ['TEXTAREA', 'SELECT'].includes(tagName)
  || tagName === 'INPUT' && !['checkbox', 'radio', 'range', 'button', 'file'].includes(type);

/** Connect the buttons above the viewport and the Q and 1 to 4 keys. */
export function setupViews(views, viewport) {
  const $ = id => document.getElementById(id), hint = $('view-hint');
  views.onchange = () => {
    const quad = views.layout === 'quad';
    $('view-quad').setAttribute('aria-pressed', String(quad));
    for (const {id, overlay} of views.panes) {
      $('view-' + id).setAttribute('aria-pressed', String(!quad && id === views.active));
      overlay.classList.toggle('active', quad && id === views.active);
    }
    hint.hidden = quad;
    hint.textContent = views.active === 'perspective' ? 'Drag to orbit · wheel to zoom · right drag to pan' : 'Drag to pan · wheel to zoom';
  };
  $('view-quad').onclick = () => views.toggle();
  for (const {id} of VIEWS) $('view-' + id).onclick = () => views.show(id);
  $('grid-unit').onchange = () => { views.gridUnit = $('grid-unit').value; };
  $('wire-overlay').onchange = () => { views.wireOverlay = $('wire-overlay').checked; };
  viewport.addEventListener('dblclick', event => {
    const pane = views.layout === 'quad' && views.paneAt(event.clientX, event.clientY);
    if (pane) views.show(pane.id);
  });
  window.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.repeat || event.ctrlKey || event.altKey || event.metaKey || typing(event.target)) return;
    if (event.key.toLowerCase() === 'q') views.toggle();
    else if (['1', '2', '3', '4'].includes(event.key)) views.show(VIEWS[event.key - 1].id);
  });
  views.onchange();
}
