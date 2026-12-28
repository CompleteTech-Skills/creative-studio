/* Run with: node --experimental-default-type=module tests/rig_viewer_boundaries.mjs */
import assert from 'node:assert/strict';
import * as THREE from '../assets/rig-viewer/vendor/build/three.module.min.js';
import {createBoundaryOverlay, MAX_TRIANGLES} from '../assets/rig-viewer/viewer-boundaries.js';

function segments(lines) {
  const p = lines.geometry.getAttribute('position'), result = [];
  for (let i = 0; i < p.count; i += 2) {
    const a = [p.getX(i), p.getY(i), p.getZ(i)].join(',');
    const b = [p.getX(i+1), p.getY(i+1), p.getZ(i+1)].join(',');
    result.push([a,b].sort().join('|'));
  }
  assert.equal(new Set(result).size, result.length);
  return result.sort();
}
const box = new THREE.BoxGeometry(2, 2, 2); // 24 face-seam vertices
const originalIndex = Array.from(box.index.array), originalPositions = Array.from(box.attributes.position.array);
const material = new THREE.MeshStandardMaterial({color: 0x123456});
const mesh = new THREE.Mesh(box, material);
let sourceDisposals = 0;
box.addEventListener('dispose', () => sourceDisposals++);
material.addEventListener('dispose', () => sourceDisposals++);
const closed = createBoundaryOverlay(box);
assert.deepEqual(segments(closed.lines), []);
assert.equal(closed.lines.material.color.getHex(), 0xff00ff);
let geometryDisposals = 0, materialDisposals = 0;
closed.lines.geometry.addEventListener('dispose', () => geometryDisposals++);
closed.lines.material.addEventListener('dispose', () => materialDisposals++);
const parent = new THREE.Group(); parent.add(closed.lines);
closed.dispose(); closed.dispose();
assert.equal(geometryDisposals, 1); assert.equal(materialDisposals, 1);
assert.equal(closed.lines.parent, null);
assert.equal(mesh.geometry, box); assert.equal(mesh.material, material);
assert.deepEqual(Array.from(box.index.array), originalIndex);
assert.deepEqual(Array.from(box.attributes.position.array), originalPositions);
assert.equal(sourceDisposals, 0);

const open = box.clone(); open.setIndex(originalIndex.slice(6));
// BoxGeometry's first face is +X.
const perimeter = ['1,-1,-1|1,-1,1', '1,-1,-1|1,1,-1', '1,-1,1|1,1,1', '1,1,-1|1,1,1'].sort();
for (const geometry of [open, open.toNonIndexed()]) {
  const overlay = createBoundaryOverlay(geometry);
  assert.deepEqual(segments(overlay.lines), perimeter);
  overlay.dispose();
}
const threeFaces = new THREE.BufferGeometry();
threeFaces.setAttribute('position', new THREE.Float32BufferAttribute([
  0,0,0, 1,0,0, 0,1,0,
  1,0,0, 0,0,0, 0,-1,0,
  0,0,0, 1,0,0, 0,0,1,
], 3));
const nonmanifold = createBoundaryOverlay(threeFaces);
assert.equal(segments(nonmanifold.lines).length, 7);
assert.ok(segments(nonmanifold.lines).includes('0,0,0|1,0,0'));
nonmanifold.dispose();
const invalid = threeFaces.clone(); invalid.setIndex([0, 1, 99]);
assert.throws(() => createBoundaryOverlay(invalid), /index/i);
invalid.setIndex([0, 1]); assert.throws(() => createBoundaryOverlay(invalid), /triangle/i);
invalid.setIndex([0, 1, -1]); assert.throws(() => createBoundaryOverlay(invalid), /index/i);
const nonfinite = threeFaces.clone(); nonfinite.attributes.position.setX(0, NaN);
assert.throws(() => createBoundaryOverlay(nonfinite), /finite/i);
const fractional = threeFaces.clone(); fractional.setIndex(new THREE.Float32BufferAttribute([0, 1, 1.5], 1));
assert.throws(() => createBoundaryOverlay(fractional), /index/i);
const degenerate = threeFaces.clone(); degenerate.setIndex([0, 1, 0]);
assert.throws(() => createBoundaryOverlay(degenerate), /degenerate/i);
const near = threeFaces.clone(); near.attributes.position.setX(3, 1.000001);
const nearOverlay = createBoundaryOverlay(near);
assert.equal(segments(nearOverlay.lines).length, 7);
assert.ok(!segments(nearOverlay.lines).includes('0,0,0|1,0,0'));
assert.ok(segments(nearOverlay.lines).some(s => s.includes('1.0000009536743164')));
nearOverlay.dispose();
// Distinct decoded positions must not collapse in the float32 output.
const rounded = new THREE.BufferGeometry();
rounded.setAttribute('position', new THREE.Uint32BufferAttribute([
  16777216,0,0, 16777217,0,0, 16777216,1,0,
], 3));
assert.throws(() => createBoundaryOverlay(rounded), /float32.*precision/i);
const underflow = new THREE.BufferGeometry();
underflow.setAttribute('position', new THREE.BufferAttribute(new Float64Array([
  0,0,0, Number.MIN_VALUE,0,0, 0,1,0,
]), 3));
assert.throws(() => createBoundaryOverlay(underflow), /float32.*precision/i);
// A collision across different triangles is just as invalid as one within a triangle.
const across = new THREE.BufferGeometry();
across.setAttribute('position', new THREE.Uint32BufferAttribute([
  16777216,0,0, 0,1,0, 0,0,1,
  16777217,0,0, 0,2,0, 0,0,2,
], 3));
assert.throws(() => createBoundaryOverlay(across), /float32.*precision/i);
assert.throws(() => createBoundaryOverlay(threeFaces, {maxTriangles: 2}), /limit/i);
assert.throws(() => createBoundaryOverlay(threeFaces, {maxTriangles: MAX_TRIANGLES + 1}), /limit/i);
console.log('boundary overlay tests passed');
