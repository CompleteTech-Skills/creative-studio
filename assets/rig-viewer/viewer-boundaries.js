import * as THREE from './vendor/build/three.module.min.js';

// Limit both traversal and the worst-case edge/output allocation, per geometry.
export const MAX_TRIANGLES = 200000;

/**
 * Build a static, local-space overlay for an entire triangle BufferGeometry.
 * Vertices with exactly equal decoded XYZ numbers are welded, including across
 * index/UV/normal seams; +0 and -0 are equal. No tolerance is applied. This
 * treats coincident disconnected surfaces as connected. Distinct positions that
 * collide at float32 precision are rejected. Draw ranges, groups,
 * skinning, morphs and instances are not evaluated. Rebuild after edits.
 *
 * The caller positions/parents `lines` in the source geometry's coordinate
 * space and calls dispose() when finished. Only overlay resources are owned.
 */
export function createBoundaryOverlay(geometry, {maxTriangles = MAX_TRIANGLES} = {}) {
  if (!Number.isSafeInteger(maxTriangles) || maxTriangles < 0 || maxTriangles > MAX_TRIANGLES)
    throw new RangeError('Invalid triangle limit.');
  const position = geometry?.getAttribute?.('position');
  if (!position || position.itemSize < 3 || !Number.isSafeInteger(position.count))
    throw new Error('Geometry needs a valid position attribute.');
  const index = geometry.getIndex(), count = index ? index.count : position.count;
  if (!Number.isSafeInteger(count) || count < 0 || count % 3 !== 0)
    throw new Error('Geometry must contain complete triangles.');
  if (count / 3 > maxTriangles) throw new RangeError('Triangle limit exceeded.');
  if (index && index.itemSize !== 1) throw new Error('Invalid index attribute.');

  const vertices = new Map(), floatVertices = new Map(), edges = new Map();
  function vertex(offset) {
    const i = index ? index.getX(offset) : offset;
    if (!Number.isSafeInteger(i) || i < 0 || i >= position.count)
      throw new RangeError(`Invalid vertex index at triangle offset ${offset}: ${i}.`);
    const xyz = [position.getX(i), position.getY(i), position.getZ(i)];
    if (!xyz.every(v => Number.isFinite(v) && Math.abs(v) <= 3.4028234663852886e38))
      throw new Error(`Position at vertex ${i} must be finite and representable as float32.`);
    const key = JSON.stringify(xyz); // JSON canonicalizes signed zero; no rounding or epsilon.
    let v = vertices.get(key);
    if (!v) {
      const floatKey = JSON.stringify(xyz.map(Math.fround));
      if (floatVertices.has(floatKey))
        throw new Error(`Position at vertex ${i} collides at float32 precision.`);
      v = {id: vertices.size, xyz};
      vertices.set(key, v);
      floatVertices.set(floatKey, v.id);
    }
    return v;
  }
  function edge(a, b) {
    const key = a.id < b.id ? `${a.id},${b.id}` : `${b.id},${a.id}`;
    const entry = edges.get(key);
    if (entry) entry.count++;
    else edges.set(key, {a, b, count: 1});
  }
  for (let i = 0; i < count; i += 3) {
    const a = vertex(i), b = vertex(i + 1), c = vertex(i + 2);
    if (a === b || b === c || c === a)
      throw new Error(`Degenerate triangle at offset ${i} has coincident vertices.`);
    edge(a, b); edge(b, c); edge(c, a);
  }
  const points = [];
  for (const {a, b, count: uses} of edges.values()) {
    if (uses !== 2) points.push(...a.xyz, ...b.xyz);
  }
  const overlayGeometry = new THREE.BufferGeometry();
  overlayGeometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
  const overlayMaterial = new THREE.LineBasicMaterial({color: 0xff00ff});
  const lines = new THREE.LineSegments(overlayGeometry, overlayMaterial);
  let disposed = false;
  return {lines, dispose() {
    if (disposed) return;
    disposed = true;
    lines.removeFromParent();
    overlayGeometry.dispose();
    overlayMaterial.dispose();
  }};
}
