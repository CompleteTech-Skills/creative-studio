import * as THREE from './vendor/build/three.module.min.js';

/** Inspect a Three.js raycast intersection. Update scene and skeleton world matrices before raycasting.
 * Coordinates are world-space meters; UVs and all joint weights are evaluated at the snapped point.
 * Joints are sorted by descending weight, then by index. Both weight sums cover the full list.
 * Degenerate posed triangles and instances with per-instance morphs are rejected.
 * Three.js raycasting does not account for per-instance morph weights.
 */
export function inspectIntersection(intersection, snap = 'point') {
  if (!['point', 'edge', 'vertex'].includes(snap)) throw new Error('Unknown snap mode');
  const {object, face, point} = intersection;
  if (!object?.isMesh || !face || !point) throw new Error('A mesh triangle intersection is required');
  if (object.isInstancedMesh && object.morphTexture) {
    throw new Error('Instanced meshes with per-instance morphs are not supported');
  }
  let worldMatrix = object.matrixWorld;
  if (object.isInstancedMesh || object.isBatchedMesh) {
    const id = object.isInstancedMesh ? intersection.instanceId : intersection.batchId;
    if (!Number.isInteger(id) || id < 0) throw new Error('An instance or batch ID is required');
    const localMatrix = new THREE.Matrix4();
    object.getMatrixAt(id, localMatrix);
    worldMatrix = new THREE.Matrix4().multiplyMatrices(object.matrixWorld, localMatrix);
  }
  const indices = [face.a, face.b, face.c];
  const vertices = indices.map(index => object.getVertexPosition(index, new THREE.Vector3()).applyMatrix4(worldMatrix));
  const triangle = new THREE.Triangle(...vertices);
  if (triangle.getArea() === 0) throw new Error('Degenerate posed triangle');
  const selected = point.clone();
  const barycentric = new THREE.Vector3();
  if (snap === 'point') {
    if (!triangle.getBarycoord(point, barycentric)) throw new Error('Degenerate posed triangle');
  } else {
    // Keep excluded corners exactly zero, even when a barycentric solve would round.
    let bestDistance = Infinity;
    for (let i = 0; i < 3; i++) {
      const next = (i + 1) % 3;
      const segment = new THREE.Line3(vertices[i], vertices[next]);
      const t = snap === 'vertex' ? 0 : segment.closestPointToPointParameter(point, true);
      const candidate = t === 0 ? segment.start : t === 1 ? segment.end : segment.at(t, new THREE.Vector3());
      const distance = candidate.distanceToSquared(point);
      if (distance < bestDistance) {
        bestDistance = distance;
        selected.copy(candidate);
        barycentric.set(0, 0, 0).setComponent(i, 1 - t).setComponent(next, t);
      }
    }
  }
  const factors = barycentric.toArray(), geometry = object.geometry;
  const uvAttribute = geometry.getAttribute('uv');
  const uv = uvAttribute ? indices.reduce((value, index, i) => value.addScaledVector(new THREE.Vector2().fromBufferAttribute(uvAttribute, index), factors[i]), new THREE.Vector2()) : null;
  const weights = geometry.getAttribute('skinWeight'), skinIndices = geometry.getAttribute('skinIndex');
  const contributions = new Map();
  if (object.isSkinnedMesh && weights && skinIndices) {
    indices.forEach((index, i) => {
      const vertexJoints = new THREE.Vector4().fromBufferAttribute(skinIndices, index);
      const vertexWeights = new THREE.Vector4().fromBufferAttribute(weights, index);
      for (let j = 0; j < 4; j++) {
        const joint = vertexJoints.getComponent(j), weight = vertexWeights.getComponent(j) * factors[i];
        if (weight !== 0) contributions.set(joint, (contributions.get(joint) ?? 0) + weight);
      }
    });
  }
  const allJoints = [...contributions].map(([index, weight]) => ({index, name: object.skeleton.bones[index]?.name ?? '', weight}))
    .sort((a, b) => b.weight - a.weight || a.index - b.index);
  const joints = allJoints;
  const sum = items => items.reduce((total, joint) => total + joint.weight, 0);
  const materialIndex = face.materialIndex ?? 0;
  const material = Array.isArray(object.material) ? object.material[materialIndex] : object.material;
  return {point: selected, vertices, barycentric, uv, materialIndex, materialName: material?.name ?? '',
    joints, retainedWeightSum: sum(joints), fullWeightSum: sum(allJoints)};
}

/** Signed delta is end minus start; both inputs are world-space meters. */
export function measureRuler(start, end) {
  const deltaMeters = end.clone().sub(start);
  return {deltaMeters, deltaMillimeters: deltaMeters.clone().multiplyScalar(1000),
    distanceMeters: deltaMeters.length(), distanceMillimeters: deltaMeters.length() * 1000};
}
