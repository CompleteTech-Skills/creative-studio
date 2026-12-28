import {Box3, Matrix4, MathUtils, Mesh, Quaternion, Vector3} from './vendor/build/three.module.min.js';

/* Inputs are already evaluated: their matrixWorld and bone transforms must be current.
   Extents are world-axis aligned, so placement changes do not affect their sizes.
   Counts are position entries and complete triangles, summed per mesh. Deltas are B - A. */
function measure(root) {
  let vertices = 0, triangles = 0;
  const box = new Box3(), point = new Vector3(), instanceMatrix = new Matrix4(), bones = new Map();
  root.traverse(object => {
    if (object.isBone || object.userData.hatchBone?.id) {
      const id = object.userData.hatchBone?.id || object.name || '';
      if (!bones.has(id)) bones.set(id, []);
      bones.get(id).push(object);
    }
    if (!object.isMesh || !object.geometry?.attributes.position) return;
    const geometry = object.geometry, count = geometry.attributes.position.count;
    vertices += count;
    triangles += Math.floor((geometry.index?.count ?? count) / 3);
    const instances = object.isInstancedMesh ? object.count : 1;
    const morphMesh = object.isInstancedMesh && object.morphTexture ? new Mesh(geometry) : null;
    for (let instance = 0; instance < instances; instance++) {
      if (object.isInstancedMesh) object.getMatrixAt(instance, instanceMatrix);
      if (morphMesh) object.getMorphAt(instance, morphMesh);
      for (let i = 0; i < count; i++) {
        (morphMesh || object).getVertexPosition(i, point);
        if (object.isInstancedMesh) point.applyMatrix4(instanceMatrix);
        box.expandByPoint(point.applyMatrix4(object.matrixWorld));
      }
    }
  });
  return {metrics: {vertices, triangles, extents: box.isEmpty() ? [0, 0, 0] : box.getSize(new Vector3()).toArray()}, bones};
}

/* Local bone identity follows the viewer's hatchBone id, falling back to name.
   Duplicate or unnamed IDs are ambiguous, never compared or called unmatched. */
export function comparePoses(rootA, rootB) {
  const left = measure(rootA), right = measure(rootB), a = left.metrics, b = right.metrics;
  const ids = [...new Set([...left.bones.keys(), ...right.bones.keys()])].sort();
  const joints = [], ambiguous = [], unmatched = {a: [], b: []};
  for (const id of ids) {
    const as = left.bones.get(id) || [], bs = right.bones.get(id) || [];
    if (!id || as.length > 1 || bs.length > 1) { ambiguous.push(id); continue; }
    if (!as.length) { unmatched.b.push(id); continue; }
    if (!bs.length) { unmatched.a.push(id); continue; }
    const qa = new Quaternion().copy(as[0].quaternion).normalize();
    const qb = new Quaternion().copy(bs[0].quaternion).normalize();
    const degrees = MathUtils.radToDeg(2 * Math.acos(Math.min(1, Math.abs(qa.dot(qb)))));
    // acos magnifies floating-point error near zero; keep the boundary stable.
    joints.push({id, degrees, flagged: degrees > 1 + 1e-9});
  }
  return {a, b, delta: {vertices: b.vertices - a.vertices, triangles: b.triangles - a.triangles,
    extents: b.extents.map((value, i) => value - a.extents[i])}, joints, ambiguous, unmatched};
}
