import assert from 'node:assert/strict';
import * as THREE from '../assets/rig-viewer/vendor/build/three.module.min.js';
import {inspectIntersection, measureRuler} from '../assets/rig-viewer/viewer-picking.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const vector = (a, b) => b.forEach((v, i) => near(a.getComponent(i), v));

// A ray hits a cube through a transformed hierarchy, and its front material group.
const group = new THREE.Group(); group.position.set(3, 4, 5); group.scale.set(2, 3, 4);
const materials = Array.from({length: 6}, (_, i) => new THREE.MeshBasicMaterial({name: `side${i}`}));
const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), materials); group.add(cube); group.updateMatrixWorld(true);
const ray = new THREE.Raycaster(new THREE.Vector3(3.2, 4.6, 20), new THREE.Vector3(0, 0, -1));
const hit = ray.intersectObject(cube)[0];
const pick = inspectIntersection(hit);
vector(pick.point, [3.2, 4.6, 7]);
near(pick.uv.x, 0.6); near(pick.uv.y, 0.7);
assert.equal(pick.materialIndex, 4); assert.equal(pick.materialName, 'side4');
assert.deepEqual(pick.joints, []); near(pick.fullWeightSum, 0);
const vertex = inspectIntersection(hit, 'vertex');
assert.ok(vertex.vertices.some(v => v.distanceTo(vertex.point) < 1e-8));
const edge = inspectIntersection(hit, 'edge');
vector(edge.point, [3.338461538461538, 4.507692307692308, 7]);
near(edge.uv.x, (edge.point.x - 2) / 2); near(edge.uv.y, (edge.point.y - 2.5) / 3);
const ruler = measureRuler(pick.point, new THREE.Vector3(4.2, 2.6, 9));
vector(ruler.deltaMeters, [1, -2, 2]); vector(ruler.deltaMillimeters, [1000, -2000, 2000]);
near(ruler.distanceMeters, 3); near(ruler.distanceMillimeters, 3000);

// Morph and skeleton both alter the picked triangle; six joints test complete aggregation.
const geo = new THREE.BufferGeometry();
geo.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 2,0,0, 0,2,0], 3));
geo.setAttribute('uv', new THREE.Float32BufferAttribute([0,0, 1,0, 0,1], 2));
geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute([0,1,2,3, 0,1,4,5, 0,2,4,5], 4));
geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute([.4,.3,.2,.1, .4,.3,.2,.1, .4,.3,.2,.1], 4));
geo.morphAttributes.position = [new THREE.Float32BufferAttribute([0,0,1, 0,0,1, 0,0,1], 3)]; geo.morphTargetsRelative = true;
const bones = Array.from({length: 6}, (_, i) => { const b = new THREE.Bone(); b.name = `joint${i}`; return b; });
const skin = new THREE.SkinnedMesh(geo, new THREE.MeshBasicMaterial({side: THREE.DoubleSide, name: 'skin'}));
for (const bone of bones) skin.add(bone);
skin.bind(new THREE.Skeleton(bones)); skin.morphTargetInfluences[0] = 1;
for (const bone of bones) bone.position.z = 2;
skin.position.set(1, 2, 0); skin.updateMatrixWorld(true);
const skinHit = new THREE.Raycaster(new THREE.Vector3(1.5, 2.5, 10), new THREE.Vector3(0,0,-1)).intersectObject(skin)[0];
const posed = inspectIntersection(skinHit);
vector(posed.point, [1.5, 2.5, 3]); near(posed.uv.x, .25); near(posed.uv.y, .25);
assert.equal(posed.materialName, 'skin'); assert.equal(posed.joints.length, 6);
assert.deepEqual(posed.joints.map(j => j.index), [0, 1, 2, 4, 3, 5]);
assert.deepEqual(posed.joints.map(j => j.name), ['joint0', 'joint1', 'joint2', 'joint4', 'joint3', 'joint5']);
[.4, .225, .175, .1, .05, .05].forEach((weight, i) => near(posed.joints[i].weight, weight));
near(posed.fullWeightSum, 1); near(posed.retainedWeightSum, 1);
const snapped = inspectIntersection(skinHit, 'vertex');
vector(snapped.point, [1, 2, 3]); near(snapped.uv.x, 0); near(snapped.uv.y, 0);

// A distinct joint at each corner exposes even tiny contributions from off-snap vertices.
const corners = new THREE.BufferGeometry();
corners.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 7,0,0, 0,1,0], 3));
corners.setAttribute('skinIndex', new THREE.Uint16BufferAttribute([0,0,0,0, 1,0,0,0, 2,0,0,0], 4));
corners.setAttribute('skinWeight', new THREE.Float32BufferAttribute([1,0,0,0, 1,0,0,0, 1,0,0,0], 4));
const cornerMesh = new THREE.SkinnedMesh(corners, skin.material);
cornerMesh.bind(new THREE.Skeleton([new THREE.Bone(), new THREE.Bone(), new THREE.Bone()]));
cornerMesh.updateMatrixWorld(true);
for (const [mode, x, y, ids, factors] of [
  ['vertex', 6.5, .02, [1], [0, 1, 0]],
  ['edge', 5.24, .18, [1, 2], [0, .75, .25]],
]) {
  const cornerRay = new THREE.Raycaster(new THREE.Vector3(x, y, 1), new THREE.Vector3(0, 0, -1));
  const result = inspectIntersection(cornerRay.intersectObject(cornerMesh)[0], mode);
  assert.deepEqual(result.joints.map(j => j.index), ids);
  vector(result.barycentric, factors);
  assert.equal(result.barycentric.x, 0);
}

// Half-float attributes must be decoded just as they are during skinning.
const halfIndices = new THREE.Float16BufferAttribute(new Uint16Array(12), 4);
const halfWeights = new THREE.Float16BufferAttribute(new Uint16Array(12), 4);
for (let i = 0; i < 3; i++) {
  halfIndices.setXYZW(i, 1, 0, 0, 0);
  halfWeights.setXYZW(i, 1, 0, 0, 0);
}
geo.setAttribute('skinIndex', halfIndices); geo.setAttribute('skinWeight', halfWeights);
const halfHit = new THREE.Raycaster(new THREE.Vector3(1.5, 2.5, 10), new THREE.Vector3(0,0,-1)).intersectObject(skin)[0];
assert.ok(halfHit);
for (const mode of ['point', 'edge', 'vertex']) {
  const halfPick = inspectIntersection(halfHit, mode);
  near(halfPick.fullWeightSum, 1); near(halfPick.retainedWeightSum, 1);
  assert.equal(halfPick.joints.length, 1);
  assert.equal(halfPick.joints[0].index, 1); assert.equal(halfPick.joints[0].name, 'joint1');
  near(halfPick.joints[0].weight, 1);
}
geo.deleteAttribute('uv'); assert.equal(inspectIntersection(skinHit).uv, null);
// A face can become degenerate after posing, even though a prior raycast produced a hit.
geo.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 0,0,0, 0,0,0], 3));
assert.throws(() => inspectIntersection(skinHit), /degenerate/i);
assert.throws(() => inspectIntersection(hit, 'bad'), /snap/i);

// Per-instance transforms are applied before the mesh's world transform.
const instanceGeometry = new THREE.BufferGeometry();
instanceGeometry.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 2,0,0, 0,2,0], 3));
instanceGeometry.setAttribute('uv', new THREE.Float32BufferAttribute([0,0, 1,0, 0,1], 2));
const instanceMaterial = new THREE.MeshBasicMaterial({side: THREE.DoubleSide});
const instances = new THREE.InstancedMesh(instanceGeometry, instanceMaterial, 2);
instances.setMatrixAt(0, new THREE.Matrix4().makeTranslation(-10, 0, 0));
instances.setMatrixAt(1, new THREE.Matrix4().makeTranslation(10, 0, 0));
instances.position.set(3, 4, 0); instances.scale.set(2, 3, 1); instances.updateMatrixWorld(true);
const instanceHit = new THREE.Raycaster(new THREE.Vector3(23.5, 4.75, 5), new THREE.Vector3(0,0,-1)).intersectObject(instances)[0];
assert.equal(instanceHit.instanceId, 1);
const instancePick = inspectIntersection(instanceHit);
vector(instancePick.point, [23.5, 4.75, 0]); near(instancePick.uv.x, .125); near(instancePick.uv.y, .125);
vector(inspectIntersection(instanceHit, 'vertex').point, [23, 4, 0]);
vector(inspectIntersection(instanceHit, 'edge').point, [23, 4.75, 0]);
assert.throws(() => inspectIntersection({...instanceHit, instanceId: undefined}), /ID/);

// Instanced morphs are not used by Three.js raycasting or getVertexPosition.
// The ray intersects both the base triangle and the triangle stretched at B.
const morphGeometry = instanceGeometry.clone();
morphGeometry.morphAttributes.position = [new THREE.Float32BufferAttribute([0,0,0, 4,0,0, 0,2,0], 3)];
const morphInstances = new THREE.InstancedMesh(morphGeometry, instanceMaterial, 1);
const morphSource = new THREE.Mesh(morphGeometry, instanceMaterial);
morphSource.morphTargetInfluences[0] = 1;
morphInstances.setMorphAt(0, morphSource);
morphInstances.updateMatrixWorld(true);
const morphHit = new THREE.Raycaster(new THREE.Vector3(1.5, .1, 5), new THREE.Vector3(0,0,-1)).intersectObject(morphInstances)[0];
assert.ok(morphHit);
for (const mode of ['point', 'edge', 'vertex']) {
  assert.throws(() => inspectIntersection(morphHit, mode), /instance.*morph/i);
}

const batch = new THREE.BatchedMesh(2, 6, 6, instanceMaterial);
batch.addGeometry(instanceGeometry); // The hit geometry starts at a nonzero vertex offset.
const geometryId = batch.addGeometry(instanceGeometry);
batch.addInstance(geometryId);
const batchId = batch.addInstance(geometryId);
batch.setMatrixAt(0, new THREE.Matrix4().makeTranslation(-10, 0, 0));
batch.setMatrixAt(batchId, new THREE.Matrix4().makeTranslation(10, 0, 0));
batch.position.set(3, 4, 0); batch.scale.set(2, 3, 1); batch.updateMatrixWorld(true);
const batchHit = new THREE.Raycaster(new THREE.Vector3(23.5, 4.75, 5), new THREE.Vector3(0,0,-1)).intersectObject(batch)[0];
assert.equal(batchHit.batchId, batchId);
const batchPick = inspectIntersection(batchHit);
vector(batchPick.point, [23.5, 4.75, 0]); near(batchPick.uv.x, .125); near(batchPick.uv.y, .125);
vector(inspectIntersection(batchHit, 'vertex').point, [23, 4, 0]);
vector(inspectIntersection(batchHit, 'edge').point, [23, 4.75, 0]);
assert.throws(() => inspectIntersection({...batchHit, batchId: undefined}), /ID/);
console.log('surface picking tests passed');
