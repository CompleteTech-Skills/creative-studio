import assert from 'node:assert/strict';
import * as THREE from '../assets/rig-viewer/vendor/build/three.module.min.js';
import {comparePoses} from '../assets/rig-viewer/viewer-pose-deltas.js';

const geometry = new THREE.BufferGeometry();
geometry.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 2,0,0, 0,1,0, 2,1,0], 3));
geometry.setIndex([0,1,2, 1,3,2]);
const a = new THREE.Group(), b = new THREE.Group();
const meshA = new THREE.Mesh(geometry), meshB = new THREE.Mesh(geometry.clone());
a.add(meshA); b.add(meshB); b.position.set(10, 3, -7);
const bone = (root, name, degrees = 0) => {
  const item = new THREE.Bone(); item.name = name;
  item.quaternion.setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(degrees));
  root.add(item); return item;
};
const aSame = bone(a, 'same', 30), bSame = bone(b, 'same', 30);
bSame.quaternion.set(-bSame.quaternion.x, -bSame.quaternion.y, -bSame.quaternion.z, -bSame.quaternion.w);
bone(a, 'low'); bone(b, 'low', .99);
bone(a, 'high'); bone(b, 'high', 1.01);
bone(a, 'duplicate'); bone(a, 'duplicate'); bone(b, 'duplicate');
bone(a, 'onlyA'); bone(b, 'onlyB');
a.updateMatrixWorld(true); b.updateMatrixWorld(true);
const before = JSON.stringify(a.toJSON()) + JSON.stringify(b.toJSON());
let result = comparePoses(a, b);
assert.equal(JSON.stringify(a.toJSON()) + JSON.stringify(b.toJSON()), before);
assert.deepEqual(result.a, {vertices: 4, triangles: 2, extents: [2,1,0]});
assert.deepEqual(result.b, result.a);
assert.deepEqual(result.delta, {vertices: 0, triangles: 0, extents: [0,0,0]});
const joints = Object.fromEntries(result.joints.map(j => [j.id, j]));
assert.ok(joints.same.degrees < 1e-6 && !joints.same.flagged);
assert.ok(!joints.low.flagged && joints.high.flagged);
assert.deepEqual(result.ambiguous, ['duplicate']);
assert.deepEqual(result.unmatched, {a: ['onlyA'], b: ['onlyB']});
meshB.geometry = meshB.geometry.toNonIndexed();
result = comparePoses(a, b);
assert.equal(result.b.vertices, 6); assert.equal(result.b.triangles, 2);
assert.deepEqual(result.delta.extents, [0,0,0]);
meshB.geometry.attributes.position.setX(1, 3);
result = comparePoses(a, b);
assert.deepEqual(result.delta.extents, [1,0,0]);
// Morph and skinning must be measured at the evaluated pose, not at rest.
const morph = new THREE.BufferGeometry();
morph.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 1,0,0, 0,1,0], 3));
morph.morphAttributes.position = [new THREE.Float32BufferAttribute([0,0,0, 2,0,0, 0,1,0], 3)];
const m = new THREE.Mesh(morph); m.morphTargetInfluences[0] = 1;
const root = new THREE.Group(); root.add(m); root.updateMatrixWorld(true);
assert.deepEqual(comparePoses(root, root).a.extents, [2,1,0]);
assert.equal(aSame.quaternion.w, Math.cos(Math.PI / 12));

// A posed skeleton changes bounds even when the geometry itself is unchanged.
const skinGeometry = new THREE.BufferGeometry();
skinGeometry.setAttribute('position', new THREE.Float32BufferAttribute([0,0,0, 1,0,0, 0,1,0], 3));
skinGeometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute([0,0,0,0, 0,0,0,0, 0,0,0,0], 4));
skinGeometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute([1,0,0,0, 1,0,0,0, 1,0,0,0], 4));
const skinned = new THREE.SkinnedMesh(skinGeometry), joint = new THREE.Bone();
skinned.add(joint); skinned.bind(new THREE.Skeleton([joint]));
const skinRoot = new THREE.Group(); skinRoot.add(skinned); skinRoot.updateMatrixWorld(true);
joint.rotation.z = Math.PI / 4; skinRoot.updateMatrixWorld(true);
const posed = comparePoses(skinRoot, skinRoot).a.extents;
assert.ok(Math.abs(posed[0] - Math.SQRT2) < 1e-6);
assert.ok(Math.abs(posed[1] - Math.SQRT1_2) < 1e-6);

const c = new THREE.Group(), d = new THREE.Group();
bone(c, 'exact'); bone(d, 'exact', 1);
bone(c, 'offsetExact', 22); bone(d, 'offsetExact', 23);
bone(c, ''); bone(d, '');
const idA = bone(c, 'differentA'), idB = bone(d, 'differentB');
idA.userData.hatchBone = {id: 'canonical'}; idB.userData.hatchBone = {id: 'canonical'};
c.updateMatrixWorld(true); d.updateMatrixWorld(true);
const edge = comparePoses(c, d);
assert.equal(edge.joints.find(j => j.id === 'exact').flagged, false);
assert.equal(edge.joints.find(j => j.id === 'offsetExact').flagged, false);
assert.ok(edge.joints.some(j => j.id === 'canonical'));
assert.deepEqual(edge.ambiguous, ['']);
assert.deepEqual(edge.a.extents, [0, 0, 0]);

// GLTFLoader leaves non-deforming tagged parents as ordinary objects.
function taggedRig(degrees) {
  const root = new THREE.Group(), parent = new THREE.Group(), child = new THREE.Bone();
  parent.userData.hatchBone = {id: 'parent'};
  parent.rotation.z = THREE.MathUtils.degToRad(degrees);
  child.name = 'child'; parent.add(child); root.add(parent);
  const mesh = new THREE.SkinnedMesh(skinGeometry);
  root.add(mesh); root.updateMatrixWorld(true); mesh.bind(new THREE.Skeleton([child]));
  root.updateMatrixWorld(true);
  return root;
}
const tagged = comparePoses(taggedRig(0), taggedRig(15));
assert.ok(Math.abs(tagged.joints.find(j => j.id === 'parent').degrees - 15) < 1e-6);
assert.equal(tagged.joints.find(j => j.id === 'parent').flagged, true);

// Instance matrices are local to the mesh, and only active instances count.
const instances = new THREE.InstancedMesh(morph, undefined, 3);
instances.setMatrixAt(0, new THREE.Matrix4().makeTranslation(0, 0, 0));
instances.setMatrixAt(1, new THREE.Matrix4().makeTranslation(10, 0, 0));
instances.setMatrixAt(2, new THREE.Matrix4().makeTranslation(100, 0, 0));
instances.count = 2;
instances.rotation.z = Math.PI / 2;
const instanceRoot = new THREE.Group(); instanceRoot.add(instances); instanceRoot.updateMatrixWorld(true);
const instanceMetrics = comparePoses(instanceRoot, instanceRoot).a;
assert.ok(Math.abs(instanceMetrics.extents[0] - 1) < 1e-6);
assert.ok(Math.abs(instanceMetrics.extents[1] - 11) < 1e-6);
// Each instance has its own morph weights, independent of the source mesh.
m.morphTargetInfluences[0] = 0;
instances.setMorphAt(0, m);
m.morphTargetInfluences[0] = 1;
instances.setMorphAt(1, m);
const morphedInstanceMetrics = comparePoses(instanceRoot, instanceRoot).a;
assert.ok(Math.abs(morphedInstanceMetrics.extents[0] - 1) < 1e-6);
assert.ok(Math.abs(morphedInstanceMetrics.extents[1] - 12) < 1e-6);
instances.count = 0;
assert.deepEqual(comparePoses(instanceRoot, instanceRoot).a.extents, [0, 0, 0]);

console.log('pose delta tests passed');
