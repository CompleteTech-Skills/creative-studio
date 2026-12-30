/* Run with: node --experimental-default-type=module tests/rig_viewer_motion_arcs.mjs */
import assert from 'node:assert/strict';
import * as THREE from '../assets/rig-viewer/vendor/build/three.module.min.js';
import {createMotionArc} from '../assets/rig-viewer/viewer-motion-arcs.js';

const root = new THREE.Group(); root.name = 'root'; root.position.set(9, 3, -2);
const hip = new THREE.Bone(); hip.name = 'hip';
const tip = new THREE.Bone(); tip.name = 'tip'; tip.position.x = 2;
root.add(hip); hip.add(tip); root.updateMatrixWorld(true);
const clip = new THREE.AnimationClip('walk', 1.05, [
  new THREE.VectorKeyframeTrack('root.position', [0, 1.05], [0, 0, 0, 4, 0, 0]),
  new THREE.QuaternionKeyframeTrack('hip.quaternion', [0, 1.05], [0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2]),
]);
const mixer = new THREE.AnimationMixer(root), beforePose = root.toJSON(), beforeClock = mixer.time;
const beforeClip = JSON.stringify(clip.toJSON());
const arc = createMotionArc({root, clip, boneId: 'tip', sampleRate: 2, maxSamples: 20});
assert.deepEqual(arc.times, [0, 0.5, 1, 1.05], 'includes nonuniform final interval');
assert.equal(arc.points.length, arc.times.length);
assert.ok(arc.points[0].distanceTo(arc.points.at(-1)) > 1, 'captures world motion through animated ancestors');
assert.ok(arc.object.geometry.getAttribute('color'), 'trajectory has speed-based vertex colors');
const geometry = arc.object.geometry, positions = geometry.getAttribute('position');
const path = arc.points.map(point => point.toArray());
arc.update(1.02); const markerEnd = arc.marker.position.clone();
arc.update(0.2); const markerReverse = arc.marker.position.clone();
arc.update(1.02);
assert.ok(arc.marker.position.distanceTo(markerEnd) < 1e-6, 'reverse seeks are deterministic');
assert.ok(markerReverse.distanceTo(markerEnd) > 0.1, 'time marker moves independently');
assert.equal(arc.object.geometry, geometry, 'scrubbing reuses geometry');
assert.equal(arc.object.geometry.getAttribute('position'), positions, 'scrubbing reuses position buffer');
assert.deepEqual(arc.points.map(point => point.toArray()), path, 'scrubbing does not rebuild path');
assert.deepEqual(root.toJSON(), beforePose, 'preserves live pose');
assert.equal(mixer.time, beforeClock, 'does not advance playback clock');
assert.equal(JSON.stringify(clip.toJSON()), beforeClip, 'does not edit clip');

const stationary = new THREE.Group(), still = new THREE.Bone(); still.name = 'still'; stationary.add(still);
const stationaryClip = new THREE.AnimationClip('still', 1.05, [
  new THREE.NumberKeyframeTrack('.userData.unused', [0, 1.05], [0, 0]),
]);
const stillArc = createMotionArc({root: stationary, clip: stationaryClip, boneId: 'still', sampleRate: 2});
assert.ok(stillArc.points.every(point => point.distanceTo(stillArc.points[0]) === 0), 'stationary bone remains stationary');
assert.ok(Array.from(stillArc.object.geometry.getAttribute('color').array).every(Number.isFinite));
assert.throws(() => createMotionArc({root: stationary, clip: stationaryClip, boneId: 'absent'}), /bone/i);
const overLimitClip = new THREE.AnimationClip('too-long', 2.1, [
  new THREE.NumberKeyframeTrack('.userData.unused', [0, 2.1], [0, 0]),
]);
assert.throws(
  () => createMotionArc({root: stationary, clip: overLimitClip, boneId: 'still', sampleRate: 2, maxSamples: 5}),
  RangeError,
  'clips needing more than maxSamples points are rejected instead of skipping motion',
);

const large = new THREE.Group(), selected = new THREE.Bone(); selected.name = 'selected'; large.add(selected);
for (let i = 0; i < 59; i++) { const bone = new THREE.Bone(); bone.name = `bone-${i}`; large.add(bone); }
const largeClip = new THREE.AnimationClip('many', 1, [
  new THREE.VectorKeyframeTrack('selected.position', [0, 1], [0, 0, 0, 1, 2, 3]),
]);
const largeArc = createMotionArc({root: large, clip: largeClip, boneId: 'selected', sampleRate: 5});
const reusedGeometry = largeArc.object.geometry;
for (let i = 0; i < 100; i++) largeArc.update((i % 11) / 10);
assert.equal(largeArc.object.geometry, reusedGeometry, 'repeated 60-bone scrubbing reuses geometry');
let gd = 0, md = 0;
largeArc.object.geometry.addEventListener('dispose', () => gd++);
largeArc.object.material.addEventListener('dispose', () => md++);
largeArc.dispose(); largeArc.dispose();
assert.equal(gd, 1); assert.equal(md, 1); assert.equal(largeArc.object.parent, null);
arc.dispose(); stillArc.dispose();
console.log('motion arc tests passed');
