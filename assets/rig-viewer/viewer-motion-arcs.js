import * as THREE from './vendor/build/three.module.min.js';

export const MAX_MOTION_ARC_SAMPLES = 2000;

function findBone(root, id) {
  let match = null, count = 0;
  root.traverse(object => {
    if ((object.isBone || object.userData?.hatchBone?.id) &&
        (object.userData?.hatchBone?.id === id || object.name === id)) {
      match = object; count++;
    }
  });
  return count === 1 ? match : null;
}

/** Build a sampled world-space joint path from a clip without evaluating the live rig.
 * `root` and `clip` are read only. The returned overlay owns its geometry and materials.
 */
export function createMotionArc({root, clip, boneId, sampleRate = 30, maxSamples = 600,
  colorStart = 0x2ecc71, colorEnd = 0xe74c3c} = {}) {
  if (!root?.isObject3D || !clip?.tracks || !Number.isFinite(clip.duration) || clip.duration < 0)
    throw new Error('A rig root and animation clip are required.');
  if (typeof boneId !== 'string' || !boneId) throw new Error('A bone ID is required.');
  if (!Number.isFinite(sampleRate) || sampleRate <= 0 || !Number.isSafeInteger(maxSamples) ||
      maxSamples < 2 || maxSamples > MAX_MOTION_ARC_SAMPLES)
    throw new RangeError('Invalid motion arc sampling limits.');
  const duration = clip.duration;
  const regularSampleCount = duration > 0 ? Math.max(1, Math.ceil(duration * sampleRate)) : 0;
  if (!Number.isFinite(regularSampleCount) ||
      (duration > 0 && regularSampleCount + 1 > maxSamples))
    throw new RangeError('The clip exceeds the motion arc sample limit.');
  const times = [];
  for (let i = 0; i < regularSampleCount; i++)
    times.push(i / sampleRate);
  if (duration > 0) times.push(duration);
  else times.push(0);
  // Mixer evaluation only touches this separate hierarchy, never the live scene.
  const sampleRoot = root.clone(true);
  const bone = findBone(sampleRoot, boneId);
  if (!bone) throw new Error(`Bone not found or ambiguous: ${boneId}`);
  const mixer = new THREE.AnimationMixer(sampleRoot);
  const action = mixer.clipAction(clip);
  action.setLoop(THREE.LoopOnce, 1);
  action.clampWhenFinished = true;
  action.play();
  const points = [];
  for (const time of times) {
    mixer.setTime(time);
    sampleRoot.updateMatrixWorld(true);
    points.push(new THREE.Vector3().setFromMatrixPosition(bone.matrixWorld));
  }
  mixer.stopAllAction(); mixer.uncacheRoot(sampleRoot);

  const positions = new Float32Array(points.length * 3), colors = new Float32Array(points.length * 3);
  const speeds = points.map((p, i) => i ? p.distanceTo(points[i - 1]) / (times[i] - times[i - 1] || 1) : 0);
  const maxSpeed = Math.max(...speeds, 0), low = new THREE.Color(colorStart), high = new THREE.Color(colorEnd);
  points.forEach((p, i) => {
    p.toArray(positions, i * 3);
    low.clone().lerp(high, maxSpeed ? speeds[i] / maxSpeed : 0).toArray(colors, i * 3);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const lineMaterial = new THREE.LineBasicMaterial({vertexColors: true});
  const line = new THREE.Line(geometry, lineMaterial);
  const markerGeometry = new THREE.SphereGeometry(0.025, 8, 6);
  const markerMaterial = new THREE.MeshBasicMaterial({color: colorEnd});
  const marker = new THREE.Mesh(markerGeometry, markerMaterial);
  const overlay = new THREE.Group(); overlay.add(line, marker);
  let disposed = false;
  function update(time) {
    if (disposed) return;
    const t = THREE.MathUtils.clamp(Number.isFinite(time) ? time : 0, 0, duration);
    let i = 0;
    while (i + 1 < times.length && times[i + 1] < t) i++;
    const next = Math.min(i + 1, times.length - 1), span = times[next] - times[i];
    marker.position.copy(points[i]).lerp(points[next], span ? (t - times[i]) / span : 0);
    return marker.position;
  }
  update(0);
  return {object: line, line, overlay, marker, times, sampleTimes: times, points, speeds, update, dispose() {
    if (disposed) return;
    disposed = true; overlay.removeFromParent(); line.removeFromParent(); marker.removeFromParent();
    geometry.dispose(); lineMaterial.dispose(); markerGeometry.dispose(); markerMaterial.dispose();
  }};
}
