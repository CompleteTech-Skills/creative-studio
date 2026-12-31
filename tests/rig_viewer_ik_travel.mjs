import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

// Run the checked-in viewer module with the checked-in Three.js build. A
// temporary package directory lets Node resolve the module's ordinary bare
// `three` import without changing the viewer or adding a repository dependency.
const here = path.dirname(fileURLToPath(import.meta.url));
const repo = path.resolve(here, '..');
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'rig-viewer-ik-'));
try {
  const moduleDir = path.join(work, 'assets', 'rig-viewer');
  const threeDir = path.join(work, 'node_modules', 'three');
  fs.mkdirSync(moduleDir, {recursive: true});
  fs.mkdirSync(threeDir, {recursive: true});
  fs.writeFileSync(path.join(moduleDir, 'package.json'), JSON.stringify({type: 'module'}));
  fs.copyFileSync(path.join(repo, 'assets/rig-viewer/viewer-ik.js'), path.join(moduleDir, 'viewer-ik.js'));
  fs.cpSync(path.join(repo, 'assets/rig-viewer/vendor/build'), threeDir, {recursive: true});
  fs.writeFileSync(path.join(threeDir, 'package.json'), JSON.stringify({type: 'module', exports: './three.module.min.js'}));
  const {solveViewerIK} = await import(pathToFileURL(path.join(moduleDir, 'viewer-ik.js')));
  const input = JSON.parse(fs.readFileSync(0, 'utf8'));
  const results = [];
  // Three is resolved from the temporary package used by viewer-ik.js.
  const THREE = await import(pathToFileURL(path.join(threeDir, 'three.module.min.js')));
  for (const scenario of input.scenarios) {
    const model = new THREE.Group();
    if (scenario.modelFrame) {
      model.position.fromArray(scenario.modelFrame.translation);
      model.quaternion.fromArray(scenario.modelFrame.rotation);
      model.scale.fromArray(scenario.modelFrame.scale || [1, 1, 1]);
    }
    const root = new THREE.Bone(); root.name = 'skeleton-root'; model.add(root);
    root.position.fromArray(scenario.root.currentPosition);
    root.quaternion.fromArray(scenario.root.currentRotation);
    const transforms = new Map(scenario.boneTransforms.map(item => [item.id, item]));
    root.scale.fromArray(transforms.get('b0').scale);
    const ids = scenario.startsAtSkeletonRoot ? ['b0', 'b1', 'b2'] : ['b0', 'b1', 'b2', 'b3'];
    const bones = new Map([[ids[0], root]]);
    for (const id of ids.slice(1)) bones.set(id, new THREE.Bone());
    ids.forEach((id, i) => {
      const bone = bones.get(id), transform = transforms.get(id);
      bone.name = id;
      if (i > 0) {
        bone.position.fromArray(transform.translation);
        bone.quaternion.fromArray(transform.rotation);
        bone.scale.fromArray(transform.scale);
        bones.get(ids[i - 1]).add(bone);
      }
    });
    const chainIds = scenario.startsAtSkeletonRoot ? ids.slice(0, 3) : ids.slice(1);
    const objects = new Map([...bones].map(([id, bone]) => [id, bone]));
    const rig = {skeleton: {root: 'b0', bones: [
      {id: 'b0', rest: transforms.get('b0')},
      ...ids.slice(1).map(id => ({id, rest: transforms.get(id)}))
    ]}, controllers: {constraints: []}};
    const chain = {bones: chainIds, solver: 'two-bone', pole: scenario.pole,
      iterations: 32, tolerance: 1e-8};
    model.updateMatrixWorld(true);
    const rootReferencePosition = root.getWorldPosition(new THREE.Vector3());
    const rootReferenceRotation = root.getWorldQuaternion(new THREE.Quaternion());
    const goal = new THREE.Vector3(...scenario.targetRelative).applyQuaternion(rootReferenceRotation).add(rootReferencePosition);
    const rootRelative = node => node.getWorldPosition(new THREE.Vector3()).sub(rootReferencePosition)
      .applyQuaternion(rootReferenceRotation.clone().invert()).toArray();
    const startPos = () => rootRelative(bones.get(chainIds[0]));
    const midPos = () => rootRelative(bones.get(chainIds[1]));
    const endPos = () => rootRelative(bones.get(chainIds[2]));
    const runs = [];
    const repeat = Math.max(1, scenario.repeat || 1);
    for (let i = 0; i < repeat; i++) {
      solveViewerIK(model, objects, rig, chain, goal.toArray());
      runs.push({startRelative: startPos(), elbowRelative: midPos(), endRelative: endPos()});
    }
    results.push({name: scenario.name, elbowRelative: midPos(), endRelative: endPos(), runs});
  }
  process.stdout.write(JSON.stringify({results}));
} finally {
  fs.rmSync(work, {recursive: true, force: true});
}
