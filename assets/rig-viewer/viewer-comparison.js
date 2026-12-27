/* Loads the model to compare with, and frees it again. Every load builds its own geometry, materials, textures and
   skeletons, so a model can be freed whole without touching the reviewed one, even when both come from the same file. */
import * as THREE from 'three';
import {GLTFLoader} from './vendor/examples/jsm/loaders/GLTFLoader.js';

const MAX_BYTES = 256 * 1024 * 1024;

export async function loadModel(file) {
  if (file.size > MAX_BYTES) throw new Error('Comparison exceeds 256 MiB.');
  const manager = new THREE.LoadingManager(), images = [];
  manager.setURLModifier(url => {
    if (url.startsWith('blob:')) images.push(url);
    else if (!url.startsWith('data:')) throw new Error('Comparison GLB must embed all resources.');
    return url;
  });
  try {
    const gltf = await new GLTFLoader(manager).parseAsync(await file.arrayBuffer(), '');
    if (!gltf.scene) throw new Error('Comparison GLB has no scene.');
    const {scene, scenes, animations} = gltf;
    return {scene, scenes, animations};
  } finally {
    /* The loader forgets the copy of an image that it could not read, which would stay until the page closes. */
    for (const url of images) URL.revokeObjectURL(url);
  }
}

/** Free everything that a loaded model holds on the graphics card, and its decoded images. Take it out of the scene first. */
export function freeModel({scenes}) {
  const held = new Set();
  for (const scene of scenes) scene.traverse(item => {
    /* Instanced meshes and lights own graphics data themselves. */
    for (const part of [item.dispose && item, item.geometry, item.skeleton, item.material].flat()) if (part) held.add(part);
  });
  for (const part of [...held]) if (part.isMaterial) for (const value of Object.values(part)) if (value instanceof THREE.Texture) held.add(value);
  for (const part of held) {
    part.dispose();
    if (part.isTexture) part.source.data?.close?.();
  }
}
