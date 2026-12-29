import * as THREE from "three";
import { OrbitControls } from "/vendor/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "/vendor/examples/jsm/loaders/GLTFLoader.js";
import { TransformControls } from "./TransformControls.js";
const $ = (id) => document.getElementById(id),
  token = location.hash.slice(1);
// The bearer token lives in memory only, never in a query, asset URL or saved document.
history.replaceState(null, "", location.pathname);
const world = new THREE.Scene(),
  content = new THREE.Group(),
  overlays = new THREE.Group();
world.add(content, overlays);
let renderer,
  orbit,
  gizmo,
  camera,
  doc,
  revision,
  sha256,
  selection = new Set(),
  objects = new Map(),
  selectedBone = null,
  outlinerFlagTarget = null,
  nodes = new Map(),
  boneObjects = new Map(),
  saving = false,
  loading = false,
  pendingReload = null,
  installingRevision = null,
  busy = false,
  drag = null,
  translationSnap = 0,
  pointer = null,
  bookmark = null,
  copied = null,
  disposed = false,
  lost = false,
  mixers = [],
  playing = false,
  animationTime = 0,
  clipDuration = 0,
  loadEpoch = 0,
  currentSnapshot = null,
  previewActive = false,
  sceneAvailable = false;
const collapsed = new Set();
const extensions = [];
let evaluatedStates = new Map(), savedNativeState = null, nativeTransformReadonly = {};
let activeNativeCameraId = null;
const editorNode = Symbol("native-scene-node");
const errors = [],
  nativeMaterials = new Map(),
  helpers = [],
  selectionHelpers = [],
  normalMaterial = new THREE.MeshNormalMaterial(),
  solidMaterial = new THREE.MeshStandardMaterial({
    color: 0x9ab5c5,
    roughness: 0.8,
  });
const perspective = new THREE.PerspectiveCamera(45, 1, 0.01, 10000),
  orthographic = new THREE.OrthographicCamera(-5, 5, 5, -5, 0.01, 10000);
camera = perspective;
camera.position.set(6, 4, 7);
const grid = new THREE.GridHelper(20, 40, 0x527587, 0x293e4b),
  axes = new THREE.AxesHelper(1);
overlays.add(grid, axes);
world.add(new THREE.HemisphereLight(0xdcefff, 0x273040, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 2);
key.position.set(5, 8, 6);
world.add(key);
const overlayState = {
  grid: true,
  axes: true,
  bounds: true,
  bones: false,
  cameras: false,
  lights: false,
  safe: false,
  thirds: false,
};
let previewWarnings = [];
function showDiagnostics(message) {
  const messages = message ? [message, ...previewWarnings] : previewWarnings;
  $("diagnostic").hidden = messages.length === 0;
  $("diagnostic").textContent = messages.join("\n");
}
function diagnostic(error) {
  const text = error?.message || String(error);
  errors.push(text);
  showDiagnostics(text);
  $("status").textContent = "Operation rejected; saved state preserved.";
}
async function api(path, body) {
  const response = await fetch("/api/" + path, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      Authorization: "Bearer " + token,
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  });
  let result;
  try {
    result = await response.json();
  } catch {
    throw Error("Invalid local service response.");
  }
  if (!response.ok)
    throw Error(result.error?.message || result.message || "Request rejected.");
  return result;
}
async function upload(file) {
  if (file.size <= 0 || file.size > 64 * 1024 * 1024)
    throw Error("Choose a file between 1 byte and 64 MiB.");
  const response = await fetch("/api/uploads", {
    method: "POST",
    headers: {
      Authorization: "Bearer " + token,
      "Content-Type": "application/octet-stream",
      "X-Filename": encodeURIComponent(file.name),
    },
    body: file,
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error?.message || "Upload rejected.");
  return result;
}
function nodeLocked(id) { return evaluatedStates.get(id)?.locked !== false; }
function nodeSelectable(id) { return evaluatedStates.get(id)?.selectable === true; }
function canRestoreFlags(id) {
  const node = nodes.get(id);
  return node && (node.locked || !node.visible);
}
function transformReason(id) {
  if (nodeLocked(id)) return "Object is locked by native scene state.";
  if (!nodeSelectable(id)) return "Object is not selectable in native scene state.";
  return Object.hasOwn(nativeTransformReadonly, id) ? nativeTransformReadonly[id] : null;
}
function transformSelectionAllowed() { return selection.size > 0 && [...selection].every(id => !transformReason(id)); }
function applyNativeState(value) {
  const state = Array.isArray(value) ? new Map(value.map(node => [node.id, node])) : new Map(Object.entries(value));
  if (state.size !== nodes.size || [...nodes.keys()].some(id => !state.has(id)))
    throw Error("The evaluated native graph has no exact viewport node mapping.");
  const matrices = new Map();
  for (const [id, item] of state) {
    if (!Array.isArray(item.world_matrix) || item.world_matrix.length !== 4 ||
        item.world_matrix.some(row => !Array.isArray(row) || row.length !== 4 || row.some(number => !Number.isFinite(number))) ||
        ["editor_visible", "locked", "selectable", "cast_shadow", "receive_shadow"].some(field => typeof item[field] !== "boolean"))
      throw Error("The native viewport state is incomplete for " + id);
    matrices.set(id, new THREE.Matrix4().set(...item.world_matrix.flat()));
  }
  content.updateWorldMatrix(true, false);
  const local = new Map();
  for (const [id, object] of objects) {
    const parentId = object.parent?.[editorNode], parent = parentId ? matrices.get(parentId) : object.parent.matrixWorld;
    if (!parent || parent.determinant() === 0) throw Error("The native parent matrix cannot be represented in this viewport.");
    local.set(id, parent.clone().invert().multiply(matrices.get(id)));
  }
  evaluatedStates = state;
  for (const [id, object] of objects) {
    object.matrixAutoUpdate = false;
    object.matrix.copy(local.get(id));
    object.matrix.decompose(object.position, object.quaternion, object.scale);
    object.visible = state.get(id).editor_visible;
    function visit(child) {
      if (child !== object && child[editorNode]) return;
      if (child.isMesh) {
        child.castShadow = state.get(id).cast_shadow;
        child.receiveShadow = state.get(id).receive_shadow;
      }
      child.children.forEach(visit);
    }
    visit(object);
  }
  content.updateMatrixWorld(true);
}
function preview(scene) {
  if (!sceneAvailable) return;
  cancelDrag();
  playing = false;
  gizmo.detach();
  applyNativeState(scene.nodes);
  previewActive = true;
  refreshSelection();
}
function clearPreview() {
  if (!sceneAvailable) return;
  applyNativeState(savedNativeState.nodes);
  previewActive = false;
  refreshSelection();
}
function roots(ids = selection) {
  return [...ids].filter((id) => {
    let parent = nodes.get(id)?.parent;
    while (parent) {
      if (ids.has(parent)) return false;
      parent = nodes.get(parent)?.parent;
    }
    return true;
  });
}
function localTransform(object) {
  return {
    translation: object.position.toArray(),
    rotation: object.quaternion.normalize().toArray(),
    scale: object.scale.toArray(),
  };
}
function setTransform(object, value) {
  object.position.fromArray(value.translation);
  object.quaternion.fromArray(value.rotation);
  object.scale.fromArray(value.scale);
  object.updateMatrix();
}
function closeChannel(x, y) {
  return Math.abs(x - y) <= 32 * Number.EPSILON * Math.max(1, Math.abs(x), Math.abs(y));
}
function sameRotation(a, b) {
  // q and -q encode the same rotation.
  return [1, -1].some(sign => a.every((x, i) => closeChannel(x, sign * b[i])));
}
function sameTransform(a, b) {
  return a.translation.every((x, i) => closeChannel(x, b.translation[i])) &&
    a.scale.every((x, i) => closeChannel(x, b.scale[i])) && sameRotation(a.rotation, b.rotation);
}
function authoredDragTransform(record, preview) {
  const { authored, local } = record;
  return {
    // The viewport may have lost local offsets when it reconstructed the saved world matrices.
    translation: authored.translation.map((x, i) => x + (preview.translation[i] - local.translation[i])),
    rotation: sameRotation(preview.rotation, local.rotation) ? authored.rotation : preview.rotation,
    scale: authored.scale.map((x, i) => closeChannel(preview.scale[i], local.scale[i]) ? x : preview.scale[i]),
  };
}
function worldRotationDelta(primary, start) {
  // TransformControls rotates the local quaternion after removing only the
  // parent's rotation. Rebuild the requested rotation before applying scale.
  const rotation = new THREE.Quaternion();
  if (gizmo.axis) {
    // rotationAxis is already in parent space. Recover the world handle axis
    // directly, including the eye-facing and free rotation handles.
    const axis = new THREE.Vector3();
    if (gizmo.axis === "XYZE") axis.subVectors(gizmo.pointEnd, gizmo.pointStart).cross(gizmo.eye).normalize();
    else if (gizmo.axis === "E") axis.copy(gizmo.eye);
    else {
      axis[gizmo.axis.toLowerCase()] = 1;
      if (axis.clone().cross(gizmo.eye).lengthSq() === 0) axis.copy(gizmo.eye);
    }
    rotation.setFromAxisAngle(axis, gizmo.rotationAngle);
  } else {
    // A programmatic objectChange can supply a rotation without a pointer handle.
    const parent = primary.parent.getWorldQuaternion(new THREE.Quaternion()).normalize();
    rotation.copy(parent).multiply(primary.quaternion)
      .multiply(new THREE.Quaternion().fromArray(start.local.rotation).invert()).multiply(parent.invert());
  }
  return new THREE.Matrix4().makeRotationFromQuaternion(rotation);
}
function applyLocalRing(primary, start) {
  if (gizmo.mode !== "rotate" || gizmo.space !== "local" || !["X", "Y", "Z"].includes(gizmo.axis)) return;
  const axis = new THREE.Vector3();
  axis[gizmo.axis.toLowerCase()] = 1;
  const worldAxis = axis.clone().applyQuaternion(gizmo.worldQuaternionStart);
  const facing = worldAxis.dot(gizmo.eye);
  if (worldAxis.cross(gizmo.eye).lengthSq() > 1e-20) return;

  // TransformControls substitutes the world eye for a parallel ring. Measure
  // on the original plane even if roundoff changes that branch on later moves.
  const cross = gizmo.pointStart.clone().cross(gizmo.pointEnd);
  let angle = Math.atan2(cross.dot(gizmo.eye), gizmo.pointStart.dot(gizmo.pointEnd));
  if (gizmo.rotationSnap) angle = Math.round(angle / gizmo.rotationSnap) * gizmo.rotationSnap;
  primary.quaternion.fromArray(start.local.rotation)
    .multiply(new THREE.Quaternion().setFromAxisAngle(axis, facing < 0 ? -angle : angle)).normalize();
}
function pivotOffset(primaryId, id) {
  // Form both positions below their common ancestor, before its potentially
  // very large world translation can erase their separation.
  const ancestors = new Set();
  for (let object = objects.get(primaryId).parent; object; object = object.parent) ancestors.add(object);
  let common = objects.get(id).parent;
  while (common && !ancestors.has(common)) common = common.parent;
  if (!common) return null;
  function relative(identifier) {
    let object = objects.get(identifier), matrix = new THREE.Matrix4(), magnitude = 0;
    while (object !== common) {
      const nodeId = object?.[editorNode], node = nodes.get(nodeId);
      // Authored transforms cannot reproduce constrained, attached or pivoted nodes.
      if (!node || Object.hasOwn(nativeTransformReadonly, nodeId)) return null;
      const t = node.transform;
      const local = new THREE.Matrix4().compose(new THREE.Vector3().fromArray(t.translation),
        new THREE.Quaternion().fromArray(t.rotation), new THREE.Vector3().fromArray(t.scale));
      matrix.premultiply(local);
      magnitude = magnitude * new THREE.Matrix3().setFromMatrix4(local).elements.reduce((a, x) => a + Math.abs(x), 0) +
        new THREE.Vector3().fromArray(t.translation).length();
      object = object.parent;
    }
    return { position: new THREE.Vector3().setFromMatrixPosition(matrix), magnitude };
  }
  const a = relative(primaryId), b = relative(id);
  if (!a || !b) return null;
  const bound = 64 * Number.EPSILON * (a.magnitude + b.magnitude);
  const offset = b.position.clone().sub(a.position);
  if (!offset.toArray().every(Number.isFinite) || offset.toArray().some((value, i) =>
    Math.abs(value) <= bound && (value !== 0 || a.position.getComponent(i) !== 0))) return null;
  const basis = new THREE.Matrix3().setFromMatrix4(common.matrixWorld);
  const components = offset.toArray(), terms = basis.elements;
  offset.applyMatrix3(basis);
  if (offset.toArray().some((value, row) => {
    const size = components.reduce((sum, component, col) => sum + Math.abs(component * terms[col * 3 + row]), 0);
    return !Number.isFinite(value) || !Number.isFinite(size) || (size > 0 && Math.abs(value) <= 64 * Number.EPSILON * size);
  })) return null;
  return offset;
}
function dragTransforms(current) {
  const primary = objects.get(current.primary);
  if (!primary || (current.primaryObject && primary !== current.primaryObject)) return null;
  const start = current.records.get(current.primary);
  applyLocalRing(primary, start);
  primary.updateMatrixWorld(true);
  const worldRotation = gizmo.mode === "rotate" &&
    (gizmo.space === "world" || gizmo.axis === "E" || gizmo.axis === "XYZE");
  const moving = gizmo.mode === "translate";
  const worldOffset = moving ? primary.position.clone().sub(new THREE.Vector3().fromArray(start.local.translation))
    .applyMatrix3(new THREE.Matrix3().setFromMatrix4(primary.parent.matrixWorld)) : null;
  // Work on the basis and the displacement from the pivot separately. An
  // absolute world position can round away motion under a distant parent.
  const delta = worldRotation ? worldRotationDelta(primary, start) :
    primary.matrixWorld.clone().setPosition(0, 0, 0).multiply(start.world.clone().setPosition(0, 0, 0).invert());
  const transforms = new Map();
  for (const [id, record] of current.records) {
    if (transformReason(id)) return null;
    const object = objects.get(id);
    if (!object || (record.object && object !== record.object) || !object.parent) return null;
    if (id === current.primary && !worldRotation) {
      transforms.set(id, localTransform(primary));
      continue;
    }
    const parentInverse = object.parent.matrixWorld.clone().setPosition(0, 0, 0).invert();
    const toLocal = new THREE.Matrix3().setFromMatrix4(parentInverse);
    const position = new THREE.Vector3().fromArray(record.local.translation);
    if (moving) {
      position.add(worldOffset.clone().applyMatrix3(toLocal));
      transforms.set(id, { ...record.local, translation: position.toArray() });
      continue;
    }
    if (id !== current.primary) {
      const fromPivot = current.offsets.get(id);
      if (!fromPivot) return null;
      position.add(fromPivot.clone().applyMatrix4(delta).sub(fromPivot).applyMatrix3(toLocal));
    }
    const matrix = parentInverse.multiply(delta).multiply(record.world.clone().setPosition(0, 0, 0)).setPosition(position);
    const rotation = new THREE.Quaternion(), scale = new THREE.Vector3();
    if (!matrix.elements.every(Number.isFinite) || !(matrix.determinant() > 0)) return null;
    matrix.decompose(position, rotation, scale);
    if (scale.toArray().some((value) => !(value > 1e-10))) return null;
    const axes = scale.toArray().map((length, i) =>
      new THREE.Vector3().setFromMatrixColumn(matrix, i).divideScalar(length));
    if (Math.abs(axes[0].dot(axes[1])) > 1e-6 || Math.abs(axes[0].dot(axes[2])) > 1e-6 ||
        Math.abs(axes[1].dot(axes[2])) > 1e-6) return null;
    rotation.normalize();
    const recomposed = new THREE.Matrix4().compose(position, rotation, scale);
    // Match the native transform_for_matrix component-wise absolute and relative tolerances.
    if (!recomposed.elements.every((value, i) =>
      Math.abs(value - matrix.elements[i]) <= 1e-7 + 1e-7 * Math.abs(matrix.elements[i]))) return null;
    transforms.set(id, { translation: position.toArray(), rotation: rotation.toArray(), scale: scale.toArray() });
  }
  return transforms;
}
function nativeCommands(commands) {
  return commands.flatMap((command) => {
    if (command.operation) return [command];
    const identifier = command.id;
    if (command.op === "set-transform")
      return [
        {
          operation: "transform",
          parameters: {
            identifier,
            transform: command.transform,
            space: "local",
          },
        },
      ];
    if (command.op === "reparent")
      return [
        {
          operation: "reparent",
          parameters: {
            identifier,
            parent: command.parent,
            preserve_world: command.keep_world !== false,
          },
        },
      ];
    if (command.op === "set-node") {
      const patch = command.patch,
        result = [],
        flags = { identifier };
      for (const field of ["visible", "selectable", "locked"])
        if (field in patch) flags[field] = patch[field];
      if (patch.render)
        for (const [source, target] of [
          ["visible", "render_visible"],
          ["cast_shadow", "cast_shadow"],
          ["receive_shadow", "receive_shadow"],
        ])
          if (source in patch.render) flags[target] = patch.render[source];
      if (Object.keys(flags).length > 1)
        result.push({ operation: "node-flags", parameters: flags });
      if ("name" in patch)
        result.push({
          operation: "rename",
          parameters: { identifier, name: patch.name },
        });
      return result;
    }
    if (command.op === "set-collection")
      return [
        {
          operation: "collection",
          parameters: { identifier, visible: command.visible },
        },
      ];
    throw Error("Unsupported editor command.");
  });
}
function updateBusy() {
  loading = pendingReload !== null || installingRevision !== null;
  busy = saving || loading;
  window.editorReady = sceneAvailable && !loading;
  inspect();
  attach();
  $("undo").disabled = busy || !currentSnapshot?.undo_available;
  $("redo").disabled = busy || !currentSnapshot?.redo_available;
  document.querySelectorAll("#group,#ungroup,#duplicate,#delete,#show-all,#collections input")
    .forEach((control) => { control.disabled = busy || !sceneAvailable; });
  document.querySelectorAll("#outliner [data-id]")
    .forEach((control) => { control.draggable = !busy && nodeSelectable(control.dataset.id); });
}
function rejectPendingEdit() {
  if (!busy) return false;
  $("status").textContent = loading ? "Loading saved state. Retry when loading finishes." :
    "Save in progress; retry this edit when saving finishes.";
  return true;
}
async function commit(commands) {
  if (!sceneAvailable || rejectPendingEdit() || !commands.length) return;
  cancelDrag();
  const acknowledged = currentSnapshot;
  saving = true;
  updateBusy();
  gizmo?.detach();
  $("status").textContent = "Saving command…";
  try {
    const batch = nativeCommands(commands);
    for (const command of batch) {
      if (command.operation !== "transform") continue;
      const id = command.parameters.identifier;
      if (transformReason(id)) throw Error(transformReason(id));
      if (selection.has(id) && !transformSelectionAllowed())
        throw Error("Selected transforms are read-only in the native viewport.");
    }
    const result = await api("commands", {
      expected_revision: revision,
      expected_sha256: sha256,
      transaction_id: crypto.randomUUID(),
      commands: { schema_version: 1, commands: batch },
    });
    const displayed = await install(result);
    if (displayed === false) return;
    $("status").textContent = "Saved revision " + revision;
  } catch (error) {
    if (currentSnapshot === acknowledged) {
      clearPreview();
      buildCollections();
    }
    await refreshAfterRejection(error);
  } finally {
    saving = false;
    updateBusy();
  }
}
function select(id, add = false, toggle = false) {
  const next = new Set(add || toggle ? selection : []);
  if (toggle && next.has(id)) next.delete(id);
  else if (objects.has(id) && nodeSelectable(id)) next.add(id);
  replaceSelection(next);
}
function replaceSelection(next, flagTarget = null) {
  cancelDrag();
  selectedBone = null;
  outlinerFlagTarget = flagTarget;
  selection = next;
  refreshSelection();
}
function selectBone(id) {
  const bone = boneObjects.get(id);
  if (!bone || !nodeSelectable(bone.userData.ownerId)) return;
  select(bone.userData.ownerId);
  selectedBone = id;
  refreshSelection();
}
function boneSelection() {
  const bone = boneObjects.get(selectedBone);
  return bone
    ? {
        owner_id: bone.userData.ownerId,
        bone_name: bone.name,
        transform: localTransform(bone),
      }
    : null;
}
function refreshSelection() {
  selection = new Set([...selection].filter(id => objects.has(id) && nodeSelectable(id)));
  if (selection.size || !canRestoreFlags(outlinerFlagTarget)) outlinerFlagTarget = null;
  for (const row of $("outliner").querySelectorAll("[data-bone]"))
    row.setAttribute(
      "aria-selected",
      String(row.dataset.bone === selectedBone),
    );
  for (const extension of extensions)
    extension.refresh?.(currentSnapshot, [...selection]);
  for (const button of $("outliner").querySelectorAll("[data-id]"))
    button.setAttribute(
      "aria-selected",
      String(selection.has(button.dataset.id) || outlinerFlagTarget === button.dataset.id),
    );
  for (const h of selectionHelpers) {
    overlays.remove(h);
    h.dispose();
  }
  selectionHelpers.length = 0;
  for (const id of selection) {
    const obj = objects.get(id);
    if (!obj) continue;
    const h = new THREE.BoxHelper(obj, 0x66ddff);
    h.visible = overlayState.bounds;
    overlays.add(h);
    selectionHelpers.push(h);
  }
  attach();
  inspect();
}
function attach() {
  if (!sceneAvailable || !gizmo || busy || lost || previewActive || selectedBone || !transformSelectionAllowed()) {
    if (drag || gizmo?.dragging) cancelDrag();
    gizmo?.detach();
    return;
  }
  const id = roots()[0],
    object = objects.get(id);
  if (object) {
    for (const identifier of roots()) objects.get(identifier).matrixAutoUpdate = true;
    gizmo.attach(object);
    gizmo.enabled = true;
  } else {
    gizmo.detach();
    gizmo.enabled = false;
  }
}
function disposeContent() {
  cancelDrag(false);
  gizmo?.detach();
  mixers.forEach(({ mixer }) => mixer.stopAllAction());
  mixers = [];
  boneObjects.clear();
  objects.clear();
  nodes.clear();
  for (const helper of [...helpers, ...selectionHelpers]) {
    overlays.remove(helper);
    helper.dispose?.();
  }
  helpers.length = 0;
  selectionHelpers.length = 0;
  disposeResources(content, nativeMaterials.values());
  nativeMaterials.clear();
  content.clear();
}
function disposeResources(group, originals = []) {
  const geometries = new Set(),
    materials = new Set(),
    textures = new Set();
  function collectMaterials(value) {
    for (const material of Array.isArray(value) ? value : [value]) {
      if (!material || material === normalMaterial || material === solidMaterial || materials.has(material)) continue;
      materials.add(material);
      for (const property of Object.values(material))
        if (property?.isTexture) textures.add(property);
    }
  }
  for (const material of originals) collectMaterials(material);
  group.traverse((object) => {
    if (object.geometry) geometries.add(object.geometry);
    collectMaterials(object.material);
  });
  geometries.forEach((x) => x.dispose());
  materials.forEach((x) => x.dispose());
  textures.forEach((x) => x.dispose());
}
function materialFromNative(value, images) {
  const pbr = value.pbrMetallicRoughness || {},
    rgba = pbr.baseColorFactor || [1, 1, 1, 1],
    m = new THREE.MeshStandardMaterial({
      color: new THREE.Color(...rgba.slice(0, 3)),
      emissive: new THREE.Color(...(value.emissiveFactor ?? [0, 0, 0])),
      opacity: rgba[3],
      transparent: value.alphaMode === "BLEND",
      alphaTest: value.alphaMode === "MASK" ? (value.alphaCutoff ?? 0.5) : 0,
      side: value.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
      metalness: pbr.metallicFactor ?? 1,
      roughness: pbr.roughnessFactor ?? 1,
    });
  const image = images?.[pbr.baseColorTexture?.index];
  if (image) {
    const texture = new THREE.TextureLoader().load(image);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.flipY = false;
    m.map = texture;
  }
  return m;
}
async function assetObject(asset, targetMixers = mixers) {
  if (asset.format === "glb") {
    const bytes = Uint8Array.from(atob(asset.data), (c) => c.charCodeAt(0));
    const manager = new THREE.LoadingManager();
    manager.setURLModifier((url) => {
      if (!url.startsWith("data:") && !url.startsWith("blob:"))
        throw Error("External GLB resource refused.");
      return url;
    });
    const gltf = await new GLTFLoader(manager).parseAsync(bytes.buffer, "");
    if (gltf.animations.length) {
      const mixer = new THREE.AnimationMixer(gltf.scene);
      targetMixers.push({ mixer, clips: gltf.animations, root: gltf.scene });
    }
    return gltf.scene;
  }
  if (asset.format === "geometry") {
    const group = new THREE.Group();
    for (const mesh of asset.meshes) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(mesh.positions.flat(), 3),
      );
      geometry.setIndex(mesh.triangles.flat());
      if (mesh.normals)
        geometry.setAttribute(
          "normal",
          new THREE.Float32BufferAttribute(mesh.normals.flat(), 3),
        );
      else geometry.computeVertexNormals();
      if (mesh.uv)
        geometry.setAttribute(
          "uv",
          new THREE.Float32BufferAttribute(mesh.uv.flat(), 2),
        );
      const object = new THREE.Mesh(
        geometry,
        materialFromNative(asset.materials[mesh.material] || {}, asset.images),
      );
      object.name = mesh.name || mesh.id;
      object.userData.nativeMeshId = mesh.id;
      group.add(object);
    }
    return group;
  }
  throw Error(asset.message || "Unsupported geometry format.");
}
function setSceneAvailable(available) {
  sceneAvailable = available;
  overlays.visible = available;
  document.querySelectorAll("nav :is(button,select,input):not(#undo,#redo,#refresh), " +
    ".selection-tools button,#filter,#overlay-controls input,#clip,#play,#time,#show-all")
    .forEach((control) => { control.disabled = !available; });
  updateTool();
  orbit.enabled = available && $("view").value !== "camera";
  inspect();
}
async function install(snapshot) {
  // A late command or history response must not cancel a newer GLB decode.
  if (snapshot.revision < revision || snapshot.revision < installingRevision) {
    updateBusy();
    return false;
  }
  cancelDrag();
  const epoch = ++loadEpoch;
  installingRevision = snapshot.revision;
  updateBusy();
  // Decode into private objects. A superseded load must never change the
  // displayed scene, its animation mixers or the revision used for commands.
  const decoded = new Map(), animations = [], warnings = [];
  try {
    const state = snapshot.viewport_state;
    if (!state || state.revision !== snapshot.revision || state.sha256 !== snapshot.sha256)
      throw Error("The repository supplied no exact native viewport evaluation.");
    if (state.available !== false && !snapshot.scene?.nodes)
      throw Error("The repository supplied no native Scene3D scene.");
    const assets = snapshot.viewport_assets || {};
    for (const node of state.available === false ? [] : snapshot.scene.nodes) {
      if (!node.asset) continue;
      const reference = node.asset;
      const component = node.metadata?.source_component;
      let asset = component !== undefined ? snapshot.viewport_nodes?.[node.id] :
        assets[JSON.stringify([reference.id, reference.version, reference.path, reference.sha256])];
      if (component !== undefined && asset?.format !== "unavailable" &&
          (asset?.source_component !== component || !asset.asset_reference ||
           JSON.stringify([asset.asset_reference.id, asset.asset_reference.version, asset.asset_reference.path, asset.asset_reference.sha256]) !==
           JSON.stringify([reference.id, reference.version, reference.path, reference.sha256])))
        asset = {format: "unavailable", message: "No exact native component projection."};
      try {
        if (!asset) throw Error("No verified viewport adapter.");
        decoded.set(node.id, await assetObject(asset, animations));
      } catch (error) {
        warnings.push("Asset " + reference.id + ": " + error.message);
      }
      if (epoch !== loadEpoch) return false;
    }
    try {
      return displaySnapshot(snapshot, decoded, animations, warnings);
    } catch (error) {
      // A partial scene must never accept commands.
      selection.clear();
      outlinerFlagTarget = selectedBone = null;
      setSceneAvailable(false);
      throw error;
    }
  } catch (error) {
    if (epoch !== loadEpoch) return false;
    throw error;
  } finally {
    if (epoch === loadEpoch) {
      installingRevision = null;
      updateBusy();
    } else {
      for (const object of decoded.values()) disposeResources(object);
    }
  }
}
function publishRevision(snapshot) {
  currentSnapshot = snapshot;
  revision = snapshot.revision;
  sha256 = snapshot.sha256;
  $("revision").textContent = "Revision " + revision + " · " + String(sha256).slice(0, 10);
}
function displaySnapshot(snapshot, decoded, animations, warnings) {
  previewWarnings = [];
  showDiagnostics();
  const recoveringViewport = currentSnapshot?.viewport_state?.available === false;
  previewActive = false;
  selectedBone = null;
  doc = snapshot.scene;
  savedNativeState = snapshot.viewport_state;
  nativeTransformReadonly = savedNativeState.transform_readonly || {};
  if (savedNativeState.available === false) {
    disposeContent();
    evaluatedStates.clear();
    selection.clear();
    selectedBone = outlinerFlagTarget = activeNativeCameraId = null;
    drag = null;
    camera = orbit.object = gizmo.camera = perspective;
    world.background = null;
    renderer.toneMappingExposure = 1;
    buildClips();
    clipDuration = 0;
    $("clock").textContent = "0 s";
    $("outliner").replaceChildren();
    $("collections").replaceChildren();
    $("stats").textContent = "";
    $("view-label").textContent = "Viewport unavailable";
    resize();
    setSceneAvailable(false);
    publishRevision(snapshot);
    diagnostic(savedNativeState.error?.message || "Native viewport evaluation is unavailable.");
    $("status").textContent = "Saved revision " + revision + "; viewport unavailable.";
    window.editorReady = false;
    return false;
  }
  disposeContent();
  mixers = animations;
  world.background = new THREE.Color(
    ...(doc.world?.background || [0.05, 0.08, 0.12]),
  );
  renderer.toneMappingExposure = 2 ** (doc.world?.exposure || 0);
  for (const node of doc.nodes) {
    nodes.set(node.id, node);
    const object = new THREE.Group();
    object.name = node.name;
    object[editorNode] = node.id;
    objects.set(node.id, object);
    setTransform(object, node.transform);
    object.visible = node.visible;
    content.add(object);
    if (decoded.has(node.id)) object.add(decoded.get(node.id));
    if (node.type === "camera") {
      const c = node.camera,
        actual =
          c.projection === "orthographic"
            ? new THREE.OrthographicCamera(
                -c.orthographic_height / 2,
                c.orthographic_height / 2,
                c.orthographic_height / 2,
                -c.orthographic_height / 2,
                c.near,
                c.far,
              )
            : new THREE.PerspectiveCamera(
                THREE.MathUtils.radToDeg(c.vertical_fov),
                1,
                c.near,
                c.far,
              );
      object.add(actual);
      const helper = new THREE.CameraHelper(actual);
      helper.userData.overlay = "cameras";
      overlays.add(helper);
      helpers.push(helper);
    }
    if (node.type === "light") {
      const l = node.light,
        ctor = {
          point: THREE.PointLight,
          directional: THREE.DirectionalLight,
          spot: THREE.SpotLight,
        }[l.type];
      if (!ctor) {
        warnings.push(
          "Area-light preview is unavailable: the native scene light has no area dimensions. No point-light substitute was rendered.",
        );
        continue;
      }
      const actual = new ctor(new THREE.Color(...l.color), l.intensity);
      actual.position.set(0, 0, 0);
      if (actual.target) {
        actual.target.position.set(0, 0, -1);
        object.add(actual.target);
      }
      object.add(actual);
      const helper = new THREE.PointLightHelper(actual, 0.1);
      helper.userData.overlay = "lights";
      overlays.add(helper);
      helpers.push(helper);
    }
  }
  for (const node of doc.nodes) {
    const object = objects.get(node.id);
    if (node.parent) objects.get(node.parent).add(object);
    function visit(child) {
      if (child !== object && child[editorNode]) return;
      if (child.isMesh) {
        nativeMaterials.set(child, child.material);
        child.castShadow = node.render.cast_shadow;
        child.receiveShadow = node.render.receive_shadow;
      }
      if (child.isBone) {
        const id = node.id + "::" + child.name;
        boneObjects.set(id, child);
        child.userData.ownerId = node.id;
      }
      child.children.forEach(visit);
    }
    visit(object);
  }
  applyNativeState(savedNativeState.nodes);
  previewWarnings = [...new Set(warnings)];
  errors.push(...previewWarnings);
  showDiagnostics();
  setSceneAvailable(true);
  if (recoveringViewport || $("view").value === "camera") setView();
  for (const [id, object] of objects) {
    if ([...boneObjects.values()].some((b) => b.userData.ownerId === id)) {
      const helper = new THREE.SkeletonHelper(object);
      helper.userData.overlay = "bones";
      overlays.add(helper);
      helpers.push(helper);
    }
  }
  selection = new Set([...selection].filter((id) => objects.has(id) && nodeSelectable(id)));
  buildOutliner();
  buildCollections();
  buildClips();
  shading();
  applyOverlays();
  publishRevision(snapshot);
  refreshSelection();
  $("stats").textContent =
    doc.nodes.length +
    " nodes · " +
    [...nativeMaterials.keys()].reduce(
      (n, m) =>
        n +
        (m.geometry.index?.count || m.geometry.attributes.position.count) / 3,
      0,
    ) +
    " triangles";
  $("status").textContent = "Loaded saved revision " + revision;
}
async function reload(frame = false) {
  // Block edits during the fetch. Only supersede a decode once we know
  // the revision, since a POST may finish while the GET is in flight.
  cancelDrag();
  const request = api("snapshot");
  pendingReload = request;
  updateBusy();
  let snapshot;
  try {
    snapshot = await request;
  } catch (error) {
    if (request !== pendingReload) return false;
    pendingReload = null;
    updateBusy();
    throw error;
  }
  if (request !== pendingReload) return false;
  pendingReload = null;
  const displayed = await install(snapshot);
  if (frame && displayed !== false) frameScene();
  return displayed;
}
function buildOutliner() {
  const root = $("outliner");
  root.replaceChildren();
  if (!sceneAvailable) return;
  const query = $("filter").value.toLowerCase();
  function add(node, depth) {
    if (
      !query ||
      node.name.toLowerCase().includes(query) ||
      node.type.includes(query)
    ) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.id = node.id;
      button.dataset.hidden = String(!evaluatedStates.get(node.id).editor_visible);
      button.setAttribute("role", "treeitem");
      button.setAttribute("aria-level", String(depth + 1));
      button.setAttribute("aria-selected", String(selection.has(node.id)));
      button.style.paddingLeft = 8 + depth * 14 + "px";
      button.textContent =
        (nodeLocked(node.id) ? "🔒 " : evaluatedStates.get(node.id).editor_visible ? "" : "◌ ") +
        node.name +
        " · " +
        node.type;
      button.title = node.id;
      button.onclick = (e) => {
        if (nodeSelectable(node.id)) {
          select(node.id, e.shiftKey, e.ctrlKey || e.metaKey);
        } else if (canRestoreFlags(node.id)) {
          replaceSelection(new Set(), node.id);
        }
      };
      button.draggable = !busy && nodeSelectable(node.id);
      button.setAttribute("aria-disabled", String(!nodeSelectable(node.id) && !canRestoreFlags(node.id)));
      button.ondragstart = (e) => e.dataTransfer.setData("text/plain", node.id);
      button.ondragover = (e) => e.preventDefault();
      button.ondrop = (e) => {
        e.preventDefault();
        const id = e.dataTransfer.getData("text/plain");
        if (nodes.has(id) && id !== node.id)
          commit([{ op: "reparent", id, parent: node.id, keep_world: true }]);
      };
      root.append(button);
      if (overlayState.bones)
        for (const [boneId, bone] of boneObjects) {
          if (bone.userData.ownerId !== node.id) continue;
          const row = document.createElement("button");
          row.textContent = "Bone · " + bone.name;
          row.style.paddingLeft = 22 + depth * 14 + "px";
          row.dataset.bone = boneId;
          row.setAttribute("role", "treeitem");
          row.setAttribute("aria-level", String(depth + 2));
          row.setAttribute("aria-selected", String(selectedBone === boneId));
          row.onclick = () => selectBone(boneId);
          root.append(row);
        }
    }
    for (const child of doc.nodes.filter((n) => n.parent === node.id))
      add(child, depth + 1);
  }
  for (const node of doc.nodes.filter((n) => !n.parent)) add(node, 0);
}
function buildCollections() {
  $("collections").replaceChildren();
  for (const collection of doc.collections || []) {
    const label = document.createElement("label"),
      input = document.createElement("input");
    input.type = "checkbox";
    input.checked = collection.visible;
    input.disabled = busy;
    input.onchange = () =>
      commit([
        { op: "set-collection", id: collection.id, visible: input.checked },
      ]);
    label.append(input, document.createTextNode(collection.name));
    $("collections").append(label);
  }
}
const fields = {};
for (const kind of ["translation", "rotation", "scale"]) {
  const row = document.createElement("div");
  row.className = "transform-row";
  const label = document.createElement("span");
  label.textContent = {
    translation: "Pos m",
    rotation: "Rot °",
    scale: "Scale",
  }[kind];
  row.append(label);
  fields[kind] = [];
  for (let i = 0; i < 3; i++) {
    const input = document.createElement("input");
    input.type = "number";
    input.step = kind === "rotation" ? "1" : ".01";
    input.setAttribute("aria-label", kind + " " + "XYZ"[i]);
    input.onchange = () => numeric(kind, i, input.valueAsNumber);
    fields[kind].push(input);
    row.append(input);
  }
  $("transform-fields").append(row);
}
function inspect() {
  const id = outlinerFlagTarget || roots()[0],
    node = nodes.get(id),
    object = objects.get(id);
  $("base-inspector")
    .querySelectorAll("input,select,button")
    .forEach((e) => {
      if (
        !e.closest("#overlay-controls") &&
        !["clip", "play", "time", "show-all"].includes(e.id)
      )
        e.disabled = !node || busy || Boolean(outlinerFlagTarget) || nodeLocked(id) || previewActive ||
          ((e.closest("#transform-fields") || ["parent", "reset", "paste", "ground"].includes(e.id)) && !transformSelectionAllowed());
    });
  $("locked").disabled = !node || busy || previewActive || Boolean(outlinerFlagTarget && !node.locked);
  if (outlinerFlagTarget && node && !busy && !previewActive && !node.visible)
    $("visible").disabled = false;
  if (!node) {
    $("selected-name").textContent = "Select an object";
    $("selected-type").textContent = "";
    $("details").textContent = "";
    return;
  }
  $("selected-name").textContent =
    selection.size > 1 ? selection.size + " objects" : node.name;
  $("selected-type").textContent = node.type + (Object.hasOwn(nativeTransformReadonly, id) ? " · transform read-only" : "");
  $("name").value = node.name;
  $("visible").checked = node.visible;
  $("render-visible").checked = node.render.visible;
  $("locked").checked = node.locked;
  if (selectedBone) {
    const bone = boneObjects.get(selectedBone);
    $("selected-name").textContent = bone.name;
    $("selected-type").textContent = "Native GLB bone · inspectable pose";
    $("inspector")
      .querySelectorAll(
        "#base-inspector input,#base-inspector select,#base-inspector button",
      )
      .forEach((input) => (input.disabled = true));
    $("details").textContent = JSON.stringify(boneSelection(), null, 2);
    return;
  }
  const channels = drag && drag.epoch === loadEpoch && drag.revision === revision &&
    drag.sha256 === sha256 && objects.get(id) === drag.records.get(id)?.object &&
    !transformReason(id) ? localTransform(object) : node.transform;
  const euler = inspectorEuler(channels.rotation);
  const values = {
    translation: channels.translation,
    rotation: [euler.x, euler.y, euler.z].map(THREE.MathUtils.radToDeg),
    scale: channels.scale,
  };
  for (const kind of Object.keys(fields))
    fields[kind].forEach(
      (input, i) => (input.value = Number(values[kind][i].toFixed(5))),
    );
  $("parent").replaceChildren(new Option("Scene root", ""));
  for (const other of doc.nodes)
    if (other.id !== id) $("parent").add(new Option(other.name, other.id));
  $("parent").value = node.parent || "";
  $("details").textContent = JSON.stringify(
    {
      id,
      asset: node.asset || null,
      bounds: node.bounds,
      collections: node.collections,
      animation_bindings: node.animation_bindings,
      constraints: node.constraints,
      authored_transform: node.transform,
      native_world_matrix: evaluatedStates.get(id).world_matrix,
      transform_readonly: transformReason(id),
    },
    null,
    2,
  );
}
function inspectorEuler(rotation) {
  return new THREE.Euler().setFromQuaternion(new THREE.Quaternion().fromArray(rotation), "ZYX");
}
function authoredTransform(id) {
  // Inverting a parent world matrix can lose small local offsets in the viewport.
  return structuredClone(nodes.get(id).transform);
}
function numeric(kind, index, number) {
  if (!transformSelectionAllowed()) { diagnostic("Selected transforms are read-only in the native viewport."); return; }
  if (
    !Number.isFinite(number) ||
    Math.abs(number) > 1e6 ||
    (kind === "scale" && number <= 0)
  ) {
    diagnostic(
      "Enter a finite value within ±1,000,000; scale must be positive.",
    );
    inspect();
    return;
  }
  cancelDrag();
  const commands = [];
  for (const id of roots()) {
    if (nodeLocked(id)) continue;
    const transform = authoredTransform(id);
    if (kind === "rotation") {
      const e = inspectorEuler(transform.rotation);
      e["xyz"[index]] = THREE.MathUtils.degToRad(number);
      transform.rotation = new THREE.Quaternion().setFromEuler(e).toArray();
    } else transform[kind][index] = number;
    commands.push({ op: "set-transform", id, transform });
  }
  commit(commands);
}
function selectedPatch(patch) {
  return roots()
    .filter((id) => !nodeLocked(id))
    .map((id) => ({ op: "set-node", id, patch }));
}
$("group").onclick = () => {
  const ids = roots();
  if (!ids.length) return;
  const parent = nodes.get(ids[0]).parent;
  const sameParent = ids.every((id) => nodes.get(id).parent === parent)
    ? parent
    : null;
  const id = "group-" + crypto.randomUUID().replaceAll("-", "").slice(0, 12);
  const node = {
    id,
    name: "Group",
    type: "group",
    parent: sameParent,
    transform: {
      translation: [0, 0, 0],
      rotation: [0, 0, 0, 1],
      scale: [1, 1, 1],
    },
    visible: true,
    collections: [],
    layers: [],
    material_overrides: [],
    animation_bindings: [],
    constraints: [],
    bounds: null,
    locked: false,
    selectable: true,
    render: { visible: true, cast_shadow: true, receive_shadow: true },
    source: null,
    metadata: {},
  };
  commit([
    { operation: "create", parameters: { node } },
    ...ids.map((identifier) => ({
      operation: "reparent",
      parameters: { identifier, parent: id, preserve_world: true },
    })),
  ]);
};
$("ungroup").onclick = () => {
  const commands = [];
  for (const id of roots()) {
    const node = nodes.get(id);
    if (node.type !== "group") continue;
    for (const child of doc.nodes.filter((n) => n.parent === id))
      commands.push({
        operation: "reparent",
        parameters: {
          identifier: child.id,
          parent: node.parent,
          preserve_world: true,
        },
      });
    commands.push({
      operation: "delete",
      parameters: { identifier: id, policy: "reject" },
    });
  }
  commit(commands);
};
$("duplicate").onclick = () =>
  commit(
    roots().map((identifier) => ({
      operation: "duplicate",
      parameters: {
        identifier,
        new_id: "copy-" + crypto.randomUUID().replaceAll("-", "").slice(0, 12),
      },
    })),
  );
$("delete").onclick = () =>
  commit(
    roots().map((identifier) => ({
      operation: "delete",
      parameters: { identifier, policy: "subtree" },
    })),
  );
$("name").onchange = () => commit(selectedPatch({ name: $("name").value }));
$("visible").onchange = () =>
  commit(outlinerFlagTarget
    ? [{ op: "set-node", id: outlinerFlagTarget, patch: { visible: true } }]
    : selectedPatch({ visible: $("visible").checked }));
$("render-visible").onchange = () =>
  commit(
    roots().map((id) => ({
      op: "set-node",
      id,
      patch: {
        render: {
          ...nodes.get(id).render,
          visible: $("render-visible").checked,
        },
      },
    })),
  );
$("locked").onchange = () =>
  commit(
    (outlinerFlagTarget ? [outlinerFlagTarget] : roots()).map((id) => ({
      op: "set-node",
      id,
      patch: { locked: outlinerFlagTarget ? false : $("locked").checked },
    })),
  );
$("parent").onchange = () =>
  commit(
    roots().map((id) => ({
      op: "reparent",
      id,
      parent: $("parent").value || null,
      keep_world: true,
    })),
  );
$("reset").onclick = () =>
  commit(
    roots().map((id) => ({
      op: "set-transform",
      id,
      transform: {
        translation: [0, 0, 0],
        rotation: [0, 0, 0, 1],
        scale: [1, 1, 1],
      },
    })),
  );
$("copy").onclick = () => {
  const id = roots()[0];
  if (id) copied = authoredTransform(id);
};
$("paste").onclick = () => {
  if (copied)
    commit(
      roots().map((id) => ({
        op: "set-transform",
        id,
        transform: structuredClone(copied),
      })),
    );
};
$("ground").onclick = () => {
  cancelDrag();
  const commands = [];
  content.updateMatrixWorld(true);
  for (const id of roots()) {
    const object = objects.get(id),
      box = new THREE.Box3().setFromObject(object),
      transform = authoredTransform(id);
    // Only the displacement needs conversion from world to parent space.
    const offset = new THREE.Vector3(0, -box.min.y, 0)
      .applyMatrix3(new THREE.Matrix3().setFromMatrix4(object.parent.matrixWorld).invert());
    transform.translation = offset.add(new THREE.Vector3().fromArray(transform.translation)).toArray();
    commands.push({ op: "set-transform", id, transform });
  }
  commit(commands);
};
$("hide").onclick = () => commit(selectedPatch({ visible: false }));
$("isolate").onclick = () => {
  const selectedRoots = roots(selection), ancestors = new Set();
  for (const id of selectedRoots) {
    let parent = nodes.get(id)?.parent;
    while (parent) { ancestors.add(parent); parent = nodes.get(parent)?.parent; }
  }
  for (const [id, obj] of objects)
    obj.visible = evaluatedStates.get(id).editor_visible && (
      ancestors.has(id) || selection.has(id) ||
      selectedRoots.some((root) => {
        let p = nodes.get(id)?.parent;
        while (p) {
          if (p === root) return true;
          p = nodes.get(p)?.parent;
        }
        return false;
      }));
  $("status").textContent = "Temporary isolation; saved visibility unchanged.";
};
$("show-all").onclick = () => {
  for (const [id, obj] of objects) obj.visible = evaluatedStates.get(id).editor_visible;
};
$("all").onclick = () => {
  replaceSelection(new Set(doc.nodes.filter((n) => nodeSelectable(n.id)).map((n) => n.id)));
};
$("none").onclick = () => replaceSelection(new Set());
$("invert").onclick = () => {
  replaceSelection(new Set(
    doc.nodes
      .filter((n) => nodeSelectable(n.id) && !selection.has(n.id))
      .map((n) => n.id),
  ));
};
$("children").onclick = () => {
  const next = new Set(selection);
  for (const id of selection)
    for (const n of doc.nodes) if (n.parent === id && nodeSelectable(n.id)) next.add(n.id);
  replaceSelection(next);
};
$("parent-select").onclick = () => {
  replaceSelection(new Set(
    [...selection].map((id) => nodes.get(id).parent).filter(id => id && nodeSelectable(id)),
  ));
};
$("same-type").onclick = () => {
  const types = new Set([...selection].map((id) => nodes.get(id).type));
  replaceSelection(new Set(
    doc.nodes.filter((n) => types.has(n.type) && nodeSelectable(n.id)).map((n) => n.id),
  ));
};
$("filter").oninput = buildOutliner;
function frameBox(box) {
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3()),
    span = Math.max(box.getSize(new THREE.Vector3()).length(), 0.5);
  if ($("view").value === "camera") {
    $("view").value = "perspective";
    setView();
  }
  const direction = camera.position.clone().sub(orbit.target).normalize();
  if (!direction.lengthSq()) direction.set(1, 0.7, 1).normalize();
  camera.position.copy(center).addScaledVector(direction, span * 1.8);
  orbit.target.copy(center);
  perspective.near = Math.max(0.001, span / 1000);
  perspective.far = Math.max(100, span * 100);
  perspective.updateProjectionMatrix();
  orthographic.userData.span = span;
  resize();
  orbit.update();
}
function frameScene() {
  if (!sceneAvailable) return;
  frameBox(new THREE.Box3().setFromObject(content));
}
$("frame").onclick = () => {
  const box = new THREE.Box3();
  for (const id of selection) box.expandByObject(objects.get(id));
  frameBox(box);
};
$("frame-all").onclick = frameScene;
$("bookmark").onclick = () => {
  bookmark = {
    position: camera.position.toArray(),
    target: orbit.target.toArray(),
    view: $("view").value,
  };
  $("status").textContent = "View bookmark saved for this session.";
};
$("recall").onclick = () => {
  if (bookmark) {
    $("view").value = bookmark.view;
    setView();
    if ($("view").value !== "camera") {
      camera.position.fromArray(bookmark.position);
      orbit.target.fromArray(bookmark.target);
      orbit.update();
    }
  }
};
function setView() {
  if (!sceneAvailable) return;
  let value = $("view").value;
  const center = orbit.target.clone(),
    distance = Math.max(camera.position.distanceTo(center), 1);
  camera = value === "perspective" ? perspective : orthographic;
  if (value === "camera") {
    const node = doc.nodes.find((n) => n.type === "camera" &&
      (activeNativeCameraId === null || n.id === activeNativeCameraId));
    if (!node) {
      diagnostic("No native camera is available.");
      $("view").value = value = "perspective";
      activeNativeCameraId = null;
      camera = perspective;
    } else {
      content.updateMatrixWorld(true);
      const actual = objects.get(node.id).children.find((o) => o.isCamera);
      camera = actual;
      activeNativeCameraId = node.id;
    }
  } else {
    activeNativeCameraId = null;
    const directions = {
      front: [0, 0, 1],
      back: [0, 0, -1],
      left: [-1, 0, 0],
      right: [1, 0, 0],
      top: [0, 1, 0],
      bottom: [0, -1, 0],
    };
    if (directions[value]) {
      camera.position
        .copy(center)
        .add(new THREE.Vector3(...directions[value]).multiplyScalar(distance));
      camera.up.set(
        0,
        value === "top" || value === "bottom" ? 0 : 1,
        value === "top" ? -1 : value === "bottom" ? 1 : 0,
      );
      camera.lookAt(center);
    } else camera.up.set(0, 1, 0);
  }
  orbit.object = camera;
  orbit.enabled = value !== "camera";
  gizmo.camera = camera;
  $("view-label").textContent = value;
  resize();
}
$("view").onchange = setView;
let preferredSpace = $("space").value;
function updateTool() {
  if (drag) cancelDrag();
  const mode = $("tool").value;
  $("space").disabled = !sceneAvailable || mode === "scale";
  $("space").value = mode === "scale" ? "local" : preferredSpace;
  gizmo.setMode(mode);
  gizmo.setSpace($("space").value);
}
$("tool").onchange = updateTool;
$("space").onchange = () => {
  preferredSpace = $("space").value;
  updateTool();
};
function translationPlane() {
  if (gizmo.mode !== "translate" || !gizmo.axis) return null;
  if (gizmo.space === "world" && gizmo.axis !== "XYZ") return null;
  // A snapped free move or a local move under nonuniform scale can take
  // the object off the pointer plane. Keep measuring from the original one.
  const plane = gizmo.getHelper().getObjectByProperty("isTransformControlsPlane", true);
  const normal = plane.getWorldDirection(new THREE.Vector3());
  return new THREE.Plane().setFromNormalAndCoplanarPoint(normal, gizmo.worldPositionStart);
}
function applyTranslation(current) {
  if (gizmo.mode !== "translate" || !gizmo.axis) return;
  let end = gizmo.pointEnd;
  if (current.plane) {
    const hit = gizmo.getRaycaster().ray.intersectPlane(current.plane, new THREE.Vector3());
    if (hit) end = hit.sub(gizmo.worldPositionStart);
  }
  const offset = new THREE.Vector3().subVectors(end, gizmo.pointStart);

  // The free handle always moves in world space, even in Local mode.
  const local = gizmo.space === "local" && gizmo.axis !== "XYZ";
  const start = current.records.get(current.primary);
  const origin = gizmo.worldPositionStart.clone();
  let rotation;
  if (local) {
    // Undo the entire starting basis, including any shear from ancestors.
    // Translation and grid spacing use the rotated axes without the object's own scale.
    offset.applyMatrix3(new THREE.Matrix3().setFromMatrix4(start.world).invert())
      .multiply(new THREE.Vector3().fromArray(start.local.scale));
    rotation = new THREE.Quaternion().fromArray(start.local.rotation);
    origin.fromArray(start.authored.translation).applyQuaternion(rotation.clone().invert());
  }
  const axes = gizmo.axis.toLowerCase();
  for (const axis of "xyz") {
    if (!axes.includes(axis)) offset[axis] = 0;
    else if (translationSnap) {
      const residual = origin[axis] - Math.round(origin[axis] / translationSnap) * translationSnap;
      offset[axis] = Math.round((offset[axis] + residual) / translationSnap) * translationSnap - residual;
    }
  }
  if (local) offset.applyQuaternion(rotation);
  else offset.applyMatrix3(new THREE.Matrix3().setFromMatrix4(gizmo.object.parent.matrixWorld).invert());
  gizmo.object.position.fromArray(start.local.translation).add(offset);
}
$("snap").onchange = () => {
  translationSnap = Number($("snap").value);
  if (!Number.isFinite(translationSnap) || translationSnap < 0 || translationSnap > 100) {
    translationSnap = 0;
    $("snap").value = 0;
  }
  gizmo.setRotationSnap(translationSnap ? THREE.MathUtils.degToRad(15) : null);
  gizmo.setScaleSnap(translationSnap || null);
};
function shading() {
  const mode = $("shading").value;
  for (const [mesh, material] of nativeMaterials) {
    mesh.material =
      mode === "solid"
        ? solidMaterial
        : mode === "normals"
          ? normalMaterial
          : material;
    for (const m of Array.isArray(mesh.material)
      ? mesh.material
      : [mesh.material])
      m.wireframe = mode === "wireframe";
  }
}
$("shading").onchange = shading;
function applyOverlays() {
  grid.visible = overlayState.grid;
  axes.visible = overlayState.axes;
  for (const h of helpers)
    h.visible = Boolean(overlayState[h.userData.overlay]);
  selectionHelpers.forEach((h) => (h.visible = overlayState.bounds));
  $("guides").style.display =
    overlayState.safe || overlayState.thirds ? "block" : "none";
  $("guides").classList.toggle("thirds", overlayState.thirds);
}
for (const name of Object.keys(overlayState)) {
  const label = document.createElement("label"),
    input = document.createElement("input");
  input.type = "checkbox";
  input.checked = overlayState[name];
  input.setAttribute("aria-label", name + " overlay");
  input.onchange = () => {
    overlayState[name] = input.checked;
    applyOverlays();
  };
  label.append(input, document.createTextNode(name));
  $("overlay-controls").append(label);
}
function buildClips() {
  $("clip").replaceChildren(new Option("No clip", ""));
  for (let i = 0; i < mixers.length; i++)
    for (let j = 0; j < mixers[i].clips.length; j++)
      $("clip").add(new Option(mixers[i].clips[j].name, i + ":" + j));
  playing = false;
  animationTime = 0;
  $("play").textContent = "Play";
}
$("clip").onchange = () => {
  mixers.forEach((x) => x.mixer.stopAllAction());
  animationTime = 0;
  clipDuration = 0;
  if ($("clip").value) {
    const [i, j] = $("clip").value.split(":").map(Number),
      entry = mixers[i],
      clip = entry.clips[j];
    entry.mixer.clipAction(clip).play();
    clipDuration = clip.duration;
    $("time").max = String(clip.duration);
  } else $("time").max = "1";
};
$("play").onclick = () => {
  playing = !playing;
  $("play").textContent = playing ? "Pause" : "Play";
};
$("time").oninput = () => {
  playing = false;
  animationTime = Number($("time").value);
  mixers.forEach((x) => x.mixer.setTime(animationTime));
  $("clock").textContent = animationTime.toFixed(2) + " s";
};
async function refreshAfterRejection(error) {
  try {
    await reload(false);
    diagnostic(error);
  } catch (refreshError) {
    diagnostic(error.message + " Could not refresh the saved revision: " + refreshError.message);
    $("status").textContent = "Showing last acknowledged revision " + revision + ".";
  }
}
async function historyCommand(name) {
  if (rejectPendingEdit()) return;
  cancelDrag();
  saving = true;
  updateBusy();
  try {
    await install(
      await api(name, {
        expected_revision: revision,
        expected_sha256: sha256,
        transaction_id: crypto.randomUUID(),
      }),
    );
  } catch (e) {
    await refreshAfterRejection(e);
  } finally {
    saving = false;
    updateBusy();
  }
}
$("undo").onclick = () => historyCommand("undo");
$("redo").onclick = () => historyCommand("redo");
$("refresh").onclick = () => reload().catch(diagnostic);
function resize() {
  if (!renderer) return;
  const width = $("viewport").clientWidth,
    height = $("viewport").clientHeight;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
  renderer.setSize(Math.min(width, 2048), Math.min(height, 2048), false);
  if (camera.isPerspectiveCamera) camera.aspect = width / Math.max(height, 1);
  else if (camera.isOrthographicCamera) {
    const span = camera === orthographic
      ? orthographic.userData.span || 5
      : camera.top - camera.bottom;
    camera.left = (-span * width) / Math.max(height, 1) / 2;
    camera.right = -camera.left;
    camera.top = span / 2;
    camera.bottom = -span / 2;
  }
  camera.updateProjectionMatrix();
}
function restoreDragTransforms(current) {
  for (const [id, record] of current.records) {
    const object = objects.get(id);
    if (object && (!record.object || object === record.object))
      setTransform(object, record.local);
  }
  content.updateMatrixWorld(true);
}
function cancelDrag(restore = true) {
  const current = drag;
  drag = null;
  if (current || gizmo?.dragging) pointer = null;
  if (restore && current && current.epoch === loadEpoch &&
      current.revision === revision && current.sha256 === sha256)
    restoreDragTransforms(current);
  if (gizmo) {
    // The gizmo may have no start point for this drag. Never overwrite the captured transforms.
    if (restore && !current && gizmo.object && gizmo.dragging) gizmo.reset();
    gizmo.axis = null;
    gizmo.dragging = false;
  }
  if (orbit) orbit.enabled = sceneAvailable && $("view").value !== "camera";
  if (restore && current && !disposed) inspect();
}
function initialize() {
  try {
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.shadowMap.enabled = true;
    $("viewport").prepend(renderer.domElement);
    orbit = new OrbitControls(camera, renderer.domElement);
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.15;
    orbit.maxDistance = 10000;
    orbit.minDistance = 0.01;
    gizmo = new TransformControls(camera, renderer.domElement);
    world.add(gizmo.getHelper());
    gizmo.addEventListener("dragging-changed", (e) => {
      orbit.enabled = sceneAvailable && $("view").value !== "camera" && !e.value;
      if (e.value) {
        pointer = null;
        if (!sceneAvailable || busy || lost || previewActive || !gizmo.object || !gizmo.object[editorNode]) {
          drag = null;
          gizmo.axis = null;
          gizmo.dragging = false;
          return;
        }
        content.updateMatrixWorld(true);
        const primary = gizmo.object[editorNode];
        const primaryObject = objects.get(primary);
        if (!primaryObject || primaryObject !== gizmo.object) {
          drag = null;
          gizmo.axis = null;
          gizmo.dragging = false;
          return;
        }
        drag = {
          revision,
          sha256,
          epoch: loadEpoch,
          primary,
          primaryObject,
          plane: translationPlane(),
          records: new Map(
            roots()
              .filter((id) => objects.has(id))
              .map((id) => [
                id,
                {
                  object: objects.get(id),
                  local: localTransform(objects.get(id)),
                  authored: authoredTransform(id),
                  world: objects.get(id).matrixWorld.clone(),
                },
              ]),
          ),
          offsets: new Map(roots().filter(id => id !== primary).map(id => [id, pivotOffset(primary, id)])),
        };
      } else if (drag) {
        const current = drag;
        drag = null;
        if (
          !sceneAvailable ||
          busy ||
          lost ||
          previewActive ||
          current.epoch !== loadEpoch ||
          current.revision !== revision ||
          current.sha256 !== sha256
        )
          return;
        const primary = objects.get(current.primary);
        if (
          !primary ||
          primary !== current.primaryObject ||
          [...current.records].some(([id, record]) => objects.get(id) !== record.object)
        )
          return;
        // No preview means a click. A null preview means the last move was
        // rejected and the displayed transforms have already been restored.
        const preview = current.transforms;
        if (preview === undefined ||
            (preview && sameTransform(preview.get(current.primary), current.records.get(current.primary).local))) {
          restoreDragTransforms(current);
          refreshSelection();
          return;
        }
        const blocked = [...current.records.keys()].some(id => transformReason(id));
        if (blocked || !preview) {
          restoreDragTransforms(current);
          refreshSelection();
          diagnostic(blocked
            ? "Selected transforms are read-only in the native viewport."
            : "This drag would require shear, reflection or a singular transform.");
          return;
        }
        commit([...preview].map(([id, transform]) => ({
          op: "set-transform", id, transform: authoredDragTransform(current.records.get(id), transform),
        })));
      }
    });
    gizmo.addEventListener("objectChange", () => {
      if (drag) {
        if (
          drag.epoch !== loadEpoch ||
          drag.revision !== revision ||
          drag.sha256 !== sha256 ||
          objects.get(drag.primary) !== drag.primaryObject
        ) {
          cancelDrag(false);
          return;
        }
        applyTranslation(drag);
        // Use the last preview to measure the edit. A drag can cross unsupported
        // angles on the way to a representable rotation, so keep listening after rollback.
        drag.transforms = dragTransforms(drag);
        if (drag.transforms) {
          for (const [id, transform] of drag.transforms) {
            const object = objects.get(id);
            setTransform(object, transform);
            object.updateMatrixWorld(true);
          }
        } else restoreDragTransforms(drag);
      }
      inspect();
      selectionHelpers.forEach((h) => h.update());
    });
    // TransformControls starts the drag synchronously on pointerdown and
    // otherwise accepts moves and releases from any pointer.
    for (const type of ["pointerdown", "pointermove", "pointerup"]) {
      renderer.domElement.addEventListener(type, (e) => {
        if (drag?.pointerId != null && drag.pointerId !== e.pointerId) e.stopImmediatePropagation();
      }, true);
    }
    renderer.domElement.addEventListener("pointerdown", (e) => {
      if (drag) drag.pointerId = e.pointerId;
      else pointer = { id: e.pointerId, x: e.clientX, y: e.clientY };
    });
    for (const type of ["pointercancel", "lostpointercapture"]) {
      renderer.domElement.addEventListener(type, (e) => {
        if (pointer?.id === e.pointerId) pointer = null;
        if (drag?.pointerId === e.pointerId) cancelDrag();
      });
    }
    renderer.domElement.addEventListener("pointerup", (e) => {
      if (pointer?.id !== e.pointerId) return;
      const start = pointer;
      pointer = null;
      if (
        !sceneAvailable ||
        drag ||
        gizmo.dragging ||
        Math.hypot(e.clientX - start.x, e.clientY - start.y) > 4
      )
        return;
      const rect = renderer.domElement.getBoundingClientRect(),
        ray = new THREE.Raycaster();
      ray.setFromCamera(
        new THREE.Vector2(
          ((e.clientX - rect.left) / rect.width) * 2 - 1,
          1 - ((e.clientY - rect.top) / rect.height) * 2,
        ),
        camera,
      );
      const hit = ray.intersectObjects(content.children, true).find((h) => {
        let object = h.object, identifier = null;
        while (object) {
          if (!object.visible) return false;
          if (!identifier && object[editorNode]) identifier = object[editorNode];
          object = object.parent;
        }
        return identifier !== null && nodeSelectable(identifier);
      });
      if (hit) {
        let object = hit.object;
        while (object && !object[editorNode]) object = object.parent;
        if (object && nodeSelectable(object[editorNode]))
          select(object[editorNode], e.shiftKey, e.ctrlKey || e.metaKey);
      } else if (!e.shiftKey) select(null);
    });
    renderer.domElement.addEventListener("webglcontextlost", (e) => {
      e.preventDefault();
      lost = true;
      cancelDrag();
      diagnostic(
        "WebGL context lost. Saved scene is preserved; waiting for GPU recovery.",
      );
    });
    renderer.domElement.addEventListener("webglcontextrestored", () => {
      lost = false;
      reload()
        .then((displayed) => {
          if (displayed === false) return;
          $("status").textContent = "WebGL restored; loaded saved revision " + revision;
        })
        .catch(diagnostic);
    });
    new ResizeObserver(resize).observe($("viewport"));
    resize();
    setSceneAvailable(false);
    reload(true).catch(diagnostic);
  } catch (e) {
    diagnostic("WebGL initialization failed: " + e.message);
  }
}
window.addEventListener("keydown", (e) => {
  if (e.target.matches("input,textarea,select")) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    historyCommand(e.shiftKey ? "redo" : "undo");
    return;
  }
  if (!sceneAvailable) return;
  if (e.key === "Escape") {
    cancelDrag();
    select(null);
  } else if (e.key.toLowerCase() === "f") $("frame").click();
  else if ({ g: "translate", r: "rotate", s: "scale" }[e.key.toLowerCase()]) {
    $("tool").value = { g: "translate", r: "rotate", s: "scale" }[
      e.key.toLowerCase()
    ];
    updateTool();
  } else if (
    !previewActive && !drag && !gizmo?.dragging && transformSelectionAllowed() &&
    ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)
  ) {
    e.preventDefault();
    const axis = e.key.includes("Left") || e.key.includes("Right") ? 0 : 2,
      sign = e.key.includes("Left") || e.key.includes("Up") ? -1 : 1,
      step = e.shiftKey ? 1 : 0.1;
    commit(
      roots()
        .filter((id) => !nodeLocked(id))
        .map((id) => {
          const transform = authoredTransform(id);
          transform.translation[axis] += step * sign;
          return { op: "set-transform", id, transform };
        }),
    );
  }
});
const clock = new THREE.Clock();
function frame() {
  if (disposed) return;
  requestAnimationFrame(frame);
  const delta = Math.min(clock.getDelta(), 0.1);
  if (!renderer || lost || document.hidden) return;
  if (playing && clipDuration) {
    animationTime = (animationTime + delta) % clipDuration;
    mixers.forEach((x) => x.mixer.setTime(animationTime));
    $("time").value = animationTime;
    $("clock").textContent = animationTime.toFixed(2) + " s";
  }
  if ($("view").value !== "camera") orbit.update();
  for (const h of helpers) h.update?.();
  selectionHelpers.forEach((h) => h.update());
  renderer.render(world, camera);
}
window.addEventListener("pagehide", () => {
  disposed = true;
  for (const extension of extensions) extension.dispose?.();
  disposeContent();
  gizmo?.dispose();
  orbit?.dispose();
  renderer?.dispose();
  normalMaterial.dispose();
  solidMaterial.dispose();
  grid.geometry.dispose();
  grid.material.dispose();
  axes.geometry.dispose();
  axes.material.dispose();
});
window.hatchEditor = {
  get snapshot() {
    return structuredClone(currentSnapshot);
  },
  get selection() {
    return [...selection];
  },
  get errors() {
    return [...errors];
  },
  select,
  selectBone,
  get boneSelection() {
    return boneSelection();
  },
  registerExtension(factory, container) {
    const extension = factory({
      container,
      api,
      upload,
      reload,
      preview,
      applyNativeState,
      clearPreview,
      getSnapshot: () => structuredClone(currentSnapshot),
      getSelection: () => [...selection],
      getBoneSelection: boneSelection,
      onBoneSelect: selectBone,
      commit,
      onSelect: select,
    });
    extensions.push(extension);
    if (currentSnapshot) extension.refresh?.(currentSnapshot, [...selection]);
    return extension;
  },
  commit,
  applyNativeState,
  preview,
  clearPreview,
  reload,
  objects,
  get renderer() {
    return renderer;
  },
  get camera() {
    return camera;
  },
  get gizmo() {
    return gizmo;
  },
};
initialize();
frame();
