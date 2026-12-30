/** Integer pane layout and model-framing cameras for the rig viewer. */
export function layoutQuadViews(width, height) {
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1)
    throw new RangeError('Viewport dimensions must be positive integers.');
  const leftWidth = Math.ceil(width / 2), rightWidth = width - leftWidth;
  const topHeight = Math.ceil(height / 2), bottomHeight = height - topHeight;
  return [
    {id: 'perspective', x: 0, y: 0, width: leftWidth, height: topHeight},
    {id: 'front', x: leftWidth, y: 0, width: rightWidth, height: topHeight},
    {id: 'right', x: 0, y: topHeight, width: leftWidth, height: bottomHeight},
    {id: 'top', x: leftWidth, y: topHeight, width: rightWidth, height: bottomHeight},
  ];
}

/**
 * Return cameras ordered as perspective, front (+Z), right (+X), top (+Y).
 * Orthographic views have a 12% border around the model at square aspect.
 */
export function createQuadCameras(THREE, box) {
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const span = Math.max(size.x, size.y, size.z, 0.01);
  const perspective = new THREE.PerspectiveCamera(38, 1, Math.max(.001, span * .005), span * 100);
  perspective.position.copy(center).add(new THREE.Vector3(span * 1.3, span * .55, span * 2.3));
  perspective.lookAt(center);

  const makeOrtho = (id, label, direction, up, horizontal, vertical) => {
    const halfHeight = Math.max(vertical, span * .08) * .56;
    const halfWidth = Math.max(horizontal, span * .08) * .56;
    const camera = new THREE.OrthographicCamera(-halfWidth, halfWidth, halfHeight, -halfHeight,
      Math.max(.001, span * .005), span * 100);
    camera.userData.quadHalfWidth = halfWidth;
    camera.userData.quadHalfHeight = halfHeight;
    camera.position.copy(center).add(direction.clone().multiplyScalar(span * 3));
    camera.up.copy(up);
    camera.lookAt(center);
    return {id, label, camera};
  };
  return [
    {id: 'perspective', label: 'Perspective', camera: perspective},
    makeOrtho('front', 'Front · +Z', new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 1, 0), size.x, size.y),
    makeOrtho('right', 'Right · +X', new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), size.z, size.y),
    // +Z is intentionally up on the +Y view; it is not parallel to view direction.
    makeOrtho('top', 'Top · +Y', new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), size.x, size.z),
  ];
}

/** Fit each camera to a pane while preserving the model bounds and aspect ratio. */
export function resizeQuadCamera(camera, width, height) {
  if (!(width > 0) || !(height > 0)) return;
  const aspect = width / height;
  if (camera.isPerspectiveCamera) camera.aspect = aspect;
  else if (camera.isOrthographicCamera) {
    const halfHeight = Math.max(camera.userData.quadHalfHeight,
      camera.userData.quadHalfWidth / aspect);
    const centerX = (camera.left + camera.right) / 2;
    camera.top = halfHeight;
    camera.bottom = -halfHeight;
    camera.left = centerX - halfHeight * aspect;
    camera.right = centerX + halfHeight * aspect;
  }
  camera.updateProjectionMatrix();
}
