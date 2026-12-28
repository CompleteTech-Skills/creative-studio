/* Compare raw RGBA8 render-target readbacks, with no color-space conversion or
   alpha compositing. Every channel, including alpha and RGB beneath zero alpha,
   participates equally. A pixel changes when any absolute channel difference
   is strictly greater than threshold (a finite number from 0 to 255).

   Inputs are tightly packed, bottom row first, as in WebGL readPixels. The
   returned Uint8ClampedArray is top row first, ready for canvas ImageData:
   changed pixels are opaque red; all others are transparent black. Neither
   input is modified. Dimensions are positive integers up to 4096 per side,
   limiting the overlay to 64 MiB. */
export function comparePixels(left, right, width, height, threshold) {
  if (!Number.isInteger(width) || !Number.isInteger(height) ||
      width < 1 || height < 1 || width > 4096 || height > 4096) {
    throw new RangeError('Dimensions must be integers from 1 to 4096.');
  }
  if (typeof threshold !== 'number' || !Number.isFinite(threshold) || threshold < 0 || threshold > 255) {
    throw new RangeError('Threshold must be a finite number from 0 to 255.');
  }
  const bytes = width * height * 4;
  const byteArray = value => value instanceof Uint8Array || value instanceof Uint8ClampedArray;
  if (!byteArray(left) || !byteArray(right) || left.byteLength !== bytes || right.byteLength !== bytes) {
    throw new TypeError('Both readbacks must be RGBA byte arrays of the specified dimensions.');
  }
  const overlay = new Uint8ClampedArray(bytes);
  let changedCount = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const input = (y * width + x) * 4;
      if (Math.abs(left[input] - right[input]) > threshold ||
          Math.abs(left[input + 1] - right[input + 1]) > threshold ||
          Math.abs(left[input + 2] - right[input + 2]) > threshold ||
          Math.abs(left[input + 3] - right[input + 3]) > threshold) {
        const output = ((height - 1 - y) * width + x) * 4;
        overlay[output] = 255;
        overlay[output + 3] = 255;
        changedCount++;
      }
    }
  }
  return {changedCount, overlay};
}
