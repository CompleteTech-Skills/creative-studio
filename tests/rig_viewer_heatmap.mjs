import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

// Load the browser ES module without imposing a package type on the repository.
const source = await readFile(new URL('../assets/rig-viewer/viewer-heatmap.js', import.meta.url), 'utf8');
const {comparePixels} = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);
const rgba = (...bytes) => new Uint8Array(bytes);
const transparent = [0, 0, 0, 0], opaque = [30, 60, 90, 255], red = [255, 0, 0, 255];

const same = rgba(...opaque, ...transparent, ...opaque, ...transparent);
const copy = same.slice();
let result = comparePixels(same, copy, 2, 2, 0);
assert.equal(result.changedCount, 0);
assert.deepEqual(result.overlay, new Uint8ClampedArray(16));
assert.deepEqual(same, copy);

// Input rows are bottom-up; the translated silhouette changes both edges.
const a = rgba(...opaque, ...opaque, ...transparent, ...transparent, ...opaque, ...transparent);
const b = rgba(...transparent, ...opaque, ...opaque, ...transparent, ...opaque, ...transparent);
const beforeA = a.slice(), beforeB = b.slice();
result = comparePixels(a, b, 3, 2, 0);
assert.equal(result.changedCount, 2);
assert.deepEqual([...result.overlay], [...transparent, ...transparent, ...transparent, ...red, ...transparent, ...red]);
assert.deepEqual(a, beforeA);
assert.deepEqual(b, beforeB);

// The bottom-left readback pixel appears at the bottom-left of canvas data.
result = comparePixels(new Uint8Array(16), rgba(1, 0, 0, 0, ...new Array(12).fill(0)), 2, 2, 0);
assert.equal(result.changedCount, 1);
assert.deepEqual([...result.overlay], [...transparent, ...transparent, ...red, ...transparent]);

// Raw RGBA channels all count, including alpha and RGB under zero alpha.
assert.equal(comparePixels(rgba(1, 2, 3, 4), rgba(1, 2, 3, 5), 1, 1, 0).changedCount, 1);
assert.equal(comparePixels(rgba(1, 0, 0, 0), rgba(0, 0, 0, 0), 1, 1, 0).changedCount, 1);
assert.equal(comparePixels(rgba(0, 0, 0, 0), rgba(10, 10, 10, 10), 1, 1, 10).changedCount, 0);
assert.equal(comparePixels(rgba(0, 0, 0, 0), rgba(10, 10, 11, 10), 1, 1, 10).changedCount, 1);
assert.equal(comparePixels(rgba(0, 0, 0, 0), rgba(255, 255, 255, 255), 1, 1, 255).changedCount, 0);

for (const [width, height] of [[0, 1], [-1, 1], [1.5, 1], [Infinity, 1], [4097, 1], [1, 4097]]) {
  assert.throws(() => comparePixels(rgba(), rgba(), width, height, 0));
}
for (const threshold of [-1, 256, NaN, Infinity, undefined, '1']) {
  assert.throws(() => comparePixels(rgba(0, 0, 0, 0), rgba(0, 0, 0, 0), 1, 1, threshold));
}
assert.throws(() => comparePixels(rgba(0, 0, 0), rgba(0, 0, 0, 0), 1, 1, 0));
assert.throws(() => comparePixels(rgba(0, 0, 0, 0), rgba(0, 0, 0, 0, 0), 1, 1, 0));
assert.throws(() => comparePixels([0, 0, 0, 0], rgba(0, 0, 0, 0), 1, 1, 0));
console.log('heatmap tests passed');
