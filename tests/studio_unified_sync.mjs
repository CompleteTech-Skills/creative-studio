/* Run with: node --experimental-default-type=module tests/studio_unified_sync.mjs */
import assert from 'node:assert/strict';
import {applySpriteFrame, createPlaybackController} from '../assets/studio-unified-review/sync.js';

const states = [
  {state: 'idle', clip: 'rest', clip_duration_ms: 2000, cells: [{x: 0}, {x: 1}, {x: 2}], durations_ms: [80, 230, 410], loop: true},
  {state: 'turn', clip: 'turn_clip', clip_duration_ms: 800, cells: [{x: 3}, {x: 4}], durations_ms: [100, 300], mode: 'hold', hold_frame: 1, loop: false},
];
const frames = [];
const controller = createPlaybackController({states, onFrame: frame => frames.push(frame)});

// Recorded durations define half-open frame intervals; exact boundaries move
// to the next cell, and the looping end wraps to the first cell.
controller.selectState('idle');
assert.equal(controller.snapshot().frameIndex, 0);
controller.play(0);
controller.tick(79);
assert.equal(controller.snapshot().frameIndex, 0);
controller.tick(80);
assert.equal(controller.snapshot().frameIndex, 1);
controller.tick(309);
assert.equal(controller.snapshot().frameIndex, 1);
controller.tick(310);
assert.equal(controller.snapshot().frameIndex, 2);
assert.ok(Math.abs(controller.snapshot().clipTimeSeconds - (310 / 720) * 2) < 1e-12);
controller.tick(720);
assert.equal(controller.snapshot().positionMs, 0);
assert.equal(controller.snapshot().frameIndex, 0);

// A hold state stops at its duration; a seek to the end stays on its last cell.
controller.selectState('turn');
controller.seek(400, 1000);
assert.equal(controller.snapshot().frameIndex, 1);
assert.equal(controller.snapshot().positionMs, 400);

// Hold mode selects the declared hold cell when playback reaches its end.
controller.selectState('turn');
controller.play(1500);
controller.tick(1900);
assert.equal(controller.snapshot().playing, false);
assert.equal(controller.snapshot().frameIndex, 1);

// Sprite crop updates remain available when the rig clip cannot be evaluated.
const spriteParent = {style: {}};
const sprite = {naturalWidth: 12, naturalHeight: 6, parentElement: spriteParent, style: {}};
assert.equal(applySpriteFrame(sprite, {x: 4, y: 2, width: 4, height: 3}), true);
assert.equal(spriteParent.style.width, '32px');
assert.equal(sprite.style.transform, 'translate(-32px, -16px)');
controller.play(1000);
controller.tick(1401);
assert.equal(controller.snapshot().playing, false);
assert.equal(controller.snapshot().positionMs, 400);

// Switching while playing restarts the selected state on the same clock and
// ignores elapsed time from before the switch.
controller.selectState('idle', 2000);
controller.play(2000);
controller.tick(2050);
assert.equal(controller.snapshot().positionMs, 50);
controller.selectState('turn', 2050);
assert.equal(controller.snapshot().playing, true);
assert.equal(controller.snapshot().positionMs, 0);
controller.tick(2110);
assert.equal(controller.snapshot().positionMs, 60);
assert.equal(controller.snapshot().frameIndex, 0);

// Resolving an iframe readiness promise from an older selection cannot replace
// the viewer belonging to the current selection.
const first = {};
const second = {};
const oldGeneration = controller.setViewer(first);
const currentGeneration = controller.setViewer(second);
assert.equal(controller.viewerReady(oldGeneration, first), false);
assert.equal(controller.viewerReady(currentGeneration, second), true);
if ('viewer' in controller.snapshot()) assert.equal(controller.snapshot().viewer, second);

assert.ok(frames.length > 0);
console.log('unified review sync tests passed');
