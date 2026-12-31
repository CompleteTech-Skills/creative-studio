/* One deterministic clock drives the atlas timing and the native rig viewer. */
export function createPlaybackController({states, onFrame = () => {}, onState = () => {}}) {
  const byId = new Map(states.map(item => [item.state, item]));
  let current = states[0] || null, position = 0, playing = false, anchor = 0;
  let generation = 0, viewer = null, activeClip = null;
  const total = (item = current) => item ? item.durations_ms.reduce((sum, duration) => sum + duration, 0) : 0;
  function sample() {
    if (!current) return {state: null, positionMs: 0, playing, frameIndex: 0, clipTimeSeconds: 0, totalMs: 0};
    const length = total();
    const positionMs = current.loop !== false && length ? position % length : Math.min(position, length);
    let remaining = positionMs, frameIndex = current.durations_ms.length - 1;
    for (let index = 0; index < current.durations_ms.length; index += 1) {
      if (remaining < current.durations_ms[index]) { frameIndex = index; break; }
      remaining -= current.durations_ms[index];
    }
    if (current.mode === 'hold' && !playing && position >= length) frameIndex = current.hold_frame;
    return {state: current.state, positionMs, playing, viewer, frameIndex,
      clipTimeSeconds: current.clip_duration_ms ? (positionMs / length) * current.clip_duration_ms / 1000 : (positionMs / 1000),
      totalMs: length, clip: current.clip, cell: current.cells[frameIndex]};
  }
  function emit() { const state = sample(); onState(state); onFrame(state, current); return state; }
  function tick(nowMs) {
    if (playing) {
      position += Math.max(0, nowMs - anchor); anchor = nowMs;
      if (current && current.loop === false && position >= total()) { position = total(); playing = false; }
    }
    return emit();
  }
  function selectState(id, nowMs = 0) {
    const wasPlaying = playing;
    if (wasPlaying) tick(nowMs);
    current = byId.get(id) || null; position = 0; anchor = nowMs; playing = wasPlaying && Boolean(current);
    return emit();
  }
  function play(nowMs = 0) {
    if (!current || !total()) return emit();
    if (current.loop === false && position >= total()) position = 0;
    playing = true; anchor = nowMs; return emit();
  }
  function pause(nowMs = 0) { if (playing) tick(nowMs); playing = false; return emit(); }
  function seek(positionMs, nowMs = 0) {
    if (playing) anchor = nowMs;
    position = Math.max(0, Math.min(Number(positionMs) || 0, total()));
    if (playing && current && current.loop === false && position >= total()) playing = false;
    return emit();
  }
  function setViewer(nextViewer) { viewer = nextViewer; activeClip = null; generation += 1; return generation; }
  function viewerReady(callbackGeneration, readyViewer) {
    if (callbackGeneration !== generation || readyViewer !== viewer) return false;
    emit(); return true;
  }
  return {selectState, play, pause, seek, tick, setViewer, viewerReady, snapshot: sample};
}

export function applySpriteFrame(image, frame, scale = 8) {
  if (!image || !frame) return false;
  const container = image.parentElement;
  if (container) {
    container.style.width = `${frame.width * scale}px`;
    container.style.height = `${frame.height * scale}px`;
  }
  image.style.width = `${image.naturalWidth * scale}px`;
  image.style.height = `${image.naturalHeight * scale}px`;
  image.style.transform = `translate(-${frame.x * scale}px, -${frame.y * scale}px)`;
  return true;
}

async function start() {
  const response = await fetch('review.json');
  if (!response.ok) throw new Error('review.json could not be loaded.');
  const metadata = await response.json();
  const rigResponse = await fetch(`${metadata.assets.rig}/rig.json`);
  if (!rigResponse.ok) throw new Error('Rig provenance is unavailable.');
  const rigData = await rigResponse.json();
  const animations = new Map((rigData.animations || []).map(animation => [animation.id, animation]));
  const image = document.querySelector('#sprite'), stateSelect = document.querySelector('#state');
  const seek = document.querySelector('#seek'), status = document.querySelector('#playback-state');
  const missing = document.querySelector('#missing-clip'), iframe = document.querySelector('#rig-frame');
  image.src = metadata.assets.atlas;
  await image.decode();
  const spriteScale = 8;
  const states = await Promise.all(metadata.states.map(async row => {
    const animation = animations.get(row.clip);
    if (!animation) return {...row, loop: row.loop !== false, clip_duration_ms: 0};
    const clipResponse = await fetch(`${metadata.assets.rig}/${animation.path}`);
    if (!clipResponse.ok) return {...row, loop: row.loop !== false, clip_duration_ms: 0};
    const clip = await clipResponse.json();
    return {...row, loop: row.loop !== false, clip_duration_ms: Number(clip.duration) * 1000};
  }));
  for (const row of states) stateSelect.add(new Option(row.state, row.state));
  const controller = createPlaybackController({states, onState(state) {
    status.textContent = state.playing ? 'Playing' : 'Paused';
    if (seek) { seek.max = String(state.totalMs); seek.value = String(state.positionMs); }
    const position = document.querySelector('#position');
    if (position) position.textContent = `${Math.round(state.positionMs)} ms`;
    const label = document.querySelector('#frame-label');
    if (label) label.textContent = state.state ? `${state.state} · cell ${state.frameIndex + 1}` : 'No state selected';
  }, onFrame(state, row) {
    applySpriteFrame(image, state.cell, spriteScale);
    if (!row || !state.cell || !row.clip_duration_ms) { missing.hidden = false; missing.textContent = `Missing rig clip or sprite cell for ${row?.state || 'this state'}.`; return; }
    const child = iframe.contentWindow;
    if (!child || !child.hatchReady || !child.hatchReview) { missing.hidden = false; missing.textContent = `Waiting for rig clip: ${row.clip}`; return; }
    missing.hidden = true;
    try {
      if (controller.snapshot().viewer !== child) return;
      if (activeClip !== row.clip) { child.hatchReview.selectClip(row.clip); activeClip = row.clip; }
      child.hatchReview.evaluate(state.clipTimeSeconds);
      missing.hidden = true;
      missing.textContent = '';
    } catch (error) { missing.hidden = false; missing.textContent = `Clip unavailable: ${row.clip}`; }
  }});
  let generation = controller.setViewer(iframe.contentWindow);
  iframe.addEventListener('load', () => {
    activeClip = null;
    const child = iframe.contentWindow;
    generation = controller.setViewer(child);
    const expectedGeneration = generation;
    const waitForReady = () => {
      if (expectedGeneration !== generation) return;
      if (child && child.hatchReady && child.hatchReview) controller.viewerReady(expectedGeneration, child);
      else requestAnimationFrame(waitForReady);
    };
    waitForReady();
  });
  const choose = () => controller.selectState(stateSelect.value, performance.now());
  stateSelect.addEventListener('change', choose);
  document.querySelector('#play')?.addEventListener('click', () => controller.play(performance.now()));
  document.querySelector('#pause')?.addEventListener('click', () => controller.pause(performance.now()));
  seek?.addEventListener('input', () => controller.seek(Number(seek.value), performance.now()));
  const provenance = document.querySelector('#sprite-provenance');
  if (provenance) provenance.textContent = `Atlas: ${metadata.assets.atlas} · profile: ${metadata.assets.profile}`;
  const rigProvenance = document.querySelector('#rig-provenance');
  if (rigProvenance) rigProvenance.textContent = `Rig: ${metadata.assets.rig} · review status remains pending`;
  if (states.length) { stateSelect.value = states[0].state; choose(); }
  function loop(now) { const state = controller.tick(now); if (state.playing) requestAnimationFrame(loop); }
  document.querySelector('#play')?.addEventListener('click', () => requestAnimationFrame(loop));
}
if (typeof document !== 'undefined') start().catch(error => {
  const status = document.querySelector('#playback-state');
  if (status) status.textContent = `Review bundle error: ${error.message}`;
});
