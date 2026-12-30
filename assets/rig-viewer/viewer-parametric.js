/** Build accessible range and number controls for a bounded recipe parameter map. */
export function createParametricControls({root, parameters, rebuild, debounceMs = 100} = {}) {
  if (!root || typeof root.replaceChildren !== 'function') throw new TypeError('A DOM root is required.');
  if (!parameters || typeof parameters !== 'object' || Array.isArray(parameters)) throw new TypeError('Parameters must be an object map.');
  if (typeof rebuild !== 'function') throw new TypeError('A rebuild callback is required.');
  if (!Number.isFinite(debounceMs) || debounceMs < 0) throw new RangeError('debounceMs must be non-negative.');
  const entries = Object.entries(parameters).map(([name, p]) => {
    if (!name || !p || ![p.min, p.max, p.default].every(Number.isFinite) || p.min > p.max || p.default < p.min || p.default > p.max)
      throw new TypeError(`Invalid numeric parameter definition: ${name}.`);
    return [name, {min: p.min, max: p.max, default: p.default}];
  });
  const values = Object.fromEntries(entries.map(([name, p]) => [name, p.default]));
  const fields = new Map();
  let timer = null, revision = 0, destroyed = false;
  const panel = document.createElement('div');
  panel.className = 'parametric-controls';
  const status = document.createElement('div'); status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
  const error = document.createElement('div'); error.setAttribute('role', 'alert');
  const actions = document.createElement('div');
  const reset = document.createElement('button'); reset.type = 'button'; reset.textContent = 'Reset parameters';
  const download = document.createElement('button'); download.type = 'button'; download.textContent = 'Download parameter JSON';
  actions.append(reset, download);
  const snapshot = () => Object.fromEntries(entries.map(([name]) => [name, values[name]]));
  function showError(text, turn = revision) {
    if (destroyed || turn !== revision) return;
    status.textContent = ''; error.textContent = text;
  }
  async function send(turn) {
    if (destroyed || turn !== revision) return;
    try {
      const result = await rebuild(snapshot());
      if (destroyed || turn !== revision) return;
      error.textContent = '';
      status.textContent = result == null ? 'Rebuild complete.' : typeof result === 'string' ? result : JSON.stringify(result);
    } catch (reason) { showError(reason instanceof Error ? reason.message : String(reason), turn); }
  }
  function schedule(slider = false) {
    const turn = ++revision;
    status.textContent = 'Rebuilding…'; error.textContent = '';
    if (timer !== null) clearTimeout(timer);
    timer = null;
    if (slider && debounceMs > 0) timer = setTimeout(() => { timer = null; send(turn); }, debounceMs);
    else send(turn);
  }
  function update(name, raw, source) {
    const spec = entries.find(([key]) => key === name)[1], f = fields.get(name);
    const value = raw.trim() === '' ? NaN : Number(raw);
    if (!Number.isFinite(value) || value < spec.min || value > spec.max) {
      const message = `Enter a number from ${spec.min} to ${spec.max}.`;
      f.message.textContent = message; source.setAttribute('aria-invalid', 'true');
      ++revision; if (timer !== null) clearTimeout(timer); timer = null;
      showError(`${name}: ${message}`); return;
    }
    values[name] = value; f.message.textContent = '';
    f.range.removeAttribute('aria-invalid'); f.number.removeAttribute('aria-invalid');
    if (source !== f.range) f.range.value = String(value);
    if (source !== f.number) f.number.value = String(value);
    schedule(source === f.range);
  }
  for (const [name, spec] of entries) {
    const row = document.createElement('div'); row.className = 'parametric-control';
    const rangeLabel = document.createElement('label'); rangeLabel.textContent = name;
    const range = document.createElement('input'); range.type = 'range'; range.min = String(spec.min); range.max = String(spec.max); range.step = 'any'; range.value = String(spec.default); range.disabled = spec.min === spec.max;
    range.id = `param-range-${name}`; rangeLabel.htmlFor = range.id; range.setAttribute('aria-label', name);
    const numberLabel = document.createElement('label'); numberLabel.textContent = `${name} value`;
    const number = document.createElement('input'); number.type = 'number'; number.min = String(spec.min); number.max = String(spec.max); number.step = 'any'; number.value = String(spec.default); number.disabled = spec.min === spec.max;
    number.id = `param-number-${name}`; numberLabel.htmlFor = number.id; number.setAttribute('aria-label', name);
    const message = document.createElement('span'); message.id = `param-error-${name}`; message.className = 'parametric-error'; range.setAttribute('aria-describedby', message.id); number.setAttribute('aria-describedby', message.id);
    range.addEventListener('input', () => update(name, range.value, range));
    number.addEventListener('input', () => update(name, number.value, number));
    row.append(rangeLabel, range, numberLabel, number, message); panel.append(row); fields.set(name, {range, number, message});
  }
  reset.addEventListener('click', () => {
    for (const [name, spec] of entries) {
      values[name] = spec.default; const f = fields.get(name);
      f.range.value = f.number.value = String(spec.default); f.message.textContent = '';
      f.range.removeAttribute('aria-invalid'); f.number.removeAttribute('aria-invalid');
    }
    schedule();
  });
  download.addEventListener('click', () => {
    const blob = new Blob([JSON.stringify(snapshot(), null, 2) + '\n'], {type: 'application/json'});
    const url = URL.createObjectURL(blob), anchor = document.createElement('a');
    anchor.href = url; anchor.download = 'parameters.json'; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  root.replaceChildren(panel, actions, status, error);
  return {getValues: snapshot, reset() { reset.click(); }, destroy() { destroyed = true; if (timer !== null) clearTimeout(timer); root.replaceChildren(); }};
}
