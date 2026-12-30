/* Run with: node --experimental-default-type=module tests/rig_viewer_parametric.mjs */
import assert from 'node:assert/strict';
import {createParametricControls} from '../assets/rig-viewer/viewer-parametric.js';

class Element {
  constructor(tag) { this.tagName=tag; this.children=[]; this.attributes={}; this.listeners={}; this.value=''; this._textContent=''; this.disabled=false; this.dataset={}; }
  get textContent() { return this._textContent + this.children.map(child=>child.textContent||'').join(''); }
  set textContent(value) { this._textContent=String(value); this.children=[]; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children=items; }
  setAttribute(key,value) { this.attributes[key]=String(value); }
  getAttribute(key) { return this.attributes[key] ?? null; }
  removeAttribute(key) { delete this.attributes[key]; }
  addEventListener(name,fn) { this.listeners[name]=fn; }
  dispatch(name) { this.listeners[name]?.({target:this}); this['on'+name]?.({target:this}); }
  click() { this.dispatch('click'); }
  querySelectorAll(tag) { return this.children.flatMap(child => [child,...(child.querySelectorAll?.(tag)||[])]).filter(child => child.tagName===tag); }
}
const oldDocument=globalThis.document, oldURL=globalThis.URL;
const downloads=[];
globalThis.document={createElement:tag=>new Element(tag), createTextNode:text=>({textContent:text}), body:new Element('body')};
globalThis.URL=class extends oldURL { static createObjectURL(blob) { downloads.push(blob); return 'blob:fixture'; } static revokeObjectURL() {} };
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
function setup(rebuild, debounceMs=5) {
  const root=new Element('section');
  const parameters={width:{min:1.25,max:4.75,default:2.5},fixed:{min:3,max:3,default:3}};
  const original=JSON.stringify(parameters);
  const controls=createParametricControls({root,parameters,rebuild,debounceMs});
  return {root,parameters,original,controls};
}
function accessibleName(root, item) {
  const explicit=item.getAttribute('aria-label');
  if (explicit) return explicit;
  const label=root.querySelectorAll('label').find(candidate=>candidate.htmlFor===item.id);
  return label?.textContent||'';
}
function input(root, type, label) {
  const found=root.querySelectorAll('input').find(item=>item.type===type&&accessibleName(root,item)===label);
  assert.ok(found, `missing ${type} input ${label}`); return found;
}

try {
  const calls=[];
  const {root,parameters,original,controls}=setup(value=>{calls.push(value); return {metrics:{triangles:12}};});
  const widthRange=input(root,'range','width');
  const widthNumber=input(root,'number','width value');
  assert.ok(widthRange&&widthNumber, 'each numeric parameter has labeled range and number inputs');
  assert.equal(accessibleName(root,widthRange),'width');
  assert.equal(accessibleName(root,widthNumber),'width value');
  assert.equal(widthRange.min,'1.25'); assert.equal(widthRange.max,'4.75');
  assert.equal(widthNumber.min,'1.25'); assert.equal(widthNumber.max,'4.75');
  assert.equal(widthRange.value,'2.5');
  widthNumber.value='1.25'; widthNumber.dispatch('input'); await wait(15);
  assert.equal(calls.at(-1).width,1.25, 'minimum bound is inclusive');
  widthRange.value='4.75'; widthRange.dispatch('input'); await wait(15);
  assert.equal(calls.at(-1).width,4.75, 'maximum bound is inclusive');
  assert.equal(widthNumber.value,'4.75', 'range and number fields stay synchronized');
  assert.equal(root.querySelectorAll('input').filter(item=>accessibleName(root,item)==='fixed'||accessibleName(root,item)==='fixed value').every(item=>item.disabled),true);
  const before=calls.length;
  widthNumber.value='4.751'; widthNumber.dispatch('input'); await wait(15);
  assert.equal(calls.length,before, 'out-of-range text does not rebuild');
  assert.ok(root.textContent.includes('width'), 'validation error is surfaced');
  assert.deepEqual(controls.getValues(),{width:4.75,fixed:3});
  assert.equal(JSON.stringify(parameters),original, 'the supplied parameter map is unchanged');
  controls.reset(); await wait(15);
  assert.deepEqual(controls.getValues(),{width:2.5,fixed:3});

  let resolveFirst;
  const results=[];
  const stale=setup(value=>new Promise(resolve=>{results.push(value.width); if(value.width===3) resolveFirst=resolve; else resolve({metrics:{triangles:value.width},errors:[]});}),3);
  const slider=input(stale.root,'range','width');
  slider.value='3'; slider.dispatch('input'); await wait(8);
  slider.value='4'; slider.dispatch('input'); await wait(8);
  assert.deepEqual(results,[3,4], 'a short slider burst is coalesced to its final value');
  resolveFirst({metrics:{triangles:3},errors:['obsolete']}); await wait(1);
  assert.ok(!stale.root.textContent.includes('obsolete'), 'late responses cannot replace newer metrics or errors');
  assert.ok(stale.root.textContent.includes('4'), 'newest metrics remain visible');
  stale.controls.destroy();

  const rejected=setup(()=>Promise.reject(new Error('build rejected')),1);
  const rejectedRange=input(rejected.root,'range','width');
  rejectedRange.value='3'; rejectedRange.dispatch('input'); await wait(10);
  assert.ok(rejected.root.textContent.includes('build rejected'), 'callback rejection appears as a validation/build error');

  const downloadSetup=setup(()=>{});
  const downloadButton=downloadSetup.root.querySelectorAll('button').find(button=>button.textContent==='Download parameter JSON');
  assert.ok(downloadButton, 'JSON download action exists'); downloadButton.click(); await wait(0);
  assert.equal(downloads.length,1);
  const downloaded=JSON.parse(await downloads[0].text());
  assert.deepEqual(downloaded,{width:2.5,fixed:3});
  console.log('parametric controls tests passed');
} finally {
  globalThis.document=oldDocument; globalThis.URL=oldURL;
}
