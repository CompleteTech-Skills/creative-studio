/* Picks and starts the viewer's renderer: classic WebGL 2, or WebGPU with a recorded fallback to it.
   Scene code uses the returned renderer the same way for both. */
export const BACKENDS=['auto','webgpu','webgl2'];
export const DEFAULT_BACKEND='webgl2';
/* The WebGPU specification guarantees these, and the renderer relies on them. */
const MINIMUM_LIMITS={maxTextureDimension2D:8192,maxTextureArrayLayers:256,maxUniformBufferBindingSize:65536};

/* The address wins over review.json. A wrong value is an error, never a silent default. */
export function requestedBackend(search,configured){
  const asked=new URLSearchParams(search).getAll('backend');
  const value=asked.length?asked.length===1?asked[0]:null:configured===undefined?DEFAULT_BACKEND:configured;
  if(!BACKENDS.includes(value))throw new Error(`Unknown renderer backend. Use ${BACKENDS.join(', ')}.`);
  return value;
}

/* Reports the adapter without creating a device. `reason` is null only when the adapter is usable. */
export async function probeWebGPU(gpu){
  const result={available:false,reason:null,software:null,vendor:null,architecture:null,limits:null};
  if(!gpu)return {...result,reason:'This browser or address does not offer WebGPU.'};
  let adapter;
  try{adapter=await gpu.requestAdapter();}catch(error){console.warn('WebGPU adapter request failed.',error);return {...result,reason:'The WebGPU adapter request failed.'};}
  if(!adapter)return {...result,reason:'No WebGPU adapter is available.'};
  const limits=Object.fromEntries(Object.keys(MINIMUM_LIMITS).map(name=>[name,adapter.limits[name]]));
  Object.assign(result,{limits,vendor:adapter.info?.vendor||null,architecture:adapter.info?.architecture||null,
    software:adapter.info?.isFallbackAdapter??adapter.isFallbackAdapter??null});
  if(!Object.entries(MINIMUM_LIMITS).every(([name,least])=>limits[name]>=least))return {...result,reason:'The WebGPU adapter limits are too low.'};
  return {...result,available:true};
}

async function vendoredWebGPU(options){
  // Loaded only when used, so a WebGL 2 review never downloads it.
  const {WebGPURenderer}=await import('./vendor/build/three.webgpu.min.js');return new WebGPURenderer(options);
}

async function startWebGPU(createWebGPU,limits,onFailure){
  let renderer;
  try{
    // A device gets the guaranteed minimum unless asked, which would refuse textures that WebGL 2 accepts.
    renderer=await createWebGPU({antialias:true,alpha:true,requiredLimits:{maxTextureDimension2D:limits.maxTextureDimension2D}});
    await renderer.init();
    // three.js swaps in its own WebGL 2 emulation when the device fails. The classic renderer is the tested one.
    if(!renderer.backend.isWebGPUBackend)throw new Error('No WebGPU device.');
  }catch(error){
    console.warn('WebGPU did not start.',error);
    // Disposing a renderer that never started makes three.js start it again, and that rejection would stop the page.
    if(renderer?.hasInitialized())renderer.dispose();
    return null;
  }
  const lost=renderer.onDeviceLost;
  renderer.onDeviceLost=info=>{lost.call(renderer,info);onFailure(new Error('The WebGPU device was lost. Reload, or add ?backend=webgl2 to the address.'));};
  // WebGPU reports drawing faults later and draws nothing. One message is enough; they repeat every frame.
  renderer.backend.device.addEventListener('uncapturederror',()=>onFailure(new Error('WebGPU could not draw this scene. Add ?backend=webgl2 to the address.')),{once:true});
  return renderer;
}

/* `createWebGL2(options)` and `createWebGPU(options)` return three.js renderers.
   `auto` takes WebGPU only on a real GPU; `webgpu` also takes a software adapter. Both fall back to WebGL 2. */
export async function createRenderer({requested,gpu,createWebGL2,createWebGPU=vendoredWebGPU,onFailure}){
  // null means that nobody looked, not that WebGPU is missing.
  let webgpu=null,renderer=null,fallbackReason=null;
  if(requested!=='webgl2'){
    webgpu=await probeWebGPU(gpu);fallbackReason=webgpu.reason;
    if(webgpu.available&&webgpu.software&&requested==='auto')fallbackReason='WebGPU would run in software here.';
    if(!fallbackReason){renderer=await startWebGPU(createWebGPU,webgpu.limits,onFailure);if(!renderer)fallbackReason='WebGPU did not start.';}
  }
  const backend=renderer?'webgpu':'webgl2';
  renderer??=createWebGL2({antialias:true,alpha:true,preserveDrawingBuffer:true});
  const maxTextureSize=backend==='webgpu'?renderer.backend.device.limits.maxTextureDimension2D:renderer.capabilities.maxTextureSize;
  return {renderer,backend,requested,fallbackReason,capabilities:{maxTextureSize,webgpu},
    label:(backend==='webgpu'?'WebGPU':'WebGL 2')+(fallbackReason?` (${fallbackReason})`:''),
    // three.js counts WebGPU draws per animation frame and WebGL draws per picture. Count per picture for both.
    draw(scene,camera){if(backend==='webgpu')renderer.info.reset();renderer.render(scene,camera);},
    telemetry(){const {render,memory}=renderer.info;
      return {drawCalls:backend==='webgpu'?render.drawCalls:render.calls,triangles:render.triangles,geometries:memory.geometries,textures:memory.textures};}};
}
