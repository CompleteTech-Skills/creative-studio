import * as THREE from 'three';
import {freeModel,loadModel} from './viewer-comparison.js';
import {GLTFLoader} from './vendor/examples/jsm/loaders/GLTFLoader.js';
import {OrbitControls} from './vendor/examples/jsm/controls/OrbitControls.js';
import {solveViewerIK} from './viewer-ik.js';
import {layoutQuadViews,createQuadCameras,resizeQuadCamera} from './viewer-quad.js';
const $=id=>document.getElementById(id), errors=[];
function fail(error){errors.push(String(error));$('errors').textContent=errors.join('\n');window.hatchReady=false;console.error(error);}
window.addEventListener('error',e=>fail(e.message));window.addEventListener('unhandledrejection',e=>fail(e.reason));
const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(36,1,.01,1000);
const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.setClearColor(0x15232e,0);
$('viewport').appendChild(renderer.domElement);const orbit=new OrbitControls(camera,renderer.domElement);orbit.enableDamping=true;
let quadViews=[],viewLayout='single',focusedView=0,quadFrameBox=null,viewRects=[];
scene.add(new THREE.HemisphereLight(0xd7eeff,0x30434b,2.2));const light=new THREE.DirectionalLight(0xffffff,2.3);light.position.set(-3,6,5);scene.add(light);
const floor=new THREE.GridHelper(6,30,0x608080,0x30454f);floor.material.transparent=true;floor.material.opacity=.25;scene.add(floor);
const loader=new GLTFLoader(),clock=new THREE.Clock(),edits=new Map(),morphEdits=new Map();
let config,model,mixer,clips=[],action,helper,boneObjects=new Map(),meshes=[],time=0,playing=false,comparison,comparisonMixer,comparisonAction;
let targets=new THREE.Group();scene.add(targets);
const originalMaterials=new Map(),originalMorphs=new Map(),weightMaterials=[];
const meshId=m=>m.userData.hatchMeshId||m.name;
const boneId=b=>b.userData.hatchBone?.id||b.name;
function download(name,blob){const a=document.createElement('a'),url=URL.createObjectURL(blob);a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function jsonDownload(name,data){download(name,new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}));}
function resetTransforms(){for(const b of config.rig.skeleton.bones){const obj=boneObjects.get(b.id);if(obj){obj.position.fromArray(b.rest.translation);obj.quaternion.fromArray(b.rest.rotation);obj.scale.fromArray(b.rest.scale);}}for(const m of meshes){if(m.morphTargetInfluences)m.morphTargetInfluences.splice(0,m.morphTargetInfluences.length,...originalMorphs.get(m));}}
function selectClip(name){if(!mixer)return;mixer.stopAllAction();resetTransforms();action=null;const clip=clips.find(c=>c.name===name);if(clip){action=mixer.clipAction(clip);action.setLoop(THREE.LoopOnce,1);action.clampWhenFinished=true;action.play();$('timeline').max=String(clip.duration);}time=0;edits.clear();morphEdits.clear();$('expression').value='';evaluate(0);}
function evaluate(value){if(!model)return;time=Math.max(0,Math.min(Number($('timeline').max),value));if(action){action.reset().play();action.paused=false;mixer.setTime(time);action.paused=true;}for(const [name,v] of edits){const obj=boneObjects.get(name);obj.position.fromArray(v.translation);obj.quaternion.fromArray(v.rotation);}for(const m of meshes){for(const [key,v] of morphEdits){const parts=key.split('::');if(parts.length>1&&parts[0]!==meshId(m))continue;const i=m.morphTargetDictionary?.[parts.at(-1)];if(i!==undefined)m.morphTargetInfluences[i]=v;}}model.updateMatrixWorld(true);for(const m of meshes)if(m.isSkinnedMesh)m.skeleton.update();if(comparisonMixer){comparisonAction?.reset().play();comparisonMixer.setTime(time);comparison.updateMatrixWorld(true);}updateTargets();$('timeline').value=String(time);$('clock').textContent=`${time.toFixed(3)} / ${Number($('timeline').max).toFixed(3)} s`;}
function updateTargets(){for(const object of targets.children){object.geometry?.dispose();if(Array.isArray(object.material))object.material.forEach(m=>m.dispose());else object.material?.dispose();}targets.clear();if(!$('contacts').checked)return;const data=config.clips[$('clip').value];if(data){for(const c of data.contacts||[]){if(time<c.start||time>c.end)continue;const mark=new THREE.Mesh(new THREE.SphereGeometry(.025,10,8),new THREE.MeshBasicMaterial({color:0xffcb65}));mark.position.fromArray(c.target);targets.add(mark);}}for(const socket of config.rig.attachments){const bone=boneObjects.get(socket.bone);if(!bone)continue;const marker=new THREE.AxesHelper(.08);marker.matrixAutoUpdate=false;marker.matrix.copy(bone.matrixWorld).multiply(new THREE.Matrix4().compose(new THREE.Vector3().fromArray(socket.transform.translation),new THREE.Quaternion().fromArray(socket.transform.rotation),new THREE.Vector3().fromArray(socket.transform.scale)));targets.add(marker);}}
function updateBone(){
  $('translate-bone').checked=false;
  const name=$('bone').value,definition=config.rig.skeleton.bones.find(b=>b.id===name),obj=boneObjects.get(name);if(!obj)return;$('bone-info').textContent=JSON.stringify({id:name,role:definition.role,parent:definition.parent,length_m:definition.length,confidence:definition.evidence.confidence},null,2);$('correction-json').value=JSON.stringify({head:definition.head,tail:definition.tail,parent:definition.parent,role:definition.role},null,2);$('pose-controls').replaceChildren();const e=new THREE.Euler().setFromQuaternion(obj.quaternion);const initial={translation:obj.position.toArray(),euler:[e.x,e.y,e.z]};for(const [kind,values] of Object.entries(initial)){values.forEach((v,i)=>{const label=document.createElement('label');label.className='control-label';label.textContent=`${kind==='euler'?'Rotate':'Translate'} ${'XYZ'[i]}`;const output=document.createElement('span');output.textContent=v.toFixed(2);label.append(output);const range=document.createElement('input');range.type='range';range.min=kind==='euler'?-Math.PI:v-.4;range.max=kind==='euler'?Math.PI:v+.4;range.step=.005;range.value=v;range.setAttribute('aria-label',label.firstChild.textContent);range.oninput=()=>{playing=false;$('play').textContent='Play';values[i]=Number(range.value);output.textContent=values[i].toFixed(2);edits.set(name,{translation:initial.translation,rotation:new THREE.Quaternion().setFromEuler(new THREE.Euler(...initial.euler)).toArray()});evaluate(time);};$('pose-controls').append(label,range);});}updateMaterials();}
function updateMaterials(){const selected=$('bone').value;for(const m of meshes){const originals=originalMaterials.get(m);if(!$('weights').checked){m.material=originals;for(const mat of (Array.isArray(m.material)?m.material:[m.material]))mat.wireframe=$('wireframe').checked;continue;}const position=m.geometry.attributes.position,colors=new Float32Array(position.count*3),js=m.geometry.attributes.skinIndex,ws=m.geometry.attributes.skinWeight;for(let i=0;i<position.count;i++){let weight=0;if(js&&ws&&m.skeleton){for(let j=0;j<4;j++){const bi=js.getComponent(i,j);if(boneId(m.skeleton.bones[bi])===selected)weight+=ws.getComponent(i,j);}}const c=new THREE.Color().setHSL((1-weight)*.65,.9,.43+weight*.12);c.toArray(colors,i*3);}m.geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));if(!m.userData.heatMaterial){m.userData.heatMaterial=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide});weightMaterials.push(m.userData.heatMaterial);}m.material=m.userData.heatMaterial;m.material.wireframe=$('wireframe').checked;}}
function sample(clipName,seconds,requests){selectClip(clipName);evaluate(seconds);const result={meshes:{},bones:{},clips:clips.map(c=>c.name),errors:[...errors]};for(const [name,indices] of Object.entries(requests)){const mesh=meshes.find(m=>meshId(m)===name);if(!mesh)continue;result.meshes[name]=indices.map(i=>{const p=new THREE.Vector3();mesh.getVertexPosition(i,p);mesh.localToWorld(p);return p.toArray();});}for(const [name,obj] of boneObjects)result.bones[name]=obj.getWorldPosition(new THREE.Vector3()).toArray();return result;}
function reducedMotionName(){const declared=config.reduced_motion_clip;if(typeof declared==='string'&&clips.some(c=>c.name===declared))return declared;return clips.some(c=>c.name==='neutral')?'neutral':null;}
function activeView(){return quadViews[focusedView]||{camera};}
function syncViewLayout(){
  const buttons=$('view-layout');if(buttons)for(const button of buttons.querySelectorAll('[data-layout]'))button.setAttribute('aria-pressed',String(button.dataset.layout===viewLayout));
  const labels=$('quad-labels');if(!labels)return;labels.replaceChildren();
  if(viewLayout!=='quad'||!quadViews.length)return;
  const size=renderer.getSize(new THREE.Vector2()),width=Math.round(size.x),height=Math.round(size.y),rects=layoutQuadViews(width,height);
  for(let i=0;i<quadViews.length;i++){const label=document.createElement('span'),rect=rects[i];label.className='quad-label';label.dataset.view=quadViews[i].id;label.textContent=quadViews[i].label;label.style.left=`${100*rect.x/width}%`;label.style.top=`${100*rect.y/height}%`;labels.append(label);}
}
function renderViews(){
  const size=renderer.getSize(new THREE.Vector2()),width=Math.round(size.x),height=Math.round(size.y);if(!width||!height)return;
  renderer.setScissorTest(false);renderer.setViewport(0,0,width,height);renderer.setScissor(0,0,width,height);
  if(viewLayout==='quad'&&quadViews.length===4){
    viewRects=layoutQuadViews(width,height);renderer.setScissorTest(true);
    for(let i=0;i<quadViews.length;i++){const rect=viewRects[i],bottom=height-rect.y-rect.height;resizeQuadCamera(quadViews[i].camera,rect.width,rect.height);renderer.setViewport(rect.x,bottom,rect.width,rect.height);renderer.setScissor(rect.x,bottom,rect.width,rect.height);renderer.clear(true,true,true);renderer.render(scene,quadViews[i].camera);}
    renderer.setScissorTest(false);renderer.setViewport(0,0,width,height);renderer.setScissor(0,0,width,height);
  }else{const view=activeView();resizeQuadCamera(view.camera,width,height);renderer.render(scene,view.camera);}
}
function setViewLayout(layout){viewLayout=layout==='quad'&&quadViews.length===4?'quad':'single';orbit.object=viewLayout==='single'?activeView().camera:camera;orbit.update();syncViewLayout();}
async function start(){const response=await fetch('review.json');if(!response.ok)throw new Error('review.json is missing; serve this folder over local HTTP.');config=await response.json();const gltf=await loader.loadAsync('character.glb');model=gltf.scene;scene.add(model);clips=gltf.animations;mixer=new THREE.AnimationMixer(model);model.traverse(obj=>{if(obj.isMesh){meshes.push(obj);originalMaterials.set(obj,obj.material);if(obj.morphTargetInfluences)originalMorphs.set(obj,obj.morphTargetInfluences.slice());}const id=boneId(obj);if(config.rig.skeleton.bones.some(b=>b.id===id))boneObjects.set(id,obj);});helper=new THREE.SkeletonHelper(model);helper.material.depthTest=false;helper.renderOrder=100;helper.visible=false;scene.add(helper);const box=new THREE.Box3().setFromObject(model),size=box.getSize(new THREE.Vector3()),center=box.getCenter(new THREE.Vector3()),span=Math.max(size.x,size.y,size.z);camera.position.copy(center).add(new THREE.Vector3(span*1.3,span*.55,span*2.3));camera.near=Math.max(.001,span*.005);camera.far=span*100;camera.updateProjectionMatrix();orbit.target.copy(center);quadFrameBox=box.clone();quadViews=createQuadCameras(THREE,quadFrameBox);quadViews[0].camera=camera;floor.position.y=box.min.y-.005;$('identity').textContent=`${config.rig.id} · revision ${config.rig.version}`;$('classification').textContent=config.rig.source.fixture?'SYNTHETIC FIXTURE · PENDING':'VISUAL REVIEW · '+config.rig.review.status.toUpperCase();$('counts').textContent=`${config.rig.skeleton.bones.length} bones · ${config.rig.geometry.vertices.toLocaleString()} vertices · ${clips.length} clips · meters / +Y up`;$('status').textContent='Actual skinned GLB · local Three.js 0.180.0';for(const c of clips){const label=Object.entries(config.clip_aliases||{}).find(([,target])=>target===c.name)?.[0]||c.name;const o=new Option(label,c.name);$('clip').add(o);}for(const b of config.rig.skeleton.bones)$('bone').add(new Option(b.id+' · '+b.role,b.id));const morphNames=new Set(meshes.flatMap(m=>Object.keys(m.morphTargetDictionary||{})));for(const name of morphNames){const label=document.createElement('label');label.textContent=name;const input=document.createElement('input');input.type='range';input.min=0;input.max=1;input.step=.01;input.value=0;input.setAttribute('aria-label','Morph '+name);input.oninput=()=>{morphEdits.set(name,Number(input.value));evaluate(time);};$('morphs').append(label,input);}if(!morphNames.size)$('morphs').textContent='No authored morph targets in this model.';$('clip').value=reducedMotionName()||clips[0]?.name;selectClip($('clip').value);updateBone();for(const name of Object.keys(config.rig.facial.expressions))$('expression').add(new Option(name,name));$('review-note').textContent=`${config.rig.uncertainties.filter(u=>u.resolution==='pending').length} unresolved placement notes. Visual acceptance: ${config.rig.review.status}. Inspect actual artifacts before approval.`;setupIK();window.hatchReview={sample,evaluate,selectClip,solveIK,ikTarget:()=>boneObjects.get(config.rig.controllers.ik.find(c=>c.id===$('ik-chain').value).bones.at(-1)).getWorldPosition(new THREE.Vector3()).toArray(),get time(){return time;},get scene(){return scene;},renderer};window.hatchReady=true;}
$('view-layout')?.addEventListener('click',event=>{const button=event.target.closest('[data-layout]');if(button)setViewLayout(button.dataset.layout);});$('clip').onchange=()=>{selectClip($('clip').value);updateBone();};$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'Pause':'Play';};$('step').onclick=()=>{playing=false;$('play').textContent='Play';evaluate(time+1/(config.clips[$('clip').value]?.fps||24));};$('timeline').oninput=()=>{playing=false;$('play').textContent='Play';evaluate(Number($('timeline').value));};$('skeleton').onchange=()=>helper.visible=$('skeleton').checked;$('wireframe').onchange=updateMaterials;$('weights').onchange=updateMaterials;$('contacts').onchange=()=>updateTargets();$('bone').onchange=updateBone;$('reduced').onchange=()=>{playing=false;$('play').textContent='Play';if($('reduced').checked){const target=reducedMotionName();$('clip').value=target||'';selectClip(target);}};$('reset-pose').onclick=()=>{playing=false;$('play').textContent='Play';edits.clear();morphEdits.clear();mixer.stopAllAction();action=null;resetTransforms();evaluate(0);updateBone();};$('screenshot').onclick=()=>{renderViews();renderer.domElement.toBlob(blob=>download(config.rig.id+'-viewport.png',blob));};
$('save-pose').onclick=()=>{const bones={},morphs={};for(const [id,obj] of boneObjects)bones[id]={translation:obj.position.toArray(),rotation:obj.quaternion.toArray(),scale:obj.scale.toArray()};for(const m of meshes)if(m.morphTargetDictionary){morphs[meshId(m)]={};for(const [name,index] of Object.entries(m.morphTargetDictionary))morphs[meshId(m)][name]=m.morphTargetInfluences[index];}jsonDownload('pose.json',{schema_version:1,kind:'hatch-3d-pose',id:'viewer-pose',rig_version:config.rig.skeleton.version,bones,morphs});};
$('download-correction').onclick=()=>{
  try{
    const value=JSON.parse($('correction-json').value),author=$('author').value.trim();
    if(!author)throw new Error('Enter the reviewer name before downloading a correction.');
    if(!Object.keys(value).every(k=>['head','tail','parent','role','roll','deform','mirror','id'].includes(k)))throw new Error('Unexpected correction field.');
    const target=$('bone').value,definition=config.rig.skeleton.bones.find(b=>b.id===target);
    // A translation can round one endpoint back to its original value.
    // Otherwise omit unchanged defaults so a one-endpoint bend stays explicit.
    const translate=$('translate-bone').checked;
    for(const key of ['head','tail']){
      const point=value[key];
      if(translate){
        if(point===undefined)value[key]=definition[key];
      }else if(Array.isArray(point)&&point.length===3&&point.every((v,i)=>v===definition[key][i])){
        delete value[key];
      }
    }
    jsonDownload('rig-correction.json',{schema_version:1,kind:'hatch-3d-rig-correction',rig_id:config.rig.id,rig_version:config.rig.version,expected_sha256:config.rig_sha256,author,reason:'Manual skeleton correction from 3D review',created_at:new Date().toISOString(),edits:[{operation:'bone-update',target,value}]});
  }catch(error){fail(error);}
};
/* The newest choice wins: a model that is still loading when another one is chosen, or on Clear, is freed instead of shown. */
let comparisonFile,comparisonTurn=0;
function clearComparison(){if(!comparison)return;const old=comparison,oldMixer=comparisonMixer,oldFile=comparisonFile;comparison=comparisonMixer=comparisonFile=comparisonAction=null;scene.remove(old);oldMixer.stopAllAction();freeModel(oldFile);}
$('compare-file').onchange=async()=>{
  const file=$('compare-file').files[0];if(!file)return;const turn=++comparisonTurn;
  try{
    const gltf=await loadModel(file);if(turn!==comparisonTurn){freeModel(gltf);return;}
    const mixer=new THREE.AnimationMixer(gltf.scene),clip=gltf.animations.find(c=>c.name===$('clip').value)||gltf.animations[0],nextAction=clip?mixer.clipAction(clip):null;if(nextAction){nextAction.setLoop(THREE.LoopOnce,1);nextAction.clampWhenFinished=true;nextAction.play();}
    try{clearComparison();}catch(error){mixer.stopAllAction();freeModel(gltf);throw error;}comparisonFile=gltf;comparison=gltf.scene;comparisonMixer=mixer;comparisonAction=nextAction;comparison.position.x=2.2;scene.add(comparison);mixer.setTime(time);
  }catch(error){if(turn===comparisonTurn)fail(error);}
};
$('clear-comparison').onclick=()=>{comparisonTurn++;$('compare-file').value='';clearComparison();};
new ResizeObserver(()=>{const element=$('viewport');renderer.setSize(element.clientWidth,element.clientHeight);for(const view of quadViews)resizeQuadCamera(view.camera,element.clientWidth,element.clientHeight);resizeQuadCamera(camera,element.clientWidth,element.clientHeight);syncViewLayout();}).observe($('viewport'));
window.addEventListener('keydown',event=>{if(event.altKey||event.ctrlKey||event.metaKey||event.repeat)return;const target=event.target;if(target?.isContentEditable||/^(INPUT|TEXTAREA|SELECT)$/.test(target?.tagName||''))return;if(event.key.toLowerCase()==='q'){event.preventDefault();setViewLayout(viewLayout==='quad'?'single':'quad');}else if(/^[1-4]$/.test(event.key)&&quadViews.length===4){focusedView=Number(event.key)-1;setViewLayout('single');}});
function frame(){requestAnimationFrame(frame);const delta=clock.getDelta();if(playing&&!$('reduced').checked){let value=time+delta*Number($('speed').value),duration=Number($('timeline').max);if(value>duration){if($('loop').checked)value%=duration;else{value=duration;playing=false;$('play').textContent='Play';}}evaluate(value);}orbit.update();renderViews();}frame();start().catch(fail);

function solveIK(id,target){
  const chain=config.rig.controllers.ik.find(c=>c.id===id);if(!chain)throw new Error('Unknown IK chain.');
  playing=false;$('play').textContent='Play';const result=solveViewerIK(model,boneObjects,config.rig,chain,target);
  for(const [name,value] of Object.entries(result.edits))edits.set(name,value);
  evaluate(time);$('ik-report').textContent=JSON.stringify({residual_m:result.residual_m,reachable:result.reachable,converged:result.converged,iterations:result.iterations},null,2);return result;
}
function setupIK(){
  for(const c of config.rig.controllers.ik)$('ik-chain').add(new Option(c.id+' · '+c.solver,c.id));
  const update=()=>{const chain=config.rig.controllers.ik.find(c=>c.id===$('ik-chain').value);$('ik-controls').replaceChildren();if(!chain)return;
    const target=boneObjects.get(chain.bones.at(-1)).getWorldPosition(new THREE.Vector3()).toArray();
    for(let i=0;i<3;i++){const label=document.createElement('label');label.textContent='Target '+'XYZ'[i]+' (meters)';const slider=document.createElement('input');slider.type='range';slider.min=target[i]-1;slider.max=target[i]+1;slider.step=.005;slider.value=target[i];slider.disabled=$('control-mode').value!=='ik';slider.setAttribute('aria-label',label.textContent);slider.oninput=()=>{target[i]=Number(slider.value);solveIK(chain.id,target);};$('ik-controls').append(label,slider);}
  };$('ik-chain').onchange=update;$('control-mode').onchange=update;update();
}
let pointerStart;
renderer.domElement.addEventListener('pointerdown',event=>pointerStart=[event.clientX,event.clientY]);
renderer.domElement.addEventListener('pointerup',event=>{
  if(!config||!pointerStart||Math.hypot(event.clientX-pointerStart[0],event.clientY-pointerStart[1])>4||!$('skeleton').checked)return;
  const rect=renderer.domElement.getBoundingClientRect(),size=renderer.getSize(new THREE.Vector2()),sx=size.x/rect.width,sy=size.y/rect.height,px=(event.clientX-rect.left)*sx,py=(event.clientY-rect.top)*sy;let pane=0;if(viewLayout==='quad')pane=viewRects.findIndex(r=>px>=r.x&&px<r.x+r.width&&py>=r.y&&py<r.y+r.height);if(pane<0)return;const view=viewLayout==='quad'?quadViews[pane]:activeView(),region=viewLayout==='quad'?viewRects[pane]:{x:0,y:0,width:size.x,height:size.y};let nearest=null,distance=16;
  for(const [name,bone] of boneObjects){const p=bone.getWorldPosition(new THREE.Vector3()).project(view.camera);const x=rect.left+(region.x+(p.x+1)*region.width/2)/sx,y=rect.top+(region.y+(1-p.y)*region.height/2)/sy,d=Math.hypot(event.clientX-x,event.clientY-y);if(d<distance){distance=d;nearest=name;}}
  if(nearest){$('bone').value=nearest;updateBone();}
});

$('expression').onchange=()=>{
  if(action)mixer.stopAllAction();resetTransforms();
  morphEdits.clear();for(const expression of Object.values(config.rig.facial.expressions))for(const id of Object.keys(expression.bones))edits.delete(id);
  const expression=config.rig.facial.expressions[$('expression').value];if(expression){
    for(const [target,weight] of Object.entries(expression.morphs))morphEdits.set(target,weight);
    for(const [id,values] of Object.entries(expression.bones)){const rest=config.rig.skeleton.bones.find(b=>b.id===id).rest;edits.set(id,{translation:values.translation||rest.translation,rotation:values.rotation||rest.rotation});}
  }evaluate(time);
};
