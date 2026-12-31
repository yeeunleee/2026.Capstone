import * as THREE from '/three.module.js';
import {CollisionView} from '/collision-view.js';
import {gripperOpening} from '/collision-math.js';
let collisionView=null,collisionModel=null;
let pathMode=false,pathResult=null,pathJob=null,pathCurve=null,pathPlaying=false,pathClock=0,pathSeconds=0,lastLiveState=null,pathBusy=false;
const pathMaterials=new Map();
const el=id=>document.getElementById(id);
let initialized=false,loading=false,sceneData,renderer,scene,camera,robot,links={},joints=[],optical,basket,axisGroup,scoutGroup,hasPose=false,lastFeedbackClock=null;
let yaw=-2.25,elevation=.48,zoom=1,view='iso',target=new THREE.Vector3(0,0,.12),radius=.65;
function matrix(origin){const q=new THREE.Quaternion().setFromEuler(new THREE.Euler(...origin.rpy,'ZYX'));return new THREE.Matrix4().compose(new THREE.Vector3(...origin.xyz),q,new THREE.Vector3(1,1,1));}
function applyMatrix(group,m){group.matrixAutoUpdate=false;group.matrix.copy(m);}
function line(points,color,dashed=false){const g=new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p)));const m=dashed?new THREE.LineDashedMaterial({color,dashSize:.015,gapSize:.008}):new THREE.LineBasicMaterial({color});const l=new THREE.Line(g,m);if(dashed)l.computeLineDistances();return l;}
function box(size,center,color,opacity=1){const m=new THREE.Mesh(new THREE.BoxGeometry(...size),new THREE.MeshStandardMaterial({color,roughness:.7,transparent:opacity<1,opacity,depthWrite:opacity===1}));m.position.set(...center);return m;}
function marker(parent,text,point,color){const m=new THREE.Mesh(new THREE.SphereGeometry(.006,16,12),new THREE.MeshBasicMaterial({color}));m.position.set(...point);parent.add(m);return m;}
function resize(){if(!renderer)return;const host=el('assemblyStage');const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;renderer.setSize(w,h,false);const span=radius/zoom;camera.left=-span*w/h;camera.right=span*w/h;camera.top=span;camera.bottom=-span;camera.updateProjectionMatrix();render();}
function render(){if(!renderer)return;camera.position.copy(target).add(new THREE.Vector3(Math.cos(yaw)*Math.cos(elevation),Math.sin(yaw)*Math.cos(elevation),Math.sin(elevation)).multiplyScalar(3));camera.up.set(0,0,1);camera.lookAt(target);camera.updateMatrixWorld();scene.updateMatrixWorld(true);renderer.render(scene,camera);
}

function pose(q,gripper,fit=false){if(!Array.isArray(q)||q.length!==6||!q.every(Number.isFinite))throw Error('관절 피드백 형식이 올바르지 않습니다.');
  for(const j of joints){const i=/^joint([1-6])$/.exec(j.name);const m=matrix(j);if(i){const angle=q[Number(i[1])-1]*Math.PI/180+sceneData.joint_offsets_rad[Number(i[1])-1];m.multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...j.axis).normalize(),angle));}if(gripper!==null&&j.name==='gripper_joint1')m.elements[13]=-gripper/2;if(gripper!==null&&j.name==='gripper_joint2')m.elements[13]=gripper/2;applyMatrix(links[j.child],m);}
  scene.updateMatrixWorld(true);if(collisionView)collisionView.update(gripper!==null);const fmt=obj=>{const p=robot.worldToLocal(obj.getWorldPosition(new THREE.Vector3()));return [p.x,p.y,p.z].map(v=>(v*100).toFixed(1)).join(' / ')+' cm';};
  el('assemblyAngles').textContent=q.map(v=>v.toFixed(2)+'°').join(' / ');el('assemblyCamera').textContent=fmt(optical);el('assemblyTcp').textContent=fmt(links.grasp_tcp);
  if(fit){const bound=new THREE.Box3().setFromObject(robot);bound.expandByPoint(new THREE.Vector3(-.24,-.21,-.24));bound.expandByPoint(new THREE.Vector3(.26,.21,0));bound.getCenter(target);radius=Math.max(.5,bound.getSize(new THREE.Vector3()).length()*.62);resize();}else render();
  // Expose only rendered, non-sensitive verification values to the page DOM.
  el('assemblyCanvas').dataset.cameraMatrix=JSON.stringify(robot.matrixWorld.clone().invert().multiply(optical.matrixWorld).elements);el('assemblyCanvas').dataset.pose=JSON.stringify(q);
}
async function json(url){const response=await fetch(url,{signal:AbortSignal.timeout(8000)});if(response.status===401){const e=Error('관제실 로그인 후 모델을 표시합니다.');e.unauthorized=true;throw e;}if(!response.ok)throw Error('모델 데이터를 불러오지 못했습니다: '+response.status);return response.json();}
async function start(){if(loading)return;loading=true;try{
  const state=await json('/api/state');
  if(!initialized){
    sceneData=await json('/api/assembly');collisionModel=await json('/api/assembly-collision');if(JSON.stringify(collisionModel.base_translation_m)!==JSON.stringify(sceneData.display_mount_adjustment.translation_m)||JSON.stringify(collisionModel.joint_offsets_rad)!==JSON.stringify(sceneData.joint_offsets_rad))throw Error('충돌 형상과 표시 좌표 불일치 · 모델 갱신 필요');const response=await fetch('/assembly-mesh.bin');if(!response.ok)throw Error('팔 메쉬를 불러오지 못했습니다.');const floats=new Float32Array(await response.arrayBuffer());
    renderer=new THREE.WebGLRenderer({canvas:el('assemblyCanvas'),antialias:true,alpha:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.setClearColor(0,0);
    scene=new THREE.Scene();camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,20);scene.add(new THREE.HemisphereLight(0xdceef5,0x30474c,2));const light=new THREE.DirectionalLight(0xffffff,2.5);light.position.set(-1,-2,3);scene.add(light);
    robot=new THREE.Group();robot.position.fromArray(sceneData.display_mount_adjustment?.translation_m||[0,0,0]);scene.add(robot);el('assemblyCanvas').dataset.baseDisplayOffset=JSON.stringify(robot.position.toArray());
    for(const link of sceneData.links){const group=new THREE.Group();group.name=link.name;links[link.name]=group;
      for(const visual of link.visuals){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(floats.subarray(visual.float_offset,visual.float_offset+visual.float_count),3));geometry.computeVertexNormals();
        const color=link.name==='d435_body'?0xf4ad65:link.name==='d435_mount'?0xac794e:link.name.startsWith('gripper')?0x94aeb8:0x8cd1c0;
        const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color,metalness:.28,roughness:.6,side:THREE.DoubleSide}));applyMatrix(mesh,matrix(visual));group.add(mesh);}
    }
    joints=sceneData.joints;const children=new Set(joints.map(j=>j.child));for(const link of Object.values(links))if(!children.has(link.name))robot.add(link);for(const j of joints)links[j.parent].add(links[j.child]);
    optical=new THREE.Group();optical.name='handeye_color_optical';applyMatrix(optical,new THREE.Matrix4().set(...sceneData.T_flange_color_optical.flat()));links.flange_link.add(optical);
    axisGroup=new THREE.Group();optical.add(axisGroup);marker(axisGroup,'RGB 광학 중심',[0,0,0],0xffdf77);
    axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(0,0,1),new THREE.Vector3(),.24,0xffdf77,.025,.013));
    axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(1,0,0),new THREE.Vector3(),.06,0xf27c86,.012,.006));
    axisGroup.add(new THREE.ArrowHelper(new THREE.Vector3(0,1,0),new THREE.Vector3(),.06,0x8be3bc,.012,.006));
    marker(links.grasp_tcp,'TCP',[0,0,0],0xbda0ff);marker(robot,'PiPER 베이스 원점',[0,0,0],0xf3f7fa);
    basket=new THREE.Group();scene.add(basket);
    basket.add(box([.005,.41,.09],[.0625,0,.045],0x70899b,.45));basket.add(box([.005,.41,.09],[-.2325,0,.045],0x70899b,.45));basket.add(box([.29,.005,.09],[-.085,-.2025,.045],0x70899b,.45));basket.add(box([.29,.005,.09],[-.085,.2025,.045],0x70899b,.45));
    const floorThickness=sceneData.display_basket_support.floor_thickness_m;const floor=box([.30,.41,floorThickness],[-.085,0,-floorThickness/2],0x4b6c79);basket.add(floor);
    basket.add(line([[.06,-.2,0],[-.23,-.2,0],[-.23,.2,0],[.06,.2,0],[.06,-.2,0]],0xadc1d0));
    const grid=new THREE.GridHelper(1.4,14,0x49626e,0x263e49);grid.rotation.x=Math.PI/2;grid.position.z=-.24;scene.add(grid);
    const axes=new THREE.AxesHelper(.12);robot.add(axes);
    const scoutData=await json('/api/scout-model');const scoutResponse=await fetch('/scout-mesh.bin');if(!scoutResponse.ok)throw Error('Scout 모델을 불러오지 못했습니다.');const scoutFloats=new Float32Array(await scoutResponse.arrayBuffer());
    scoutGroup=new THREE.Group();basket.add(scoutGroup);
    scoutGroup.position.set(.255-scoutData.body_bounds_m[1][0],scoutData.placement.lateral_offset_m,-.24-scoutData.bounds_m[0][2]);
    for(const part of scoutData.parts){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(scoutFloats.subarray(part.float_offset,part.float_offset+part.float_count),3));geometry.computeVertexNormals();const mesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color:new THREE.Color(...part.color),roughness:.65,metalness:.25,side:THREE.DoubleSide}));scoutGroup.add(mesh);}
    // Raise the basket only. The chassis and ground stay fixed.
    const basketLift=sceneData.display_basket_support?.lift_m||0;
    for(const child of basket.children)if(child!==scoutGroup)child.position.z+=basketLift;
    el('assemblyCanvas').dataset.basketDisplayLift=String(basketLift);
    collisionView=new CollisionView(scene,robot,links,collisionModel,render);robot.visible=false;initialized=true;new ResizeObserver(resize).observe(el('assemblyStage'));resize();
  }
  applyFeedback(state);el('assemblyError').textContent='';if(!pathJob&&!pathBusy)loadPath();
}catch(e){el('assemblyStatus').textContent=e.unauthorized?e.message:'모델 표시 실패';if(!e.unauthorized)el('assemblyError').textContent=e.message;}finally{loading=false;}}
function disconnected(message){if(pathMode)return;collisionView?.clear();if(robot)robot.visible=false;el('assemblyStatus').textContent=message;el('assemblyBadge').textContent='현재 자세 수신 대기';for(const id of ['assemblyAngles','assemblyCamera','assemblyTcp','assemblyGrip'])el(id).textContent='—';el('assemblyCanvas').dataset.live='false';delete el('assemblyCanvas').dataset.pose;delete el('assemblyCanvas').dataset.cameraMatrix;render();}
function applyFeedback(state){lastLiveState=state;if(pathMode)return;const arm=state.arm;const q=arm?.joints_deg;const fresh=arm?.connected===true&&Number.isFinite(arm.age)&&arm.age<.7&&Array.isArray(q)&&q.length===6&&q.every(Number.isFinite);
  if(!fresh){disconnected('현재 자세 수신 대기 · '+(arm?.interface||'CAN')+' · '+(arm?.error||'최신 관절 피드백 없음'));return;}
  const opening=gripperOpening(arm);
  lastFeedbackClock=performance.now()-arm.age*1000;robot.visible=true;pose(q,opening,!hasPose);hasPose=true;el('assemblyStatus').textContent='LIVE · 관절 피드백 '+arm.age.toFixed(2)+'초 전 · '+arm.interface;el('assemblyBadge').textContent='실시간 피드백 · 수신 전용';el('assemblyGrip').textContent=opening===null?'개방폭 확인 불가 · 80mm 가정 표시':(opening*1000).toFixed(1)+' mm';el('assemblyCanvas').dataset.live='true';
}
el('assemblyReload').onclick=start;
el('assemblyBasket').onchange=e=>{if(basket){basket.children.forEach(child=>{if(child!==scoutGroup)child.visible=e.target.checked;});render();}};
el('assemblyScout').onchange=e=>{if(scoutGroup){scoutGroup.visible=e.target.checked;render();}};
el('assemblyAxes').onchange=e=>{if(axisGroup){axisGroup.visible=e.target.checked;render();}};
document.querySelectorAll('[data-assembly-view]').forEach(b=>b.onclick=()=>{view=b.dataset.assemblyView;[yaw,elevation]=view==='top'?[Math.PI,.5*Math.PI-.001]:view==='side'?[-Math.PI/2,0]:[-2.25,.48];zoom=1;document.querySelectorAll('[data-assembly-view]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));resize();});
let drag=null;const canvas=el('assemblyCanvas');canvas.addEventListener('pointerdown',e=>{if(jointPointerDown(e))return;drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});canvas.addEventListener('pointermove',e=>{if(jointPointerMove(e))return;if(!drag)return;yaw-=(e.clientX-drag[0])*.008;elevation=Math.max(-1.35,Math.min(1.55,elevation+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];document.querySelectorAll('[data-assembly-view]').forEach(x=>x.setAttribute('aria-pressed','false'));render();});for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,()=>drag=null);
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.6,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));resize();},{passive:false});
async function tick(){try{if(document.hidden||el('arm3d-view').hidden)return;if(initialized){const s=await json('/api/state');applyFeedback(s);}else await start();}catch(e){disconnected(e.unauthorized?'로그인 후 현재 자세를 표시합니다.':'서버 연결 끊김 · 현재 자세 표시 중단');}finally{setTimeout(tick,300);}}tick();setInterval(()=>{if(!pathMode&&robot?.visible&&lastFeedbackClock!==null&&performance.now()-lastFeedbackClock>=700)disconnected('관절 피드백 지연 · 현재 자세 표시 중단');},100);


let loadedPlanId=null,goalGhost=null,goalDot=null,modelAnimating=false,modelClock=0,modelSeconds=0,lastOperatorTaskBusy=false;
function disposePlan(){
 if(pathCurve){scene.remove(pathCurve);pathCurve.geometry.dispose();pathCurve.material.dispose();pathCurve=null;}
 if(goalGhost){scene.remove(goalGhost);goalGhost.traverse(o=>{if(o.isMesh)o.material.dispose();});goalGhost=null;}
 if(goalDot){scene.remove(goalDot);goalDot.geometry.dispose();goalDot.material.dispose();goalDot=null;}
}
function drawPlan(plan){
 disposePlan();pathResult=plan;
 pathCurve=line(plan.tcp_base_m,0xbca9ff);pathCurve.position.fromArray(plan.base_translation_m);scene.add(pathCurve);
 const colors=plan.tcp_base_m.flatMap((_,i)=>new THREE.Color(i<(plan.recovery_end_sample||0)?0xffc274:0xbca9ff).toArray());
 pathCurve.geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));pathCurve.material.color.setHex(0xffffff);pathCurve.material.vertexColors=true;
 goalGhost=robot.clone(true);goalGhost.visible=true;const ghostLinks={};goalGhost.traverse(o=>{if(o.name)ghostLinks[o.name]=o;if(o.isMesh){o.material=o.material.clone();o.material.color.setHex(0xf2d293);o.material.transparent=true;o.material.opacity=.2;o.material.depthWrite=false;}});
 for(const j of joints){const match=/^joint([1-6])$/.exec(j.name);if(!match)continue;const index=Number(match[1])-1;const m=matrix(j);m.multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...j.axis).normalize(),plan.goal_deg[index]*Math.PI/180+sceneData.joint_offsets_rad[index]));applyMatrix(ghostLinks[j.child],m);}
 scene.add(goalGhost);
 const end=plan.tcp_base_m.at(-1).map((v,i)=>v+plan.base_translation_m[i]);goalDot=marker(scene,'목표',end,0xf2d293);goalDot.scale.setScalar(1.5);
 el('modelStep').max=plan.positions_deg.length-1;el('modelStep').value=0;el('modelStep').disabled=false;el('modelPlay').disabled=false;
 el('modelPathStatus').textContent=`${plan.status==='forced'?'강제 경로 (충돌 검사 무시)':plan.target_kind==='joint_pose'?(plan.free_joint_goal?'지정 자세 이동':'카메라 자세 이동'):plan.status==='escape_candidate'?'초기 간섭 탈출 + 복귀':'복귀'} · 계산 ${Number(plan.calculation_s).toFixed(2)}초 · 이동 ${Number(plan.duration_s).toFixed(1)}초 · 주황: 탈출 / 보라: 복귀`;
 pathVisibility();render();
}
function pathVisibility(){for(const o of [pathCurve,goalGhost,goalDot])if(o)o.visible=el('pathVisible').checked;render();}
function liveModel(){modelAnimating=false;pathMode=false;el('modelPlay').textContent='화면 재생';el('assemblyCanvas').dataset.mode='live';if(lastLiveState)applyFeedback(lastLiveState);pathVisibility();}
function previewModel(index){
 if(!pathResult||!initialized)return;pathMode=true;index=Math.max(0,Math.min(pathResult.positions_deg.length-1,index));
 lastFeedbackClock=null;robot.visible=true;pose(pathResult.positions_deg[index],null,false);el('assemblyCanvas').dataset.mode='preview';el('assemblyCanvas').dataset.live='false';el('assemblyBadge').textContent='화면 미리보기 · 실제 팔 이동 없음';el('assemblyStatus').textContent=`PREVIEW · ${pathResult.time_s[index].toFixed(1)} / ${pathResult.duration_s.toFixed(1)}초`;el('modelStep').value=index;pathVisibility();
}
async function loadPath(){
 if(pathBusy||!initialized)return;pathBusy=true;
 try{
  const meta=await json('/api/operator/path-state');pathJob=meta;
  if(meta.state==='running'){
   if(loadedPlanId!==null){disposePlan();loadedPlanId=null;pathResult=null;el('modelStep').disabled=true;el('modelPlay').disabled=true;liveModel();}
   el('modelPathStatus').textContent='새 복귀 경로 계산 중 · 완료되면 자동 표시';return;
  }
  if(meta.state!=='completed'){const msg=friendlyPlanMessage(meta.message)||'복귀를 준비하면 경로가 자동 표시됩니다.';el('modelPathStatus').textContent=msg;if(jointMode&&meta.state==='failed')el('jointStatus').textContent=msg;return;}
  if(meta.id===loadedPlanId)return;
  const full=await json('/api/assembly-preview');
  if(full.state!=='completed'){disposePlan();loadedPlanId=null;pathResult=null;el('modelStep').disabled=true;el('modelPlay').disabled=true;liveModel();el('modelPathStatus').textContent=full.message||'현재 자세로 경로를 다시 계산하세요.';return;}
  const plan=full.result;if(JSON.stringify(plan.base_translation_m)!==JSON.stringify(sceneData.display_mount_adjustment.translation_m))throw Error('경로와 모델 좌표 불일치');
  loadedPlanId=full.id;drawPlan(plan);
 }catch(e){el('modelPathStatus').textContent=e.message;}finally{pathBusy=false;}
}
el('pathVisible').onchange=pathVisibility;el('modelLive').onclick=liveModel;
el('modelStep').oninput=e=>{modelAnimating=false;el('modelPlay').textContent='화면 재생';previewModel(Number(e.target.value));};
el('modelPlay').onclick=()=>{if(modelAnimating){modelAnimating=false;el('modelPlay').textContent='화면 재생';return;}if(!pathResult)return;modelAnimating=true;modelSeconds=pathResult.time_s[Number(el('modelStep').value)];if(modelSeconds>=pathResult.duration_s)modelSeconds=0;modelClock=performance.now();el('modelPlay').textContent='재생 일시정지';requestAnimationFrame(animateModel);};
function animateModel(t){if(!modelAnimating||!pathResult)return;modelSeconds+=Math.min(.1,(t-modelClock)/1000);modelClock=t;let lo=0,hi=pathResult.time_s.length-1;while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(pathResult.time_s[mid]<=modelSeconds)lo=mid;else hi=mid-1;}previewModel(lo);if(modelSeconds>=pathResult.duration_s){modelAnimating=false;el('modelPlay').textContent='화면 재생';return;}requestAnimationFrame(animateModel);}
el('modelPlan').onclick=async()=>{
 el('modelPlan').disabled=true;
 try{const response=await fetch('/api/assembly-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',signal:AbortSignal.timeout(5000)});const data=await response.json();if(!response.ok)throw Error(data.error||'계산 시작 실패');el('modelPathStatus').textContent='계산 중 · 실제 이동 없음';loadedPlanId=null;disposePlan();pathResult=null;liveModel();}
 catch(e){el('modelPathStatus').textContent=e.message;}finally{el('modelPlan').disabled=false;}
};
document.addEventListener('operator-state',e=>{
 const task=e.detail.task,busy=task.busy;
 if(busy&&!lastOperatorTaskBusy)liveModel();lastOperatorTaskBusy=busy;
 el('arm3dExec').textContent=busy?`${task.message} · ${Math.round((task.progress||0)*100)}%`:task.success!==undefined?task.message:'LIVE · 드래그로 회전 / 휠로 확대';
 el('modelPlay').disabled=busy||!pathResult;el('modelStep').disabled=busy||!pathResult;el('modelPlan').disabled=busy;
});
document.addEventListener('arm3d-resize',()=>requestAnimationFrame(resize));
setInterval(()=>{if(!document.hidden&&!el('arm3d-view').hidden)loadPath();},1000);

// ---- joint editor: drag the coloured rings on a translucent target arm (or type angles), check the path, then move.
// Nothing moves until '이동'; the move uses the same collision-checked planner and slow execution as the default return.
let jointMode=false,targetQ=null,targetGhost=null,ghostLinks={},rings=[],ringDrag=null,ringHover=null,jointBusy=false;
const raycaster=new THREE.Raycaster();
const RING=[[0xff8a80,.085],[0xffd180,.072],[0xa5d6a7,.062],[0x80deea,.05],[0xb39ddb,.045],[0xf48fb1,.04]];
const liveQ=()=>{const q=lastLiveState?.arm?.joints_deg;return Array.isArray(q)&&q.length===6&&q.every(Number.isFinite)?q.slice():null;};
const refQ=()=>{const q=lastLiveState?.arm?.reference?.joints_deg;return Array.isArray(q)&&q.length===6&&q.every(Number.isFinite)?q.slice():null;};
function jointLimits(){const l=lastLiveState?.arm?.limits_deg;return Array.isArray(l)&&l.length===6&&l.every(x=>Array.isArray(x)&&x.length===2)?l:Array.from({length:6},()=>[-180,180]);}
function clampJ(k,v){const [lo,hi]=jointLimits()[k];return Math.max(lo,Math.min(hi,v));}
function ensureGhost(){
 if(targetGhost||!robot)return;
 targetGhost=robot.clone(true);ghostLinks={};
 targetGhost.traverse(o=>{if(o.name)ghostLinks[o.name]=o;if(o.isMesh){o.material=o.material.clone();o.material.color.setHex(0x5fd4ff);o.material.transparent=true;o.material.opacity=.3;o.material.depthWrite=false;}});
 for(let k=0;k<6;k++){const j=joints.find(x=>x.name==='joint'+(k+1));if(!j||!ghostLinks[j.child])continue;const [color,r]=RING[k];
  const ring=new THREE.Mesh(new THREE.TorusGeometry(r,.0042,10,64),new THREE.MeshBasicMaterial({color,transparent:true,opacity:.8,depthTest:false}));
  ring.renderOrder=20;ring.userData={joint:k,axis:new THREE.Vector3(...j.axis).normalize()};ring.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),ring.userData.axis);
  ghostLinks[j.child].add(ring);rings.push(ring);}
 scene.add(targetGhost);
}
function poseGhost(){
 if(!targetGhost||!targetQ)return;
 for(const j of joints){const m=/^joint([1-6])$/.exec(j.name);if(!m||!ghostLinks[j.child])continue;const k=Number(m[1])-1;const t=matrix(j);t.multiply(new THREE.Matrix4().makeRotationAxis(new THREE.Vector3(...j.axis).normalize(),targetQ[k]*Math.PI/180+sceneData.joint_offsets_rad[k]));applyMatrix(ghostLinks[j.child],t);}
 scene.updateMatrixWorld(true);syncJointRows();render();
}
function buildJointRows(){
 const host=el('jointRows');if(host.childElementCount)return;
 for(let k=0;k<6;k++){const row=document.createElement('div');row.className='joint-row';row.style.setProperty('--ring','#'+RING[k][0].toString(16).padStart(6,'0'));
  row.innerHTML=`<span class="joint-name">J${k+1}</span><input type="range" step="0.5" aria-label="J${k+1} 목표 각도"><input type="number" step="0.5" aria-label="J${k+1} 목표 각도(도)"><span class="joint-delta"></span>`;
  const [range,num]=row.querySelectorAll('input');const set=v=>{if(!Number.isFinite(v)||!targetQ)return;targetQ[k]=clampJ(k,v);poseGhost();};
  range.oninput=()=>set(Number(range.value));num.onchange=()=>set(Number(num.value));host.append(row);}
}
function syncJointRows(){
 if(!targetQ)return;const L=jointLimits(),live=liveQ();
 el('jointRows').querySelectorAll('.joint-row').forEach((row,k)=>{const [range,num]=row.querySelectorAll('input');range.min=L[k][0];range.max=L[k][1];
  if(document.activeElement!==range)range.value=targetQ[k];if(document.activeElement!==num)num.value=targetQ[k].toFixed(1);
  const d=live?targetQ[k]-live[k]:null;row.querySelector('.joint-delta').textContent=d===null?`${L[k][0].toFixed(0)} ~ ${L[k][1].toFixed(0)}°`:`현재 ${live[k].toFixed(1)}° · ${d>=0?'+':''}${d.toFixed(1)}°`;
  row.classList.toggle('changed',d!==null&&Math.abs(d)>=.5);});
}
function updateJointButtons(){
 const live=!!liveQ()&&el('assemblyCanvas').dataset.live==='true';const ok=jointMode&&!!targetQ&&live&&!jointBusy&&!lastOperatorTaskBusy;
 el('jointPlan').disabled=!ok;el('jointMove').disabled=!ok;el('jointForce').disabled=!ok;el('jointFromLive').disabled=!jointMode||!liveQ();el('jointFromDefault').disabled=!jointMode||!refQ();
 if(jointMode&&!live&&!jointBusy)el('jointStatus').textContent='실시간 관절 피드백이 있어야 경로 확인·이동을 할 수 있습니다. 목표 자세는 미리 정해 둘 수 있습니다.';
}
function setJointMode(on){
 if(on&&!initialized){el('jointPanel').hidden=false;el('jointStatus').textContent='3D 모델을 불러온 뒤 사용할 수 있습니다.';return;}
 jointMode=on;el('jointMode').setAttribute('aria-pressed',String(on));el('jointPanel').hidden=!on;
 if(on){ensureGhost();buildJointRows();if(!targetQ)targetQ=liveQ()||refQ();
  if(!targetQ){el('jointStatus').textContent='현재 자세나 기본 자세를 알 수 없습니다.';updateJointButtons();return;}
  targetGhost.visible=true;liveModel();poseGhost();fitJointView();el('jointStatus').textContent='색 고리를 드래그하거나 숫자를 바꿔 목표 자세(하늘색)를 정하세요. 실제 팔은 ‘이동’을 눌러야 움직입니다.';}
 else if(targetGhost){targetGhost.visible=false;if(ringHover){ringHover.material.opacity=.8;ringHover.scale.setScalar(1);ringHover=null;}canvas.style.cursor='';render();}
 document.dispatchEvent(new Event('arm3d-resize'));updateJointButtons();
}
function fitJointView(){if(!robot)return;const b=new THREE.Box3().setFromObject(robot);if(targetGhost?.visible)b.union(new THREE.Box3().setFromObject(targetGhost));b.expandByPoint(new THREE.Vector3(-.24,-.21,-.24));b.expandByPoint(new THREE.Vector3(.26,.21,0));b.getCenter(target);radius=Math.max(.5,b.getSize(new THREE.Vector3()).length()*.62);zoom=1;resize();}
function canvasNdc(e){const r=canvas.getBoundingClientRect();return new THREE.Vector2(((e.clientX-r.left)/r.width)*2-1,-((e.clientY-r.top)/r.height)*2+1);}
function ringAt(e){if(!jointMode||!rings.length||!targetGhost?.visible)return null;raycaster.setFromCamera(canvasNdc(e),camera);const hit=raycaster.intersectObjects(rings,false)[0];return hit?hit.object:null;}
function onPlane(e,center,axis){raycaster.setFromCamera(canvasNdc(e),camera);const p=new THREE.Vector3();return raycaster.ray.intersectPlane(new THREE.Plane().setFromNormalAndCoplanarPoint(axis,center),p)?p.sub(center):null;}
function jointPointerDown(e){
 const ring=ringAt(e);if(!ring)return false;const center=ring.getWorldPosition(new THREE.Vector3());
 const axis=ring.userData.axis.clone().applyQuaternion(ring.parent.getWorldQuaternion(new THREE.Quaternion())).normalize();
 const start=onPlane(e,center,axis);if(!start||start.length()<1e-4)return false;
 ringDrag={k:ring.userData.joint,center,axis,start,q0:targetQ[ring.userData.joint]};canvas.setPointerCapture(e.pointerId);canvas.style.cursor='grabbing';return true;
}
function jointPointerMove(e){
 if(ringDrag){const v=onPlane(e,ringDrag.center,ringDrag.axis);if(v&&v.length()>1e-4){const s=ringDrag.start;const a=Math.atan2(new THREE.Vector3().crossVectors(s,v).dot(ringDrag.axis),s.dot(v));targetQ[ringDrag.k]=clampJ(ringDrag.k,Math.round((ringDrag.q0+a*180/Math.PI)*2)/2);poseGhost();}return true;}
 const ring=ringAt(e);if(ring!==ringHover){if(ringHover){ringHover.material.opacity=.8;ringHover.scale.setScalar(1);}ringHover=ring;if(ring){ring.material.opacity=1;ring.scale.setScalar(1.18);}canvas.style.cursor=ring?'grab':'';render();}
 return false;
}
for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,()=>{if(ringDrag){ringDrag=null;canvas.style.cursor=ringHover?'grab':'';}});
async function operatorPost(name,data){const r=await fetch('/api/operator/'+name,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal:AbortSignal.timeout(8000)});const d=await r.json().catch(()=>({}));if(!r.ok)throw Error(d.error||('요청 실패 '+r.status));return d;}
const roundedTarget=()=>targetQ.map(v=>Math.round(v*100)/100);
const jointSpeed=()=>Number(el('jointSpeed').value)||1;
function showSpeed(){const f=jointSpeed();el('jointSpeedValue').textContent=`×${f.toFixed(2).replace(/0$/,'')}${f===1?' · 기본 저속':f<1?' · 더 느리게':''}`;el('jointSpeed').closest('.joint-speed').classList.toggle('fast',f>1.5);}
el('jointSpeed').oninput=showSpeed;showSpeed();
el('jointMode').onclick=()=>setJointMode(!jointMode);
el('jointFromLive').onclick=()=>{const q=liveQ();if(q){targetQ=q;poseGhost();}};
el('jointFromDefault').onclick=()=>{const q=refQ();if(q){targetQ=q.map((v,k)=>clampJ(k,v));poseGhost();fitJointView();}};
el('jointPlan').onclick=async()=>{jointBusy=true;updateJointButtons();
 try{await operatorPost('joint-plan',{joints_deg:roundedTarget(),speed_factor:jointSpeed()});loadedPlanId=null;disposePlan();pathResult=null;el('jointStatus').textContent='경로 계산 중 · 끝나면 보라색 경로와 노란 목표 자세가 표시됩니다 (실제 이동 없음).';}
 catch(e){el('jointStatus').textContent=e.message;}finally{jointBusy=false;updateJointButtons();}};
el('jointMove').onclick=async()=>{jointBusy=true;updateJointButtons();
 try{await operatorPost('joint-move',{joints_deg:roundedTarget(),speed_factor:jointSpeed()});el('jointStatus').textContent=`이동 시작 (×${jointSpeed()}) · 경로 계산 → 충돌 검사 → 이동 순서로 진행합니다. 멈추려면 Space(전체 정지).`;}
 catch(e){el('jointStatus').textContent=e.message;}finally{jointBusy=false;updateJointButtons();}};
el('jointForce').onclick=async()=>{
 if(!confirm(`충돌 검사를 통과하지 못해도 이동합니다 (×${jointSpeed()}).\n\n검사가 실패하면 현재 자세에서 목표까지 관절을 직선으로 움직입니다. 관절 한계와 전체 정지(Space)는 그대로입니다.\n팔 주변에 사람·물체가 없고, 바로 멈출 준비가 됐나요?`))return;
 jointBusy=true;updateJointButtons();
 try{await operatorPost('joint-move',{joints_deg:roundedTarget(),speed_factor:jointSpeed(),force:true});el('jointStatus').textContent='강제 이동 시작 · 충돌 검사를 통과하면 일반 경로, 실패하면 직선 관절 경로로 움직입니다. 멈추려면 Space.';}
 catch(e){el('jointStatus').textContent=e.message;}finally{jointBusy=false;updateJointButtons();}};
document.addEventListener('operator-state',()=>updateJointButtons());
setInterval(()=>{if(jointMode&&!document.hidden){syncJointRows();updateJointButtons();}},500);

function friendlyPlanMessage(m){if(!m)return m;if(/collision margins/i.test(m))return '경로 계산 실패: 목표 자세가 바스켓·차체·팔 자신과의 충돌 여유를 침범합니다. 각도를 바꿔 보세요.';if(/joint limit|limits/i.test(m))return '경로 계산 실패: 목표가 관절 한계에 너무 가깝습니다. 한계에서 2° 이상 떨어지게 해 보세요.';return m;}
