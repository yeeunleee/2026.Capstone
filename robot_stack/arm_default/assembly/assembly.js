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
async function json(url){const response=await fetch(url,{signal:AbortSignal.timeout(3000)});if(response.status===401){const e=Error('관제실 로그인 후 모델을 표시합니다.');e.unauthorized=true;throw e;}if(!response.ok)throw Error('모델 데이터를 불러오지 못했습니다: '+response.status);return response.json();}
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
let drag=null;const canvas=el('assemblyCanvas');canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);});canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw-=(e.clientX-drag[0])*.008;elevation=Math.max(-1.35,Math.min(1.55,elevation+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];document.querySelectorAll('[data-assembly-view]').forEach(x=>x.setAttribute('aria-pressed','false'));render();});for(const event of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(event,()=>drag=null);
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.6,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));resize();},{passive:false});
async function tick(){try{if(initialized){const s=await json('/api/state');applyFeedback(s);}else await start();}catch(e){disconnected(e.unauthorized?'로그인 후 현재 자세를 표시합니다.':'서버 연결 끊김 · 현재 자세 표시 중단');}finally{setTimeout(tick,300);}}tick();setInterval(()=>{if(!pathMode&&robot?.visible&&lastFeedbackClock!==null&&performance.now()-lastFeedbackClock>=700)disconnected('관절 피드백 지연 · 현재 자세 표시 중단');},100);

const pathName={base_link:'베이스',link1:'링크 1',link2:'링크 2',link3:'링크 3',link4:'링크 4',link5:'링크 5',link6:'링크 6',flange_link:'플랜지',gripper_base:'그리퍼 몸체',gripper_link1:'손가락 1',gripper_link2:'손가락 2',d435_body:'D435',d435_mount:'카메라 마운트',basket_front:'바스켓 앞벽',basket_back:'바스켓 뒷벽'};
function resetPathColors(){for(const [material,color] of pathMaterials)material.color.copy(color);}
function pathDescription(){return pathResult.status==='clear'?'복귀 경로 모델 검사 통과 · 실물 실행은 별도 허용 필요':pathResult.status==='escape_candidate'?'탈출·복귀 경로 검사 통과 · 초기 간섭 별도 허용 필요':'차단 · 간섭 악화 또는 새 간섭 발생';}
function showPath(index){
  if(!pathResult||!initialized)return;
  pathMode=true;lastFeedbackClock=null;robot.visible=true;
  index=Math.max(0,Math.min(pathResult.positions_deg.length-1,Math.round(index)));
  if(!pathMaterials.size)for(const group of Object.values(links))for(const child of group.children)if(child.isMesh)pathMaterials.set(child.material,child.material.color.clone());
  resetPathColors();pose(pathResult.positions_deg[index],null,false);
  const check=pathResult.sample_checks[index],self=check.violations.filter(v=>v.kind==='self');
  for(const v of self)for(const name of [v.link,v.other].filter(n=>!["base_link","link1"].includes(n)))for(const child of links[name]?.children||[])if(child.isMesh)child.material.color.setHex(0xff525f);
  el('assemblyBadge').textContent='경로 미리보기 · 실제 팔 구동 없음';
  el('assemblyStatus').textContent=`PREVIEW · ${pathResult.time_s[index].toFixed(1)} / ${pathResult.duration_s.toFixed(1)}초 · ${pathDescription()}`;
  el('assemblyGrip').textContent='80mm 가정 · 실시간 상태 아님';
  el('assemblyCanvas').dataset.live='false';el('assemblyCanvas').dataset.mode='preview';
  el('pathStep').value=index;
  el('pathStatus').textContent=pathDescription();
  const stamp=new Date(pathResult.captured_at*1000).toLocaleString('ko-KR');
  const violations=check.violations.map(v=>`${v.kind==='self'?'자가':'환경'}: ${pathName[v.link]||v.link} ↔ ${pathName[v.other]||v.other} (${(v.clearance_m*1000).toFixed(1)}mm)`).join(' · ');
  const now=lastLiveState?.arm;const changed=now?.joints_deg&&Math.max(...now.joints_deg.map((q,i)=>Math.abs(q-pathResult.start_deg[i])))>.5;
  const phase=index<pathResult.recovery_end_sample?'초기 간섭 감소 구간':'안전 여유 확보 후 복귀 구간';
  el('pathDetails').textContent=`실행 대상: ${pathResult.target_kind==='cartesian'?'드래그 목표 위치':'저장 default'} · 최대 ${pathResult.max_velocity_rad_s}rad/s · ${phase} · 계산 ${Number(pathResult.calculation_s||0).toFixed(2)}초 · 캡처 ${stamp} · ${index+1}/${pathResult.positions_deg.length} · ${pathResult.duration_s.toFixed(1)}초 이동 기준 · 자가충돌 포함 · ${violations||'이 샘플의 모델 간섭 없음'}${changed?' · 현재 팔 자세가 시작점과 달라짐: 다시 계산 필요':''}`;
  if(pathCurve)pathCurve.visible=true;render();
}
function stopPathPlayback(){pathPlaying=false;el('pathPlay').textContent='화면 재생';}
function enterLive(){stopPathPlayback();pathMode=false;resetPathColors();if(pathCurve)pathCurve.visible=false;el('assemblyCanvas').dataset.mode='live';if(lastLiveState)applyFeedback(lastLiveState);else start();}
async function loadPath(){
  if(pathBusy)return;pathBusy=true;
  try{
    const job=await json('/api/assembly-preview');if(pathJob?.id!==job.id)el('physicalEscape').checked=false;pathJob=job;
    if(job.state==='running'){el('pathStatus').textContent=job.message;setTimeout(loadPath,1000);return;}
    el('pathCalculate').disabled=false;
    if(job.state!=='completed'){el('pathStatus').textContent=job.message||'현재 자세에서 경로를 계산하세요.';return;}
    pathResult=job.result;
    if(JSON.stringify(pathResult.base_translation_m)!==JSON.stringify(sceneData.display_mount_adjustment.translation_m))throw Error('경로와 모델 좌표 불일치 · 다시 계산 필요');
    el('pathStep').max=pathResult.positions_deg.length-1;
    for(const id of ['pathStep','pathShow','pathPlay'])el(id).disabled=false;
    if(pathCurve){scene.remove(pathCurve);pathCurve.geometry.dispose();pathCurve.material.dispose();}
    pathCurve=line(pathResult.tcp_base_m,pathResult.status==='blocked'?0xffbd45:0xa5a3ff);
    const curveColors=pathResult.tcp_base_m.flatMap((_,i)=>new THREE.Color(i<(pathResult.recovery_end_sample||0)?0xffbd45:0xa5a3ff).toArray());
    pathCurve.geometry.setAttribute('color',new THREE.Float32BufferAttribute(curveColors,3));pathCurve.material.color.setHex(0xffffff);pathCurve.material.vertexColors=true;pathCurve.material.needsUpdate=true;
    pathCurve.position.fromArray(pathResult.base_translation_m);scene.add(pathCurve);
    pathSeconds=0;showPath(pathResult.target_kind==='cartesian'?pathResult.positions_deg.length-1:0);
    if(pathResult.target_kind==='cartesian'){el('dragStatus').textContent=pathResult.status==='clear'?'드래그 목표 경로 검사 통과 · 표시된 목표 자세와 경로를 확인하세요.':'목표 경로에 초기 간섭이 있습니다 · 실물 실행 차단';}
    else {dragDraft=false;disposeGizmo();dragTarget=null;el('dragEdit').checked=false;}
  }catch(e){el('pathStatus').textContent=e.message;el('pathCalculate').disabled=false;}finally{pathBusy=false;}
}
el('pathCalculate').onclick=async()=>{
  stopPathPlayback();el('pathCalculate').disabled=true;
  try{const response=await fetch('/api/assembly-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',signal:AbortSignal.timeout(5000)});const data=await response.json();if(!response.ok)throw Error(data.error||'경로 계산 시작 실패');el('physicalEscape').checked=false;pathJob=data;el('pathStatus').textContent=data.message;loadPath();}
  catch(e){el('pathStatus').textContent=e.message;el('pathCalculate').disabled=false;}
};
el('pathShow').onclick=()=>{stopPathPlayback();showPath(Number(el('pathStep').value));};
el('pathLive').onclick=enterLive;
el('pathStep').oninput=e=>{stopPathPlayback();showPath(Number(e.target.value));pathSeconds=pathResult.time_s[Number(e.target.value)];};
el('pathPlay').onclick=()=>{if(pathPlaying){stopPathPlayback();return;}if(!pathResult)return;pathPlaying=true;pathClock=performance.now();pathSeconds=pathResult.time_s[Number(el('pathStep').value)];if(pathSeconds>=pathResult.duration_s)pathSeconds=0;el('pathPlay').textContent='화면 일시정지';requestAnimationFrame(animatePath);};
function animatePath(clock){if(!pathPlaying)return;pathSeconds+=Math.min(.1,(clock-pathClock)/1000)*Number(el('pathSpeed').value);pathClock=clock;let lo=0,hi=pathResult.time_s.length-1;while(lo<hi){const mid=Math.ceil((lo+hi)/2);if(pathResult.time_s[mid]<=pathSeconds)lo=mid;else hi=mid-1;}showPath(lo);if(pathSeconds>=pathResult.duration_s){stopPathPlayback();return;}requestAnimationFrame(animatePath);}

// Planning and playback never call the physical start endpoint.
let holdReady=false;
let physicalAllowed=false,physicalPending=false,physicalBusy=false,physicalHeartbeatPending=false;
async function physicalPost(action,data={}){
  const r=await fetch('/api/physical-return/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),signal:AbortSignal.timeout(2500)});
  const body=await r.json();if(!r.ok)throw Error(body.error||'실제 실행 요청 실패');return body;
}
function physicalButtons(){
  el('physicalHold').disabled=!holdReady||physicalAllowed||physicalBusy||physicalPending||!el('physicalConfirm').checked;
  el('dragReset').disabled=physicalBusy||physicalAllowed||physicalPending;el('dragEdit').disabled=physicalBusy||physicalAllowed||physicalPending;
  el('physicalStart').disabled=dragDraft||!physicalAllowed||physicalBusy||physicalPending||pathJob?.state!=='completed';
  el('physicalEnable').disabled=physicalPending;
  el('physicalConfirm').disabled=physicalAllowed||physicalBusy;el('physicalEscape').disabled=physicalAllowed||physicalBusy||physicalPending;
  if(physicalBusy)el('pathCalculate').disabled=true;
}
async function physicalOff(){
  physicalAllowed=false;el('physicalEnable').checked=false;el('physicalEscape').checked=false;physicalButtons();
  try{await physicalPost('stop');}catch(e){el('physicalStatus').textContent=e.message+' · 현장 상태를 확인하세요.';}
}
el('physicalEnable').onchange=async e=>{
  const enabled=e.target.checked;
  if(enabled&&dragDraft){e.target.checked=false;el('physicalStatus').textContent='드래그한 새 목표를 먼저 검사하세요.';return;}
  if(!enabled){await physicalOff();return;}
  physicalPending=true;physicalButtons();
  try{
    await physicalPost('permission',{enabled:true,confirmed:el('physicalConfirm').checked,allow_initial_overlap:el('physicalEscape').checked,plan_id:pathJob?.id});
    physicalAllowed=true;el('physicalStatus').textContent='실제 실행 허용 · 시작 버튼을 눌러야 움직입니다.';
  }catch(err){physicalAllowed=false;el('physicalEnable').checked=false;el('physicalStatus').textContent=err.message;}
  finally{physicalPending=false;physicalButtons();}
};
el('physicalStart').onclick=async()=>{
  if(dragDraft||!physicalAllowed||physicalPending||physicalBusy)return;
  physicalPending=true;physicalButtons();
  try{
    await physicalPost('start',{plan_id:pathJob?.id});physicalBusy=true;enterLive();
    el('physicalStatus').textContent='실행 직전 상태 재확인 중';
  }catch(e){el('physicalStatus').textContent=e.message;await physicalOff();}
  finally{physicalPending=false;physicalButtons();}
};
el('physicalStop').onclick=physicalOff;
el('stop').addEventListener('click',physicalOff);
// One bounded heartbeat at a time; no detached keep-alive after tab departure.
setInterval(async()=>{
  if(!physicalAllowed||physicalHeartbeatPending||document.hidden)return;
  physicalHeartbeatPending=true;
  try{await physicalPost('heartbeat');}
  catch(e){physicalAllowed=false;el('physicalEnable').checked=false;el('physicalStatus').textContent='실행 허용 만료 · '+e.message;physicalButtons();}
  finally{physicalHeartbeatPending=false;}
},250);
async function physicalPoll(){
  try{
    const r=await json('/api/physical-return');physicalBusy=r.busy;
    el('activeRun').textContent=r.busy?' 실행 중 · '+r.message:' 실행 없음';
    el('recentRuns').replaceChildren(...(r.recent||[]).map(item=>{const li=document.createElement('li');li.textContent=new Date(item.finished_at*1000).toLocaleTimeString('ko-KR')+' · '+(item.operation==='hold'?'자세 유지':'경로 이동')+' · '+item.message;return li;}));
    el('escapeConsentState').textContent=r.initial_overlap_approved?'서버 허용 등록됨 · 현재 경로에만 적용':r.initial_overlap_required?(el('physicalEscape').checked?'확인란 체크됨 · 실제 실행 허용을 ON으로 바꾸면 서버에 등록됩니다.':'현재 경로는 초기 간섭 탈출에 대한 별도 확인이 필요합니다.'):'현재 계산 경로에는 초기 간섭 허용이 필요하지 않습니다.';
    holdReady=Array.isArray(r.hold_blockers)&&r.hold_blockers.length===0;
    el('holdStatus').textContent=r.hold_blockers?.join(' · ')||(r.operation==='hold'?r.message:'현재 자세 유지 활성화 가능');
    if(physicalAllowed&&!r.enabled&&!physicalPending){physicalAllowed=false;el('physicalEnable').checked=false;}
    if(!physicalPending)el('physicalStatus').textContent=(physicalAllowed?'실행 허용 ON · ':'실행 허용 OFF · ')+r.message+(r.busy?' · '+Math.round((r.progress||0)*100)+'%':'');
    el('physicalBlockers').replaceChildren(...r.blockers.map(text=>{const li=document.createElement('li');li.textContent=text;return li;}));
    if(!physicalBusy&&!pathBusy&&pathJob?.state!=='running')el('pathCalculate').disabled=false;
    physicalButtons();
  }catch(e){el('physicalStatus').textContent=e.message;physicalAllowed=false;el('physicalEnable').checked=false;physicalButtons();}
  finally{setTimeout(physicalPoll,750);}
}
function physicalLeave(){
  if(physicalAllowed||physicalBusy){physicalAllowed=false;el('physicalEnable').checked=false;physicalButtons();
    fetch('/api/physical-return/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{});
  }
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)physicalLeave();});
window.addEventListener('pagehide',physicalLeave);
physicalPoll();

el('physicalConfirm').addEventListener('change',physicalButtons);
el('physicalHold').onclick=async()=>{
  if(!holdReady||physicalBusy||physicalPending||!el('physicalConfirm').checked)return;
  physicalPending=true;physicalButtons();
  try{
    await physicalPost('hold-permission',{confirmed:true});physicalAllowed=true;el('physicalEnable').checked=true;
    await physicalPost('hold-start');physicalBusy=true;enterLive();
    el('physicalStatus').textContent='현재 자세 유지 활성화 검사 중';
  }catch(e){el('holdStatus').textContent=e.message;await physicalOff();}
  finally{physicalPending=false;physicalButtons();}
};

// Cartesian editing is a draft only. Pointer handlers never send motor commands.
let dragTarget=null,dragAnchor=null,dragGizmo=null,dragHandles=[],targetDrag=null,dragDraft=false;
const targetRay=new THREE.Raycaster();
function disposeGizmo(){if(!dragGizmo)return;scene.remove(dragGizmo);dragGizmo.traverse(o=>{o.geometry?.dispose();if(o.material)o.material.dispose();});dragGizmo=null;dragHandles=[];}
function drawTarget(){
  if(!dragTarget||!scene)return;disposeGizmo();dragGizmo=new THREE.Group();
  dragGizmo.position.copy(dragTarget).add(robot.position);scene.add(dragGizmo);
  const center=marker(dragGizmo,'목표',[0,0,0],0xffdf77);center.userData.axis=el('dragAxis').value;dragHandles.push(center);
  const axes={x:[1,0,0],y:[0,1,0],z:[0,0,1]},colors={x:0xff737c,y:0x6ef0b0,z:0x73afff};
  for(const [name,axis] of Object.entries(axes)){const endpoint=axis.map(x=>x*.07);dragGizmo.add(line([[0,0,0],endpoint],colors[name]));const handle=marker(dragGizmo,name,endpoint,colors[name]);handle.scale.setScalar(1.4);handle.userData.axis=name;dragHandles.push(handle);}
  render();
  const delta=dragTarget.clone().sub(dragAnchor);
  el('dragStatus').textContent=`목표 XYZ ${dragTarget.toArray().map(x=>(x*100).toFixed(1)).join(' / ')}cm · 이동 ${Math.round(delta.length()*1000)}mm · ${dragDraft?'새 목표: 경로 검사 필요':'목표 준비됨'} · 축 손잡이를 당기세요`;
  el('dragPlan').disabled=physicalBusy||physicalAllowed||!dragDraft||delta.length()<.0005;
}
el('dragReset').onclick=()=>{
  if(physicalBusy||physicalAllowed||physicalPending){el('dragStatus').textContent='현재 실행을 정지하고 실행 허용을 OFF로 바꾼 뒤 조정하세요.';return;}
  if(!initialized||!lastLiveState?.arm?.connected||!Number.isFinite(lastLiveState.arm.age)||lastLiveState.arm.age>=.7){el('dragStatus').textContent='최신 관절 피드백이 필요합니다.';return;}
  enterLive();scene.updateMatrixWorld(true);
  dragAnchor=robot.worldToLocal(links.grasp_tcp.getWorldPosition(new THREE.Vector3()));dragTarget=dragAnchor.clone();dragDraft=true;
  el('dragEdit').checked=true;drawTarget();
};
el('dragAxis').onchange=drawTarget;
canvas.addEventListener('pointerdown',e=>{
  if(!el('dragEdit').checked||!dragTarget||physicalBusy||physicalAllowed||physicalPending)return;
  const rect=canvas.getBoundingClientRect();targetRay.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),camera);
  const hit=targetRay.intersectObjects(dragHandles,false)[0];if(!hit)return;
  const name=hit.object.userData.axis;el('dragAxis').value=name;
  const axis=new THREE.Vector3(name==='x'?1:0,name==='y'?1:0,name==='z'?1:0);
  const world=dragTarget.clone().add(robot.position),a=world.clone().project(camera),b=world.clone().addScaledVector(axis,.1).project(camera);
  const vx=(b.x-a.x)*rect.width/2,vy=-(b.y-a.y)*rect.height/2,length2=vx*vx+vy*vy;
  if(length2<225){el('dragStatus').textContent='이 축이 정면으로 보여 당기기 어렵습니다. 입체/측면 시점으로 바꾸세요.';return;}
  e.preventDefault();e.stopImmediatePropagation();drag=null;canvas.setPointerCapture(e.pointerId);
  targetDrag={pointerId:e.pointerId,x:e.clientX,y:e.clientY,start:dragTarget.clone(),axis,vx,vy,length2};
},true);
canvas.addEventListener('pointermove',e=>{
  if(!targetDrag||targetDrag.pointerId!==e.pointerId)return;e.preventDefault();e.stopImmediatePropagation();
  if(physicalBusy||physicalAllowed||physicalPending){targetDrag=null;return;}
  const d=targetDrag,meters=((e.clientX-d.x)*d.vx+(e.clientY-d.y)*d.vy)/d.length2*.1;
  const goal=d.start.clone().addScaledVector(d.axis,meters),delta=goal.sub(dragAnchor);
  if(delta.length()>.05)delta.setLength(.05);
  dragTarget=dragAnchor.clone().add(delta);dragDraft=true;drawTarget();
},true);
for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,e=>{if(targetDrag?.pointerId===e.pointerId)targetDrag=null;},true);
el('dragPlan').onclick=async()=>{
  if(!dragTarget||physicalBusy||physicalAllowed||!dragDraft)return;
  el('dragPlan').disabled=true;stopPathPlayback();
  try{
    const r=await fetch('/api/assembly-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target_tcp_m:dragTarget.toArray()}),signal:AbortSignal.timeout(5000)});
    const result=await r.json();if(!r.ok)throw Error(result.error||'목표 검사 실패');
    el('physicalEscape').checked=false;pathJob=result;pathResult=null;dragDraft=false;for(const id of ['pathStep','pathShow','pathPlay'])el(id).disabled=true;if(pathCurve)pathCurve.visible=false;el('dragStatus').textContent='목표 IK·충돌 경로 검사 중 · 실제 팔 구동 없음';loadPath();
  }catch(e){el('dragStatus').textContent=e.message;el('dragPlan').disabled=false;}
};
el('dragStop').onclick=physicalOff;

const escapeConsentState=document.createElement('p');escapeConsentState.id='escapeConsentState';escapeConsentState.setAttribute('role','status');el('physicalEscape').closest('label').after(escapeConsentState);
