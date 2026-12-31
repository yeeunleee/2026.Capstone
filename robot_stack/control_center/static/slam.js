'use strict';
const $=id=>document.getElementById(id), canvas=$('map'), ctx=canvas.getContext('2d');
let state=null,mapImage=null,mapVersion=-1,mapLoading=false,zoom=1,pan={x:0,y:0},drag=null,loggedOut=false;
let actionPending=false,mapListSignature='',sessionKey='';
const backendLabels={rtabmap:'기존 RTAB-Map',cricavpr_efficientloftr_opt_fp16:'CricaVPR + EfficientLoFTR opt FP16'};
try{const saved=localStorage.getItem('localization-backend');if(saved in backendLabels)$('localizationBackend').value=saved;}catch(_){}
$('localizationBackend').onchange=()=>{try{localStorage.setItem('localization-backend',$('localizationBackend').value);}catch(_){} };
const modeLabels={hybrid:'바퀴 + SuperPoint · LightGlue',wheel:'바퀴 오도메트리',visual:'기존 영상 오도메트리'};
function controls(c){
 if(!c)return;
 const busy=c.busy||actionPending,active=!!c.active;
 $('odometryMode').disabled=busy||active;if(active&&c.odometry)$('odometryMode').value=c.odometry;
 $('loopClosureMode').disabled=busy||active;if(active&&c.loop_closure)$('loopClosureMode').value=c.loop_closure;
 $('localizationBackend').disabled=busy||active;
 if(active&&c.localization_backend)$('localizationBackend').value=c.localization_backend;
 $('mapMode').textContent=c.mode==='mapping'?'지도 생성 중':c.mode==='localization'?'위치 추정 중':'대기';
 $('activeMap').textContent=c.active_name||'실행 중인 지도 없음';$('mapMessage').textContent=c.message;
 $('startMap').disabled=busy||active;$('mapName').disabled=busy||active;$('stopMap').disabled=busy||!active;
 $('stopMap').textContent=c.shared_navigation?'■ 공유 위치추정 중단':c.mode==='localization'?'■ 위치 추정 중단':'■ 중단 · 저장';
 const saved=c.maps.filter(m=>m.status==='saved'&&(!m.hidden||$('showHidden').checked)),signature=JSON.stringify(saved.map(m=>[m.id,m.name,m.saved_at,m.hidden]));
 if(signature!==mapListSignature){
  const old=$('savedMaps').value;mapListSignature=signature;$('savedMaps').replaceChildren();
  if(!saved.length){const o=document.createElement('option');o.value='';o.textContent='저장된 지도 없음';$('savedMaps').append(o);}
  for(const m of saved){const o=document.createElement('option');o.value=m.id;o.textContent=`${m.hidden?'[숨김] ':''}${m.name} · ${m.saved_at?.slice(0,16).replace('T',' ')||''}`;$('savedMaps').append(o);}
  if(saved.some(m=>m.id===old))$('savedMaps').value=old;
 }
 if(c.shared_navigation&&saved.some(m=>m.id===c.active?.map_id))$('savedMaps').value=c.active.map_id;
 $('savedMaps').disabled=busy||!saved.length;$('useMap').disabled=busy||active||!$('savedMaps').value||!!saved.find(m=>m.id===$('savedMaps').value)?.hidden;
 appearanceControls(c);
}
function appearanceControls(c){
 const a=c.appearance||{},cur=a.current,status=cur?.status||'idle',busy=actionPending||c.busy;
 const pending=['recording','paused','review'].includes(status),selected=c.maps.find(m=>m.id===$('savedMaps').value);
 const labels={idle:'누적 OFF',recording:'관측 누적 중',paused:'누적 일시정지',review:'저장 여부 검토',saved:'새 버전 저장 완료',discarded:'이번 누적 폐기됨'};
 $('captureMode').textContent=labels[status]||status;
 $('captureRuntime').textContent=a.runtime_map_id?`현재 위치추정 지도: ${c.maps.find(m=>m.id===a.runtime_map_id)?.name||a.runtime_map_id}`:'CricaVPR 위치추정 연결 대기';
 $('captureMessage').textContent=a.message||'수집 기능 확인 중';
 $('captureStats').textContent=cur?`${cur.name} · 검증 관측 ${cur.count}개 · ${(cur.bytes/1e6).toFixed(1)} MB`:'누적은 시작 버튼을 눌렀을 때만 수행합니다.';
 $('captureBegin').disabled=busy||pending||!a.localized||!selected||selected.hidden||selected.id!==a.runtime_map_id;
 $('capturePause').disabled=busy||status!=='recording';$('captureResume').disabled=busy||status!=='paused'||!a.localized;
 $('captureFinish').disabled=busy||!['recording','paused'].includes(status);
 $('captureSave').disabled=busy||status!=='review'||!cur.count;
 $('captureDiscard').disabled=busy||!pending;
 $('captureName').disabled=busy||pending;
 $('hideMap').disabled=busy||!selected||!!selected.hidden;$('restoreMap').disabled=busy||!selected?.hidden;
}
async function appearanceAction(name,payload={}){
 actionPending=true;$('mapActionError').textContent='';controls(state?.control);
 try{
  const r=await fetch('/api/slam/appearance/'+name,{signal:AbortSignal.timeout(15000),method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await r.json();if(!r.ok)throw Error(data.error||'누적 작업 실패');
  if(state)state.control.appearance=data;
  if(['hide','restore','save'].includes(name)){
   const next=await(await get('/api/slam/state')).json();state=next;
  }
 }catch(e){$('mapActionError').textContent=e.message;}
 finally{actionPending=false;controls(state?.control);}
}
$('showHidden').onchange=()=>controls(state?.control);
$('savedMaps').onchange=()=>controls(state?.control);
$('hideMap').onclick=()=>appearanceAction('hide',{map_id:$('savedMaps').value});
$('restoreMap').onclick=()=>appearanceAction('restore',{map_id:$('savedMaps').value});
$('captureBegin').onclick=()=>appearanceAction('begin',{map_id:$('savedMaps').value,name:$('captureName').value});
for(const name of ['pause','resume','finish','save','discard']){
 $('capture'+name[0].toUpperCase()+name.slice(1)).onclick=()=>{
  if(name==='discard'&&!window.confirm('이번에 누적한 관측을 폐기할까요? 기존 지도는 유지됩니다.'))return;
  appearanceAction(name,{session_id:state?.control?.appearance?.current?.id});
 };
}
async function action(name,payload={}){
 actionPending=true;$('mapActionError').textContent='';controls(state?.control);
 try{const r=await fetch('/api/slam/'+name,{signal:AbortSignal.timeout(15000),method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(name==='stop'?payload:{...payload,odometry:$('odometryMode').value,loop_closure:$('loopClosureMode').value,localization_backend:$('localizationBackend').value})});const data=await r.json();if(!r.ok)throw Error(data.error||'지도 작업 실패');if(state)state.control=data;}
 catch(e){$('mapActionError').textContent=e.message;}
 finally{actionPending=false;controls(state?.control);}
}
$('newMap').addEventListener('submit',e=>{e.preventDefault();action('new',{name:$('mapName').value});});
$('stopMap').onclick=()=>action('stop');$('useMap').onclick=()=>action('localize',{map_id:$('savedMaps').value});
const age=v=>v==null?'수신 없음':v<1?'방금':`${v.toFixed(1)}초 전`;
async function get(url){const r=await fetch(url,{cache:'no-store',signal:AbortSignal.timeout(4000)});if(r.status===401){loggedOut=true;$('login').hidden=false;throw Error('로그인이 필요합니다.');}if(!r.ok)throw Error(`수신 대기 (${r.status})`);loggedOut=false;$('login').hidden=true;return r;}
function offline(message){$('connection').textContent='연결 끊김';$('status').className='status offline';$('statusTitle').textContent='현재 상태를 확인할 수 없습니다';$('reason').textContent=message;$('position').textContent='위치 미확인';$('heading').textContent='—';$('poseNote').textContent='서버 연결이 복구되면 현재 위치를 다시 확인합니다.';$('tracking').className='status offline';$('trackingTitle').textContent='위치 추정 상태 수신 끊김';if(state)state.pose_valid=false;draw();}
function draw(){
 const box=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;canvas.width=Math.round(box.width*dpr);canvas.height=Math.round(box.height*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,box.width,box.height);
 const m=state?.map;if(!m||!mapImage)return;
 const scale=Math.min((box.width-32)/m.width,(box.height-32)/m.height)*zoom;
 const left=(box.width-m.width*scale)/2+pan.x,top=(box.height-m.height*scale)/2+pan.y;
 ctx.imageSmoothingEnabled=false;ctx.drawImage(mapImage,left,top,m.width*scale,m.height*scale);
 if(state.pose_valid&&state.pose&&m.frame===state.pose.frame){
  const p=state.pose,o=m.origin,dx=p.x-o.x,dy=p.y-o.y,c=Math.cos(o.yaw),s=Math.sin(o.yaw);
  const x=left+(c*dx+s*dy)/m.resolution*scale,y=top+(m.height-(-s*dx+c*dy)/m.resolution)*scale;
  ctx.save();ctx.translate(x,y);ctx.rotate(-(p.yaw-o.yaw));ctx.fillStyle=state.tracking?.state==='wheel_only'?'#ffc66d':'#54e1ba';ctx.strokeStyle='#09231e';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(14,0);ctx.lineTo(-9,-9);ctx.lineTo(-5,0);ctx.lineTo(-9,9);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();
 }
 for(const o of (state.object_memory?.objects||[])){
  const a=m.origin.yaw||0,dx=o.x-m.origin.x,dy=o.y-m.origin.y;
  const x=left+(Math.cos(a)*dx+Math.sin(a)*dy)/m.resolution*scale;
  const y=top+(m.height-(-Math.sin(a)*dx+Math.cos(a)*dy)/m.resolution)*scale;
  const color=o.state==='historical'?'#aaa':o.confirmed?'#54e1ba':'#ffc66d';
  ctx.save();ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);if(o.confirmed)ctx.fill();ctx.stroke();ctx.font='12px sans-serif';ctx.fillText(`${o.label} ${Math.round(o.existence_probability*100)}%`,x+10,y-8);ctx.restore();
 }
 const barMeters=1,barPx=barMeters/m.resolution*scale;
 if(barPx>20&&barPx<box.width*.5){ctx.strokeStyle='#86a8c8';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(22,box.height-24);ctx.lineTo(22+barPx,box.height-24);ctx.stroke();ctx.fillStyle='#c7ddf2';ctx.font='12px sans-serif';ctx.fillText('1 m',22,box.height-32);}
}
async function updateMap(){
 if(!state?.map||state.map.version===mapVersion||mapLoading)return;
 mapLoading=true;const version=state.map.version,requestSession=sessionKey;
 try{const response=await get('/api/slam/map'),blob=await response.blob(),img=await createImageBitmap(blob);if(requestSession!==sessionKey){img.close();return;}if(mapImage)mapImage.close();mapImage=img;mapVersion=version;draw();}catch(e){$('mapInfo').textContent=e.message;}finally{mapLoading=false;}
}

function tracking(data){
 const t=data.tracking||{},active=!!data.control?.active;
 let title='위치 추정 대기',reason=t.reason||'',cls='waiting';
 if(active&&t.mode==='vpr'){title=(t.backend_label||'VPR')+(data.pose_valid?' · 위치 확인됨':' · 위치 검증 대기');cls=data.pose_valid?'ok':'waiting';}
 else if(active&&t.mode==='hybrid'){
  if(t.state==='visual_corrected'){title='영상 보정 정상 · 바퀴와 함께 추정';cls='ok';reason=`SuperPoint + LightGlue 검증 통과 · 누적 보정 ${t.visual_accepted??0}회`;}
  else if(t.state==='wheel_only'){title='바퀴 추정으로 이어가는 중';reason=t.model_error?'영상 처리 오류 · 바퀴 추정은 유지됩니다.':!t.model_ready?'영상 모델 준비 중 · 바퀴 추정은 유지됩니다.':`영상 보정 대기 · ${t.reason==='영상 보정 정상'?'새 영상 관측을 기다립니다.':t.reason||'새 영상에서 다시 확인합니다.'} 위치 오차가 누적될 수 있습니다.`;}
  else{title='위치 추정 중단 / 수신 대기';cls='offline';reason=t.fault||t.reason||'바퀴 데이터와 추정기 상태를 확인하세요.';}
 }else if(active&&t.mode==='wheel'){title=t.state==='unavailable'?'바퀴 위치 수신 중단':'바퀴 오도메트리로 추정 중';cls=t.state==='unavailable'?'offline':'waiting';}
 else if(active){title=modeLabels[t.mode]||'위치 추정 중';}
 $('tracking').className='status '+cls;$('trackingTitle').textContent=title;$('trackingReason').textContent=reason;
 $('visualAge').textContent=age(t.visual_age_s);$('visualInliers').textContent=t.inliers??'—';$('visualLatency').textContent=t.latency_ms==null?'—':`${t.latency_ms.toFixed(1)} ms`;
}

async function pollState(){
 try{
  const data=await (await get('/api/slam/state')).json();
  const nextSession=data.control?.active?`${data.control.active.map_id}:${data.control.active.pid}:${data.control.active.invocation||''}`:'';
  if(nextSession!==sessionKey){sessionKey=nextSession;mapVersion=-1;if(mapImage)mapImage.close();mapImage=null;}
  state=data;controls(data.control);tracking(data);
  $('objectMemoryNote').textContent=data.object_memory?.note||'저장 지도·VPR 위치 검증 대기';
  const memoryList=$('objectMemoryList');memoryList.replaceChildren();
  for(const o of (data.object_memory?.objects||[])){const row=document.createElement('p');row.textContent=`${o.label} · 존재 추정 ${Math.round(o.existence_probability*100)}% · ${o.x.toFixed(2)}, ${o.y.toFixed(2)} m · ${Math.round(o.age_s)}초 전`;memoryList.append(row);}
  $('connection').textContent='관제 서버 연결됨';$('reason').textContent=data.reason;
  const cameraOK=data.guard?.camera_age_s!=null&&data.guard.camera_age_s<1;
  const allowed=data.guard_fresh&&data.guard?.allowed===true&&cameraOK;
  $('status').className='status '+(!data.control?.active?'waiting':allowed?'ok':data.guard_fresh?'waiting':'offline');
  $('statusTitle').textContent=!data.control?.active?'지도 작업 대기':allowed?'RGB-D 입력 허용':data.guard_fresh?'SLAM 입력 차단 / 대기':'SLAM 상태 수신 대기';
  $('forwarded').textContent=data.guard?.forwarded?.toLocaleString()??'—';$('guardAge').textContent=age(data.guard_age_s);
  $('mapEmpty').hidden=!!data.map;
  $('mapInfo').textContent=data.map?`${data.map.width} × ${data.map.height} · ${(data.map.resolution*100).toFixed(0)} cm/셀`:'수신 대기';
  if(data.pose_valid){$('position').textContent=`${data.pose.x.toFixed(2)} / ${data.pose.y.toFixed(2)} m`;$('heading').textContent=`${(data.pose.yaw*180/Math.PI).toFixed(1)}°`;$('poseNote').textContent=data.control.shared_navigation?'Operator와 동일한 세션에서 검증한 map 좌표 · 위치 갱신 '+age(data.pose.age_s):`${data.tracking?.state==='wheel_only'?'바퀴로 이어가는 추정 위치 · ':''}map 좌표계 · 위치 갱신 ${age(data.pose.age_s)} · 지도 갱신 ${age(data.map?.age_s)}`;}
  else{$('position').textContent='위치 미확인';$('heading').textContent='—';$('poseNote').textContent=data.control?.mode==='localization'&&!data.localization_confirmed?'저장 지도에서 현재 장소를 찾는 중입니다. 재인식 확인 전에는 위치를 표시하지 않습니다.':data.map?'지도는 유지됩니다. 입력·TF가 유효해질 때까지 현재 위치 표시는 숨깁니다.':'실제 환경 지도가 아직 없습니다. 테스트 지도나 임의 위치를 표시하지 않습니다.';}
  draw();void updateMap();
 }catch(e){offline(e.message);}finally{setTimeout(pollState,1000);}
}
async function pollFrames(){
 try{
  if(loggedOut)return;
  const [frameResponse,statusResponse]=await Promise.all([get('/api/frames'),get('/api/state')]);
  const frames=await frameResponse.json(),status=await statusResponse.json();
  for(const key of ['color','depth']){
   const image=$(key),wrap=image.parentElement,fresh=status.age?.[key]!=null&&status.age[key]<2;
   if(frames.images?.[key]){image.src='data:image/jpeg;base64,'+frames.images[key];wrap.classList.add('hasFrame');}
   wrap.classList.toggle('stale',!fresh);wrap.querySelector('.imageEmpty').textContent=fresh?'':`영상 수신 지연 · 마지막 프레임`;
   $(key+'Age').textContent=age(status.age?.[key]);
  }
 }catch(e){for(const key of ['color','depth']){$(key+'Age').textContent='수신 대기';$(key).parentElement.classList.add('stale');$(key).parentElement.querySelector('.imageEmpty').textContent='영상 연결 대기';}}
 finally{setTimeout(pollFrames,350);}
}
$('login').addEventListener('submit',async event=>{event.preventDefault();try{const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({code:$('code').value})});if(!r.ok)throw Error('접속 코드를 확인해 주세요.');$('code').value='';$('login').hidden=true;loggedOut=false;$('loginError').textContent='';}catch(e){$('loginError').textContent=e.message;}});
$('fit').onclick=()=>{zoom=1;pan={x:0,y:0};draw();};
canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.25,Math.min(20,zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});
canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);});
canvas.addEventListener('pointermove',e=>{if(!drag)return;pan.x+=e.clientX-drag.x;pan.y+=e.clientY-drag.y;drag={x:e.clientX,y:e.clientY};draw();});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
new ResizeObserver(draw).observe(canvas.parentElement);pollState();pollFrames();
