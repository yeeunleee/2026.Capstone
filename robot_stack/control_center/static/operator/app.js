'use strict';
const $=id=>document.getElementById(id);
let selectedLocalization='rtabmap';try{selectedLocalization=localStorage.getItem('localization-backend')||'rtabmap';}catch(_){}
if(!['rtabmap','cricavpr_efficientloftr_opt_fp16'].includes(selectedLocalization))selectedLocalization='rtabmap';
$('localization-backend').value=selectedLocalization;
$('localization-backend').onchange=()=>{selectedLocalization=$('localization-backend').value;try{localStorage.setItem('localization-backend',selectedLocalization);}catch(_){} };
let pipelineRequestPending=false,requestedPipeline=null;
let focusedMemory=null;
let state=null,nav=null,connected=false,manual=false,key='',sequence=0,drivePending=0;
const manualInputs=new Map();
let resetPending=false,lastDriveAck=0,driveWindow=0;
const speedInputs=[['linear-speed','linear-speed-value',.01,.50,.10,'m/s'],['angular-speed','angular-speed-value',.02,.60,.20,'rad/s']];
function paintSpeeds(){
  for(const [id,out] of speedInputs){const input=$(id);$(out).textContent=Number(input.value).toFixed(2)+' '+(id==='linear-speed'?'m/s':'rad/s');input.style.setProperty('--fill',((input.value-input.min)/(input.max-input.min)*100)+'%');}
  $('reverse-speed').textContent='후진 최대 '+(Number($('linear-speed').value)*.5).toFixed(2)+' m/s';
}
for(const [id,out,min,max,value] of speedInputs){
  try{const saved=Number(localStorage.getItem('operator-'+id));$(id).value=Number.isFinite(saved)&&saved>=min&&saved<=max?saved:value;}catch(_){$(id).value=value;}
  $(id).addEventListener('input',()=>{paintSpeeds();try{localStorage.setItem('operator-'+id,$(id).value);}catch(_){} });
}
paintSpeeds();
let controlEpoch=0,manualStarting=false,focusObject=null,frameMeta=null;
let detectionWasOn=false,detectionViewPending=false,detectionImageKey='',detectionViewEpoch=0;
let mode='map',goal=null,mapImage=new Image(),mapVersion='',viewTransform=null,lastImage=0,framePending=false;
const labels={bottle:'병',can:'캔',cup:'컵','plastic bag':'비닐봉지',paper:'종이','cardboard box':'상자',wallet:'지갑','cell phone':'휴대전화',keys:'열쇠','sunscreen stick':'선스틱','cosmetic container':'화장품 용기'};
function notice(message){$('notice').textContent=message;$('notice').hidden=!message;}
async function api(path,data){
  const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),8000);
  try{
    const r=await fetch(path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'Content-Type':'application/json'},body:data===undefined?undefined:JSON.stringify(data),signal:controller.signal,cache:'no-store'});
    const result=await r.json();
    if(r.status===401){connected=false;dropManual();if(!$('login').open)$('login').showModal();throw new Error('접속 코드로 연결해 주세요.');}
    if(!r.ok)throw new Error(result.error||'요청 실패');return result;
  }catch(e){if(e.name==='AbortError'||e.name==='TimeoutError')throw new Error('서버 응답이 지연되고 있습니다. 연결 상태를 확인한 뒤 다시 시도하세요.');if(e instanceof TypeError)throw new Error('서버 연결이 끊겼습니다. 네트워크 확인 후 자동으로 다시 연결합니다.');throw e;}finally{clearTimeout(timer);}
}
const post=(name,data={})=>api('/api/operator/'+name,data);
function checked(id,value){$(id).setAttribute('aria-checked',String(!!value));}
function paintKeys(){document.querySelectorAll('[data-key]').forEach(b=>b.classList.toggle('pressed',key.includes(b.dataset.key)));}
function clearManualInputs(){manualInputs.clear();key='';paintKeys();}
function dropManual(){driveWindow=0;controlEpoch++;manualStarting=false;manual=false;clearManualInputs();checked('manual-toggle',false);}
function release(){const owned=manual||manualStarting;dropManual();if(!owned)return;fetch('/api/operator/release',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{});}
async function sendDrive(force=false){
  if(!manual||!connected||(!force&&drivePending>=8))return;
  drivePending++;const sentSequence=++sequence,epoch=controlEpoch;
  try{const response=await post('drive',{key,sequence:sentSequence,valid_until:driveWindow,linear_speed:Number($('linear-speed').value),angular_speed:Number($('angular-speed').value)});if(epoch===controlEpoch){lastDriveAck=performance.now();driveWindow=Math.max(driveWindow,response.drive_valid_until||0);}}catch(e){if(epoch===controlEpoch&&sentSequence===sequence){release();notice(e.message);}}
  finally{drivePending=Math.max(0,drivePending-1);}
}
function setManualInput(source,direction,pressed){
  if(!manual||!connected)return;
  if(pressed)manualInputs.set(source,direction);else manualInputs.delete(source);
  const held=new Set(manualInputs.values()),next=[...'wasd'].filter(k=>held.has(k)).join('');
  if(next===key)return;
  key=next;paintKeys();sendDrive(true);
}
async function action(fn){try{notice('');await fn();await poll();}catch(e){notice(e.message);}}
$('login-form').onsubmit=async e=>{e.preventDefault();try{await api('/api/login',{code:$('code').value});$('code').value='';$('login').close();$('login-error').textContent='';notice('');poll();}catch(e){$('login-error').textContent=e.message;}};
$('login').addEventListener('cancel',e=>e.preventDefault());
$('detection-target-apply').onclick=()=>action(async()=>{await post('detection-targets',{text:$('detection-target-text').value});});
$('detect-toggle').onclick=()=>action(async()=>{const enabled=$('detect-toggle').getAttribute('aria-checked')!=='true';await post('detect',{enabled});if(enabled)view('detect');});
$('manual-toggle').onclick=()=>action(async()=>{
  if(manual||manualStarting){release();return;}
  const epoch=++controlEpoch;manualStarting=true;$('manual-toggle').disabled=true;
  try{const acquired=await post('manual');if(epoch!==controlEpoch){await post('release');return;}
    controlEpoch++;manualStarting=false;manual=true;sequence=0;clearManualInputs();driveWindow=acquired.drive_valid_until||0;await sendDrive(true);
  }catch(e){manualStarting=false;throw e;}
});
$('default').onclick=()=>action(async()=>{view('arm');release();await post('default',{pose:'base'});});
$('default-up').onclick=()=>action(async()=>{view('arm');release();await post('default',{pose:'camera_up'});});
const gripperForce=()=>Number($('gripper-force').value);
const gripper=(command,extra={})=>action(async()=>{await post('gripper',{command,force_n:gripperForce(),...extra});});
$('gripper-open').onclick=()=>gripper('open');
$('gripper-close').onclick=()=>gripper('close');
$('gripper-release').onclick=()=>gripper('release');
$('gripper-go').onclick=()=>gripper('width',{width_mm:Number($('gripper-width').value)});
$('gripper-width').oninput=()=>{$('gripper-width-value').textContent=$('gripper-width').value+' mm';};
$('gripper-force').oninput=()=>{$('gripper-force-value').textContent=gripperForce().toFixed(1)+' N';};
const graspOpts=()=>({stop_after:$('grasp-stop-after').value,override:$('grasp-override').checked});
$('grasp-plan').onclick=()=>action(async()=>{await post('grasp',{mode:'plan',...graspOpts()});});
$('grasp-exec').onclick=()=>{const o=graspOpts();const msg='팔이 실제로 움직여 물체를 잡습니다'+(o.override?' (검사 무시: 보정 미검증 상태로 실행)':'')+'. 주변을 비웠나요?';if(!confirm(msg))return;action(async()=>{await post('grasp',{mode:'execute',confirmed:true,...o});});};
$('grasp-stop').onclick=()=>action(()=>post('grasp-stop'));
$('grasp-override').onchange=()=>{if($('grasp-override').checked&&!confirm('검사를 무시하면 hand-eye·영점 오차로 빗나가거나 부딪힐 수 있습니다. 켤까요?'))$('grasp-override').checked=false;};
$('mission-grasp').onchange=()=>{const mode=$('mission-grasp').value;if(mode==='execute'&&!confirm('미션에서 물체 앞에 설 때마다 실제로 파지를 시도합니다. 켤까요?')){$('mission-grasp').value=state?.grasp?.mission?.mode||'plan';return;}action(async()=>{await post('mission-grasp',{mode,override:$('grasp-override').checked,confirmed:mode==='execute'});});};
let graspImagesRun=null;
function renderGrasp(s){
  const g=s.grasp||{},j=g.job||{},busy=!!j.busy;
  const blocked=!g.available||s.stopped||!s.connections?.selected?.piper||!s.connections?.selected?.camera||s.task.busy||busy||s.mission?.active;
  $('grasp-plan').disabled=$('grasp-exec').disabled=blocked;$('grasp-stop').disabled=!busy;
  if(document.activeElement!==$('mission-grasp'))$('mission-grasp').value=g.mission?.mode||'plan';
  $('grasp-badge').textContent=!g.available?'사용 불가':busy?({preflight:'준비',snapshot:'촬영',pipeline:'계산 중','execution-check':'검사',execute:'실행 중'}[j.stage]||'진행 중'):j.status==='completed'?'파지 완료':j.status==='preview'?'계획 완료':j.status==='failed'?'실패':'대기';
  $('grasp-badge').className='badge '+(busy||j.status==='completed'||j.status==='preview'?'good':j.status==='failed'?'bad':'');
  const where=!s.connections?.selected?.camera?'카메라 연결 버튼을 먼저 누르세요.':!s.connections?.selected?.piper?'PiPER 연결 버튼을 먼저 누르세요.':'';
  $('grasp-status').textContent=j.run?`${j.mode==='execute'?'실행':'계획'}${j.override?' · 검사 무시':''} · ${j.message||''}`:(where||'카메라 앞에 물체를 두고 계획부터 확인하세요.');
  if(j.run&&!busy&&graspImagesRun!==j.run+':'+(j.images||[]).join()){graspImagesRun=j.run+':'+(j.images||[]).join();$('grasp-images').replaceChildren(...(j.images||[]).filter(n=>n!=='input').map(n=>{const a=document.createElement('a');a.href=`/api/operator/grasp/image/${j.run}/${n}`;a.target='_blank';const img=document.createElement('img');img.src=a.href;img.alt=n;a.append(img);return a;}));}
}
let sortSam3Run=null,sortSam3PreviewKey=null,sortSam3ImageKey=null,sortSam3Selection=null;

function collectionSort(s){
  const sort=s?.sort,mission=s?.mission;
  if(sort?.run&&mission?.sort_run===sort.run)return sort;
  if(mission?.object_source==='depth'&&mission.active)return null;
  return sort;
}

function renderSortSam3Decisions(frame, busy){
  const panel=$('sort-sam3-decisions');
  const rows=frame?.decisions||[];
  const message=busy?'분류 결과를 기다리는 중입니다.':frame?'저장된 분류 결과가 없습니다.':'분류 결과 대기';
  const key=JSON.stringify(rows.length?rows:message);
  if(panel.dataset.content===key)return;
  panel.dataset.content=key;
  const status=$('sort-sam3-decisions-status'),list=$('sort-sam3-decisions-list');
  status.hidden=rows.length>0;
  list.hidden=rows.length===0;
  status.textContent=message;
  const labels={trash:'쓰레기',lost_property:'분실물',unknown:'분류 보류'};
  list.replaceChildren(...rows.map(row=>{
    const item=document.createElement('li');
    const title=document.createElement('strong');
    const reason=document.createElement('p');
    title.textContent=`#${row.rank} · ${labels[row.category]||labels.unknown}`;
    reason.textContent=row.reason;
    item.append(title,reason);
    return item;
  }));
}

function renderSortSam3(sort){
  const preview=sort?.sam3,frames=preview?.frames||[];
  const result=$('sort-sam3-result'),status=$('sort-sam3-status'),count=$('sort-sam3-count');
  result.hidden=count.hidden=frames.length===0;
  status.hidden=frames.length>0;
  if(!frames.length){
    status.textContent=sort?.busy?'SAM3 관측 결과를 기다리는 중입니다.':'파지용 카메라 관측 후 SAM3 마스크가 표시됩니다.';
    renderSortSam3Decisions(null,sort?.busy);
    sortSam3Run=sortSam3PreviewKey=sortSam3ImageKey=sortSam3Selection=null;
    return;
  }
  if(preview.run!==sortSam3Run){
    sortSam3Run=preview.run;
    sortSam3Selection=null;
  }
  const select=$('sort-sam3-round');
  const previewKey=JSON.stringify([preview.run,frames.map(frame=>[frame.observation,frame.accepted_count])]);
  if(previewKey!==sortSam3PreviewKey){
    sortSam3PreviewKey=previewKey;
    select.replaceChildren(...frames.map(frame=>{
      const number=Number(frame.observation.slice(6))+1;
      return new Option(number+'번째 관측 · 파지 후보 '+frame.accepted_count+'개',frame.observation);
    }));
    $('sort-sam3-round-label').hidden=frames.length===1;
  }
  const frame=frames.find(row=>row.observation===sortSam3Selection)
    || frames.findLast(row=>row.accepted_count>0) || frames.at(-1);
  select.value=frame.observation;
  count.textContent='파지 후보 '+frame.accepted_count+'개';
  renderSortSam3Decisions(frame,sort.busy);
  const imageKey=preview.run+'/'+frame.observation;
  if(imageKey===sortSam3ImageKey)return;
  sortSam3ImageKey=imageKey;
  for(const kind of ['accepted','raw']){
    const url='/api/operator/sort/sam3/'+imageKey+'/'+kind;
    $('sort-sam3-'+kind+'-link').href=url;
    $('sort-sam3-'+kind).src=url;
  }
}
$('sort-sam3-round').onchange=event=>{
  sortSam3Selection=event.target.value;
  renderSortSam3(collectionSort(state));
};

function renderGripper(s){
  const g=s.gripper||{},c=g.control||{},f=g.feedback||null,fresh=f&&g.feedback_age!=null&&g.feedback_age<1;
  const width=fresh&&f.unit==='m'?f.value*1000:null,busy=!!c.busy;
  const blocked=!g.available||s.stopped||!s.connections?.selected?.piper||!fresh||s.task.busy||s.grasp_busy||busy;
  ['gripper-open','gripper-close','gripper-release','gripper-go'].forEach(id=>$(id).disabled=blocked);
  $('gripper-badge').textContent=!g.available?'사용 불가':busy?'움직이는 중':!fresh?'피드백 없음':f.driver_enabled?'힘 유지 중':'힘 풀림';
  $('gripper-badge').className='badge '+(!g.available||!fresh?'bad':f.driver_enabled||busy?'good':'');
  $('gripper-bar').style.width=width==null?'0%':Math.max(0,Math.min(100,width/70*100))+'%';
  $('gripper-reading').textContent=width==null?'그리퍼 피드백을 기다리는 중 · PiPER 연결을 켜세요.':`폭 ${width.toFixed(1)} mm / 최대 70 mm`+(f.fault_bits?' · 오류 비트 '+f.fault_bits:'');
  $('gripper-status').textContent=!g.available?'그리퍼 제어 기능을 불러오지 못했습니다.':s.stopped?'전체 정지 잠금 중에는 그리퍼를 움직이지 않습니다.':!s.connections?.selected?.piper?'PiPER 연결 버튼을 먼저 누르세요.':(c.message&&c.message!=='대기'?c.message:'');
}
$('default-capture').onclick=()=>{const q=state?.arm_joints_deg;if(!confirm('지금 팔 관절값을 기본 자세로 저장합니다 (팔은 움직이지 않음).'+(state?.default_profile?.active==='camera_up'?'\n카메라 +10° 설정이 켜져 있어, 이 자세가 그대로 기본이 되고 "저장된 자세"는 J5 +10°로 기록됩니다.':'')))return;action(async()=>{const r=await post('default-capture');notice('기본 자세 저장: '+r.joints_deg.map(v=>v.toFixed(1)).join(', '));});};
$('camera-up-toggle').onclick=()=>action(async()=>{await post('default-profile',{camera_up:$('camera-up-toggle').getAttribute('aria-checked')!=='true'});});
$('stop').onclick=()=>{release();$('stop-banner').hidden=false;$('stop-feedback').textContent='차체 정지와 팔 작업 취소를 요청하고 있습니다.';action(()=>post('stop'));};
$('reset').onclick=async()=>{if(resetPending)return;resetPending=true;$('reset').disabled=true;$('reset').textContent='해제 확인 중…';try{await action(()=>post('reset'));}finally{resetPending=false;$('reset').textContent='정지 잠금 해제';poll();}};
document.querySelectorAll('[data-key]').forEach(button=>{
  button.addEventListener('pointerdown',e=>{e.preventDefault();if(!manual||!connected||e.button!==0)return;button.setPointerCapture(e.pointerId);setManualInput('pointer:'+e.pointerId,button.dataset.key,true);});
  for(const name of ['pointerup','pointercancel','lostpointercapture'])button.addEventListener(name,e=>setManualInput('pointer:'+e.pointerId,button.dataset.key,false));
});
const driveKey=e=>({KeyW:'w',KeyA:'a',KeyS:'s',KeyD:'d'})[e.code]||'';
document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName)||$('login').open)return;
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)$('stop').click();return;}
  if(e.ctrlKey||e.metaKey||e.altKey)return;
  const k=driveKey(e);if(k){e.preventDefault();if(!manual){notice('수동 조종을 켠 뒤 WASD 키를 눌러 주세요. 한글 입력 상태에서도 사용할 수 있습니다.');return;}if(!e.repeat)setManualInput('keyboard:'+e.code,k,true);}
});
document.addEventListener('keyup',e=>{const k=driveKey(e);if(k){e.preventDefault();setManualInput('keyboard:'+e.code,k,false);}});
document.addEventListener('focusin',()=>{if(manual&&['INPUT','SELECT','TEXTAREA'].includes(document.activeElement?.tagName)){clearManualInputs();sendDrive(true);}});
window.addEventListener('blur',release);window.addEventListener('pagehide',release);
document.addEventListener('visibilitychange',()=>{if(document.hidden)release();});
setInterval(()=>sendDrive(),100);
function navigationError(e){
  if(e.root_cause)return e.root_cause;
  const messages={102:'차체·카메라 좌표 변환(TF)을 확인할 수 없어 경로 추종이 중단됐습니다.',
    105:'일정 시간 동안 필요한 이동 거리를 진행하지 못했습니다. 가까운 장애물과 출발 방향의 회전 공간을 확인하세요.',
    106:'현재 장애물 지도에서 충돌 없이 실행할 제어 명령을 찾지 못했습니다.'};
  return e.error_source==='code'&&messages[e.error_code]?messages[e.error_code]:(e.error||'');
}
function navigationOutcome(s,n){
  const m=s.mission||{},e=n.execution?.state==='idle'?(n.last_execution||n.execution||{}):(n.execution||{});
  if(m.active||['requesting','running','canceling'].includes(e.state))return null;
  if(m.phase==='blocked'||m.phase==='stop_unconfirmed')return {title:'이동 중단',message:(!m.message||m.message==='주행이 중단됐습니다.'||m.message.startsWith('Nav2 오류 코드 ')?(navigationError(e)||n.diagnostics?.last_stop_reason):m.message)||'Nav2의 상세 종료 사유가 없습니다. 최근 실행 로그를 확인하세요.'};
  if(['failed','canceled'].includes(e.state))return {title:e.state==='failed'?'이동 실패':'이동 취소·중단',message:navigationError(e)||n.diagnostics?.last_stop_reason||'Nav2가 상세 사유 없이 이동 종료를 반환했습니다. 아래 실행 로그를 확인하세요.'};
  return null;
}
let dismissedNavigationOutcome='';
try{dismissedNavigationOutcome=sessionStorage.getItem('dismissed-navigation-outcome')||'';}catch(_){}
function navigationOutcomeKey(s,n){
  const e=n.execution?.state==='idle'?(n.last_execution||n.execution||{}):(n.execution||{});
  return JSON.stringify([e.started_at,e.completed_at,e.state,e.goal,e.error,s.mission?.phase,s.mission?.message]);
}
$('close-navigation-result').onclick=()=>{
  dismissedNavigationOutcome=navigationOutcomeKey(state||{},nav||{});
  try{sessionStorage.setItem('dismissed-navigation-outcome',dismissedNavigationOutcome);}catch(_){}
  $('navigation-result').hidden=true;
  if(mode==='map')drawMap();
};
function renderNavigationOutcome(s,n){
  const result=navigationOutcomeKey(s,n)===dismissedNavigationOutcome?null:navigationOutcome(s,n);
  $('navigation-result').hidden=!result;
  if(result){$('navigation-result-title').textContent=result.title;$('navigation-result-message').textContent=result.message+' 자동으로 다시 출발하지 않습니다.';}
  const e=n.execution?.state==='idle'?n.last_execution:n.execution;
  $('navigation-result-log').textContent=(e?.recent_log||n.diagnostics?.evidence||'기록된 상세 실행 로그가 없습니다.')+(e?.incident?'\n\n충돌 당시 기록: '+location.origin+e.incident.url:'');
  const evidence=$('collision-evidence-link');evidence.hidden=!e?.incident;evidence.href=e?.incident?.url||'#';
  const overlay=e?.collision_overlay;
  $('collision-overlay-note').textContent=overlay?'지도: 빨간 격자는 충돌 판정 셀, 주황 외곽은 예측 차체입니다. '+new Date(overlay.stamp*1000).toLocaleTimeString()+' 당시 기록입니다.':e?.collision_overlay_unavailable||((e?.root_cause||e?.error||'').includes('충돌')?'이전 실행은 정확한 충돌 위치 기록이 없습니다. 다음 실행부터 표시됩니다.':'');

}
function renderLocalization(n){
  let panel=$('nav-recovery-panel');
  if(!panel){panel=document.createElement('div');panel.id='nav-recovery-panel';panel.className='safety-panel';$('localization-panel').parentNode.insertBefore(panel,$('localization-panel'));}
  const recovery=n.recovery||{},titles={idle:'자동 복구 감시 중',waiting:'자동 복구 준비 대기',resetting:'Nav2 초기화 중',starting:'Nav2 재활성화 중',verifying:'서버 활성화 확인 중',ready:'Nav2 복구 완료',failed:'자동 복구 중단'};
  panel.replaceChildren();
  const title=document.createElement('strong');title.textContent=(titles[recovery.phase]||'복구 상태 수신 대기')+` · ${recovery.attempts||0}/3회`;panel.appendChild(title);
  if(recovery.phase==='waiting'||recovery.failure){const reason=document.createElement('p');reason.textContent=[recovery.phase==='waiting'?recovery.wait_reason:'',recovery.failure].filter(Boolean).join(' · ');panel.appendChild(reason);}
  const details=document.createElement('details'),summary=document.createElement('summary'),log=document.createElement('pre');summary.textContent='복구 기록 · 실패 이유';log.textContent=(recovery.events||[]).map(e=>new Date(e.time*1000).toLocaleTimeString('ko-KR')+' '+e.message).join('\n')||'기록 없음 · 초기 지도 TF 활성화 시간 초과에만 자동 복구합니다. 작업 없음·위치 준비·차체 정지를 확인한 뒤 최대 3회 시도합니다.';details.append(summary,log);panel.appendChild(details);

  const d=n.diagnostics||{};
  $('localization-status').textContent=n.localized?'현재 위치 확인됨':'현재 위치 미확정 · '+(d.reason||n.reason||'상태 수신 대기');
  $('localization-status').className=n.localized?'localization-good':'localization-wait';
  $('localization-detail').textContent=n.localized?'지도에서 검증된 위치와 방향을 표시합니다.':(d.detail||'입력 상태를 확인하고 있습니다.');
  $('localization-next').textContent=n.localized?'':(d.next_action||'');
  $('localization-log').textContent=d.evidence?.trim()&&d.evidence.trim()!=='-- No entries --'?d.evidence:'현재 세션에 기록된 상세 진단 로그가 없습니다.';
  $('localization-panel').hidden=!['active','activating'].includes(n.control?.state);

}
function sameNavigationGoal(a,b){return !!a&&!!b&&Math.abs(a.x-b.x)<.0001&&Math.abs(a.y-b.y)<.0001&&Math.abs(a.yaw-b.yaw)<.0001;}
function navigationButtonReasons(s,n,hasGoal,isManual,selectedGoal=null){
  const common=[];
  if(s.stopped)common.push('전체 정지 잠금이 켜져 있습니다.');
  if(s.mission?.active)common.push('현재 미션이 진행 중입니다.');
  if(isManual)common.push('수동 조종을 끈 뒤 사용할 수 있습니다.');
  if(s.task?.busy)common.push('팔 작업이 진행 중입니다.');
  if(!hasGoal)common.push('지도에서 목표점을 먼저 선택하세요.');
  if(!n.ready)common.push(n.diagnostics?.reason||n.reason||'주행 연결·위치·센서 준비를 기다리고 있습니다.');
  if(n.preview?.state==='planning')common.push('실행 가능한 경로를 계산하고 있습니다.');
  const navigate=[...common];
  if(n.preview?.state==='failed'&&sameNavigationGoal(n.preview.goal,selectedGoal))navigate.push(n.preview.error||'선택한 목표로 실행 가능한 경로가 없습니다. 경로를 다시 계산하세요.');
  if(!n.drive_ready)navigate.push(translate(n.drive?.reason)||'차체 제어 연결을 기다리고 있습니다.');
  return {plan:common,navigate};
}
function setNavigationHint(name,message){
  const hint=$(name+'-hint'),button=$(name);
  hint.removeAttribute('title');button.removeAttribute('title');
  hint.dataset.reason=message;hint.tabIndex=message?0:-1;
  hint.setAttribute('aria-label',message||button.textContent);
  let box=$(name+'-disabled-reason');
  if(!box){box=document.createElement('span');box.id=name+'-disabled-reason';box.className='nav-disabled-tooltip';box.setAttribute('role','tooltip');hint.appendChild(box);}
  if(box.textContent!==message)box.textContent=message;
  box.hidden=!message;button.setAttribute('aria-describedby',box.id);
}
function updateNavigationButtons(){
  const reasons=navigationButtonReasons(state||{},nav||{},!!goal,manual,goal);
  for(const name of ['plan','navigate']){
    const message=reasons[name].join('\n');
    $(name).disabled=!!message;
    setNavigationHint(name,message);
  }
}
function render(s,n,pollEpoch=controlEpoch){
  renderMemory(s.memory);renderGpuCap(s.gpu_cap);renderDevices(s.connections,s);state=s;nav=n;connected=true;$('connection').textContent='서버 연결됨';$('connection').className='badge good';
  const freshControl=pollEpoch===controlEpoch;
  if(freshControl&&!manualStarting&&manual&&!s.manual_owned)dropManual();
  const active=freshControl?!!s.manual_owned:manual;
  $('manual-toggle').disabled=manualStarting||s.stopped||s.mission?.active||s.manual_other||s.task.busy||(!active&&!s.manual_ready);
  checked('manual-toggle',manual&&active);
  renderSafety(s.safety,s.manual_sensor_checks===false);
  const transport=s.manual_transport||{},standalone=['active','activating'].includes(transport.state),navRunning=['active','activating'].includes(n.control?.state);
  $('manual-connection').textContent=standalone?'수동 조종 연결 끄기':'수동 조종 연결';
  $('manual-connection').disabled=!!transport.busy||transport.state==='unknown'||transport.state==='deactivating'||(!standalone&&s.stopped)||navRunning||manual||!!s.mission?.active||s.task.busy||s.grasp_busy||!s.connections?.selected?.scout;
  $('manual-connection-status').textContent=navRunning?'Nav2의 차체 연결을 공유 중 · 주행 연결을 끄면 수동 전용 연결을 사용할 수 있습니다.':transport.error?transport.error:standalone?(s.manual_ready?'수동 전용 연결됨 · 지도·위치추정 없이 조종 가능':transport.message||'CAN 연결 확인 중'):'지도 생성 시 이 연결을 켠 뒤 조종 스위치를 켜세요. 지도·Nav2는 필요하지 않습니다.';
  $('manual-status').textContent=s.stopped?'전체 정지 잠금을 해제한 뒤 조종할 수 있습니다.':s.mission?.active?'현재 미션을 종료하면 수동 조종할 수 있습니다.':manual?'직접 확인 조종 중 · WASD 키 또는 아래 버튼을 누르세요.':s.manual_other?'다른 화면에서 조종하고 있습니다.':s.manual_ready?'조종을 켜고 WASD로 움직일 수 있습니다.':translate(s.manual_reason);
  document.querySelectorAll('[data-key]').forEach(b=>b.disabled=!manual||!active||s.stopped);
  $('stop-banner').hidden=!s.stopped;
  $('stop-feedback').textContent=`차체: ${s.base_stopped?'정지 확인':'정지 미확인'} · 팔: ${s.arm_stopped?'정지 확인':'정지 미확인'}`;
  $('reset').disabled=resetPending||s.reset_pending||!s.base_stopped||!s.arm_stopped||s.task.busy;
  $('default').disabled=$('default-up').disabled=s.stopped||s.task.busy||!s.arm_connected||s.grasp_busy;
  {const dp=s.default_profile||{},up=dp.active==='camera_up',tag=' <small class="default-tag">기본</small>';
   checked('camera-up-toggle',up);$('camera-up-toggle').disabled=s.task.busy||!dp.active;
   $('camera-up-status').textContent=!dp.active?('기본 자세 설정 오류: '+(dp.error||'확인 필요')):up?'ON · 카메라 +10° 자세가 기본 (파이프라인 포함)':'OFF · 저장된 자세가 기본';
   $('default').innerHTML=s.task.busy?'복귀 준비·진행 중…':'<span>↺</span> 저장된 자세로 복귀'+(up?'':tag);
   $('default-up').innerHTML=s.task.busy?'복귀 준비·진행 중…':'<span>↺</span> 카메라 10° 올려서 복귀'+(up?tag:'');}
  document.dispatchEvent(new CustomEvent('operator-state',{detail:s}));
  $('arm-badge').textContent=s.arm_connected?'연결됨':'연결 대기';$('arm-badge').className='badge '+(s.arm_connected?'good':'bad');
  $('arm-status').textContent=s.task.busy||s.task.success!==undefined?s.task.message:'팔 주변과 그리퍼의 이동 공간을 확인한 뒤 눌러 주세요.';
  renderGripper(s);
  renderGrasp(s);
  renderSortSam3(collectionSort(s));
  $('collection-view-phase').textContent=s.mission?.object_source==='depth'&&s.mission.phase!=='idle'
    ?phases[s.mission.phase]||s.mission.message:'미션 대기';
  const collectionDetail=$('collection-view-detail');
  collectionDetail.textContent=s.mission?.object_source==='depth'&&s.mission.phase!=='idle'?s.mission.message||'':'';
  collectionDetail.hidden=!collectionDetail.textContent;
  $('stationary-depth').hidden=s.mission?.object_source!=='depth'||s.mission.active;
  $('drive-depth-status').hidden=!$('stationary-depth').hidden;
  $('arm-progress').hidden=!s.task.busy;$('arm-progress').value=Math.max(0,Math.min(1,s.task.progress||0));
  const detecting=s.detect_enabled===null?(s.detect_fresh||s.detection_visual_fresh):s.detect_enabled;
  if(detecting&&!detectionWasOn)view('detect');
  detectionWasOn=!!detecting;
  checked('detect-toggle',detecting);$('detect-toggle').disabled=(!s.detect_available&&!s.detection_targets?.manageable)||s.mission?.active||s.detection_targets?.busy;
  renderDetectionTargets(s);
  $('detect-status').textContent=s.detection_targets?.busy?s.detection_targets.message:!s.detect_available?'탐지 꺼짐 · 스위치를 켜면 모델을 시작합니다.':!detecting?'탐지 일시정지':s.detect_fresh?'RGB-D에서 물체 위치를 확인하고 있습니다.':'탐지 입력 대기 · 최신 결과 없음';
  $('object-count').textContent=s.detect_fresh?s.objects.length:'—';$('objects').replaceChildren();
  if(!s.objects.length){const p=document.createElement('p');p.className='empty';p.textContent=detecting?'현재 확인된 물체가 없습니다.':'탐지를 켜면 확인된 물체가 여기에 표시됩니다.';$('objects').append(p);}
  s.objects.forEach((o,i)=>{const item=document.createElement('button');item.type='button';item.className='object'+(focusedUid()===o.uid?' selected':'');item.textContent=`${i+1} · ${labels[o.label]||o.label}`;item.onclick=()=>{focusObject=o.uid;renderTarget();drawOverlays();if(mode==='map')drawMap();};const small=document.createElement('small');small.textContent=`${o.distance.toFixed(2)} m · ${Math.round(o.score*100)}%`;item.append(small);$('objects').append(item);});
  $('flow-detect').textContent=detecting?(s.detect_fresh?'탐지 중':'입력 대기'):'일시정지';
  $('flow-nav').textContent=n.drive?.phase==='waiting_input'?'센서 회복 대기':n.drive?.phase==='planning'?'경로 계산 중':n.drive?.active_goal?'추종 중':n.drive_ready?'이동 준비됨':'준비 대기';
  const maps=n.control?.maps||[],signature=JSON.stringify(maps);
  if($('map-select').dataset.maps!==signature){const selected=$('map-select').value;$('map-select').replaceChildren();maps.forEach(m=>{const option=document.createElement('option');option.value=m.id;option.textContent=m.name||m.id;$('map-select').append(option);});if(!maps.length){const option=document.createElement('option');option.textContent='저장된 지도 없음';option.value='';$('map-select').append(option);}else if(maps.some(m=>m.id===selected))$('map-select').value=selected;$('map-select').dataset.maps=signature;}
  const running=['active','activating'].includes(n.control?.state);
  $('pipeline-toggle').textContent=running?'주행 연결 끄기':'주행 연결';$('pipeline-toggle').disabled=(standalone&&!navRunning)||!!transport.busy||pipelineRequestPending||!!n.control?.busy||s.stopped||s.task.busy||manual||s.mission?.active||n.control?.state==='activating';
  $('map-select').disabled=running||pipelineRequestPending||!!n.control?.busy;
  $('localization-backend').disabled=running||pipelineRequestPending||!!n.control?.busy||manual||!!s.mission?.active;
  // The selector is the user's next-start choice. Old session telemetry must never overwrite it.
  $('localization-backend').value=selectedLocalization;
  $('localization-backend-status').textContent=pipelineSelectionStatus(n.control,selectedLocalization,requestedPipeline,pipelineRequestPending);
  if(requestedPipeline&&n.control?.state==='active'&&!n.control?.busy&&n.control?.session?.map_id===requestedPipeline.map_id&&n.control?.session?.localization_backend===requestedPipeline.localization_backend)requestedPipeline=null;
  $('pipeline-status').textContent=n.ready?(n.drive_ready?'주행 준비됨':translate(n.drive?.reason)):(translate(n.reason)||n.control?.message||'지도를 선택해 주행을 연결하세요.');
  updateNavigationButtons();
  const preview=n.preview||{};
  const relevant=sameNavigationGoal(preview.goal,goal);
  $('plan-feedback').textContent=!relevant?'':preview.state==='failed'?(preview.error||'실행 가능한 경로를 찾지 못했습니다.'):preview.state==='ready'?('차체 방향·크기를 반영한 경로 계산 완료'+(Math.abs(preview.diagnostic?.initial_alignment_rad||0)>.1?' · 먼저 '+((preview.diagnostic.initial_alignment_rad>0)?'왼쪽 ':'오른쪽 ')+Math.round(Math.abs(preview.diagnostic.initial_alignment_rad)*180/Math.PI)+'° 정렬':'')):preview.state==='planning'?'실행 가능한 경로 계산 중…':'';
  $('plan-feedback').className=preview.state==='failed'?'plan-error':'';
  renderObjectMemory(s.object_memory);renderMission(s.mission||{});renderNavigationOutcome(s,n);renderLocalization(n);renderTarget();drawOverlays();
  const detected=(s.objects||[]).length;$('rgb-det-count').hidden=!detected;$('rgb-det-count').textContent=`탐지 ${detected}`;
  if(mode==='map')refreshMap();
  ensureMapImage();drawObjectMini();refreshNav2Mini();
}
function translate(reason){return ({'saved-map localization not confirmed':'저장 지도에서 현재 위치 확인 중','camera / arm default pose not ready':'카메라 입력 또는 팔 기본 자세 확인 필요','wheel odometry invalid':'바퀴 오도메트리 확인 필요','driver / collision monitor connection pending':'차체·장애물 감시 연결 대기','driver / manual connection pending':'차체·단독 수동 제어 연결 대기','CAN feedback stale':'차체 상태 피드백 끊김','cloud stale':'깊이 영상 입력 대기','odom stale':'오도메트리 입력 대기','guard stale':'주행 입력 상태 확인 대기','hybrid stale':'오도메트리 상태 확인 대기','localization status stale':'위치 인식 상태 수신 대기','map transform stale':'현재 위치 갱신 대기','map transform unavailable':'현재 위치 확인 대기'})[reason]||reason||'주행 준비 상태를 확인하고 있습니다.';}
let polling=false;
async function poll(){if(polling||$('login').open)return;polling=true;const pollEpoch=controlEpoch;try{const [s,n]=await Promise.all([api('/api/operator/state'),api('/api/nav2/state')]);render(s,n,pollEpoch);}catch(e){if(manual&&performance.now()-lastDriveAck<700){$('connection').textContent='상태 조회 지연 · 조종 연결 유지';$('connection').className='badge bad';return;}connected=false;release();$('connection').textContent='연결 끊김';$('connection').className='badge bad';$('manual-toggle').disabled=true;$('default').disabled=true;$('default-up').disabled=true;$('navigate').disabled=true;$('plan').disabled=true;for(const id of ['plan','navigate']){setNavigationHint(id,'서버 연결이 끊겨 현재 주행 준비 상태를 확인할 수 없습니다.');}document.querySelectorAll('[data-key]').forEach(b=>b.disabled=true);if(!$('login').open)notice(e.message);}finally{polling=false;}}
async function refreshCamera(){
  if(!connected||document.hidden||framePending)return;
  if(!state?.connections?.selected?.camera){for(const id of ['rgb-mini','depth-mini','camera'])$(id).removeAttribute('src');frameMeta=null;for(const id of ['rgb-markers','depth-markers','camera-markers']){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height);}$('rgbd-status').textContent='우리 영상 수신 해제됨';return;}
  if(state?.camera_age>1.5){$('rgbd-status').textContent='입력 끊김';$('sensor-strip').classList.add('stale');return;}
  framePending=true;
  try{
    const response=await fetch('/api/frames',{cache:'no-store',signal:AbortSignal.timeout(1500)});
    if(!response.ok)throw new Error('영상 대기');const frame=await response.json();
    if(!frame.images?.color||!frame.images?.depth)throw new Error('RGB-D 대기');
    if(!state?.connections?.selected?.camera)return;
    frameMeta=frame.meta;const imageMime=frame.mime_type||'image/jpeg';const color='data:'+imageMime+';base64,'+frame.images.color;
    $('rgb-mini').src=color;$('depth-mini').src='data:'+imageMime+';base64,'+frame.images.depth;
    $('camera').src=color;$('camera').style.opacity='1';lastImage=Date.now();
    drawOverlays();$('rgbd-status').textContent='실시간 · 동기화';$('sensor-strip').classList.remove('stale');
    if(mode==='camera')$('view-empty').hidden=true;
  }catch(e){if(Date.now()-lastImage>1500){$('rgbd-status').textContent='영상 연결 대기';$('sensor-strip').classList.add('stale');}}
  finally{framePending=false;}
}

let driveDepthFrameId='',driveDepthPending=false;
function renderStationaryDepth(frame){
  const result=$('stationary-depth-result');
  const hasResult=connected&&!frame.reason&&frame.floor;
  result.textContent=hasResult?(frame.count?'물체 후보 있음':'물체 후보 없음'):(!connected?'운영 화면 연결 대기':
    !state?.connections?.selected?.camera?'카메라 연결 대기':
    frame.reason||'Depth 판정 대기');
  $('stationary-depth').classList.toggle('confirmed',!!(hasResult&&frame.count));
}

function describeApproach(report){
  const messages={nearby:'예상 위치 근처에 Depth 후보 있음',missing:'예상 위치 근처에 Depth 후보 없음',
    outside_image:'예상 바닥 위치가 화면 밖',outside_search:'예상 위치가 Depth 검사 범위 밖',
    floor_unavailable:'Depth 바닥 평면 확인 실패',waiting_pose:'촬영 시각의 대상 좌표 확인 대기',
    ambiguous:'예상 위치 근처 후보를 구분할 수 없음',gripper_overlap:'예상 바닥 위치가 그리퍼 영역과 겹침'};
  const distance=Number.isFinite(report.distance_m)?` · 예상 거리 ${report.distance_m.toFixed(2)} m`:'';
  if(report.camera_tf_synced===false)return '촬영 시각의 카메라 좌표 확인 대기'+distance;
  const edges=report.trimmed_edges?' · 가장자리 점 제외':'';
  return (messages[report.status]||'접근 영상 확인 중')+edges+distance;
}

async function refreshDriveDepth(){
  if(document.hidden||driveDepthPending)return;
  const status=$('drive-depth-status');
  if(!connected){status.textContent='운영 화면 연결 대기';renderStationaryDepth({});return;}
  driveDepthPending=true;
  try{
    const response=await fetch('/api/operator/drive-depth?after='+encodeURIComponent(driveDepthFrameId),
      {cache:'no-store',signal:AbortSignal.timeout(1500)});
    if(!response.ok)throw new Error('Depth 미리보기 응답 대기');
    const frame=await response.json(),mission=state?.mission;
    const image=$('drive-depth-image'),count=$('drive-depth-count'),caption=$('drive-depth-caption');
    if(frame.jpeg){
      image.src='data:image/jpeg;base64,'+frame.jpeg;
      driveDepthFrameId=frame.id;
    }else if(!frame.id){
      image.removeAttribute('src');
      driveDepthFrameId='';
    }
    image.hidden=caption.hidden=!frame.id;
    $('drive-depth-empty').hidden=!!frame.id;
    count.hidden=!frame.floor;
    count.textContent=`Depth 후보 ${frame.count}개`;
    if(frame.id){
      const time=new Date(frame.captured_at*1000).toLocaleTimeString('ko-KR');
      const legend=frame.approach
        ?[frame.approach.pixel?'흰색 십자: 예상 바닥 위치':'',frame.approach.candidate_index==null?'':'초록색: 예상 위치 근처 후보'].filter(Boolean).join(' · ')
        :frame.selected==null?'':'초록색: 선택한 후보 '+(frame.selected+1)+'번';
      caption.textContent=[legend,`촬영 ${time}`].filter(Boolean).join(' · ');
    }
    const approaching=mission?.active&&mission.depth_direct_approach&&
      ['direct_stop','direct_recheck','direct_waiting_pose','direct_face','direct_drive','direct_lowering'].includes(mission.phase);
    const handingOff=mission?.active&&mission.phase==='direct_sorting';
    const checking=mission?.active&&mission.auto_switch&&mission.phase==='point_navigation';
    const inputMessage=frame.reason?(frame.id?'마지막 수신 영상 · ':'')+frame.reason:'';
    status.textContent=handingOff?'SAM3 촬영으로 전환 · 마지막 Depth 영상':inputMessage||
      (approaching&&frame.approach?describeApproach(frame.approach):'')||
      (frame.floor?(frame.count?(checking?'바닥 확인 · 후보 반복 확인 중':'바닥 확인 · 물체 후보 감지')
        :'바닥 확인 · 물체 후보 없음'):'바닥 평면 검증 대기');
    renderStationaryDepth(frame);
  }catch(_){status.textContent='Depth 미리보기 응답 대기';renderStationaryDepth({reason:status.textContent});}
  finally{driveDepthPending=false;}
}

const collectionView=$('collection-view'),collectionFullscreen=$('collection-view-fullscreen');
collectionFullscreen.hidden=!document.fullscreenEnabled;
collectionFullscreen.onclick=async()=>{
  try{
    if(document.fullscreenElement===collectionView)await document.exitFullscreen();
    else await collectionView.requestFullscreen();
  }catch(_){$('collection-view-phase').textContent='이 브라우저에서 전체 화면을 열 수 없습니다.';}
};
document.addEventListener('fullscreenchange',()=>{
  collectionFullscreen.textContent=document.fullscreenElement===collectionView?'전체 화면 닫기':'전체 화면';
});
setInterval(refreshDriveDepth,250);

function view(which){
 mode=which;detectionViewEpoch++;
 $('observation-viewport').hidden=which==='arm';$('arm3d-view').hidden=which!=='arm';$('arm3d-tab').setAttribute('aria-selected',which==='arm');document.dispatchEvent(new Event('arm3d-resize'));
 $('camera-markers').hidden=which!=='camera';$('camera').hidden=which!=='camera';$('map').hidden=which!=='map';$('map-controls').hidden=which!=='map';
 $('detection-rgb').hidden=which!=='detect';$('detection-empty').hidden=which!=='detect'||!!detectionImageKey;$('detection-tools').hidden=which!=='detect';$('detection-rgb-detail').hidden=which!=='detect';
 for(const [id,value] of [['camera-tab','camera'],['map-tab','map'],['detection-rgb-tab','detect']])$(id).setAttribute('aria-selected',which===value);
 $('view-status').textContent=which==='detect'?'YOLO · 깊이':which==='camera'?'RGB · LIVE':'MAP · GOAL';$('view-empty').hidden=true;
 if(which==='map')refreshMap();else if(which==='detect')refreshDetectionView();else refreshCamera();
}
$('arm3d-tab').onclick=()=>view('arm');$('camera-tab').onclick=()=>view('camera');$('map-tab').onclick=()=>view('map');$('detection-rgb-tab').onclick=()=>view('detect');
$('detection-stop').onclick=()=>$('stop').click();
$('detection-fullscreen').onclick=async()=>{try{if(document.fullscreenElement=== $('observation-viewport'))await document.exitFullscreen();else await $('observation-viewport').requestFullscreen();}catch(_){notice('이 브라우저에서는 전체화면을 열 수 없습니다.');}};
document.addEventListener('fullscreenchange',()=>{$('detection-fullscreen').textContent=document.fullscreenElement?'축소':'크게 보기';});
function paintDetectionFrame(frame){
 if(mode!=='detect')return;
 const fresh=!!(frame.ready&&frame.image),image=$('detection-rgb');
 const depth=frame.meta?.depth;
 const depthNotes={waiting_frame:'동기 깊이 영상 대기',waiting_transform:'카메라 위치 정보 대기',invalid_depth:'깊이 영상 형식 불일치',floor_not_found:'바닥 평면 확인 실패',error:'깊이 처리 오류'};
 $('detection-empty').hidden=fresh;$('detection-empty').textContent=frame.message||'탐지 RGB 입력을 기다리고 있습니다.';image.classList.toggle('stale',!fresh);
 $('detection-rgb-live').textContent=fresh?'● LIVE · 탐지 RGB':'○ 탐지 영상 대기';
 $('detection-rgb-count').textContent=fresh?`YOLO ${frame.meta.count}개 · ${depth?.status==='ok'?`깊이 후보 ${depth.count}개`:depthNotes[depth?.status]||'깊이 비교 대기'}`:'탐지 대기';
 $('detection-rgb-status').textContent=fresh?'청록색 D · 깊이 후보 / 영상 지연 '+Number(frame.age_s).toFixed(2)+'초':frame.message||'탐지 입력 대기';
 const tags=$('detection-rgb-tags');tags.replaceChildren();
 if(!fresh)return;
 if(frame.key!==detectionImageKey){image.src='data:image/jpeg;base64,'+frame.image;detectionImageKey=frame.key;}
 for(const row of frame.meta.objects.slice(0,20)){const tag=document.createElement('span');tag.textContent=(labels[row.label]||row.label)+' · '+Math.round(row.score*100)+'%';tags.append(tag);}
 if(frame.meta.count>20){const tag=document.createElement('span');tag.textContent='+'+(frame.meta.count-20);tags.append(tag);}
}
async function refreshDetectionView(){
 if(mode!=='detect'||!connected||document.hidden||detectionViewPending)return;
 if(!state?.connections?.selected?.camera){paintDetectionFrame({ready:false,message:'장치 연결에서 RealSense를 연결해 주세요.'});return;}
 detectionViewPending=true;const epoch=detectionViewEpoch;
 try{const response=await fetch('/api/operator/detection-frame',{cache:'no-store',signal:AbortSignal.timeout(2500)});if(!response.ok)throw new Error('탐지 영상 응답 대기');const frame=await response.json();if(epoch===detectionViewEpoch)paintDetectionFrame(frame);}
 catch(_){if(epoch===detectionViewEpoch)paintDetectionFrame({ready:false,message:'탐지 영상 연결 지연 · 다시 연결하고 있습니다.'});}
 finally{detectionViewPending=false;}
}
setInterval(refreshDetectionView,200);
function refreshMap(){const m=nav?.map;if(!m){$('view-empty').hidden=false;$('view-empty').textContent='주행을 연결하면 저장 지도가 표시됩니다.';return;}$('view-empty').hidden=true;ensureMapImage();drawMap();}
function ensureMapImage(){const m=nav?.map;if(!m||mapVersion===String(m.version))return;mapVersion=String(m.version);mapImage.onload=()=>{if(mode==='map')drawMap();drawObjectMini();};mapImage.onerror=()=>{mapVersion='';};mapImage.src='/api/nav2/map?v='+encodeURIComponent(mapVersion);}
function robotScreenAngle(yaw,mapYaw){return -(yaw-mapYaw);}
function collisionOverlayForDisplay(s,n,visible){
  if(!visible||!navigationOutcome(s,n))return null;
  const e=n.execution?.state==='idle'?n.last_execution:n.execution;
  const o=e?.collision_overlay;
  return o&&o.map_id===n.control?.session?.map_id?o:null;
}
function drawCollisionOverlay(ctx,o,pixel){
  if(!o)return;
  ctx.save();
  for(const cell of o.cells||[]){
    ctx.beginPath();cell.polygon.forEach((p,i)=>{const [x,y]=pixel(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.closePath();
    ctx.fillStyle='rgba(230,45,45,.65)';ctx.strokeStyle='#b51c21';ctx.lineWidth=1;ctx.fill();ctx.stroke();
  }
  ctx.beginPath();o.footprint.forEach((p,i)=>{const [x,y]=pixel(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.closePath();
  ctx.fillStyle='rgba(244,130,35,.12)';ctx.strokeStyle='#e77c22';ctx.lineWidth=2;ctx.setLineDash([5,3]);ctx.fill();ctx.stroke();ctx.setLineDash([]);
  const point=o.cells?.[0]?.center||o.pose;const [x,y]=pixel(point);
  ctx.strokeStyle='#dd2222';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.moveTo(x-11,y);ctx.lineTo(x+11,y);ctx.moveTo(x,y-11);ctx.lineTo(x,y+11);ctx.stroke();
  ctx.font='bold 12px sans-serif';ctx.fillStyle='#fff';ctx.fillRect(x+11,y-23,107,19);ctx.fillStyle='#a91d20';ctx.fillText('충돌 예측 · 당시',x+15,y-9);ctx.restore();
}
function drawMap(){const c=$('map'),m=nav?.map;if(!m||!mapImage.complete||!mapImage.naturalWidth)return;const r=c.getBoundingClientRect(),dpr=devicePixelRatio||1;c.width=r.width*dpr;c.height=r.height*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='#17252a';ctx.fillRect(0,0,r.width,r.height);const scale=Math.min(r.width/m.width,r.height/m.height)*.95,ox=(r.width-m.width*scale)/2,oy=(r.height-m.height*scale)/2;viewTransform={scale,ox,oy};ctx.imageSmoothingEnabled=false;ctx.drawImage(mapImage,ox,oy,m.width*scale,m.height*scale);
  function pixel(p){const dx=p[0]-m.origin.x,dy=p[1]-m.origin.y,a=m.origin.yaw||0;return [ox+(Math.cos(a)*dx+Math.sin(a)*dy)/m.resolution*scale,oy+(m.height-(-Math.sin(a)*dx+Math.cos(a)*dy)/m.resolution)*scale];}
  const path=nav.active_path?.length?nav.active_path:nav.preview?.path;
  if(path?.length){ctx.strokeStyle='#1baf86';ctx.lineWidth=3;ctx.beginPath();path.forEach((p,i)=>{const [x,y]=pixel(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
  drawCollisionOverlay(ctx,collisionOverlayForDisplay(state,nav,!$('navigation-result').hidden),pixel);
  if(nav.pose){const [x,y]=pixel([nav.pose.x,nav.pose.y]);ctx.save();ctx.translate(x,y);ctx.rotate(robotScreenAngle(nav.pose.yaw,m.origin.yaw||0));ctx.fillStyle='#2380cc';ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(16,0);ctx.lineTo(-8,-8);ctx.lineTo(-4,0);ctx.lineTo(-8,8);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();}
  else if(nav.pose_unconfirmed){const q=nav.pose_unconfirmed,[x,y]=pixel([q.x,q.y]);ctx.save();ctx.translate(x,y);ctx.rotate(robotScreenAngle(q.yaw,m.origin.yaw||0));ctx.fillStyle='#e8892b';ctx.strokeStyle='white';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(16,0);ctx.lineTo(-8,-8);ctx.lineTo(-4,0);ctx.lineTo(-8,8);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();}   // verified pose, drive gate not confirming (e.g. remote-controller mode)
  drawObjectMemory(ctx,pixel,m);
  const approach=state?.mission?.approach_goal;if(approach){const [x,y]=pixel([approach.x,approach.y]);ctx.strokeStyle='#df9333';ctx.lineWidth=2;ctx.strokeRect(x-7,y-7,14,14);ctx.font='11px sans-serif';ctx.fillText(state.mission.object_source==='depth'?'접근 경로 목표':state.mission.phase==='planning_approach'?'접근 후보점':'접근 정지점',x+11,y+5);}
  const detected=state?.mission?.target;if(detected){const [x,y]=pixel([detected.x,detected.y]);ctx.fillStyle='#df9333';ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke();}
  if(goal){const [x,y]=pixel([goal.x,goal.y]);ctx.strokeStyle='#b54844';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,8,0,Math.PI*2);ctx.moveTo(x-13,y);ctx.lineTo(x+13,y);ctx.moveTo(x,y-13);ctx.lineTo(x,y+13);ctx.stroke();}
  if(goal?.face_heading){const [x,y]=pixel([goal.x,goal.y]);ctx.save();ctx.translate(x,y);ctx.rotate(robotScreenAngle(goal.yaw,m.origin.yaw||0));ctx.strokeStyle='#b54844';ctx.fillStyle='#b54844';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(30,0);ctx.stroke();ctx.beginPath();ctx.moveTo(38,0);ctx.lineTo(26,-7);ctx.lineTo(26,7);ctx.closePath();ctx.fill();ctx.restore();}   // requested arrival heading
}
function mapPoint(e){if(!viewTransform||!nav?.map)return null;const r=$('map').getBoundingClientRect(),m=nav.map,{scale,ox,oy}=viewTransform;const x=(e.clientX-r.left-ox)/scale,y=m.height-(e.clientY-r.top-oy)/scale;if(x<0||x>=m.width||y<0||y>=m.height)return null;const a=m.origin.yaw||0,dx=x*m.resolution,dy=y*m.resolution;return {x:m.origin.x+Math.cos(a)*dx-Math.sin(a)*dy,y:m.origin.y+Math.sin(a)*dx+Math.cos(a)*dy,sx:e.clientX,sy:e.clientY};}
// 2026-12-03: press = goal position; drag >= 12 px = heading to face after arrival (face_heading). A plain click leaves the heading free.
let goalDrag=null;$('map').style.touchAction='none';
function goalText(){return `선택한 목표 · ${goal.x.toFixed(2)}, ${goal.y.toFixed(2)} m`+(goal.face_heading?` · 도착 후 ${Math.round(goal.yaw*180/Math.PI)}° 방향으로 회전`:' · 방향 자유 (누른 채 끌면 방향 지정)');}
$('map').addEventListener('pointerdown',e=>{if(e.button!==0||state?.mission?.active)return;const p=mapPoint(e);if(!p)return;e.preventDefault();goalDrag={p,id:e.pointerId};try{$('map').setPointerCapture(e.pointerId);}catch(_){}goal={x:p.x,y:p.y,yaw:nav.pose?.yaw||0,face_heading:false};$('goal-label').textContent=goalText();updateNavigationButtons();drawMap();});
$('map').addEventListener('pointermove',e=>{if(!goalDrag||e.pointerId!==goalDrag.id||!goal)return;const dx=e.clientX-goalDrag.p.sx,dy=e.clientY-goalDrag.p.sy;if(Math.hypot(dx,dy)<12)return;const a=Math.atan2(-dy,dx)+(nav?.map?.origin?.yaw||0);goal={...goal,yaw:Math.atan2(Math.sin(a),Math.cos(a)),face_heading:true};$('goal-label').textContent=goalText();updateNavigationButtons();drawMap();});
for(const n of ['pointerup','pointercancel'])$('map').addEventListener(n,e=>{if(goalDrag&&e.pointerId===goalDrag.id)goalDrag=null;});
let plannedGoal='';
$('plan').onclick=()=>action(async()=>{await api('/api/nav2/plan',goal);plannedGoal=JSON.stringify(goal);});
$('navigate').onclick=()=>action(async()=>{if(!goal)throw new Error('지도에서 목적지를 선택하세요.');await post('mission-start',{...goal,auto_switch:$('auto-switch').getAttribute('aria-checked')==='true',speed_multiplier:Number($('point-speed').value)});});
$('pipeline-toggle').onclick=()=>action(async()=>{
  if(pipelineRequestPending||nav?.control?.busy)return;
  const running=['active','activating'].includes(nav?.control?.state);
  const request=running?null:{map_id:$('map-select').value,localization_backend:selectedLocalization};
  if(request&&!request.map_id)throw new Error('사용할 저장 지도를 선택하세요.');
  pipelineRequestPending=true;requestedPipeline=request;$('pipeline-toggle').disabled=true;$('localization-backend').disabled=true;$('map-select').disabled=true;
  try{await api(running?'/api/nav2/stop':'/api/nav2/start',request||{});}
  catch(error){requestedPipeline=null;throw error;}
  finally{pipelineRequestPending=false;}
});

const phases={idle:'목적지를 선택하세요.',planning_point:'목적지 경로 확인 중',point_navigation:'목적지로 이동 중',stopping_for_object:'물체 발견 · 정지 확인 중',facing_target:'물체 쪽으로 회전 중',stopping_for_resume:'정지 후 재출발',object_review:'대상 처리 모드',object_lost:'대상 재확인 필요',planning_approach:'접근 경로 확인 중',object_approach:'물체로 접근 중',settling_point:'목적지 도착 · 정지 확인 중',turning_point:'도착 · 지정 방향으로 회전 중',settling_object:'접근 완료 · 정지 확인 중',handoff_ready:'물체 앞 도착',point_reached:'목적지 도착',canceling:'미션 종료 · 정지 확인 중',stopped:'미션 종료',blocked:'미션 중단',stop_unconfirmed:'정지 미확인'};
Object.assign(phases,{direct_stop:'접근 준비 · 차체 정지 확인',direct_recheck:'정지 · Depth로 물체 재확인',direct_waiting_pose:'정지 · Depth 좌표 변환 회복 대기',direct_face:'물체 쪽으로 방향 보정',direct_drive:'짧은 구간 직진',direct_lowering:'근거리 확인을 위해 카메라 내림',direct_sorting:'분류·파지·투하 중',depth_sorted:'수거 완료',depth_sort_failed:'수거 실패',preparing_review:'대상 RGB-D·SAM3 준비',awaiting_decision:'brain 분류 판단 중',collecting:'파지·바구니 투하 중',collection_preview:'수거 계획 확인 · 정지 유지'});
phases.waiting_depth_input='Depth 탐지 복구 대기';
function renderMission(m){
  $('point-speed').disabled=!!m.active;
  if(m.active)$('point-speed').value=String(m.speed_multiplier||2);
  paintPointSpeed();
  $('mission-phase').textContent=phases[m.phase]||'목적지를 선택하세요.';
  $('mission-message').textContent=m.message||'지도에서 목표점을 누른 뒤 이동을 시작하세요.';
  if(m.active&&['point_navigation','object_approach'].includes(m.phase)){
    if(nav?.drive?.phase==='planning'){
      $('mission-phase').textContent='실행용 경로 계산 중';
      $('mission-message').textContent='차체 정지 유지 · '+Math.floor(nav.drive.planning_wait_s||0)+' / '+(nav.drive.planning_wait_limit_s||20)+'초';
    }else if(nav?.drive?.phase==='waiting_input'){
      $('mission-phase').textContent='센서 회복 대기 · 차체 정지';
      $('mission-message').textContent='최대 2초 대기 후 입력 안정화와 새 경로를 확인하고 자동으로 이어갑니다.';
    }else if(nav?.drive?.phase==='awaiting_command'){
      $('mission-phase').textContent='경로 추종 준비 중';
      $('mission-message').textContent='추종 제어기의 첫 속도 명령을 기다리고 있습니다.';
    }
  }

  $('auto-switch').disabled=!!m.active;if(m.active)checked('auto-switch',m.auto_switch);
  $('stage-point').classList.toggle('current',m.mode==='point'||m.phase==='idle');
  $('stage-object').classList.toggle('current',m.mode==='object'&&m.phase!=='handoff_ready');
  $('stage-handoff').classList.toggle('current',m.phase==='handoff_ready');
  $('mission-cancel').hidden=!m.active;$('mission-resume').hidden=!m.resume_available;
  $('mission-resume').disabled=state.stopped||!state.base_stopped||state.task.busy;
  $('mission-resume').textContent=m.target?'이 물체 건너뛰고 계속':'목적지 이동 다시 시도';
  $('mission-target').hidden=!m.target;
  if(m.target)$('mission-target').textContent=`선택한 물체: ${labels[m.target.label]||m.target.label} · ${Math.round(m.target.score*100)}%${m.target_fresh?'':' · 최신 관측 대기'}`;
  if(m.active&&m.original_goal){goal=m.original_goal;$('goal-label').textContent=`원래 목적지 · ${goal.x.toFixed(2)}, ${goal.y.toFixed(2)} m`;}
  $('navigate').textContent=m.active?'미션 진행 중':'목표점 이동 시작';
}
$('auto-switch').onclick=()=>checked('auto-switch',$('auto-switch').getAttribute('aria-checked')!=='true');
$('mission-cancel').onclick=()=>action(()=>post('mission-cancel'));
$('object-memory-clear').onclick=()=>{if(confirm('누적된 물체 기록을 모두 지울까요?'))action(()=>post('objects-clear'));};
$('mission-resume').onclick=()=>action(()=>post('mission-resume'));


function focusedUid(){const m=state?.mission;return focusObject||(m?.object_source==='depth'&&m.target?null:m?.target?.uid||state?.objects?.[0]?.uid||null);}
function renderTarget(){
  const m=state?.mission||{},uid=focusedUid(),camera=(state?.objects||[]).find(o=>o.uid===uid),mapped=(state?.mapped_objects||[]).find(o=>o.uid===uid);
  const selected=m.target&&(m.target.uid===uid||(!uid&&!focusObject));const o=camera||mapped||(selected?m.target:null);
  if(!o){$('target-name').textContent=focusObject?'선택한 물체의 최신 관측이 없습니다.':'아직 발견된 물체가 없습니다.';$('target-badge').textContent='대기';$('target-description').textContent='새 물체가 검출되면 목록과 지도·영상에 같은 번호로 표시합니다.';for(const id of ['target-distance','target-position','target-image','target-age'])$(id).textContent='—';}
  else{
    const index=(state.objects||[]).findIndex(x=>x.uid===uid);$('target-name').textContent=`${index>=0?index+1+' · ':''}${labels[o.label]||o.label}${Number.isFinite(o.score)?' · '+Math.round(o.score*100)+'%':''}`;
    $('target-badge').textContent=selected?'미션 선택 대상':'살펴보는 물체';$('target-description').textContent=selected?(m.message||''):'목록 선택은 화면 강조만 바꿉니다. 주행 대상을 임의로 변경하지 않습니다.';
    $('target-distance').textContent=Number.isFinite(camera?.distance)?camera.distance.toFixed(2)+' m':'최신 depth 관측 대기';
    const position=mapped||(selected?m.target:null);$('target-position').textContent=position?`${position.x.toFixed(2)}, ${position.y.toFixed(2)} m${!mapped?' · 마지막 관측':''}${nav?.localized===false?' · 지도 위치 검증 대기':''}`:'지도 좌표 변환 대기';
    const imageReady=camera?.uv&&frameMeta&&Math.abs(Number(frameMeta.stamp)-camera.stamp)<=.5;
    $('target-image').textContent=imageReady?`${index+1}번 원형 표시`:'영상 위치 갱신 대기';
    const age=camera?.stamp&&frameMeta?Math.max(0,Number(frameMeta.stamp)-camera.stamp):selected?m.target_age_s:null;
    $('target-age').textContent=Number.isFinite(age)?`${age.toFixed(2)}초 전${age>.75?' · 오래된 관측':''}`:'관측 대기';
  }
  const depthMode=m.object_source==='depth';
  const flags=[['check-detection',!!m.target,'대상 반복 확인'],['check-floor',depthMode?!!m.object_input_fresh:!!m.floor_validated,depthMode?'Depth 입력':'바닥 검증'],['check-path',!!m.approach_goal&&['object_approach','settling_object','handoff_ready','depth_stopped'].includes(m.phase),'접근 경로'],['check-handoff',m.phase==='depth_stopped',depthMode?'차체 정지 확인':'파지 팀 재탐지']];
  for(const [id,done,label] of flags){$(id).textContent=(done?'✓ ':'○ ')+label;$(id).classList.toggle('done',done);}
  $('approach-reason').textContent=m.phase==='object_approach'?`물체 앞 ${Number(m.approach_distance_m||.8).toFixed(2)}m 정지점으로 접근 중입니다.`:m.phase==='handoff_ready'?'접근 완료. 파지 팀 자체 재탐지 연결을 기다립니다.':!m.approach_enabled?'접근 대기: 바닥 물체 검증과 실제 접근 거리 설정이 아직 완료되지 않았습니다.':!m.floor_validated?'접근 대기: 이 물체의 최신 바닥 검증이 필요합니다.':m.message||'대상 확인 대기';
}
function drawOverlays(){
  if(!frameMeta)return;
  for(const [canvasId,imageId] of [['rgb-markers','rgb-mini'],['depth-markers','depth-mini'],['camera-markers','camera']]){
    const canvas=$(canvasId),img=$(imageId);if(canvas.hidden||!img.naturalWidth)continue;
    const r=img.getBoundingClientRect();if(!r.width||!r.height)continue;const dpr=devicePixelRatio||1;
    canvas.width=r.width*dpr;canvas.height=r.height*dpr;const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);ctx.clearRect(0,0,r.width,r.height);
    const fit=Math.min(r.width/img.naturalWidth,r.height/img.naturalHeight),w=img.naturalWidth*fit,h=img.naturalHeight*fit,ox=(r.width-w)/2,oy=(r.height-h)/2;
    (state?.objects||[]).forEach((o,index)=>{
      if(!o.uv||o.camera_frame!==frameMeta.frame_id||Math.abs(Number(frameMeta.stamp)-o.stamp)>.5)return;
      const big=canvasId==='camera-markers',x=ox+o.uv.u*w,y=oy+o.uv.v*h;
      const color=focusedUid()===o.uid?'#ffbc53':detectionColor(o);
      ctx.strokeStyle=color;ctx.lineWidth=big?3:2;
      // box from the 3D size when available (approximate), otherwise a target ring
      let top=y-(big?16:10),left=x;
      if(o.box){const bw=Math.max(big?18:10,o.box.w*w),bh=Math.max(big?18:10,o.box.h*h);left=x-bw/2;top=y-bh/2;
        ctx.fillStyle=color+'26';ctx.beginPath();if(ctx.roundRect)ctx.roundRect(left,top,bw,bh,3);else ctx.rect(left,top,bw,bh);ctx.fill();ctx.stroke();}
      else{const rr=big?14:8;ctx.beginPath();ctx.arc(x,y,rr,0,Math.PI*2);ctx.stroke();
        ctx.beginPath();ctx.moveTo(x-rr-4,y);ctx.lineTo(x-rr+3,y);ctx.moveTo(x+rr-3,y);ctx.lineTo(x+rr+4,y);ctx.moveTo(x,y-rr-4);ctx.lineTo(x,y-rr+3);ctx.moveTo(x,y+rr-3);ctx.lineTo(x,y+rr+4);ctx.stroke();left=x-rr;}
      ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,big?3:2,0,Math.PI*2);ctx.fill();
      const compact=!big&&r.width<240;   // small thumbnails: number tag only (full list is in the detection card)
      const label=compact?`${index+1}`:`${index+1} ${labels[o.label]||o.label} ${Math.round((o.score||0)*100)}%`,font=big?13:10;ctx.font=`700 ${font}px sans-serif`;
      const tw=ctx.measureText(label).width+10,tx=Math.max(0,Math.min(r.width-tw,left)),ty=Math.max(font+5,Math.min(r.height-3,top-4));
      ctx.fillStyle=color;ctx.fillRect(tx,ty-font-3,tw,font+7);ctx.fillStyle='#0d1f19';ctx.fillText(label,tx+5,ty);
    });
  }
}
for(const id of ['rgb-mini','depth-mini','camera'])$(id).onload=drawOverlays;

window.addEventListener('resize',()=>{if(mode==='map')drawMap();drawOverlays();drawObjectMini();drawNav2Mini();});
setInterval(poll,700);setInterval(refreshCamera,333);poll();

function renderSafety(s,direct=false){
  const box=$('safety-summary');if(!box)return;
  const f=direct?null:s?.filtered;
  box.textContent=s?.reason?`차단: ${translate(s.reason)}`:f?.limited?'장애물 필터가 요청 속도를 감속·차단했습니다.':s?.fresh?(direct?'직접 관찰 조종 · 장애물 자동 정지 꺼짐':'상태 검사 통과 · 장애물은 이동 요청 시 별도 검사'):'안전 상태 수신 대기';
  box.className=s?.reason||f?.limited?'safety-blocked':direct?'manual-direct-status':'';
  $('safety-speed').textContent=f?`요청 → 필터 통과: 전후 ${f.requested[0].toFixed(3)} → ${f.output[0].toFixed(3)} m/s · 회전 ${f.requested[1].toFixed(3)} → ${f.output[1].toFixed(3)} rad/s`:(direct?'수동: 깊이·카메라·장애물·지도 검사 제외 · CAN 오류·입력 만료·정지 잠금 유지':'최근 명령 비교 없음 · 정지 중에는 충돌 통과 여부를 확정하지 않습니다.');
  $('safety-auto').textContent=s?.automatic_reason?`자동 주행 제한: ${translate(s.automatic_reason)}`:'자동 주행 제한: 수신된 사유 없음';
  $('safety-log').textContent=(s?.events||[]).filter(e=>!direct||(e.source!=='manual_collision_filter'&&!e.source.startsWith('navigation_manual.'))).map(e=>`${new Date(e.time*1000).toLocaleTimeString('ko-KR',{timeZone:'Asia/Seoul'})} [${e.source}] ${e.message}`).join('\n')||'아직 수신된 안전 로그가 없습니다.';
}

let devicePending=false,modelRuntimePending=false;
function renderDevices(connections,s){
  if(!connections)return;
  const container=$('device-controls');container.replaceChildren();
  for(const [id,label] of [['piper','PiPER'],['scout','Scout CAN'],['camera','RealSense']]){
    const row=document.createElement('div');row.className='device-row';
    const status=document.createElement('span');const selected=connections.selected[id];
    const can=connections.can[id];
    let actual=id==='piper'?(s.arm_connected?'피드백 수신':'피드백 대기'):id==='camera'?(s.camera_age<1&&Number.isFinite(s.camera_age)?'영상 수신':connections.camera_usb_present?'영상 대기':'지정된 D435가 USB에서 인식되지 않음'):(connections.scout_feedback?.fresh?'차체 피드백 수신':can?.ready?'CAN 준비 · 피드백 대기':'CAN 미준비');
    status.className='device-info';
    const dot=document.createElement('i');dot.className='device-dot '+(!selected?'off':/수신$/.test(actual)?'ok':'wait');
    const name=document.createElement('strong');name.textContent=label;
    const detail=document.createElement('small');detail.textContent=(selected?actual:'우리 수신 해제됨')+(can?' · '+can.interface:'');
    status.append(dot,name,detail);row.append(status);
    const seg=document.createElement('div');seg.className='device-seg';row.append(seg);
    for(const enabled of [true,false]){const button=document.createElement('button');button.type='button';button.textContent=enabled?'연결':'해제';button.disabled=devicePending||selected===enabled;button.classList.toggle('active',selected===enabled);button.setAttribute('aria-pressed',String(selected===enabled));
      button.onclick=async()=>{devicePending=true;renderDevices(connections,s);try{await post('device',{device:id,enabled});$('device-message').textContent=enabled?label+' 연결 요청 완료 · 데이터 수신 상태를 확인하세요.':label+' 우리 수신 해제 · 공유 장치 유지';await poll();}catch(e){$('device-message').textContent=e.message;}finally{devicePending=false;}};seg.append(button);}
    container.append(row);
  }
  const runtime=s.model_runtime;
  if(runtime){
    const row=document.createElement('div');row.className='device-row model-runtime-row';
    const info=document.createElement('span');info.className='device-info';
    const dot=document.createElement('i');
    dot.className='device-dot '+(runtime.status==='ready'?'ok':runtime.status==='starting'?'wait':'off');
    const name=document.createElement('strong');name.textContent='분류·파지 모델';
    const detail=document.createElement('small');
    detail.textContent=modelRuntimePending?'모델 준비 요청 중':runtime.message;
    detail.setAttribute('role','status');
    info.append(dot,name,detail);
    const controls=document.createElement('div');controls.className='device-seg';
    const button=document.createElement('button');button.type='button';
    button.textContent=runtime.status==='failed'?'다시 준비':'모델 준비';
    button.disabled=modelRuntimePending||runtime.status==='ready'||runtime.status==='starting'||!!s.sort?.busy||s.grasp_busy||!!s.mission?.active;
    button.classList.toggle('active',runtime.status==='ready');
    button.onclick=async()=>{
      modelRuntimePending=true;
      renderDevices(connections,s);
      try{await post('model-runtime-start');}
      catch(error){notice(error.message);}
      finally{modelRuntimePending=false;await poll();}
    };
    controls.append(button);row.append(info,controls);container.append(row);
  }
  if(!connections.can_helper_installed)$('device-message').textContent='CAN이 DOWN이면 관리자 도우미 설치가 필요합니다. 이미 UP인 장치는 연결할 수 있습니다.';
}

async function copyLogText(text){
  if(!text.trim())throw new Error('복사할 로그가 없습니다.');
  if(window.isSecureContext&&navigator.clipboard?.writeText){
    try{await navigator.clipboard.writeText(text);return;}catch(_){}
  }
  // The operator is served over HTTP; Clipboard API may be unavailable.
  const box=document.createElement('textarea'),previous=document.activeElement;
  box.value=text;box.readOnly=true;box.style.position='fixed';box.style.opacity='0';box.style.left='0';box.style.top='0';
  document.body.append(box);
  try{
    box.focus();box.select();box.setSelectionRange(0,text.length);
    if(!document.execCommand('copy'))throw new Error('브라우저가 복사를 차단했습니다. 로그를 직접 선택해 복사해주세요.');
  }finally{box.remove();if(previous?.focus)previous.focus({preventScroll:true});}
}
$('copy-navigation-log').onclick=async()=>{
  const button=$('copy-navigation-log'),status=$('copy-navigation-log-status');
  button.disabled=true;status.textContent='';
  try{await copyLogText($('navigation-result-log').textContent||'');status.textContent='복사됨';}
  catch(e){status.textContent=e.message;}
  finally{button.disabled=false;}
};

let targetEditorValue=null;
function renderDetectionTargets(s){
 const t=s.detection_targets;if(!t)return;
 const value=t.classes.join(', '),input=$('detection-target-text');
 if(targetEditorValue===null||(document.activeElement!==input&&input.value===targetEditorValue)){input.value=value;targetEditorValue=value;}
 const locked=t.busy||s.manual_active||s.manual_other||s.manual_owned||s.mission?.active||s.task?.busy||s.grasp_busy;
 input.disabled=locked;$('detection-target-apply').disabled=locked||!t.manageable;
 $('detection-target-apply').textContent=t.busy?'적용 중…':'대상 적용';
 $('detection-model').textContent='YOLO-World · '+t.classes.length+'종';
 $('detection-target-status').textContent=t.busy||t.error?t.message:'설정된 대상: '+value+(s.detect_available?' · 모델 연결됨':' · 탐지 모델 꺼짐');
}

function renderMemory(m){
 const box=$('memory-monitor'),value=$('memory-value');
 if(!m?.available){value.textContent='—';$('memory-label').textContent='메모리';$('memory-fill').style.width='0%';box.classList.add('memory-stale');$('memory-note').textContent=m?.message||'메모리 정보를 기다리고 있습니다.';return;}
 box.classList.remove('memory-stale');
 $('memory-label').textContent=m.kind==='gpu'?'GPU 메모리':'CPU·GPU 공유';
 value.textContent=(m.used_bytes/1073741824).toFixed(1)+' / '+(m.total_bytes/1073741824).toFixed(1)+' GiB';
 $('memory-mode').textContent=m.label;$('memory-note').textContent=m.note;
 const percent=Math.max(0,Math.min(100,m.used_percent));$('memory-fill').style.width=percent+'%';$('memory-fill').style.background=percent>=90?'#bc5050':percent>=75?'#c68c36':'#358b70';
 $('memory-age').textContent='사용 '+percent.toFixed(1)+'% · 여유 '+(m.available_bytes/1073741824).toFixed(1)+' GiB · '+m.interval_s+'초마다 갱신';
 box.title=m.label+' '+value.textContent;
}

// RGB-D paired view resize: display sizes only; no stream or robot changes.
{
  const strip=$('sensor-strip'),inner=strip.querySelector('.sensor-inner'),handle=$('rgbd-resize');
  let preferred=160,drag=null;
  try{const saved=Number(localStorage.getItem('operator-rgbd-width'));if(Number.isFinite(saved)&&saved>=96&&saved<=640)preferred=saved;}catch(_){}
  function bounds(){
    const style=getComputedStyle(inner),title=inner.querySelector('.sensor-title').getBoundingClientRect().width;
    const available=inner.clientWidth-(parseFloat(style.paddingLeft)||0)-(parseFloat(style.paddingRight)||0)-title-3*(parseFloat(style.gap)||12);
    const top=Math.max(0,strip.getBoundingClientRect().top);
    const max=Math.max(60,Math.min(640,available/2,(window.innerHeight-top-80)*.7/.75));
    return {min:Math.min(96,max),max};
  }
  function paintSize(){
    const {min,max}=bounds(),size=Math.max(min,Math.min(max,preferred));
    strip.style.setProperty('--rgbd-size',size+'px');strip.classList.toggle('expanded',size>240);
    handle.setAttribute('aria-valuemin',String(Math.round(min)));handle.setAttribute('aria-valuemax',String(Math.round(max)));handle.setAttribute('aria-valuenow',String(Math.round(size)));
    handle.setAttribute('aria-valuetext','영상당 너비 '+Math.round(size)+'픽셀');
    requestAnimationFrame(drawOverlays);return size;
  }
  function save(){try{localStorage.setItem('operator-rgbd-width',String(preferred));}catch(_){} }
  handle.addEventListener('pointerdown',e=>{
    if(e.button!==0||drag)return;e.preventDefault();drag={id:e.pointerId,y:e.clientY,size:paintSize()};
    handle.setPointerCapture(e.pointerId);handle.classList.add('dragging');
  });
  handle.addEventListener('pointermove',e=>{
    if(!drag||e.pointerId!==drag.id)return;
    const {min,max}=bounds();preferred=Math.max(min,Math.min(max,drag.size+(e.clientY-drag.y)*4/3));paintSize();
  });
  for(const type of ['pointerup','pointercancel','lostpointercapture'])handle.addEventListener(type,e=>{
    if(!drag||e.pointerId!==drag.id)return;drag=null;handle.classList.remove('dragging');save();
  });
  handle.addEventListener('keydown',e=>{
    const {min,max}=bounds();let next=paintSize();
    if(e.key==='ArrowDown')next+=24;else if(e.key==='ArrowUp')next-=24;else if(e.key==='Home')next=min;else if(e.key==='End')next=max;else return;
    e.preventDefault();preferred=Math.max(min,Math.min(max,next));paintSize();save();
  });
  $('rgbd-size-reset').onclick=()=>{preferred=160;paintSize();save();};
  window.addEventListener('resize',paintSize);paintSize();
}

function paintPointSpeed(){
  const m=Number($('point-speed').value);
  $('point-speed-detail').textContent=`직진 최대 ${(0.1*m).toFixed(2)} m/s · 회전 최대 ${(0.2*m).toFixed(2)} rad/s`;
}
$('point-speed').addEventListener('change',paintPointSpeed);
paintPointSpeed();

// Pure status formatter: stale startup metadata cannot masquerade as the selected backend.
function pipelineSelectionStatus(control,selected,requested,pending){
  const labels={rtabmap:'기존 RTAB-Map',cricavpr_efficientloftr_opt_fp16:'CricaVPR + EfficientLoFTR opt FP16'};
  const c=control||{},session=c.session||{},actual=session.localization_backend;
  const matches=requested&&session.map_id===requested.map_id&&actual===requested.localization_backend;
  if(pending||c.state==='activating'||c.busy)return '요청한 방식: '+labels[requested?.localization_backend||selected]+' · 주행 연결 처리 중';
  if(c.state==='active'){
    if(requested&&!matches)return '요청한 방식: '+labels[requested.localization_backend]+' · 새 실행 정보 확인 중';
    return '실행 중: '+(labels[actual]||'방식 확인 중')+(actual===selected?' · 변경하려면 주행 연결을 끄세요.':' · 선택한 다음 방식: '+labels[selected]+' · 재연결 시 적용');
  }
  return '다음 연결: '+labels[selected]+' · 선택한 방식으로 시작합니다.'+(c.last_error?' · 시작 오류: '+c.last_error:'');
}

$('manual-connection').onclick=()=>action(async()=>{
  const active=['active','activating'].includes(state?.manual_transport?.state);
  await post('manual-connection',{enabled:!active});
});


function memoryRows(){return state?.object_memory?.objects||[];}
function renderObjectMemory(memory){
 const c=memory?.counts||{};
 $('object-memory-count').textContent=`확인 ${c.confirmed||0} · 후보 ${c.tentative||0} · 과거 ${c.historical||0}`;
 $('object-memory-note').textContent=memory?.note||'저장 지도·VPR 위치 검증 대기';
 const list=$('object-memory-list');list.replaceChildren();
 for(const o of [...(memory?.objects||[])].sort((a,b)=>b.existence_probability-a.existence_probability)){
  const button=document.createElement('button');button.type='button';button.className='memory-object '+o.state;
  const title=document.createElement('strong');title.textContent=(labels[o.label]||o.label)+` · 존재 추정 ${Math.round(o.existence_probability*100)}%`;
  const detail=document.createElement('small');detail.textContent=`${({tentative:'후보',confirmed:'모델상 확인',historical:'과거 관측'})[o.state]} · ${o.x.toFixed(2)}, ${o.y.toFixed(2)} m · ${Math.round(o.age_s)}초 전`;
  button.append(title,detail);button.onclick=()=>{focusedMemory=o.uid;drawMap();};list.append(button);
 }
}
function drawObjectMemory(ctx,pixel,map){
 const occupied=[],bounds=ctx.canvas.getBoundingClientRect();
 for(const o of memoryRows()){
  const [x,y]=pixel([o.x,o.y]),selected=o.uid===focusedMemory;
  const color=o.state==='historical'?'#7e878b':o.confirmed?'#187d69':'#b27922';
  if(o.ellipse95){
   const e=o.ellipse95,angle=e.angle_rad;
   const p=pixel([o.x+e.major_m*Math.cos(angle),o.y+e.major_m*Math.sin(angle)]);
   const q=pixel([o.x-e.minor_m*Math.sin(angle),o.y+e.minor_m*Math.cos(angle)]);
   ctx.save();ctx.strokeStyle=color;ctx.globalAlpha=.45;ctx.setLineDash([3,3]);
   ctx.beginPath();ctx.ellipse(x,y,Math.hypot(p[0]-x,p[1]-y),Math.hypot(q[0]-x,q[1]-y),Math.atan2(p[1]-y,p[0]-x),0,Math.PI*2);ctx.stroke();ctx.restore();
  }
  ctx.save();ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=selected?3:2;
  ctx.beginPath();ctx.arc(x,y,selected?8:6,0,Math.PI*2);if(o.confirmed)ctx.fill();else{ctx.fillStyle='white';ctx.fill();}ctx.stroke();
  ctx.font='12px sans-serif';const text=`${labels[o.label]||o.label} ${Math.round(o.existence_probability*100)}%`,width=ctx.measureText(text).width+8;
  let box;
  for(const offset of [-12,-32,-52,24,44,64]){
   const candidate={x:Math.max(3,Math.min(bounds.width-width-3,x+10)),y:Math.max(15,Math.min(bounds.height-5,y+offset)),w:width,h:17};
   box=candidate;if(!occupied.some(b=>candidate.x<b.x+b.w&&candidate.x+candidate.w>b.x&&candidate.y-13<b.y+4&&candidate.y+4>b.y-13))break;
  }
  occupied.push(box);ctx.strokeStyle=color;ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x+6,y);ctx.lineTo(box.x,box.y-5);ctx.stroke();
  ctx.fillStyle='rgba(255,255,255,.9)';ctx.fillRect(box.x,box.y-13,box.w,17);ctx.fillStyle=color;ctx.fillText(text,box.x+4,box.y);ctx.restore();
 }
}

// ---- Object map preview in the RGB-D strip (2026-11-17) ----
// Shows the saved map around the robot, accumulated objects (object memory) and the objects detected
// right now (map-frame detections). Placeholder text when Nav2/map or the pose is not available.
const DETECTION_COLORS=['#65e6ac','#7cc4ff','#ffd166','#f78fb3','#b39cff','#5ee0e6'];
const OBJMAP_RADIUS_M=4;
// same tracked object -> same colour on RGB, depth and map (camera and map detections share the tracking id)
function detectionColor(o){const key=String(o.id||o.label||'');let h=0;for(const ch of key)h=(h*31+ch.charCodeAt(0))>>>0;return DETECTION_COLORS[h%DETECTION_COLORS.length];}
function drawObjectMini(){
 const c=$('objmap-mini'),empty=$('objmap-empty'),count=$('objmap-count');if(!c||!empty)return;
 const r=c.getBoundingClientRect();if(!r.width||!r.height)return;
 const dpr=devicePixelRatio||1;c.width=Math.round(r.width*dpr);c.height=Math.round(r.height*dpr);
 const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,r.width,r.height);
 const m=nav?.map,pose=nav?.pose||nav?.pose_unconfirmed,poseOrange=!nav?.pose&&!!nav?.pose_unconfirmed,live=state?.mapped_objects||[],mem=memoryRows(),now=(state?.objects||[]).length;
 count.hidden=!(now||mem.length);count.textContent=`지금 ${now} · 누적 ${mem.length}`;
 if(!m){empty.hidden=false;empty.textContent='주행 연결 시 물체 지도 표시';return;}
 if(!mapImage.complete||!mapImage.naturalWidth){empty.hidden=false;empty.textContent='지도 불러오는 중';return;}
 const a=m.origin.yaw||0,res=m.resolution;
 const toImg=p=>{const dx=p[0]-m.origin.x,dy=p[1]-m.origin.y;return [(Math.cos(a)*dx+Math.sin(a)*dy)/res,m.height-(-Math.sin(a)*dx+Math.cos(a)*dy)/res];};
 const center=pose?toImg([pose.x,pose.y]):[m.width/2,m.height/2];
 const S=pose?Math.min(r.width,r.height)/(2*OBJMAP_RADIUS_M/res):Math.min(r.width/m.width,r.height/m.height);
 const px=p=>{const [ix,iy]=toImg(p);return [r.width/2+(ix-center[0])*S,r.height/2+(iy-center[1])*S];};
 ctx.fillStyle='#17252a';ctx.fillRect(0,0,r.width,r.height);
 ctx.save();ctx.imageSmoothingEnabled=false;ctx.setTransform(S*dpr,0,0,S*dpr,(r.width/2-center[0]*S)*dpr,(r.height/2-center[1]*S)*dpr);ctx.drawImage(mapImage,0,0);ctx.restore();
 empty.hidden=!!pose;if(!pose)empty.textContent='현재 위치 확인 대기';
 for(const o of mem){const [x,y]=px([o.x,o.y]);if(x<-8||y<-8||x>r.width+8||y>r.height+8)continue;
  const color=o.state==='historical'?'#7e878b':o.confirmed?'#2fbf93':'#e0a33a';
  ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.lineWidth=1.5;ctx.strokeStyle=color;
  if(o.confirmed&&o.state!=='historical'){ctx.fillStyle=color;ctx.fill();}ctx.stroke();}
 live.forEach((o,i)=>{const [x,y]=px([o.x,o.y]);if(x<-10||y<-10||x>r.width+10||y>r.height+10)return;
  const color=detectionColor(o);
  ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.lineWidth=2;ctx.strokeStyle=color;ctx.stroke();
  ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
  if(r.width<240)return;   // small preview: markers only
  const text=labels[o.label]||o.label;ctx.font='700 9px sans-serif';const tw=ctx.measureText(text).width+8;
  const tx=Math.max(0,Math.min(r.width-tw,x+8)),ty=Math.max(11,y-6);ctx.fillStyle=color;ctx.fillRect(tx,ty-9,tw,13);ctx.fillStyle='#0d1f19';ctx.fillText(text,tx+4,ty);});
 if(pose){const [x,y]=px([pose.x,pose.y]);ctx.save();ctx.translate(x,y);ctx.rotate(robotScreenAngle(pose.yaw,a));
  ctx.fillStyle=poseOrange?'#e8892b':'#2f8fe0';ctx.strokeStyle='#fff';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(10,0);ctx.lineTo(-6,-6);ctx.lineTo(-3,0);ctx.lineTo(-6,6);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();
  ctx.font='600 8px sans-serif';ctx.fillStyle='#9fb4bf';ctx.fillText(`반경 ${OBJMAP_RADIUS_M} m`,6,12);}
}

// ---- NAV2 VIEW in the RGB-D strip (2026-12-03): global costmap around the robot, path, footprint ----
let nav2Cost=null,nav2CostImg=new Image(),nav2CostAt=0,nav2CostPending=false;
async function refreshNav2Mini(){
 if(nav2CostPending||document.hidden||performance.now()-nav2CostAt<900)return;
 nav2CostPending=true;nav2CostAt=performance.now();
 try{const d=await api('/api/nav2/costmap?r='+OBJMAP_RADIUS_M);
  if(d&&d.png){nav2Cost=d;const img=new Image();img.onload=()=>{nav2CostImg=img;drawNav2Mini();};img.src='data:image/png;base64,'+d.png;}
  else{nav2Cost=d||null;drawNav2Mini();}}
 catch(e){nav2Cost={error:String(e.message||e)};drawNav2Mini();}
 finally{nav2CostPending=false;}
}
function drawNav2Mini(){
 const c=$('nav2-mini'),empty=$('nav2-empty'),count=$('nav2-count');if(!c||!empty)return;
 const r=c.getBoundingClientRect();if(!r.width||!r.height)return;
 const dpr=devicePixelRatio||1;c.width=Math.round(r.width*dpr);c.height=Math.round(r.height*dpr);
 const ctx=c.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#17252a';ctx.fillRect(0,0,r.width,r.height);
 const d=nav2Cost;if(!d||!d.png||!nav2CostImg.naturalWidth){empty.hidden=false;empty.textContent=d?.error||'주행 연결 시 Nav2 비용 지도 표시';count.hidden=true;return;}
 empty.hidden=true;
 const pose=nav?.pose||nav?.pose_unconfirmed||(d.robot.from_tf?d.robot:null),cx=pose?pose.x:d.robot.x,cy=pose?pose.y:d.robot.y;
 const S=Math.min(r.width,r.height)/(2*OBJMAP_RADIUS_M);   // px per metre, north up
 const px=p=>[r.width/2+(p[0]-cx)*S,r.height/2-(p[1]-cy)*S];
 const [ix,iy]=px([d.x0,d.y0+d.size*d.res]);
 ctx.save();ctx.imageSmoothingEnabled=false;ctx.drawImage(nav2CostImg,ix,iy,d.size*d.res*S,d.size*d.res*S);ctx.restore();
 const path=nav?.active_path?.length?nav.active_path:nav?.preview?.path;
 if(path?.length){ctx.strokeStyle='#38d39f';ctx.lineWidth=2;ctx.beginPath();path.forEach((p,i)=>{const [x,y]=px(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
 if(pose){const fp=d.footprint||{},poly=fp.polygon;ctx.save();const [x,y]=px([pose.x,pose.y]);ctx.translate(x,y);ctx.rotate(-pose.yaw);
  if(poly?.length){const pad=fp.padding||0;ctx.beginPath();poly.forEach((q,i)=>{const sx=Math.sign(q[0])*(Math.abs(q[0])+pad)*S,sy=-Math.sign(q[1])*(Math.abs(q[1])+pad)*S;i?ctx.lineTo(sx,sy):ctx.moveTo(sx,sy);});ctx.closePath();
   ctx.strokeStyle='#7cc4ff';ctx.setLineDash([3,2]);ctx.lineWidth=1.2;ctx.stroke();ctx.setLineDash([]);
   ctx.beginPath();poly.forEach((q,i)=>{const sx=q[0]*S,sy=-q[1]*S;i?ctx.lineTo(sx,sy):ctx.moveTo(sx,sy);});ctx.closePath();ctx.strokeStyle='#7cc4ff';ctx.lineWidth=1.5;ctx.stroke();}
  ctx.fillStyle=nav?.pose?'#2f8fe0':'#e8892b';ctx.strokeStyle='#fff';ctx.lineWidth=1.2;ctx.beginPath();ctx.moveTo(8,0);ctx.lineTo(-5,-5);ctx.lineTo(-2,0);ctx.lineTo(-5,5);ctx.closePath();ctx.fill();ctx.stroke();ctx.restore();}
 ctx.font='600 8px sans-serif';ctx.fillStyle='#9fb4bf';ctx.fillText(`반경 ${OBJMAP_RADIUS_M} m · ${d.age_s}초 전`,6,12);
 count.hidden=!d.live_obstacle_cells;count.textContent=`센서 장애물 ${(d.live_obstacle_cells*d.res*d.res).toFixed(2)} m²`;
}

let gpuCapPending=false;
function renderGpuCap(g){
 const box=$('gpu-cap');if(!box)return;
 if(!g?.available){$('gpu-cap-value').textContent='—';$('gpu-cap-note').textContent=g?.message||'GPU 정보를 기다리고 있습니다.';box.classList.add('memory-stale');return;}
 box.classList.remove('memory-stale');
 const capped=g.preset!=='off';
 $('gpu-cap-value').textContent=capped?g.max_mhz+' MHz':'제한 없음';
 $('gpu-cap-fill').style.width=Math.min(100,100*g.max_mhz/Math.max(1,g.original_mhz))+'%';
 $('gpu-cap-fill').style.background=capped?'#c68c36':'#358b70';
 $('gpu-cap-mode').textContent=capped?'상한 적용 중 · '+g.max_mhz+' / '+g.original_mhz+' MHz':'제한 없음 · 최대 '+g.max_mhz+' MHz';
 if(!gpuCapPending)$('gpu-cap-note').textContent=g.helper_installed?g.note:'도우미 미설치 · control_center/system/install-gpu-cap.bash를 sudo로 실행하세요.';
 $('gpu-cap-meta').textContent=[g.cur_mhz<=g.max_mhz?'현재 '+g.cur_mhz+' MHz':'',capped&&g.set_at?g.set_at.slice(11,16)+' '+(g.by||'')+' 설정':'',g.external_change?'다른 곳에서 클럭이 바뀜':''].filter(Boolean).join(' · ');
 const wrap=$('gpu-cap-buttons'),sig=g.preset+'|'+gpuCapPending+'|'+g.helper_installed;
 if(wrap.dataset.sig===sig)return;
 wrap.dataset.sig=sig;wrap.replaceChildren();
 for(const p of g.presets){
  const b=document.createElement('button');b.type='button';b.textContent=p.label;b.className=p.id===g.preset?'active':'';
  b.disabled=gpuCapPending||!g.helper_installed||p.id===g.preset;
  b.onclick=async e=>{e.preventDefault();gpuCapPending=true;renderGpuCap(g);
   try{await post('gpu-cap',{preset:p.id});$('gpu-cap-note').textContent=p.id==='off'?'상한을 해제했습니다.':p.label+' MHz 상한을 걸었습니다.';}
   catch(err){$('gpu-cap-note').textContent=err.message;}
   finally{gpuCapPending=false;await poll();}};
  wrap.append(b);}
}
