(()=>{
const $=s=>document.querySelector(s),c=$('#armCanvas'),ctx=c.getContext('2d');let data=null,yaw=-.8,elevation=.48,drag=null,returnData=null;
const colors=['#a4f0cf','#80b6ff','#d4a5ff','#ffc17d','#fa95ba','#f0df86'];
const rad=d=>d*Math.PI/180,fmt=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):'—';
function project(p){const x=Math.cos(yaw)*p[0]-Math.sin(yaw)*p[1],d=Math.sin(yaw)*p[0]+Math.cos(yaw)*p[1],z=p[2]-.25;return [c.clientWidth/2+x*scale(),c.clientHeight*.55+(d*Math.sin(elevation)-z*Math.cos(elevation))*scale()]}
function scale(){return Math.min(c.clientWidth*.85,c.clientHeight*1.35)}
function line(a,b,color,width=1,dash=[]){const p=project(a),q=project(b);ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();ctx.setLineDash([])}
function text(p,t,color='#92a2b9',dx=6,dy=-6){const a=project(p);ctx.fillStyle=color;ctx.font='11px system-ui';ctx.fillText(t,a[0]+dx,a[1]+dy)}
function skeleton(k,ghost=false){const p=k.points_m;for(let i=0;i<p.length-1;i++)line(p[i],p[i+1],ghost?'#8191a0':colors[Math.max(0,i-1)],ghost?2:9,ghost?[5,4]:[]);if(ghost)return;
 p.slice(1).forEach((v,i)=>{const [x,y]=project(v);ctx.fillStyle=colors[i];ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fill();text(v,'J'+(i+1),colors[i],8,i%2?-12:18);const axis=k.joint_axes[i];line(v,v.map((x,j)=>x+axis[j]*.045),colors[i],2)});
 const o=k.flange_xyz_m,R=k.flange_rotation;['#ff8189','#a4f0cf','#80b6ff'].forEach((color,i)=>{const end=o.map((x,j)=>x+R[j][i]*.075);line(o,end,color,2);text(end,['Xf','Yf','Zf'][i],color)});
}
function draw(){const rect=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;if(c.width!==Math.round(rect.width*dpr)||c.height!==Math.round(rect.height*dpr)){c.width=Math.round(rect.width*dpr);c.height=Math.round(rect.height*dpr)}ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,rect.width,rect.height);
 for(let i=-5;i<=5;i++){const a=i*.1;line([a,-.5,0],[a,.5,0],'#233144');line([-.5,a,0],[.5,a,0],'#233144')}
 for(const [i,col] of ['#ff8189','#a4f0cf','#80b6ff'].entries()){const p=[0,0,0];p[i]=.15;line([0,0,0],p,col,2);text(p,['X','Y','Z'][i],col)}
 if(returnData?.plan?.preview){
 const path=returnData.plan.preview;
 for(let i=0;i<path.length;i+=5)skeleton({points_m:path[i]},true);
 const index=Math.round(Number($('#returnStep').value)/100*(path.length-1));
 const chain=path[index];for(let i=0;i<chain.length-1;i++)line(chain[i],chain[i+1],'#f8b66a',4);
}
 if(data?.reference_kinematics)skeleton(data.reference_kinematics,true);if(data?.kinematics)skeleton(data.kinematics);
 ctx.fillStyle='#92a2b9';ctx.font='11px system-ui';ctx.fillText('base_link · 1 grid = 0.10 m',16,24);if(!data?.connected){ctx.fillStyle='#f8b66a';ctx.fillText('실시간 관절 데이터 대기 / 연결 끊김',16,45)}
}
c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;elevation=Math.max(-1.4,Math.min(1.55,elevation+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()};c.onpointerup=c.onpointercancel=()=>drag=null;
document.querySelectorAll('[data-armview]').forEach(b=>b.onclick=()=>{[yaw,elevation]=({iso:[-.8,.48],top:[0,Math.PI/2],front:[0,0],side:[Math.PI/2,0]})[b.dataset.armview];draw()});new ResizeObserver(draw).observe(c);
$('#saveDefault').onclick=async()=>{if(!data?.capture_ready)return;if(!confirm('현재 J1~J6를 default 자세로 저장할까요? 기존 저장값이 있으면 덮어씁니다. 팔은 움직이지 않습니다.'))return;try{const r=await fetch('/api/arm/default',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});const d=await r.json();if(!r.ok)throw Error(d.error);$('#armSaveNote').textContent='default 자세 저장 완료 · 이동은 실행하지 않았습니다.'}catch(e){$('#armSaveNote').textContent=e.message}};

let returnActive=false,returnRequest=false;
async function request(path,payload={}){const r=await fetch('/api/return/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:AbortSignal.timeout(9000)});const d=await r.json();if(!r.ok)throw Error(d.error||'복귀 요청 실패');return d}
$('#returnStep').oninput=draw;
$('#returnPreview').onclick=async()=>{try{$('#returnPreview').disabled=true;$('#returnReason').textContent='경로 준비 중…';await request('preview')}catch(e){$('#returnReason').textContent=e.message}finally{$('#returnPreview').disabled=false}};
$('#returnExecute').onclick=async()=>{if(!returnData?.plan?.checked)return;if(!confirm('검증된 경로로 실제 팔을 이동합니다. 주변 공간과 물리 비상정지를 확인했나요?'))return;try{await request('execute',{plan_id:returnData.plan.id});returnActive=true}catch(e){$('#returnReason').textContent=e.message}};
$('#returnCancel').onclick=async()=>{returnActive=false;try{await request('cancel')}catch(e){$('#returnReason').textContent='취소 전달 실패 · 물리 비상정지를 확인하세요.'}};
setInterval(async()=>{if(!returnActive||returnRequest)return;returnRequest=true;try{await request('heartbeat')}catch(e){returnActive=false}finally{returnRequest=false}},200);
function cancelReturn(){if(returnActive){returnActive=false;fetch('/api/return/cancel',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}',keepalive:true}).catch(()=>{})}}
window.addEventListener('blur',cancelReturn);window.addEventListener('pagehide',cancelReturn);document.addEventListener('visibilitychange',()=>{if(document.hidden)cancelReturn()});
window.updateReturn=r=>{if(!r)return;returnData=r;const running=r.executing;const names={idle:'대기',planning:'계획 중',blocked:'실행 잠김',ready:'계획 검증 완료',starting:'실행 준비',executing:'복귀 중',settling:'도착 확인',arrived:'도착 확인 완료',cancelled:'취소됨',failed:'실패'};$('#returnState').textContent=names[r.state]||r.state;$('#returnReason').textContent=r.reason+(r.plan?' · 예상 '+r.plan.duration.toFixed(1)+'초':'');$('#returnExecute').disabled=!(r.state==='ready'&&r.plan?.checked&&r.blockers.length===0);$('#returnPreview').disabled=running||r.state==='planning'||!data?.capture_ready||!data?.reference;$('#returnStep').disabled=!r.plan;$('#returnBlockers').replaceChildren();for(const text of r.blockers){const li=document.createElement('li');li.textContent=text;$('#returnBlockers').append(li)}if(!running)returnActive=false;draw()};

window.updateArm=a=>{if(!a)return;data=a;$('#armConnection').textContent=a.connected?'CAN 수신 중 · '+a.interface:'팔 연결 대기 · '+a.interface;$('#armConnection').style.color=a.connected?'#a4f0cf':'#f8b66a';$('#armJoints').replaceChildren();a.joints_deg.forEach((q,i)=>{const box=document.createElement('div');box.className='jointcard';const title=document.createElement('label');title.textContent='J'+(i+1);title.style.color=colors[i];const angle=document.createElement('strong');angle.textContent=fmt(q,2)+'°';const progress=document.createElement('progress');progress.max=100;const [lo,hi]=a.limits_deg[i];progress.value=q===null?0:Math.max(0,Math.min(100,(q-lo)/(hi-lo)*100));const limit=document.createElement('small');limit.textContent=fmt(lo,0)+'° … '+fmt(hi,0)+'°';box.append(title,angle,progress,limit);$('#armJoints').append(box)});
 const status=a.status;const modes=['대기','CAN 제어','티칭','이더넷','Wi-Fi','리모컨','연동 티칭','궤적'];$('#armMode').textContent=status?(modes[status.control_mode]||status.control_mode)+' / 상태 '+status.arm_status+' / 오류 0x'+status.error_code.toString(16):'—';$('#armRx').textContent=a.rx_count.toLocaleString()+' frames · '+(a.age===null?'—':a.age+'s');
 $('#flangeXYZ').textContent=a.kinematics?a.kinematics.flange_xyz_m.map(v=>fmt(v*1000,1)).join(' / ')+' mm':'—';
 $('#reportedXYZ').textContent=a.reported_pose.xyz_m.map(v=>v===null?'—':fmt(v*1000,1)).join(' / ')+' mm';
 $('#armGripper').textContent=a.gripper?(a.gripper.position_valid?fmt(a.gripper.value*(a.gripper.unit==='m'?1000:1),1)+(a.gripper.unit==='m'?' mm':'°'):(a.gripper.position_reason||'개방폭 미확인'))+' · 상태 '+a.gripper.status+(a.gripper_age>1?' (지연)':''):'—';
 $('#saveDefault').disabled=!a.capture_ready;$('#armSaveNote').textContent=a.capture_reason;$('#defaultState').textContent=a.reference?'저장됨 · '+a.reference.saved_at:'아직 저장된 default 자세가 없습니다.';
 $('#defaultDifference').textContent=a.reference&&a.connected?'최대 관절 차이 '+fmt(Math.max(...a.joints_deg.map((q,i)=>Math.abs(q-a.reference.joints_deg[i]))),2)+'°':'원하는 자세에서 저장하세요. 복귀 실행 기능은 아직 없습니다.';
 draw();};draw();
})();
