'use strict';
const $ = id => document.getElementById(id);
const colors = ['#9ae9c5','#70b6ff','#e7bd7f','#c89dfa','#f28e9a','#6ed9e4'];
const prefix = location.pathname.startsWith('/default') ? '/default' : '';
let state, result = null, busy = false, shownJob = null, loaded = false, dirty = false;
for(let i=0;i<6;i++){
  const row = document.createElement('div'); row.className='jointrow';
  row.innerHTML=`<label>J${i+1}</label><input id="start${i}" type="number" step="any" required aria-label="J${i+1} 시작 각도"><input id="goal${i}" type="number" step="any" required aria-label="J${i+1} 목표 각도">`;
  $('jointInputs').append(row);
  const legend=document.createElement('span'); legend.textContent=`J${i+1}`; legend.style.color=colors[i]; $('legend').append(legend);
}
async function api(path, data){
  const endpoint = path === '/api/login' ? path : prefix+path;
  const response=await fetch(endpoint,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const value=await response.json();
  if(!response.ok){if(response.status===401){$('loginPanel').hidden=false;$('workspace').hidden=true;}throw Error(value.error||'요청 실패');}
  return value;
}
function setAngles(prefix,values){values.forEach((x,i)=>$(prefix+i).value=Number(x.toFixed(6)));}
function payload(){return {start_encoder_deg:Array.from({length:6},(_,i)=>Number($('start'+i).value)),goal_encoder_deg:Array.from({length:6},(_,i)=>Number($('goal'+i).value)),max_velocity_rad_s:Number($('speed').value)};}
function invalidate(){dirty=true;result=null;$('step').disabled=true;$('download').hidden=true;['duration','samples','peak','stepTime'].forEach(x=>$(x).textContent='—');$('jobState').textContent='입력 변경';$('jobMessage').textContent='변경한 입력으로 경로를 다시 계산하세요.';draw();}
function fieldsDisabled(value){busy=value;$('poseFields').disabled=value;}
function accept(data){
  state=data;$('loginPanel').hidden=true;$('workspace').hidden=false;
  if(!loaded){
    loaded=true;setAngles('goal',data.settings.goal_encoder_deg);setAngles('start',data.settings.goal_encoder_deg);
    $('start0').value=Number(data.settings.goal_encoder_deg[0])+5;
    $('speed').value=data.settings.max_velocity_rad_s;
    data.limits_encoder_deg.forEach(([lo,hi],i)=>['start','goal'].forEach(p=>{$(p+i).min=lo;$(p+i).max=hi;$(p+i).title=`${lo.toFixed(2)}° ~ ${hi.toFixed(2)}°`;}));
    $('source').textContent=data.source;
  }
  const job=data.job;
  if(job){
    const working=['queued','running'].includes(job.status);fieldsDisabled(working);
    if(working||(!dirty&&shownJob!==job.id)){
      $('jobState').textContent={queued:'준비 중',running:'계산 중',completed:'계산 완료',failed:'계산 실패'}[job.status];
      $('jobMessage').textContent=job.message;
      $('log').hidden=false;
    }
    if(job.status==='completed'&&shownJob!==job.id&&!dirty){
      shownJob=job.id;result=job.result;
      // On reload, show the exact inputs of the displayed result, not another saved configuration.
      setAngles('start',result.start_encoder_deg);setAngles('goal',result.goal_encoder_deg);$('speed').value=job.settings.max_velocity_rad_s;
      $('duration').textContent=`${result.duration_s.toFixed(2)} s`;$('samples').textContent=result.samples;
      $('peak').textContent=`${result.peak_speed_rad_s.toFixed(3)} rad/s`;
      $('step').max=result.preview.length-1;$('step').value=0;$('step').disabled=false;$('download').hidden=false;
    }
  }
  draw();
}
$('loginForm').addEventListener('submit',async event=>{event.preventDefault();$('loginError').textContent='';try{await api('/api/login',{code:$('code').value});$('code').value='';accept(await api('/api/state'));}catch(e){$('loginError').textContent=e.message;}});
$('poseForm').addEventListener('input',invalidate);
$('example').onclick=()=>{const q=payload().goal_encoder_deg;const upper=state.limits_encoder_deg[0][1];q[0]+=q[0]+5<=upper?5:-5;setAngles('start',q);invalidate();};
$('baseline').onclick=()=>{setAngles('goal',state.baseline_encoder_deg);invalidate();$('saveNote').textContent='원래 default를 불러왔습니다. 저장하려면 목표 설정 저장을 누르세요.';};
$('save').onclick=async()=>{if(!$('poseForm').reportValidity())return;$('error').textContent='';try{const p=payload();await api('/api/settings',p);$('saveNote').textContent='목표 관절각과 계획 속도를 저장했습니다. 로봇 이동 없음.';}catch(e){$('error').textContent=e.message;}};
$('poseForm').addEventListener('submit',async event=>{event.preventDefault();if(busy)return;$('error').textContent='';invalidate();fieldsDisabled(true);try{await api('/api/plan',payload());dirty=false;shownJob=null;accept(await api('/api/state'));}catch(e){fieldsDisabled(false);$('error').textContent=e.message;}});
$('step').oninput=draw;$('view').onchange=draw;window.addEventListener('resize',draw);
function canvas(id){const c=$(id),width=c.clientWidth,height=c.clientHeight,dpr=window.devicePixelRatio||1;if(!width)return null;c.width=width*dpr;c.height=height*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);return {ctx,width,height};}
function arm(){const v=canvas('arm');if(!v)return;const {ctx,width:w,height:h}=v;ctx.fillStyle='#819aa5';ctx.font='12px system-ui';
  if(!result){ctx.textAlign='center';ctx.fillText(busy?'GPU에서 경로를 계산하고 있습니다…':'경로를 계산하면 자세를 확인할 수 있습니다.',w/2,h/2);return;}
  const frame=result.preview[Number($('step').value)];$('stepTime').textContent=`${frame.time_s.toFixed(2)} s`;
  const mode=$('view').value;const project=p=>mode==='side'?[p[0],p[2]]:mode==='top'?[p[0],p[1]]:[.72*(p[0]-p[1]),p[2]-.32*(p[0]+p[1])];
  const all=result.preview.flatMap(f=>f.points.map(project));const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
  const loX=Math.min(...xs)-.05,hiX=Math.max(...xs)+.05,loY=Math.min(...ys)-.05,hiY=Math.max(...ys)+.05;
  const scale=Math.min((w-60)/(hiX-loX),(h-40)/(hiY-loY));const center=[(loX+hiX)/2,(loY+hiY)/2];
  const point=p=>{const [x,y]=project(p);return [w/2+(x-center[0])*scale,h/2-(y-center[1])*scale];};
  ctx.strokeStyle='#24343d';ctx.lineWidth=1;
  for(let y=30;y<h;y+=35){ctx.beginPath();ctx.moveTo(20,y);ctx.lineTo(w-20,y);ctx.stroke();}
  function line(points,color,dashed){ctx.strokeStyle=color;ctx.lineWidth=dashed?2:5;ctx.setLineDash(dashed?[5,5]:[]);ctx.beginPath();points.forEach((p,i)=>{const [x,y]=point(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();ctx.setLineDash([]);if(!dashed){points.forEach((p,i)=>{const[x,y]=point(p);ctx.beginPath();ctx.arc(x,y,i?4:7,0,Math.PI*2);ctx.fillStyle='#13242b';ctx.fill();ctx.strokeStyle=color;ctx.lineWidth=2;ctx.stroke();});}}
  line(result.preview[0].points,'#70b6ff',true);line(frame.points,'#9ae9c5',false);
}
function chart(){const v=canvas('chart');if(!v)return;const {ctx,width:w,height:h}=v;ctx.font='10px system-ui';ctx.fillStyle='#819aa5';if(!result){ctx.fillText('관절각 / 시간',12,20);return;}
  const frames=result.preview,values=frames.flatMap(x=>x.joints_deg);const lo=Math.min(...values)-5,hi=Math.max(...values)+5;const x=t=>38+(w-52)*t/Math.max(.001,result.duration_s),y=a=>h-26-(h-40)*(a-lo)/(hi-lo);
  ctx.strokeStyle='#263b44';ctx.lineWidth=1;for(let n=0;n<4;n++){const a=lo+(hi-lo)*n/3;ctx.beginPath();ctx.moveTo(35,y(a));ctx.lineTo(w-12,y(a));ctx.stroke();ctx.fillStyle='#819aa5';ctx.fillText(`${a.toFixed(0)}°`,3,y(a)+3);}
  for(let j=0;j<6;j++){ctx.strokeStyle=colors[j];ctx.lineWidth=1.7;ctx.beginPath();frames.forEach((f,i)=>i?ctx.lineTo(x(f.time_s),y(f.joints_deg[j])):ctx.moveTo(x(f.time_s),y(f.joints_deg[j])));ctx.stroke();}
  const t=frames[Number($('step').value)].time_s;ctx.strokeStyle='#e8f1f1';ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(x(t),10);ctx.lineTo(x(t),h-23);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#819aa5';ctx.fillText('0 s',35,h-8);ctx.fillText(`${result.duration_s.toFixed(2)} s`,w-55,h-8);
}
function draw(){arm();chart();}
async function poll(){try{accept(await api('/api/state'));$('error').textContent='';}catch(e){if(loaded)$('error').textContent=e.message;}finally{setTimeout(poll,1500);}}
poll();
