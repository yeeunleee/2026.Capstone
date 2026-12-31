'use strict';
const $=id=>document.getElementById(id),I=()=>[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const mul=(a,b)=>{const c=Array(16).fill(0);for(let r=0;r<4;r++)for(let k=0;k<4;k++)for(let j=0;j<4;j++)c[r*4+j]+=a[r*4+k]*b[k*4+j];return c};
const trans=a=>new Float32Array([0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15].map(i=>a[i]));
const sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],norm=a=>{let n=Math.hypot(...a);return a.map(v=>v/(n||1))};
function axisRot(axis,t){let[x,y,z]=axis,c=Math.cos(t),s=Math.sin(t),v=1-c;return [x*x*v+c,x*y*v-z*s,x*z*v+y*s,0,y*x*v+z*s,y*y*v+c,y*z*v-x*s,0,z*x*v-y*s,z*y*v+x*s,z*z*v+c,0,0,0,0,1]}
function frames(q,width){const out={world:I()},v={gripper:width};q.forEach((a,i)=>v['joint'+(i+1)]=a);let pending=[...robotAsset.joints];for(let pass=0;pending.length&&pass<30;pass++){let next=[];for(const j of pending){if(!out[j.parent]){next.push(j);continue}let a=v[j.name]||0;if(j.mimic)a=(v[j.mimic.joint]||0)*j.mimic.multiplier+j.mimic.offset;let d=I();if(j.type==='revolute')d=axisRot(j.axis,a);if(j.type==='prismatic')j.axis.forEach((v,i)=>d[i*4+3]=v*a);out[j.child]=mul(mul(out[j.parent],j.origin),d)}pending=next}return out}
function lookAt(eye,center){let f=norm(sub(center,eye)),s=norm(cross(f,[0,0,1])),u=cross(s,f);return [...s,-dot(s,eye),...u,-dot(u,eye),...f.map(x=>-x),dot(f,eye),0,0,0,1]}
function perspective(aspect){let n=.01,f=20,a=1/Math.tan(.7/2);return [a/aspect,0,0,0,0,a,0,0,0,0,(f+n)/(n-f),2*f*n/(n-f),0,0,-1,0]}
function floats(b64){const raw=atob(b64),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);return new Float32Array(bytes.buffer)}
class Scene{
 constructor(canvas,robot=false){this.canvas=canvas;this.robot=robot;this.gl=canvas.getContext('webgl',{antialias:true,alpha:false});if(!this.gl)throw Error('WebGL을 사용할 수 없습니다');this.center=robot?[.25,0,.12]:[0,0,.7];this.az=robot?-.8:-1.57;this.el=robot?.5:-1.0;this.radius=robot?1.35:1.2;this.meshes=[];this.cloud=null;this.path=null;this.markers=null;this.overlays=[];this.showCloud=true;this.showRobot=true;this.init();this.controls()}
 init(){let g=this.gl;const vs=`attribute vec3 p;attribute vec3 n;attribute vec3 c;uniform mat4 m;uniform mat4 vp;uniform float pointSize;uniform float lit;uniform float alpha;varying vec4 color;void main(){vec3 normal=mat3(m)*n;float light=.45+.55*abs(dot(normalize(normal+vec3(.0001)),normalize(vec3(-.4,-.6,1.))));color=vec4(c*mix(1.,light,lit),alpha);gl_Position=vp*m*vec4(p,1.);gl_PointSize=pointSize;}`;
 const fs=`precision mediump float;varying vec4 color;uniform float roundPoint;void main(){if(roundPoint>.5&&distance(gl_PointCoord,vec2(.5))>.5)discard;gl_FragColor=color;}`;
 const shader=(type,src)=>{let s=g.createShader(type);g.shaderSource(s,src);g.compileShader(s);if(!g.getShaderParameter(s,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(s));return s};this.program=g.createProgram();g.attachShader(this.program,shader(g.VERTEX_SHADER,vs));g.attachShader(this.program,shader(g.FRAGMENT_SHADER,fs));g.linkProgram(this.program);if(!g.getProgramParameter(this.program,g.LINK_STATUS))throw Error(g.getProgramInfoLog(this.program));g.useProgram(this.program);this.a={};for(let name of ['p','n','c'])this.a[name]=g.getAttribLocation(this.program,name);this.u={};for(let name of ['m','vp','pointSize','lit','alpha','roundPoint'])this.u[name]=g.getUniformLocation(this.program,name);g.enable(g.DEPTH_TEST);g.enable(g.BLEND);g.blendFunc(g.SRC_ALPHA,g.ONE_MINUS_SRC_ALPHA);const grid=[];for(let i=-10;i<=10;i++){let v=i*.1;grid.push(-1,v,0,1,v,0,v,-1,0,v,1,0)}this.grid=this.buffer(grid);this.gridCount=grid.length/3}
 buffer(values){const g=this.gl,b=g.createBuffer();g.bindBuffer(g.ARRAY_BUFFER,b);g.bufferData(g.ARRAY_BUFFER,values instanceof Float32Array?values:new Float32Array(values),g.STATIC_DRAW);return b}
 geometry(vertices,normals=null,colors=null){return {p:this.buffer(vertices),n:normals?this.buffer(normals):null,c:colors?this.buffer(colors):null,count:vertices.length/3}}
 deleteGeometry(o){if(o)for(let k of ['p','n','c'])if(o[k])this.gl.deleteBuffer(o[k])}
 points(points,colors){this.deleteGeometry(this.cloud);this.cloud=this.geometry(points.flat(),null,colors.flat().map(v=>v/255))}
 setPath(path){this.deleteGeometry(this.path);this.path=this.geometry(path.flatMap(w=>[w.T_B_E[3],w.T_B_E[7],w.T_B_E[11]]))}
 marker(point){this.deleteGeometry(this.markers);this.markers=this.geometry(point)}
 setOverlays(items){for(const item of this.overlays)this.deleteGeometry(item.geometry);this.overlays=items.filter(item=>item.points?.length).map(item=>({...item,geometry:this.geometry(item.points.flat())}))}
 controls(){let down=null;const c=this.canvas;c.onpointerdown=e=>{down=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>down=null;c.onpointermove=e=>{if(!down)return;let dx=e.clientX-down[0],dy=e.clientY-down[1];down=[e.clientX,e.clientY];if(e.shiftKey){this.center[0]-=dx*this.radius*.001;this.center[2]+=dy*this.radius*.001}else{this.az-=dx*.008;this.el=Math.max(-1.45,Math.min(1.45,this.el+dy*.008))}};c.addEventListener('wheel',e=>{e.preventDefault();this.radius=Math.max(.12,Math.min(5,this.radius*Math.exp(e.deltaY*.001)))},{passive:false})}
 attribute(name,buffer,fallback){let g=this.gl,loc=this.a[name];if(buffer){g.bindBuffer(g.ARRAY_BUFFER,buffer);g.enableVertexAttribArray(loc);g.vertexAttribPointer(loc,3,g.FLOAT,false,0,0)}else{g.disableVertexAttribArray(loc);g.vertexAttrib3fv(loc,fallback)}}
 drawGeometry(obj,mode,model=I(),color=[.7,.8,.9],lit=0,alpha=1,size=2){if(!obj||!obj.count)return;const g=this.gl;this.attribute('p',obj.p,[0,0,0]);this.attribute('n',obj.n,[0,0,1]);this.attribute('c',obj.c,color);g.uniformMatrix4fv(this.u.m,false,trans(model));g.uniform1f(this.u.lit,lit);g.uniform1f(this.u.alpha,alpha);g.uniform1f(this.u.pointSize,size*(devicePixelRatio||1));g.uniform1f(this.u.roundPoint,mode===g.POINTS?1:0);g.drawArrays(mode,0,obj.count)}
 robotAt(q,width,alpha=1){let f=frames(q,width);for(let mesh of this.meshes)if(f[mesh.link])this.drawGeometry(mesh,gEnum(this,'TRIANGLES'),mul(f[mesh.link],mesh.origin),mesh.color,1,alpha)}
 render(q,width,start=null){let c=this.canvas,g=this.gl,dpr=Math.min(devicePixelRatio||1,2),w=Math.floor(c.clientWidth*dpr),h=Math.floor(c.clientHeight*dpr);if(c.width!==w||c.height!==h){c.width=w;c.height=h}g.viewport(0,0,w,h);g.clearColor(.058,.084,.115,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);g.useProgram(this.program);let eye=[this.center[0]+this.radius*Math.cos(this.el)*Math.cos(this.az),this.center[1]+this.radius*Math.cos(this.el)*Math.sin(this.az),this.center[2]+this.radius*Math.sin(this.el)];g.uniformMatrix4fv(this.u.vp,false,trans(mul(perspective(w/h),lookAt(eye,this.center))));if(this.robot){this.drawGeometry({p:this.grid,count:this.gridCount},g.LINES,I(),[.16,.22,.29]);if(this.showRobot){if(start){g.depthMask(false);this.robotAt(start,width,.15);g.depthMask(true)}this.robotAt(q,width)}}if(this.showCloud)this.drawGeometry(this.cloud,g.POINTS,I(),[.7,.8,.9],0,1,1.6);this.drawGeometry(this.path,g.LINE_STRIP,I(),[.35,1.,.63],0,1,2);this.drawGeometry(this.markers,g.POINTS,I(),[1.,.85,.3],0,1,10);g.disable(g.DEPTH_TEST);for(const item of this.overlays)this.drawGeometry(item.geometry,g[item.mode||'LINES'],I(),item.color,0,1,item.size||4);g.enable(g.DEPTH_TEST);const axes=this.geometry([0,0,0,.12,0,0,0,0,0,0,.12,0,0,0,0,0,0,.12],null,[1,.3,.3,1,.3,.3,.3,1,.4,.3,1,.4,.3,.5,1,.3,.5,1]);this.drawGeometry(axes,g.LINES);this.deleteGeometry(axes)}
}
const gEnum=(scene,name)=>scene.gl[name];
let robotAsset,state,plan,robotScene,cloudScene,playing=false,progress=0,lastTime=0,initialized=false;
const goalInputs=[],jointInputs=[];
for(const [i,name]of ['X','Y','Z','Roll','Pitch','Yaw'].entries()){let label=document.createElement('label');label.textContent=name;let input=document.createElement('input');input.type='number';input.step=i<3?'.005':'1';input.value='0';label.append(input);$('goalFields').append(label);goalInputs.push(input)}
for(let i=0;i<6;i++){let label=document.createElement('label');label.textContent='J'+(i+1)+' °';let input=document.createElement('input');input.type='number';input.step='1';input.value='0';label.append(input);$('jointFields').append(label);jointInputs.push(input)}
async function api(path,body){const r=await fetch(path,{signal:AbortSignal.timeout(8000),...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})}),data=await r.json();if(!r.ok)throw Error(data.error||r.statusText);return data}
function usePlan(value){plan=value;robotScene.setPath(plan.path);progress=0;playing=true;$('play').textContent='❚❚ 일시정지';$('planStatus').textContent='IK/관절 제한 확인 · 충돌 미검증 · 화면 미리보기 전용';$('planStatus').classList.remove('error');$('pathInfo').textContent=`${plan.path.length} waypoints\n${plan.method}\n시작 자세: ${plan.q_source==='measured_feedback'?'관측한 관절값':'설정값 (실측 아님)'}\n모터 명령 전송: 없음`;jointInputs.forEach((e,i)=>e.value=(plan.q_goal[i]*180/Math.PI).toFixed(1))}
async function requestPlan(body){try{usePlan(await api('/api/plan',body))}catch(e){$('planStatus').textContent=e.message;$('planStatus').classList.add('error')}}
$('goalForm').onsubmit=e=>{e.preventDefault();requestPlan({flange_goal:goalInputs.map((v,i)=>Number(v.value)*(i<3?1:Math.PI/180))})};
$('jointPlan').onclick=()=>requestPlan({joint_goal:jointInputs.map(e=>Number(e.value)*Math.PI/180)});
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'❚❚ 일시정지':'▶ 경로 재생'};
$('scrub').oninput=e=>{progress=Number(e.target.value)/1000;playing=false;$('play').textContent='▶ 경로 재생'};
$('resetView').onclick=()=>{robotScene.center=[.25,0,.12];robotScene.az=-.8;robotScene.el=.5;robotScene.radius=1.35};
$('reference').onclick=async()=>{try{await api('/api/reference',{});$('inspectionReadout').textContent='현재 마커 위치를 비교 기준으로 고정했습니다.'}catch(e){$('inspectionReadout').textContent=e.message}};
$('inspectReset').onclick=()=>$('resetView').click();
$('focusMarker').onclick=()=>{const m=state?.inspection;if(m?.visible){robotScene.center=m.position_base_m.slice();robotScene.radius=.32;robotScene.az=-.8;robotScene.el=.8}};
$('showCloud').onchange=e=>robotScene.showCloud=e.target.checked;
$('showRobot').onchange=e=>robotScene.showRobot=e.target.checked;
for(const [id,path]of [['sceneReference','/api/scene-reference'],['sceneSample','/api/scene-sample']])$(id).onclick=async()=>{try{const r=await api(path,{});$('sceneAction').textContent='저장: '+r.saved}catch(e){$('sceneAction').textContent=e.message}};
$('sceneReset').onclick=()=>$('resetView').click();
$('sceneShowRobot').onchange=e=>robotScene.showRobot=e.target.checked;
function updateSceneInspection(s){
 document.body.classList.add('inspectionMode');plan=null;playing=false;
 $('goalPanel').hidden=true;$('playback').hidden=true;$('inspectionPanel').hidden=true;$('scenePanel').hidden=false;
 $('robotTitle').textContent='PiPER · CAD 카메라 위치 · 실제 점군';
 $('robotLegend').innerHTML='<i class="orange"></i>관절 피드백 기반 모델 <i class="markerReference"></i>청록색 기준 점군 <i class="cameraFrame"></i>카메라 시야';
 $('robotHint').textContent='드래그: 회전 · Shift+드래그: 이동 · 휠: 확대. 격자는 로봇 베이스 z=0, 간격 10cm입니다.';
 $('cloudHint').textContent='오른쪽: 카메라 좌표 점군. 가운데: CAD 보정으로 변환한 베이스 좌표 점군.';
 $('pathTitle').textContent='검사에 사용하는 설정';
 $('pathInfo').textContent=s.handeye_file+'\n이전 팔의 관절 영점 오프셋: 적용 안 함\nRGB 영상을 클릭하면 카메라·베이스 XYZ를 확인할 수 있습니다.\n다른 자세에서도 고정 물체의 모서리와 표면이 유지되는지 비교하세요.';
 const m=s.inspection||{},c=m.cloud_comparison,items=[{points:m.camera_lines,color:[.74,.62,1]}];
 if($('sceneShowReference').checked&&m.reference_points?.length)items.unshift({points:m.reference_points,color:[.25,.9,.95],mode:'POINTS',size:1});
 robotScene.setOverlays(items);
 const lines=[s.registration_available?(m.stationary?'팔 정지 확인 · 저장 가능':'팔을 1~2초 멈춰 주세요'):'카메라·관절 피드백 대기 중'];
 const exceeded=(s.robot?.nominal_limit_excess_deg||[]).map((v,i)=>v>.01?`J${i+1} ${v.toFixed(2)}°`:null).filter(Boolean);
 if(exceeded.length)lines.push('명목 관절범위 초과: '+exceeded.join(', ')+' · 측정값 그대로 표시');
 if(m.camera_position_base_m)lines.push('카메라 위치 [m]: '+m.camera_position_base_m.map(x=>x.toFixed(4)).join(', '));
 if(m.reference_points?.length){
  lines.push('기준 대비 최대 관절 변화: '+m.joint_change_max_deg.toFixed(1)+'°');
  if(c?.available)lines.push(`30mm 이내 겹침 ${c.overlap_percent.toFixed(1)}% · 최근접 거리 중앙값 ${c.median_mm.toFixed(1)}mm / 95%값 ${c.p95_mm.toFixed(1)}mm`);
  else lines.push('겹치는 표면 부족 · 기준 장면이 보이도록 자세를 조절하세요');
  lines.push('추가 정렬 없이 비교 · 위 수치는 절대 보정 정확도가 아닙니다.');
 }else lines.push('먼저 정지한 장면을 기준으로 저장하세요.');
 lines.push('저장한 자세: '+(m.sample_count||0));
 $('sceneReadout').textContent=lines.join('\n');
 const ready=s.registration_available&&m.stationary&&(s.age_s??0)<1.5;
 $('sceneReference').disabled=!ready;$('sceneSample').disabled=!ready||!m.reference_points?.length;
}
function updateInspection(s){
 if(!s.inspect_handeye)return;
 if(s.markerless){updateSceneInspection(s);return;}
 document.body.classList.add('inspectionMode');plan=null;playing=false;
 $('goalPanel').hidden=true;$('playback').hidden=true;$('inspectionPanel').hidden=false;
 $('robotTitle').textContent='로봇 · 카메라 · 점군 · 고정 마커';
 $('robotLegend').innerHTML='<i class="orange"></i>실제 로봇 <i class="markerCurrent"></i>현재 마커 <i class="markerReference"></i>기준 마커 (점선) <i class="cameraFrame"></i>카메라 시야';
 $('robotHint').textContent='드래그: 회전 · Shift+드래그: 이동 · 휠: 확대. 실제 관절 피드백으로 자세를 표시합니다.';
 $('cloudHint').textContent='오른쪽은 카메라 좌표의 원본 점군, 가운데는 hand-eye를 적용한 베이스 좌표 점군입니다.';
 $('pathTitle').textContent='겹쳐보기 안내';
 $('pathInfo').textContent='마커를 고정한 채 팔 자세를 바꿔보세요.\n현재 마커와 점선 기준의 위치가 일치하는지 확인합니다.\n빨간 선과 점은 기준에서의 이동과 최근 관측 위치입니다.\n이 화면은 보정의 검증 상태를 변경하지 않습니다.';
 const m=s.inspection||{},items=[{points:m.camera_lines,color:[.74,.62,1]}];
 if(m.reference_lines?.length)items.push({points:m.reference_lines,color:[.3,.88,.93]});
 if(m.visible){items.push({points:m.current_lines,color:[1,.83,.28]},{points:m.delta_line,color:[1,.35,.35]},{points:m.history,color:[1,.45,.4],mode:'POINTS',size:3});}
 robotScene.setOverlays(items);
 const lines=[m.visible?'마커 ID 582 검출됨':'마커 미검출 · 네 모서리와 흰 여백을 확인하세요'];
 if(m.visible&&m.reference_available)lines.push(`기준 대비 이동 ${m.translation_mm.toFixed(1)} mm / 회전 ${m.rotation_deg.toFixed(2)}°`);
 else if(m.visible)lines.push('팔을 잠시 정지하면 비교 기준이 고정됩니다.');
 if(m.visible)lines.push('마커 베이스 XYZ [m]: '+m.position_base_m.map(x=>x.toFixed(3)).join(', '));
 if(m.camera_position_base_m)lines.push('카메라 베이스 XYZ [m]: '+m.camera_position_base_m.map(x=>x.toFixed(3)).join(', '));
 if(m.visible)lines.push(`마커 재투영 오차 ${m.reprojection_px.toFixed(2)} px`);
 $('inspectionReadout').textContent=lines.join('\n');
 $('inspectionReadout').classList.toggle('error',m.visible&&(m.translation_mm>5||m.rotation_deg>1));
 $('reference').disabled=!m.visible;$('focusMarker').disabled=!m.visible;
}
$('rgb').onclick=async e=>{if(!state?.rgb_size)return;let r=e.target.getBoundingClientRect(),u=(e.clientX-r.left)/r.width*state.rgb_size[0],v=(e.clientY-r.top)/r.height*state.rgb_size[1];try{const selected=await api('/api/pick',{pixel:[u,v]});cloudScene.marker(selected.point_camera);if(state.inspect_handeye&&selected.point_base)robotScene.marker(selected.point_base);$('pickResult').textContent='카메라 XYZ: '+selected.point_camera.map(n=>n.toFixed(3)).join(', ')+' m'+(selected.point_base?'\n베이스 XYZ: '+selected.point_base.map(n=>n.toFixed(3)).join(', '):'\n베이스 변환: 보정값 없음');$('pickMarker').style.cssText=`display:block;left:${u/state.rgb_size[0]*100}%;top:${v/state.rgb_size[1]*100}%`}catch(err){$('pickResult').textContent=err.message}};
async function update(){try{state=await api('/api/state');const stale=state.status==='live'&&state.age_s>2;const live=state.status==='live'&&!stale;$('notice').classList.toggle('error',stale);$('rgb').style.opacity=stale?'.45':'1';$('cameraBadge').textContent=live?`D435 LIVE · 프레임 ${state.color_frame_number??'—'} · ${state.point_count.toLocaleString()} points`:stale?'영상 수신 중단 · 저장하지 마세요':state.status==='replay'?'저장 프레임 재생':'RGB-D 연결 대기';if(state.rgb){$('rgb').src=state.rgb;$('depth').src=state.depth;$('serial').textContent=state.camera_serial;cloudScene.points(state.points,state.colors);if(state.base_points?.length)robotScene.points(state.base_points,state.colors);else if(state.inspect_handeye)robotScene.points([],[]);updateInspection(state);$('notice').textContent=(state.synthetic?'합성 입력 · ':'실제 RGB-D · ')+state.calibration_note;if(state.age_s>3)$('notice').textContent+=` · 입력 지연 ${state.age_s.toFixed(1)}초`;$('inputInfo').replaceChildren();for(const [key,val]of [['프레임 시각',state.captured_utc],['프레임 번호',state.color_frame_number??'—'],['입력 지연',(state.age_s??0).toFixed(1)+'초'],['유효 점',state.point_count.toLocaleString()],['화면 갱신',(state.worker?.view_hz||'—')+' Hz'],['광학 좌표','color_optical · m']]){let dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=val;$('inputInfo').append(dt,dd)}}else if(state.worker?.error)$('notice').textContent=state.worker.error;if(state.robot){const r=state.robot;$('poseSource').textContent=r.pose_source==='measured_feedback'?'PiPER 실제 관절 피드백':'설정 자세 · 실제 팔 자세 아님';$('robotStatus').textContent=state.worker?.robot_error|| (r.pose_source==='measured_feedback'?'최신 관절 피드백 수신':'관절 피드백 미수신');$('robotQ').textContent=r.q.map((v,i)=>`J${i+1}: ${(v*180/Math.PI).toFixed(1)}°`).join(' · ');if(!initialized){r.flange_pose.forEach((v,i)=>goalInputs[i].value=(v*(i<3?1:180/Math.PI)).toFixed(i<3?3:1));jointInputs.forEach((v,i)=>{v.min=(r.limits[i][0]*180/Math.PI).toFixed(1);v.max=(r.limits[i][1]*180/Math.PI).toFixed(1)});if(state.plan)usePlan(state.plan);initialized=true}}}catch(e){$('cameraBadge').textContent='연결 끊김 · 영상 정지';$('notice').textContent='실시간 연결이 끊겼습니다. 마지막 영상이 표시되고 있으므로 저장하지 마세요. 자동 재연결 중: '+e.message;$('notice').classList.add('error');$('rgb').style.opacity='.45';$('sceneReference').disabled=true;$('sceneSample').disabled=true}finally{setTimeout(update,700)}}
function tick(now){let dt=lastTime?(now-lastTime)/1000:0;lastTime=now;if(playing&&plan)progress=(progress+dt/5)%1;if(playing)$('scrub').value=Math.round(progress*1000);$('frameLabel').textContent=Math.round(progress*100)+'%';let q=state?.robot?.q||[0,1.6,-1.3,0,.6,0],width=state?.robot?.width??.04;if(plan){let x=progress*(plan.path.length-1),i=Math.floor(x),a=x-i,j=Math.min(i+1,plan.path.length-1);q=plan.path[i].q.map((v,k)=>v*(1-a)+plan.path[j].q[k]*a)}robotScene.render(q,width,plan?.q_start);cloudScene.render(q,width);requestAnimationFrame(tick)}
(async()=>{try{robotAsset=await api('/api/robot');robotScene=new Scene($('robotCanvas'),true);cloudScene=new Scene($('cloudCanvas'));for(const m of robotAsset.meshes){let v=floats(m.vertices),n=floats(m.normals);robotScene.meshes.push({...robotScene.geometry(v,n),link:m.link,origin:m.origin,color:m.color})}await update();requestAnimationFrame(tick)}catch(e){$('notice').textContent=e.message;$('notice').classList.add('error')}})();
