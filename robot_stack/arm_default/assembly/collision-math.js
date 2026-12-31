// Pure geometry helpers: distances are relative to the arm base, in metres.
export function sphereBox(center, radius, box) {
  const d=center.map((x,i)=>Math.abs(x-box.center[i])-box.dims[i]/2);
  const signed=Math.hypot(...d.map(x=>Math.max(0,x)))+Math.min(Math.max(...d),0);
  const nearest=center.map((x,i)=>Math.max(box.center[i]-box.dims[i]/2,Math.min(box.center[i]+box.dims[i]/2,x)));
  if(d.every(x=>x<=0)) {
    const i=d.indexOf(Math.max(...d));
    nearest[i]=box.center[i]+(center[i]>=box.center[i]?1:-1)*box.dims[i]/2;
  }
  return {distance:signed-radius,nearest};
}
export function assessCollision(model, matrices) {
  const pairs=[];
  for(const [link,spheres] of Object.entries(model.spheres)) {
    const m=matrices[link];
    if(!m||m.length!==16||!m.every(Number.isFinite))throw Error('충돌 좌표 없음: '+link);
    const transformed=spheres.map(s=>{
      const [x,y,z]=s.center;
      return {center:[m[0]*x+m[4]*y+m[8]*z+m[12],m[1]*x+m[5]*y+m[9]*z+m[13],m[2]*x+m[6]*y+m[10]*z+m[14]],radius:s.radius};
    });
    for(const box of model.boxes) {
      let worst=null;
      for(const sphere of transformed) {
        const r=sphereBox(sphere.center,sphere.radius,box);
        if(!worst||r.distance<worst.distance)worst={...r,...sphere};
      }
      if(worst&&worst.distance<box.margin_m)pairs.push({...worst,link,obstacle:box.name,margin:box.margin_m,severity:worst.distance<0?'overlap':'margin',key:link+'|'+box.name});
    }
  }
  return pairs.sort((a,b)=>a.distance-b.distance);
}
export function gripperOpening(arm) {
  const g=arm?.gripper;
  return g?.position_valid===true && g.unit==='m' && Number.isFinite(g.value) && g.value>=0 && g.value<=.081 && Number.isFinite(arm.gripper_age) && arm.gripper_age<.7 ? Math.min(.08,g.value) : null;
}
