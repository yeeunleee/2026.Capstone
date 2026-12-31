from __future__ import annotations

import html
import json
from pathlib import Path
import numpy as np
import cv2

from .config import write_json
from .geometry import points_in
from .perception import eligible, object_cloud


def save_artifacts(out,snapshot,cfg,result,plan=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    snapshot.save(out/"snapshot.npz")
    overlay=snapshot.rgb.copy()
    for i,d in enumerate(eligible(snapshot.detections,cfg)):
        color=np.array([255,140,35] if d.category=="trash_candidate" else [50,170,255])
        overlay[d.mask]=(overlay[d.mask]*.55+color*.45).astype(np.uint8)
        ys,xs=np.nonzero(d.mask)
        if len(xs):
            cv2.putText(overlay,f"{d.label} {d.confidence:.2f}",(int(xs.min()),max(15,int(ys.min())-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    if not cv2.imwrite(str(out/"overlay.png"),overlay[...,::-1]):
        raise OSError("Could not write RGB/mask overlay")
    points=snapshot.xyz
    frame="color_optical"
    if plan:
        points=points_in(plan.T_B_C,points)
        frame="robot_base"
        write_json(out/"plan.json",plan.record())
    uv=snapshot.uv.astype(int)
    colors=snapshot.rgb[uv[:,1],uv[:,0]]
    # PLY retains all available points; browser preview is bounded.
    with (out/"scene.ply").open("w") as f:
        f.write(f"ply\nformat ascii 1.0\ncomment frame {frame}, meters\nelement vertex {len(points)}\n"
                "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        np.savetxt(f,np.c_[points,colors],fmt="%.5f %.5f %.5f %d %d %d")
    cloud_records=[]
    target=[]
    for d in eligible(snapshot.detections,cfg):
        try:
            obj=object_cloud(snapshot,d,cfg["vision"])
            cloud_records.append({"label":d.label,"category":d.category,"confidence":d.confidence,
                                  "frame":"color_optical","point_count":len(obj),"centroid_m":np.median(obj,axis=0).tolist()})
            target.extend((points_in(plan.T_B_C,obj) if plan else obj).tolist())
        except ValueError as exc:
            cloud_records.append({"label":d.label,"error":str(exc)})
    result={**result,"pointcloud_frame":frame,"units":"m_rad","detections":cloud_records}
    write_json(out/"result.json",result)
    stride=max(1,len(points)//5000)
    data={"points":points[::stride].tolist(),"colors":colors[::stride].tolist(),"target":target[::max(1,len(target)//1500)],
          "path":[w["T_B_G"] for w in plan.waypoints] if plan else [],"frame":frame}
    embedded=json.dumps(data,allow_nan=False).replace("<","\\u003c")
    summary=html.escape(json.dumps(result,ensure_ascii=False,indent=2))
    document='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>PiPER 파지 기록</title>
<style>body{font:15px system-ui;background:#121820;color:#e0e8f0;margin:24px}main{display:flex;gap:16px;flex-wrap:wrap}section{flex:1;min-width:320px}img,canvas{width:100%;background:#1d2733;border-radius:8px}canvas{height:480px;touch-action:none}pre{white-space:pre-wrap;background:#1d2733;padding:16px}a{color:#7dc7ff}</style>
<h1>PiPER 파지 기록</h1><p>드래그: 회전 · 휠: 확대 · 주황색: 대상 물체 · 초록색: TCP 경로</p>
<main><section><h2>범주·Mask</h2><img src="overlay.png"></section><section><h2 id="frame"></h2><canvas id="cloud"></canvas></section></main>
<p><a href="result.json">결과 JSON</a> · <a href="scene.ply">점군 PLY</a> · <a href="snapshot.npz">재생용 RGB-D</a></p><pre>SUMMARY</pre>
<script>const data=DATA;const c=document.getElementById('cloud'),ctx=c.getContext('2d');document.getElementById('frame').textContent=data.frame+' · m';
let yaw=.6,pitch=-.6,zoom=500,drag=false,last;const center=data.points.length?data.points.reduce((a,p)=>a.map((v,i)=>v+p[i]/data.points.length),[0,0,0]):[0,0,0];
function project(p){let x=p[0]-center[0],y=p[1]-center[1],z=p[2]-center[2];let u=Math.cos(yaw)*x-Math.sin(yaw)*y,v=Math.sin(yaw)*x+Math.cos(yaw)*y;return [c.width/2+zoom*u,c.height/2-zoom*(Math.cos(pitch)*z-Math.sin(pitch)*v)];}
function line(a,b,color){a=project(a);b=project(b);ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();}
function draw(){c.width=c.clientWidth*devicePixelRatio;c.height=480*devicePixelRatio;ctx.fillStyle='#1d2733';ctx.fillRect(0,0,c.width,c.height);for(let i=0;i<data.points.length;i++){const p=project(data.points[i]);ctx.fillStyle=`rgb(${data.colors[i].join(',')})`;ctx.fillRect(p[0],p[1],2,2);}ctx.fillStyle='#ff9c3d';for(const v of data.target){const p=project(v);ctx.fillRect(p[0],p[1],3,3);}for(let i=1;i<data.path.length;i++)line(data.path[i-1].slice(0,3).map(r=>r[3]),data.path[i].slice(0,3).map(r=>r[3]),'#61ef9e');for(const [i,color]of ['#ff6b6b','#6bff9b','#6baaff'].entries()){let p=[0,0,0];p[i]=.1;line([0,0,0],p,color);}if(data.path.length){const t=data.path[Math.floor(data.path.length/2)],o=t.slice(0,3).map(r=>r[3]);for(const [i,color]of ['#ff6b6b','#6bff9b','#6baaff'].entries())line(o,o.map((v,j)=>v+.05*t[j][i]),color);}}
c.onpointerdown=e=>{drag=true;last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=false;c.onpointermove=e=>{if(drag){yaw+=(e.clientX-last[0])*.01;pitch+=(e.clientY-last[1])*.01;last=[e.clientX,e.clientY];draw()}};c.onwheel=e=>{e.preventDefault();zoom=Math.max(30,Math.min(5000,zoom*Math.exp(-e.deltaY*.001)));draw()};window.onresize=draw;draw();</script></html>'''
    (out/"report.html").write_text(document.replace("SUMMARY",summary).replace("DATA",embedded),encoding="utf-8")
    return result
