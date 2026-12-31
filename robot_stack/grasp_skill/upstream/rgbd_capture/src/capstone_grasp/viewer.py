"""Read-only live RGB-D viewer. There is intentionally no motor command API."""
from __future__ import annotations

import base64
from contextlib import ExitStack
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import hashlib
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlparse
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from .config import ROOT,write_json
from .geometry import PiperModel,Calibration,points_in
from .perception import Snapshot,map_color_cloud,voxelize
from .visual_robot import VisualRobot


def image_uri(rgb):
    ok,encoded=cv2.imencode(".jpg",rgb[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,82])
    if not ok:raise ValueError("Image encoding failed")
    return "data:image/jpeg;base64,"+base64.b64encode(encoded).decode()


def load_native(path):
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["meta"]))
        h,w=f["rgb"].shape[:2]
        xyz,uv=map_color_cloud(f["vertices"],f["texture"],meta["T_color_depth"],w,h)
        return Snapshot(f["rgb"],xyz,uv,f["depth_raw"],meta,live=True).validate()


class ViewerState:
    def __init__(self,cfg,run,*,replay=None,inspect_handeye=False,markerless=False):
        self.cfg,self.run=cfg,Path(run)
        self.model=PiperModel(cfg["paths"]["model"])
        # Inspection must display measured poses even just beyond nominal limits.
        # Keep planning limits intact; the display model only evaluates FK.
        self.display_model=PiperModel(cfg["paths"]["model"])
        self.display_model.limits=np.tile([-2*np.pi,2*np.pi],(6,1))
        self.joint_limit_excess_deg=[0.]*6
        self.visual=VisualRobot(Path(cfg["paths"]["model"]).parent/"piper_visual")
        self.lock=threading.RLock()
        self.stamp=None
        self.snapshot=None
        self.packet={"status":"waiting","message":"실제 RGB-D 입력 대기 중"}
        self.q=np.array([0.,1.6,-1.3,0.,.6,0.])
        self.q_source="configured_preview"
        self.width=.04
        self.plan=None
        self.replay=Path(replay) if replay else None
        self.calibration=None
        self.inspect_handeye=inspect_handeye
        self.markerless=markerless
        self.cloud_reference=None
        self.cloud_reference_q=None
        self.sample_count=0
        self.handeye_path=Path(cfg['paths']['handeye'])
        self.handeye_digest=hashlib.sha256(self.handeye_path.read_bytes()).hexdigest() if inspect_handeye else None
        if markerless:
            for folder in sorted(self.run.glob('scene-*')):
                if not folder.name[6:].isdigit():continue
                self.sample_count=max(self.sample_count,int(folder.name[6:]))
                record_path=folder/'comparison.json'
                cloud_path=folder/'base_cloud.npz'
                if not record_path.is_file() or not cloud_path.is_file():continue
                record=json.loads(record_path.read_text())
                if record.get('reference') and record.get('handeye_sha256')==self.handeye_digest:
                    with np.load(cloud_path,allow_pickle=False) as data:
                        self.cloud_reference=data['points'].copy()
                    self.cloud_reference_q=record['q']
        self.inspection_camera=None
        from .inspection import MarkerInspection
        self.marker_inspection=MarkerInspection()
        if not inspect_handeye:self.default_plan()

    def default_plan(self):
        goal=self.q.copy()
        goal[0]+=.25
        self.make_plan({"joint_goal":goal.tolist()})

    def make_plan(self,body):
        with self.lock:
            if self.inspect_handeye:raise ValueError("Hand-eye inspection has no planning actions")
            start=self.model.validate_q(self.q)
            if "joint_goal" in body:
                goal=self.model.validate_q(body["joint_goal"])
                method="joint_interpolation"
            elif "flange_goal" in body:
                a=np.asarray(body["flange_goal"],float)
                if a.shape!=(6,) or not np.isfinite(a).all():raise ValueError("Expected flange XYZ/RPY, m/rad")
                from .geometry import pose
                goal=self.model.ik(pose(a[:3],a[3:]),start)
                method="cartesian_IK_then_joint_interpolation"
            else:raise ValueError("Specify a joint or flange goal")
            count=max(2,int(np.ceil(np.max(np.abs(goal-start))/.025))+1)
            path=[]
            for q in np.linspace(start,goal,count):
                t=self.model.fk(q)
                path.append({"q":q.tolist(),"T_B_E":t.ravel().tolist()})
            self.plan={"method":method,"q_source":self.q_source,"q_start":start.tolist(),"q_goal":goal.tolist(),
                 "path":path,"frame":"robot_base","execution_enabled":False,"collision_checked":False,
                 "note":"시각화 전용 IK/관절 보간 경로. 실측 보정·장애물 충돌 검증 없음."}
            write_json(self.run/"preview_plan.json",self.plan)
            return self.plan

    def refresh(self):
        with self.lock:
            native=self.run/"native.npz"
            source=self.replay or native
            worker={}
            status_path=self.run/"worker_status.json"
            if status_path.exists():
                try:worker=json.loads(status_path.read_text())
                except (OSError,json.JSONDecodeError):pass
            if not source.exists():
                self.packet={"status":"waiting","worker":worker,"robot":self.robot_packet(),"plan":self.plan}
                return self.packet
            stamp=source.stat().st_mtime_ns
            if self.stamp==stamp:
                self.packet["worker"]=worker
                self.packet["age_s"]=max(0,time.monotonic()-self.snapshot.meta["host_monotonic_s"]) if not self.replay else None
                return self.packet
            snap=Snapshot.load(source) if self.replay else load_native(source)
            self.snapshot=snap
            self.stamp=stamp
            q=snap.meta.get("q_capture")
            if q is not None:
                self.q=(self.display_model if self.inspect_handeye else self.model).validate_q(q)
                self.joint_limit_excess_deg=np.rad2deg(np.maximum(0,np.maximum(
                    self.model.limits[:,0]-self.q,self.q-self.model.limits[:,1]))).tolist()
                gap=snap.meta.get("gripper_m_capture")
                self.width=float(gap if gap is not None else .04)
                self.q_source="measured_feedback"
            else:self.q_source="configured_preview"
            self.calibration=None
            calibration_note="실측 hand–eye/TCP 없음: RGB-D와 로봇 좌표를 분리 표시"
            if q is not None and not self.inspect_handeye:
                try:
                    self.calibration=Calibration.load(self.cfg,self.model,snap.meta["camera_serial"])
                    calibration_note="실측 보정 적용: RGB-D를 로봇 베이스 좌표계에 표시"
                except (FileNotFoundError,ValueError,KeyError) as exc:
                    calibration_note=str(exc)
            uv=snap.uv.astype(int)
            colors=snap.rgb[uv[:,1],uv[:,0]]
            valid=(snap.xyz[:,2]>.1)&(snap.xyz[:,2]<2.0)
            points=snap.xyz[valid]
            colors=colors[valid]
            stride=max(1,int(np.ceil(len(points)/14000)))
            points,colors=points[::stride],colors[::stride]
            depth=snap.depth_raw.astype(float)*snap.meta["depth_scale_m"]
            scaled=np.uint8(np.clip((depth-.15)/1.35,0,1)*255)
            depth_rgb=cv2.cvtColor(cv2.applyColorMap(255-scaled,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
            depth_rgb[depth<=0]=0
            base_points=[]
            inspection={}
            if self.calibration:
                base_points=points_in(self.calibration.camera_in_base(self.model,self.q),points).round(5).tolist()
            display_rgb=snap.rgb
            self.inspection_camera=None
            if self.inspect_handeye:
                calibration_note="실측 관절값·hand-eye 입력 대기 중"
                if q is not None:
                    try:
                        from .inspection import inspection_handeye,marker_observation,camera_lines,square_lines
                        if hashlib.sha256(self.handeye_path.read_bytes()).hexdigest()!=self.handeye_digest:
                            raise ValueError('Calibration changed; restart viewer to use a consistent calibration')
                        E_C,verified=inspection_handeye(self.cfg["paths"]["handeye"],self.model,snap.meta["camera_serial"])
                        self.inspection_camera=self.display_model.fk(self.q)@E_C
                        base_points=points_in(self.inspection_camera,points).round(5).tolist()
                        inspection={"handeye_verified":verified,"camera_lines":camera_lines(self.inspection_camera,snap.meta["color_intrinsics"]),
                                    "camera_position_base_m":self.inspection_camera[:3,3].tolist(),"visible":False,
                                    "reference_lines":square_lines(self.marker_inspection.reference,dashed=True) if self.marker_inspection.reference is not None else []}
                        calibration_note="가져온 hand-eye로 로봇·점군을 겹쳐 표시 중 · 정확도 검증 전"
                        if self.markerless:
                            calibration_note="CAD 보정 · 실제 관절각 적용 · 이전 팔 영점 오프셋 0 · 정지 장면 겹쳐보기"
                            inspection.update(markerless=True,stationary=bool(snap.meta.get('robot_stationary')),
                                reference_points=self.cloud_reference.tolist() if self.cloud_reference is not None else [],
                                reference_q=self.cloud_reference_q,sample_count=self.sample_count)
                            if self.cloud_reference is not None:
                                from .inspection import cloud_comparison
                                inspection['cloud_comparison']=cloud_comparison(self.cloud_reference,base_points)
                                inspection['joint_change_max_deg']=float(np.max(np.abs(self.q-np.array(self.cloud_reference_q)))*180/np.pi)
                        else:
                            try:
                                marker=marker_observation(snap)
                                display_rgb=marker["rgb"]
                                inspection.update(self.marker_inspection.update(self.inspection_camera,marker,snap.meta.get("robot_stationary",False)))
                            except ValueError as exc:
                                self.marker_inspection.current=None
                                inspection["marker_error"]=str(exc)
                    except (ValueError,FileNotFoundError,KeyError) as exc:
                        calibration_note=str(exc)
            self.packet={"status":"replay" if self.replay else "live","synthetic":bool(snap.meta.get("synthetic",False)),
              "rgb":image_uri(display_rgb),"depth":image_uri(depth_rgb),"points":points.round(5).tolist(),"colors":colors.tolist(),
              "rgb_size":[snap.rgb.shape[1],snap.rgb.shape[0]],
              "base_points":base_points,"point_count":len(snap.xyz),"camera_serial":snap.meta["camera_serial"],
              "captured_utc":snap.meta["captured_utc"],"camera_frame":"color_optical","robot_frame":"robot_base",
              "color_frame_number":snap.meta.get('color_frame_number'),
              "calibration_note":calibration_note,"registration_available":bool(self.calibration) or self.inspection_camera is not None,
              "inspect_handeye":self.inspect_handeye,"inspection":inspection,
              "markerless":self.markerless,"handeye_file":str(self.handeye_path),
              "handeye_sha256":self.handeye_digest,"joint_offsets_rad":[0.]*6,
              "worker":worker,"robot":self.robot_packet(),"plan":self.plan,
              "age_s":max(0,time.monotonic()-snap.meta['host_monotonic_s']) if not self.replay else None}
            # Archive the most recent actual input in the package's replay format.
            snap.save(self.run/"snapshot.tmp.npz")
            (self.run/"snapshot.tmp.npz").replace(self.run/"snapshot.npz")
            write_json(self.run/"viewer_status.json",{k:v for k,v in self.packet.items() if k not in ("rgb","depth","points","colors","base_points")})
            return self.packet

    def capture_scene(self,*,reference=False):
        with self.lock:
            packet=self.refresh()
            if not self.markerless or self.snapshot is None or self.inspection_camera is None:
                raise ValueError('Live camera and robot feedback with markerless inspection are required')
            age=time.monotonic()-self.snapshot.meta['host_monotonic_s']
            if self.replay or age>1.5 or not self.snapshot.meta.get('robot_stationary'):
                raise ValueError('팔을 1~2초 멈추고 최신 관절 피드백이 들어온 뒤 저장하세요.')
            points=np.asarray(packet['base_points'],float)
            if len(points)<50:raise ValueError('Too few scene points')
            self.sample_count+=1
            target=self.run/f'scene-{self.sample_count:03d}'
            target.mkdir()
            self.snapshot.save(target/'snapshot.npz')
            record={"reference":reference,"captured_utc":self.snapshot.meta['captured_utc'],
                "q":self.q.tolist(),"T_B_C":self.inspection_camera.tolist(),
                "handeye_file":str(self.handeye_path),"handeye_sha256":self.handeye_digest,
                "joint_offsets_rad":[0.]*6,"cloud_comparison":packet.get('inspection',{}).get('cloud_comparison'),
                "reference_q":self.cloud_reference_q,"verified":False}
            write_json(target/'comparison.json',record)
            np.savez_compressed(target/'base_cloud.npz',points=points,colors=np.asarray(packet['colors'],np.uint8))
            if reference:
                self.cloud_reference=points.copy()
                self.cloud_reference_q=self.q.tolist()
            self.stamp=None
            return {"saved":str(target),"reference":reference,"sample_count":self.sample_count}

    def robot_packet(self):
        flange=(self.display_model if self.inspect_handeye else self.model).fk(self.q)
        return {"q":self.q.tolist(),"width":self.width,"pose_source":self.q_source,
                "nominal_limit_excess_deg":self.joint_limit_excess_deg,
                "flange_pose":[*flange[:3,3].tolist(),*Rotation.from_matrix(flange[:3,:3]).as_euler("xyz").tolist()],
                "limits":self.model.limits.tolist()}

    def pick(self,body):
        with self.lock:
            if self.snapshot is None:raise ValueError("No RGB-D frame yet")
            p=np.asarray(body.get("pixel"),float)
            if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError("Expected RGB pixel [u,v]")
            distance=np.linalg.norm(self.snapshot.uv-p,axis=1)
            idx=np.flatnonzero(distance<=2.5)
            if not len(idx):raise ValueError("선택 픽셀에 유효한 Depth가 없습니다")
            point=np.median(self.snapshot.xyz[idx],axis=0)
            result={"pixel":p.tolist(),"point_camera":point.tolist(),"point_base":None,
                    "classification":"manual_pixel_selection; no object-category inference"}
            if self.calibration:
                result["point_base"]=points_in(self.calibration.camera_in_base(self.model,self.q),[point])[0].tolist()
            elif self.inspection_camera is not None:
                result["point_base"]=points_in(self.inspection_camera,[point])[0].tolist()
            write_json(self.run/"selected_point.json",result)
            return result


def serve(cfg,*,port=8765,run=None,replay=None,robot_feedback=True,hz=2.,inspect_handeye=False,markerless=False):
    if not 1024<=port<=65535:raise ValueError("Choose an unprivileged TCP port")
    run=Path(run or Path(cfg["paths"]["runs"])/("live-view-"+datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    run.mkdir(parents=True,exist_ok=True)
    state=ViewerState(cfg,run,replay=replay,inspect_handeye=inspect_handeye,markerless=markerless)
    web=Path(__file__).parent/"web"
    robot_bytes=json.dumps(state.visual.packet()).encode()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def send(self,data,content_type="application/json",status=200):
            payload=json.dumps(data,allow_nan=False).encode() if content_type=="application/json" else data
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        def do_GET(self):
            try:
                path=urlparse(self.path).path
                if path=="/api/state":return self.send(state.refresh())
                if path=="/api/robot":return self.send(robot_bytes,"application/json; charset=utf-8")
                files={"/":("viewer.html","text/html; charset=utf-8"),"/viewer.js":("viewer.js","application/javascript"),
                       "/viewer.css":("viewer.css","text/css")}
                if path in files:
                    name,kind=files[path]
                    return self.send((web/name).read_bytes(),kind)
                return self.send({"error":"Not found"},status=404)
            except Exception as exc:
                return self.send({"error":str(exc)},status=500)
        def do_POST(self):
            try:
                if self.headers.get("Origin") not in (None,"http://"+self.headers.get("Host","")):
                    return self.send({"error":"Cross-origin request refused"},status=403)
                length=int(self.headers.get("Content-Length","0"))
                if not 0<length<=16384:raise ValueError("Invalid request size")
                body=json.loads(self.rfile.read(length))
                path=urlparse(self.path).path
                if path=="/api/plan":return self.send(state.make_plan(body))
                if path=="/api/pick":return self.send(state.pick(body))
                if path=="/api/scene-reference":return self.send(state.capture_scene(reference=True))
                if path=="/api/scene-sample":return self.send(state.capture_scene())
                if path=="/api/reference" and state.inspect_handeye:
                    with state.lock:
                        state.refresh()
                        if not state.packet.get("inspection",{}).get("visible") or state.packet.get("age_s",100)>1:
                            raise ValueError("A fresh visible marker is required")
                        state.marker_inspection.reset()
                        state.stamp=None
                        return self.send({"reference_set":True})
                return self.send({"error":"No robot execution endpoint exists"},status=404)
            except Exception as exc:return self.send({"error":str(exc)},status=400)
    worker=None
    worker_log=None
    httpd=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    try:
        if not replay:
            native_python=Path(cfg["paths"]["mobile_root"])/".venv/bin/python"
            if not native_python.is_file():raise ValueError("Existing hardware Python environment not found")
            cmd=[str(native_python),str(Path(__file__).with_name("hardware_worker.py")),"--mobile-root",cfg["paths"]["mobile_root"],
                 "--mobile-config",cfg["paths"]["mobile_config"],"--out",str(run),"--hz",str(hz)]
            if robot_feedback:cmd.append("--robot-feedback")
            worker_log=(run/"hardware.log").open("a")
            worker=subprocess.Popen(cmd,stdout=worker_log,stderr=subprocess.STDOUT)
        write_json(run/"server.json",{"url":f"http://localhost:{port}","port":port,"run":str(run),"pid":__import__("os").getpid(),
                                    "worker_pid":worker.pid if worker else None,"execution_enabled":False,
                                    "handeye_file":str(state.handeye_path),"handeye_sha256":state.handeye_digest,
                                    "markerless":markerless,"joint_offsets_rad":[0.]*6})
        print(f"PiPER RGB-D viewer: http://localhost:{port}  |  {run}",flush=True)
        print("Read-only visualization. Motor/torque command endpoints are absent.",flush=True)
        httpd.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:pass
    finally:
        httpd.server_close()
        if worker:
            worker.terminate()
            try:worker.wait(timeout=6)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=3)
        if worker_log:worker_log.close()
    return 0
