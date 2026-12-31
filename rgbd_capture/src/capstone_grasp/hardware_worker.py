"""Camera/feedback-only subprocess for the existing native hardware environment.

It deliberately imports neither SciPy nor the manipulation executor. Transport
is an atomic NPZ file, so the old NumPy 2 hardware environment and the new NumPy
1/SciPy environment do not load each other's binary modules.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import tomllib
import numpy as np


class CaptureFeedback:
    """Passive 50 Hz sampling, independent of RGB-D publication/compression.

    The camera warmup supplies the observation window; sampling never sends
    commands or waits for a stationary pose. A capture takes one fresh sample
    under the same lock, so its joint pose and stationary evidence agree.
    """
    period_s = .02
    window_s = .5
    tolerance_rad = .075
    max_gap_s = .25

    def __init__(self, monitor, *, clock=time.monotonic):
        self.monitor, self.clock = monitor, clock
        self.history = deque()
        self.lock = threading.Lock()

    def sample(self):
        with self.lock:
            error = None
            try:
                # Keep the existing freshness, fault and external-control checks.
                pose = self.monitor.pose(self.max_gap_s)
                q = np.asarray(pose.joints, dtype=float)
                if q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(pose.gripper_m):
                    raise ValueError("Invalid capture joint/gripper feedback")
            except Exception as exc:
                error = str(exc)
                pose = None
                self.history.clear()
            host = self.clock()
            if pose is not None:
                if self.history and not 0 <= host-self.history[-1][0] <= self.max_gap_s:
                    self.history.clear()
                self.history.append((host, q.copy()))
                # Retain the sample bracketing the start of the 0.5 s window.
                # Dropping it would make jitter turn a complete window into
                # 0.49 s of evidence, even when every joint is constant.
                while len(self.history) > 1 and self.history[1][0] <= host-self.window_s:
                    self.history.popleft()
            duration = host-self.history[0][0] if self.history else 0.
            delta = (float(np.max(np.abs(np.asarray([item[1] for item in self.history])-q)))
                     if self.history else None)
            stationary = bool(len(self.history) >= 2 and duration >= self.window_s
                              and delta <= self.tolerance_rad)
            reason = ("feedback unavailable" if error else
                      "observation shorter than 0.5 s" if duration < self.window_s else
                      "joint variation exceeds 0.075 rad" if not stationary else "stationary")
            evidence = dict(reason=reason, samples=len(self.history), duration_s=duration,
                            max_joint_delta_rad=delta, required_duration_s=self.window_s,
                            tolerance_rad=self.tolerance_rad, sampling_hz=1/self.period_s)
            return dict(host_monotonic_s=host, q_capture=None if pose is None else q.tolist(),
                        gripper_m_capture=None if pose is None else float(pose.gripper_m),
                        robot_stationary=stationary, stationary_feedback=evidence,
                        robot_error=error)

    def run(self, stop):
        while not stop.is_set():
            self.sample()
            stop.wait(self.period_s)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mobile-root",type=Path,required=True)
    p.add_argument("--mobile-config",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--hz",type=float,default=2.)
    p.add_argument("--frames",type=int,default=0)
    p.add_argument("--robot-feedback",action="store_true")
    args=p.parse_args()
    if not .2<=args.hz<=5 or args.frames<0: raise ValueError("Invalid refresh rate/frame count")
    args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.mobile_root/"src"))
    from capstone_mobile.config import load_config
    from capstone_mobile.camera import CameraSettings,_selected_device
    from capstone_mobile.canbus import adapter_lock,find_adapter,require_link
    config=load_config(args.mobile_config)
    settings=CameraSettings.from_dict(config["camera"])
    status={"state":"starting","motion_commands_sent":False,"torque_commands_sent":False}
    def publish():
        tmp=args.out/"status.tmp"
        tmp.write_text(json.dumps(status,ensure_ascii=False,allow_nan=False))
        tmp.replace(args.out/"worker_status.json")
    publish()
    stop=False
    def finish(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,finish)
    signal.signal(signal.SIGINT,finish)
    pipeline=None
    try:
        with ExitStack() as stack:
            session=None
            feedback_sampler=None
            if args.robot_feedback:
                try:
                    from capstone_mobile.piper import PiperSession
                    pcfg=config["piper"]
                    stack.enter_context(adapter_lock(pcfg["adapter_serial"]))
                    iface=find_adapter(pcfg["adapter_serial"])
                    require_link(iface,pcfg["bitrate"])
                    session=PiperSession(iface,config)
                    stack.callback(session.disconnect)
                    session.connect() # Firmware/limit queries only; no mode/enable/move.
                    status["firmware"]=session.firmware
                    status["firmware_limits"]=session.limit_records
                    status["robot_interface"]=iface
                    feedback_sampler=CaptureFeedback(session.monitor)
                    feedback_stop=threading.Event()
                    feedback_thread=threading.Thread(target=feedback_sampler.run,
                                                     args=(feedback_stop,),daemon=True)
                    feedback_thread.start()
                    # Stop sampling before the earlier disconnect callback.
                    stack.callback(feedback_thread.join)
                    stack.callback(feedback_stop.set)
                except Exception as exc:
                    status["robot_error"]=str(exc)
            import pyrealsense2 as rs
            stack.enter_context(adapter_lock("camera-"+settings.serial))
            context=rs.context({"inherit":False})
            _selected_device(rs,context,settings)
            pipeline=rs.pipeline(context)
            cfg=rs.config()
            cfg.enable_device(settings.serial)
            cfg.enable_stream(rs.stream.color,settings.width,settings.height,rs.format.rgb8,settings.fps)
            cfg.enable_stream(rs.stream.depth,settings.width,settings.height,rs.format.z16,settings.fps)
            profile=pipeline.start(cfg)
            scale=profile.get_device().first_depth_sensor().get_depth_scale()
            if not np.isfinite(scale) or scale<=0: raise ValueError("Invalid depth scale")
            warmed=time.monotonic()+settings.warmup_s
            pc=rs.pointcloud()
            count=0
            while not stop and (not args.frames or count<args.frames):
                started=time.monotonic()
                frames=pipeline.wait_for_frames(3000)
                if time.monotonic()<warmed: continue
                color,depth=frames.get_color_frame(),frames.get_depth_frame()
                if not color or not depth: raise ValueError("Missing RGB/Depth")
                if str(color.get_frame_timestamp_domain())!=str(depth.get_frame_timestamp_domain()):
                    raise ValueError("RGB/Depth timestamp domains differ")
                if abs(color.get_timestamp()-depth.get_timestamp())>1000/settings.fps:
                    continue
                host=time.monotonic()
                q=gap=None
                evidence=None
                stationary=False
                if feedback_sampler:
                    sampled=feedback_sampler.sample()
                    host=sampled["host_monotonic_s"]
                    q=sampled["q_capture"]
                    gap=sampled["gripper_m_capture"]
                    evidence=sampled["stationary_feedback"]
                    stationary=sampled["robot_stationary"]
                    if sampled["robot_error"] is None:
                        status.pop("robot_error",None)
                    else:
                        status["robot_error"]=sampled["robot_error"]
                pc.map_to(color)
                points=pc.calculate(depth)
                vertices=np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1,3).copy()
                texture=np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1,2).copy()
                extr=depth.profile.get_extrinsics_to(color.profile)
                T=np.eye(4)
                T[:3,:3]=np.array(extr.rotation).reshape(3,3,order="F")
                T[:3,3]=extr.translation
                def intrinsics(stream):
                    i=stream.profile.as_video_stream_profile().get_intrinsics()
                    return {"width":i.width,"height":i.height,"fx":i.fx,"fy":i.fy,"ppx":i.ppx,"ppy":i.ppy,
                            "coeffs":list(i.coeffs),"model":str(i.model)}
                meta={"units":"m_rad","camera_frame":"color_optical","camera_serial":settings.serial,
                      "firmware_limits":session.limit_records if feedback_sampler else None,
                      "camera_model":settings.model,"synthetic":False,"q_capture":q,"gripper_m_capture":gap,
                      "robot_stationary":stationary,"stationary_feedback":evidence,
                      "captured_utc":datetime.now(timezone.utc).isoformat(),"host_monotonic_s":host,
                      "color_intrinsics":intrinsics(color),"depth_intrinsics":intrinsics(depth),"depth_scale_m":scale,
                      "T_color_depth":T.tolist(),"color_frame_number":color.get_frame_number(),
                      "depth_frame_number":depth.get_frame_number(),"color_timestamp_ms":color.get_timestamp(),
                      "depth_timestamp_ms":depth.get_timestamp(),"timestamp_domain":str(color.get_frame_timestamp_domain())}
                temp=args.out/"native.tmp.npz"
                np.savez_compressed(temp,rgb=np.asanyarray(color.get_data()).copy(),depth_raw=np.asanyarray(depth.get_data()).copy(),
                                    vertices=vertices,texture=texture,meta=json.dumps(meta,allow_nan=False))
                temp.replace(args.out/"native.npz")
                count+=1
                status.update(state="streaming",frames=count,camera_serial=settings.serial,
                              last_frame_utc=meta["captured_utc"],host_monotonic_s=host,robot_feedback_available=q is not None,
                              robot_stationary=stationary,stationary_feedback=evidence,
                              view_hz=args.hz,source_fps=settings.fps)
                publish()
                remaining=1/args.hz-(time.monotonic()-started)
                if remaining>0:time.sleep(remaining)
    except Exception as exc:
        status.update(state="error",error=f"{type(exc).__name__}: {exc}")
        publish()
        return 1
    finally:
        if pipeline:
            try:pipeline.stop()
            except Exception:pass
    status["state"]="stopped"
    publish()
    return 0


if __name__=="__main__":raise SystemExit(main())
