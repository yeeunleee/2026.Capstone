from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np

from . import __version__
from .config import load,write_json
from .geometry import PiperModel,Calibration
from .perception import Snapshot,Segmenter,RealSenseSource
from .grasp import plan_snapshot
from .artifacts import save_artifacts


def output_dir(cfg,selected=None):
    p=Path(selected) if selected else Path(cfg["paths"]["runs"])/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    p=p.resolve()
    p.mkdir(parents=True,exist_ok=True)
    if (p/"result.json").exists() or (p/"snapshot.npz").exists():
        raise ValueError(f"Run directory already has results: {p}")
    return p


def run_pipeline(snapshot,cfg,model,out,*,calibration=None,recorded=False,segmenter=None,do_plan=False):
    timing={}
    started=time.perf_counter()
    if not recorded:
        t=time.perf_counter()
        segmenter=segmenter or Segmenter(cfg)
        snapshot.detections=segmenter(snapshot)
        # Materializing detections as NumPy above synchronizes GPU results.
        timing["segmentation_ms"]=(time.perf_counter()-t)*1000
    else:
        timing["segmentation_ms"]=None
    plan=None
    result={"version":__version__,"synthetic":snapshot.meta.get("synthetic",False),
            "recorded_detections":recorded,"mode":"plan" if do_plan else "observe","status":"observed"}
    if do_plan:
        t=time.perf_counter()
        try:
            calibration=calibration or Calibration.load(cfg,model,snapshot.meta["camera_serial"])
            plan=plan_snapshot(snapshot,cfg,model,calibration)
            result["status"]="planned"
        except (ValueError,FileNotFoundError,KeyError) as exc:
            result.update(status="plan_rejected",reason=str(exc))
        timing["grasp_planning_ms"]=(time.perf_counter()-t)*1000
    timing["pipeline_ms"]=(time.perf_counter()-started)*1000
    result["latency"]=timing
    result["execution_ready"]=bool(plan and snapshot.live and not plan.synthetic and
        cfg["collision"]["geometry_verified"] and cfg["collision"]["workspace_verified"])
    result=save_artifacts(out,snapshot,cfg,result,plan)
    return plan,result,calibration


def parser():
    p=argparse.ArgumentParser(description="Fixed-base PiPER grasping (default: no robot movement)")
    p.add_argument("--config",type=Path)
    sub=p.add_subparsers(dest="command",required=True)
    demo=sub.add_parser("demo",help="Synthetic end-to-end plan; opens no hardware")
    demo.add_argument("--out",type=Path)
    replay=sub.add_parser("replay",help="Replay a saved RGB-D snapshot")
    replay.add_argument("snapshot",type=Path)
    replay.add_argument("--recorded-detections",action="store_true",help="Use recorded masks/classes instead of running neural inference")
    replay.add_argument("--plan",action="store_true")
    replay.add_argument("--calibration-dir",type=Path)
    replay.add_argument("--allow-synthetic",action="store_true",help="Offline replay of demo calibration only")
    replay.add_argument("--out",type=Path)
    live=sub.add_parser("live",help="Observe live RGB-D; optional read-only plan or explicit single grasp")
    group=live.add_mutually_exclusive_group()
    group.add_argument("--plan",action="store_true")
    group.add_argument("--execute",action="store_true")
    live.add_argument("--out",type=Path)
    view=sub.add_parser("view",help="Live RGB-D + official PiPER mesh + read-only planning visualization")
    view.add_argument("--port",type=int,default=8765)
    view.add_argument("--run-dir",type=Path)
    view.add_argument("--replay",type=Path,help="Display a saved snapshot without opening devices")
    view.add_argument("--no-robot-feedback",action="store_true")
    view.add_argument("--hz",type=float,default=2.)
    view.add_argument("--inspect-handeye",action="store_true",help="Display imported hand-eye for visual inspection, without TCP or planning authorization")
    view.add_argument("--handeye-file",type=Path,help="Calibration JSON for this viewer session")
    view.add_argument("--markerless",action="store_true",help="Compare fixed scene clouds without an ArUco marker; implies --inspect-handeye")
    cap=sub.add_parser("capture",help="Save RGB-D only, optionally recording stationary robot joints")
    cap.add_argument("--with-robot",action="store_true")
    cap.add_argument("--out",type=Path)
    b=sub.add_parser("board-add",help="Extract a board observation from a capture --with-robot snapshot")
    b.add_argument("snapshot",type=Path)
    b.add_argument("--samples",type=Path,required=True)
    b.add_argument("--columns",type=int,required=True)
    b.add_argument("--rows",type=int,required=True)
    b.add_argument("--square-m",type=float,required=True)
    h=sub.add_parser("handeye-fit",help="Fit and validate hand-eye on held-out poses")
    h.add_argument("samples",type=Path)
    h.add_argument("--out",type=Path)
    imp=sub.add_parser("handeye-import",help="Import AgileX ROS hand-eye JSON as T_E_C; optionally validate without refitting")
    imp.add_argument("result",type=Path)
    imp.add_argument("--mode",choices=("eye_in_hand",),required=True,help="Mode used in ROS; the upstream JSON does not record it")
    imp.add_argument("--camera-serial",required=True)
    imp.add_argument("--frame-transforms",type=Path,help="JSON with T_E_ee and T_cam_C; default identities require matching frames")
    imp.add_argument("--validation-samples",type=Path,help="Independent fixed-board observations, excluded from ROS fitting")
    imp.add_argument("--out",type=Path)
    board=sub.add_parser("board-print",help="Generate an actual-size landscape A4 checkerboard PDF")
    board.add_argument("--columns",type=int,default=9)
    board.add_argument("--rows",type=int,default=6)
    board.add_argument("--square-mm",type=float,default=25.)
    board.add_argument("--out",type=Path,required=True)
    sample=sub.add_parser("handeye-sample",help="Capture one stationary RGB/robot pair; never moves/enables the arm")
    sample.add_argument("--columns",type=int,required=True)
    sample.add_argument("--rows",type=int,required=True)
    sample.add_argument("--square-m",type=float,required=True)
    sample.add_argument("--samples",type=Path)
    pivot=sub.add_parser("pivot-add",help="Record stationary flange pose for a manually positioned TCP pivot")
    pivot.add_argument("--samples",type=Path,required=True)
    tcp=sub.add_parser("tcp-fit",help="Fit TCP translation; orientation must be physically measured")
    tcp.add_argument("samples",type=Path)
    tcp.add_argument("--rpy-rad",type=float,nargs=3,required=True,metavar=("RX","RY","RZ"))
    tcp.add_argument("--out",type=Path)
    sub.add_parser("doctor",help="Check software, configuration and assets without opening devices")
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    out=None
    try:
        cfg=load(args.config)
        model=PiperModel(cfg["paths"]["model"])
        command=args.command
        if command=="board-print":
            from .handeye_session import print_board
            print(print_board(args.out,args.columns,args.rows,args.square_mm))
            return 0
        if command=="handeye-sample":
            from .handeye_session import capture_sample
            samples=args.samples or Path(cfg["paths"]["handeye"]).parent/"board_samples.json"
            print(json.dumps(capture_sample(cfg,model,args.columns,args.rows,args.square_m,samples),ensure_ascii=False,indent=2))
            return 0
        if command=="view":
            from .viewer import serve
            if args.handeye_file:
                cfg["paths"]["handeye"]=str(args.handeye_file.resolve())
            return serve(cfg,port=args.port,run=args.run_dir,replay=args.replay,
                         robot_feedback=not args.no_robot_feedback,hz=args.hz,
                         inspect_handeye=args.inspect_handeye or args.markerless,markerless=args.markerless)
        if command=="doctor":
            import importlib.util
            report={"version":__version__,"model_sha256":model.digest,"config":cfg["config_path"],
                    "packages":{n:bool(importlib.util.find_spec(n)) for n in ("numpy","scipy","cv2","torch","ultralytics","pyrealsense2","pyAgxArm")},
                    "files":{k:Path(cfg["paths"][k]).is_file() for k in ("weights","handeye","tcp","mobile_config")},
                    "geometry_verified":cfg["collision"]["geometry_verified"],"workspace_verified":cfg["collision"]["workspace_verified"],
                    "hardware_opened":False}
            print(json.dumps(report,indent=2))
            return 0
        if command=="board-add":
            from .calibration import append_record,board_observation
            record=board_observation(Snapshot.load(args.snapshot),model,args.columns,args.rows,args.square_m)
            count=append_record(args.samples,record)
            print(f"Board sample {count}: reprojection {record['reprojection_px']:.3f}px -> {args.samples}")
            return 0
        if command=="handeye-import":
            import hashlib
            from .calibration import import_ros_handeye
            raw=args.result.read_bytes()
            frames=json.loads(args.frame_transforms.read_text()) if args.frame_transforms else None
            samples=json.loads(args.validation_samples.read_text()) if args.validation_samples else None
            record=import_ros_handeye(json.loads(raw),model,cfg,mode=args.mode,camera_serial=args.camera_serial,
                                      frame_transforms=frames,validation_records=samples)
            record.update(source_file=str(args.result.resolve()),source_sha256=hashlib.sha256(raw).hexdigest())
            if args.validation_samples:
                record["validation_samples_file"]=str(args.validation_samples.resolve())
            dest=Path(args.out or cfg["paths"]["handeye"])
            inputs=(args.result,args.validation_samples,args.frame_transforms)
            if any(dest.resolve()==path.resolve() for path in inputs if path is not None):
                raise ValueError("Import output must not overwrite its input files")
            write_json(dest,record)
            print(json.dumps(record,indent=2))
            if not record["verified"]:
                print(f"Imported to {dest}, but not verified; planning requires independent validation.",file=sys.stderr)
            return 1 if args.validation_samples and not record["verified"] else 0
        if command in ("handeye-fit","tcp-fit"):
            from .calibration import solve_handeye,solve_tcp
            records=json.loads(args.samples.read_text())
            record=solve_handeye(records,model,cfg) if command=="handeye-fit" else solve_tcp(records,model,args.rpy_rad,cfg)
            dest=args.out or cfg["paths"]["handeye" if command=="handeye-fit" else "tcp"]
            write_json(dest,record)
            print(json.dumps(record,indent=2))
            return 0 if record["verified"] else 1
        if command=="pivot-add":
            from .calibration import append_record
            from .robot import PiperConnection
            with PiperConnection(cfg) as robot:
                p=robot.stable_pose()
                record={"T_B_E":model.fk(p.joints).tolist(),"model_sha256":model.digest,"q":list(p.joints),"synthetic":False}
            print(f"TCP pivot sample {append_record(args.samples,record)} -> {args.samples}")
            return 0
        out=output_dir(cfg,args.out)
        if command=="demo":
            from .demo import make_demo
            snap,cal=make_demo(cfg,model)
            write_json(out/"handeye.json",cal.handeye)
            write_json(out/"tcp.json",cal.tcp)
            _,result,_=run_pipeline(snap,cfg,model,out,calibration=cal,recorded=True,do_plan=True)
        elif command=="replay":
            snap=Snapshot.load(args.snapshot)
            cal=None
            if args.calibration_dir:
                if args.allow_synthetic and not snap.meta.get("synthetic",False):
                    raise ValueError("Synthetic calibration is allowed only for synthetic observations")
                h=json.loads((args.calibration_dir/"handeye.json").read_text())
                t=json.loads((args.calibration_dir/"tcp.json").read_text())
                cal=Calibration(h,t,model,snap.meta["camera_serial"],allow_synthetic=args.allow_synthetic)
            if snap.meta.get("synthetic",False):
                cfg["grasp"]["support_z_m"]=snap.meta["demo_support_z_m"]
            _,result,_=run_pipeline(snap,cfg,model,out,calibration=cal,recorded=args.recorded_detections,do_plan=args.plan)
        else:
            from .robot import PiperConnection,Executor,verify_target
            with ExitStack() as stack:
                robot=None
                do_plan=command=="live" and (args.plan or args.execute)
                if do_plan or (command=="capture" and args.with_robot):
                    robot=stack.enter_context(PiperConnection(cfg))
                # Load/warm up a detector before capturing the observation used
                # for planning; first CUDA initialization must not age the frame.
                segmenter=Segmenter(cfg) if command=="live" else None
                if segmenter:
                    dummy=type("Warmup",(),{"rgb":np.zeros((480,640,3),np.uint8)})()
                    segmenter(dummy)
                if robot:
                    robot.stable_pose()
                source=stack.enter_context(RealSenseSource(cfg,robot.session.pose if robot else None))
                start=time.monotonic()
                snap=source.read(after=start)
                if robot:
                    current=robot.stable_pose()
                    if np.max(np.abs(np.array(current.joints)-snap.meta["q_capture"]))>.003:
                        raise ValueError("Arm moved during observation")
                if command=="capture":
                    result=save_artifacts(out,snap,cfg,{"mode":"capture","status":"captured","synthetic":False})
                else:
                    plan,result,cal=run_pipeline(snap,cfg,model,out,segmenter=segmenter,do_plan=do_plan)
                    if args.execute:
                        if plan is None:
                            raise ValueError(result["reason"])
                        runner=Executor(robot.session,cfg,model,cal)
                        def verify(lifted):
                            fresh=source.read(after=time.monotonic())
                            return verify_target(fresh,plan,cfg,model,cal,segmenter,lifted=lifted)
                        started=time.monotonic()
                        try:
                            result["execution"]=runner.execute(plan,snap,lambda:verify(False),lambda:verify(True))
                            result["status"]=result["execution"]["status"]
                        except BaseException:
                            result["execution"]={"status":"fault","events":runner.events}
                            write_json(out/"result.json",result)
                            raise
                        result["latency"]["execution_ms"]=(time.monotonic()-started)*1000
                        save_artifacts(out,snap,cfg,result,plan)
        print(f"{result['status']}: {out/'report.html'}")
        if result.get("reason"):
            print(result["reason"],file=sys.stderr)
        return 1 if result["status"] in ("plan_rejected","fault","unknown") else 0
    except KeyboardInterrupt:
        print("Interrupted. Existing robot torque is retained; inspect physical state.",file=sys.stderr)
        return 130
    except Exception as exc:
        if out:
            write_json(out/"error.json",{"error":f"{type(exc).__name__}: {exc}"})
        print(f"{type(exc).__name__}: {exc}",file=sys.stderr)
        return 1


if __name__=="__main__":
    raise SystemExit(main())
