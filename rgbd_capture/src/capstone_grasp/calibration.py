from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

from .config import write_json
from .geometry import inverse, pose_error, transform


def mean_pose(poses):
    out=np.eye(4)
    out[:3,:3]=Rotation.from_matrix(np.array([p[:3,:3] for p in poses])).mean().as_matrix()
    out[:3,3]=np.mean([p[:3,3] for p in poses],axis=0)
    return out


def check_diversity(poses):
    vectors=np.array([Rotation.from_matrix(poses[0][:3,:3].T@p[:3,:3]).as_rotvec() for p in poses[1:]])
    if len(vectors)<3 or np.linalg.svd(vectors,compute_uv=False)[1]<np.deg2rad(8):
        raise ValueError("Calibration needs rotations about at least two independent axes")


def handeye_observations(records,model,cfg):
    """Check observation identity/quality for fitting or external-result validation."""
    if not isinstance(records,list):
        raise ValueError("Calibration samples must be a JSON list")
    if len(records)<cfg["calibration"]["min_samples"]:
        raise ValueError(f"Need at least {cfg['calibration']['min_samples']} calibration samples")
    serials={r["camera_serial"] for r in records}
    if len(serials)!=1 or any(r.get("model_sha256")!=model.digest or r.get("camera_frame")!="color_optical" for r in records):
        raise ValueError("Calibration samples mix robot models/cameras/frames")
    boards={json.dumps(r["board"],sort_keys=True) for r in records if "board" in r}
    if len(boards)>1:
        raise ValueError("Calibration samples use different checkerboard dimensions/square sizes")
    if any(not np.isfinite(r["reprojection_px"]) or r["reprojection_px"]>cfg["calibration"]["max_reprojection_px"] for r in records):
        raise ValueError("Board reprojection error exceeds threshold")
    robot=[transform(r["T_B_E"]) for r in records]
    board=[transform(r["T_C_board"]) for r in records]
    return next(iter(serials)),robot,board


def import_ros_handeye(result,model,cfg,*,mode,camera_serial,frame_transforms=None,validation_records=None):
    """Import AgileX's position/quaternion JSON; validate without refitting X.

    The ROS result is T_ee_cam, orientation is [x,y,z,w], translation is m.
    Optional frame bridges give T_E_ee and T_cam_C, so the application receives
    T_E_C = T_E_ee @ T_ee_cam @ T_cam_C. Identity bridges require matching frames.
    """
    if mode!="eye_in_hand":
        raise ValueError("Wrist camera requires an eye_in_hand result, not eye_to_hand")
    if not isinstance(camera_serial,str) or not camera_serial.strip():
        raise ValueError("A measured camera serial is required")
    if not isinstance(result,dict):
        raise ValueError("ROS hand-eye result must be a JSON object")
    if result.get("mode",mode)!=mode:
        raise ValueError("ROS result mode does not match eye_in_hand")
    position=np.asarray(result["position"],float)
    quaternion=np.asarray(result["orientation"],float)
    if position.shape!=(3,) or not np.isfinite(position).all():
        raise ValueError("ROS position must contain three finite values in meters")
    if quaternion.shape!=(4,) or not np.isfinite(quaternion).all() or not np.isclose(np.linalg.norm(quaternion),1.,atol=1e-6):
        raise ValueError("ROS orientation must be a unit quaternion [x,y,z,w]")
    if frame_transforms is None:
        frame_transforms={"T_E_ee":np.eye(4).tolist(),"T_cam_C":np.eye(4).tolist()}
    if not isinstance(frame_transforms,dict) or set(frame_transforms)!={"T_E_ee","T_cam_C"}:
        raise ValueError("Frame transforms must contain T_E_ee and T_cam_C")
    E_ee=transform(frame_transforms["T_E_ee"])
    cam_C=transform(frame_transforms["T_cam_C"])
    ee_cam=np.eye(4)
    ee_cam[:3,:3]=Rotation.from_quat(quaternion).as_matrix()
    ee_cam[:3,3]=position
    T=transform(E_ee@ee_cam@cam_C)
    record={"units":"m_rad","verified":False,"synthetic":bool(result.get("synthetic",False)),
            "camera_serial":camera_serial,"camera_frame":"color_optical","model_sha256":model.digest,
            "T_E_C":T.tolist(),"method":"agilexrobotics/handeye_calibration_ros import (no refit)",
            "source_repository":"https://github.com/agilexrobotics/handeye_calibration_ros",
            "source_mode":mode,"source_position_m":position.tolist(),"source_orientation_xyzw":quaternion.tolist(),
            "frame_transforms":{"T_E_ee":E_ee.tolist(),"T_cam_C":cam_C.tolist()},
            "validation_count":0,"validation_method":"Not yet independently validated"}
    if validation_records is not None:
        serial,robot,board=handeye_observations(validation_records,model,cfg)
        if serial!=camera_serial:
            raise ValueError("Validation camera serial does not match imported result")
        check_diversity(robot)
        poses=[r@T@b for r,b in zip(robot,board)]
        reference=mean_pose(poses)
        errors=np.array([pose_error(reference,p) for p in poses])
        translation_rms=float(np.sqrt(np.mean(errors[:,0]**2)))
        rotation_rms=float(np.rad2deg(np.sqrt(np.mean(errors[:,1]**2))))
        record.update(verified=translation_rms<=cfg["calibration"]["translation_rms_m"] and
                      rotation_rms<=cfg["calibration"]["rotation_rms_deg"],
                      synthetic=record["synthetic"] or any(r.get("synthetic",False) for r in validation_records),
                      validation_count=len(poses),validation_translation_rms_m=translation_rms,
                      validation_rotation_rms_deg=rotation_rms,
                      validation_method="Fixed-board consistency on supplied independent observations; X is not refitted")
    return record


def solve_handeye(records,model,cfg):
    serial,robot,board=handeye_observations(records,model,cfg)
    # Deterministic holdout: every fourth pose, never used to fit hand-eye.
    train=[i for i in range(len(records)) if i%4!=3]
    holdout=[i for i in range(len(records)) if i%4==3]
    if len(train)<8 or len(holdout)<3:
        raise ValueError("Need >=8 fitting and >=3 held-out observations")
    check_diversity([robot[i] for i in train])
    R,t=cv2.calibrateHandEye([robot[i][:3,:3] for i in train],[robot[i][:3,3] for i in train],
                            [board[i][:3,:3] for i in train],[board[i][:3,3] for i in train],method=cv2.CALIB_HAND_EYE_PARK)
    T=np.eye(4)
    T[:3,:3],T[:3,3]=R,np.asarray(t).ravel()
    T=transform(T)
    reference=mean_pose([robot[i]@T@board[i] for i in train])
    errors=np.array([pose_error(reference,robot[i]@T@board[i]) for i in holdout])
    translation_rms=float(np.sqrt(np.mean(errors[:,0]**2)))
    rotation_rms=float(np.rad2deg(np.sqrt(np.mean(errors[:,1]**2))))
    verified=translation_rms<=cfg["calibration"]["translation_rms_m"] and rotation_rms<=cfg["calibration"]["rotation_rms_deg"]
    return {"units":"m_rad","verified":verified,"synthetic":any(r.get("synthetic",False) for r in records),
            "camera_serial":serial,"camera_frame":"color_optical","model_sha256":model.digest,
            "T_E_C":T.tolist(),"method":"OpenCV PARK, every fourth observation held out",
            "sample_count":len(records),"holdout_count":len(holdout),
            "heldout_translation_rms_m":translation_rms,"heldout_rotation_rms_deg":rotation_rms}


def detect_board(snapshot,columns,rows,square_m):
    """Estimate board pose in color optical coordinates, independently of CAN."""
    if columns<3 or rows<3 or not np.isfinite(square_m) or square_m<=0:
        raise ValueError("Invalid checkerboard inner-corner count/square size")
    gray=cv2.cvtColor(snapshot.rgb,cv2.COLOR_RGB2GRAY)
    found,corners=cv2.findChessboardCornersSB(gray,(columns,rows))
    if not found:
        raise ValueError("Checkerboard not detected (use INNER corner counts)")
    uv=corners.reshape(-1,2)
    intr=snapshot.meta["color_intrinsics"]
    k=np.array([[intr["fx"],0,intr["ppx"]],[0,intr["fy"],intr["ppy"]],[0,0,1.]])
    coeff=np.array(intr["coeffs"],float)
    distortion=intr["model"].lower()
    if not np.any(coeff) or "none" in distortion:
        norm=cv2.undistortPoints(uv[:,None,:],k,None).reshape(-1,2)
    elif "inverse_brown_conrady" in distortion:
        # OpenCV's Brown coefficients are not inverse-Brown coefficients.
        import pyrealsense2 as rs
        i=rs.intrinsics()
        i.width,i.height=intr["width"],intr["height"]
        i.fx,i.fy,i.ppx,i.ppy=intr["fx"],intr["fy"],intr["ppx"],intr["ppy"]
        i.coeffs=intr["coeffs"]
        i.model=rs.distortion.inverse_brown_conrady
        rays=np.array([rs.rs2_deproject_pixel_to_point(i,p.tolist(),1.) for p in uv])
        norm=rays[:,:2]/rays[:,2,None]
    elif "brown_conrady" in distortion and "modified" not in distortion:
        norm=cv2.undistortPoints(uv[:,None,:],k,coeff).reshape(-1,2)
    else:
        raise ValueError(f"Unsupported color distortion for board solve: {distortion}")
    obj=np.zeros((rows*columns,3),np.float64)
    obj[:,:2]=np.mgrid[0:columns,0:rows].T.reshape(-1,2)*square_m
    ok,rvec,tvec=cv2.solvePnP(obj,norm,np.eye(3),None)
    if not ok or tvec[2,0]<=0:
        raise ValueError("Board pose solve failed")
    projected,_=cv2.projectPoints(obj,rvec,tvec,np.eye(3),None)
    error=float(np.sqrt(np.mean(np.sum(((projected.reshape(-1,2)-norm)*[intr["fx"],intr["fy"]])**2,axis=1))))
    T=np.eye(4)
    T[:3,:3]=cv2.Rodrigues(rvec)[0]
    T[:3,3]=tvec.ravel()
    return {"T_C_board":T.tolist(),"reprojection_px":error,"corners_px":uv.tolist(),
            "board":{"columns":columns,"rows":rows,"square_m":square_m}}


def board_observation(snapshot,model,columns,rows,square_m):
    board=detect_board(snapshot,columns,rows,square_m)
    if snapshot.meta.get("q_capture") is None:
        raise ValueError("Board found but robot joint feedback is missing; cannot save a hand-eye pair")
    if snapshot.meta.get("robot_stationary") is False:
        raise ValueError("Robot pose has not remained stationary for 0.5s")
    return {"camera_serial":snapshot.meta["camera_serial"],"camera_frame":"color_optical","model_sha256":model.digest,
            "T_B_E":model.fk(snapshot.meta["q_capture"]).tolist(),**board,
            "q_capture":snapshot.meta["q_capture"],"captured_utc":snapshot.meta["captured_utc"],
            "synthetic":snapshot.meta.get("synthetic",False)}


def solve_tcp(records,model,rpy,cfg):
    if len(records)<cfg["calibration"]["min_samples"]:
        raise ValueError("TCP pivot needs at least 12 observations of one fixed contact point")
    if any(r.get("model_sha256")!=model.digest for r in records):
        raise ValueError("TCP observations do not match robot model")
    poses=[transform(r["T_B_E"]) for r in records]
    check_diversity(poses)
    train=[p for i,p in enumerate(poses) if i%4!=3]
    test=[p for i,p in enumerate(poses) if i%4==3]
    a=np.vstack([np.c_[p[:3,:3],-np.eye(3)] for p in train])
    b=np.concatenate([-p[:3,3] for p in train])
    x,_,rank,singular=np.linalg.lstsq(a,b,rcond=None)
    if rank<6 or singular[-1]<.05:
        raise ValueError("TCP pivot poses are degenerate")
    errors=[np.linalg.norm(p[:3,:3]@x[:3]+p[:3,3]-x[3:]) for p in test]
    rms=float(np.sqrt(np.mean(np.square(errors))))
    T=np.eye(4)
    T[:3,:3]=Rotation.from_euler("xyz",rpy).as_matrix()
    T[:3,3]=x[:3]
    return {"units":"m_rad","verified":rms<=cfg["calibration"]["translation_rms_m"],
            "synthetic":any(r.get("synthetic",False) for r in records),"model_sha256":model.digest,
            "T_E_G":T.tolist(),"heldout_translation_rms_m":rms,"sample_count":len(records),
            "orientation_source":"User-measured flange->gripper RPY, xyz Euler, radians",
            "method":"Pivot fit with every fourth pose held out"}


def append_record(path,record):
    path=Path(path)
    records=json.loads(path.read_text()) if path.exists() else []
    if not isinstance(records,list):
        raise ValueError("Calibration samples must be a JSON list")
    records.append(record)
    write_json(path,records)
    return len(records)
