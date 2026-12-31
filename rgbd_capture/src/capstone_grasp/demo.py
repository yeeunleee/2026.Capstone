"""Synthetic fixtures exercise geometry without claiming model/hardware validation."""
from __future__ import annotations

from datetime import datetime, timezone
import time
import numpy as np

from .geometry import Calibration, inverse, points_in, pose
from .perception import Detection, Snapshot


def make_demo(cfg,model):
    cfg["grasp"]["support_z_m"]=-.12
    tcp=pose([0,0,.12],[0,0,np.pi/2])
    desired=pose([.42,0,-.02],[np.pi,0,0])
    q=model.ik(desired@inverse(tcp),[0,2,-1.5,0,.8,1.5])
    T_B_C=pose([.42,0,.50],[np.pi,0,0])
    T_E_C=inverse(model.fk(q))@T_B_C
    h={"verified":True,"synthetic":True,"units":"m_rad","model_sha256":model.digest,
       "camera_serial":"SYNTHETIC","camera_frame":"color_optical","T_E_C":T_E_C.tolist()}
    t={"verified":True,"synthetic":True,"units":"m_rad","model_sha256":model.digest,"T_E_G":tcp.tolist()}
    cal=Calibration(h,t,model,"SYNTHETIC",allow_synthetic=True)
    height,width=240,320
    fx=fy=300.
    cx,cy=width/2,height/2
    u,v=np.meshgrid(np.arange(width),np.arange(height))
    base_depth=.50-cfg["grasp"]["support_z_m"]
    z=np.full((height,width),base_depth)
    mask=(np.abs(u-cx)<12)&(np.abs(v-cy)<20)
    z[mask]-=.05
    xyz=np.c_[(u.ravel()-cx)*z.ravel()/fx,(v.ravel()-cy)*z.ravel()/fy,z.ravel()]
    rgb=np.full((height,width,3),[76,87,96],np.uint8)
    rgb[mask]=[70,180,130]
    intr={"width":width,"height":height,"fx":fx,"fy":fy,"ppx":cx,"ppy":cy,"coeffs":[0]*5,"model":"none"}
    meta={"units":"m_rad","camera_frame":"color_optical","camera_serial":"SYNTHETIC","synthetic":True,
          "host_monotonic_s":time.monotonic(),"captured_utc":datetime.now(timezone.utc).isoformat(),"q_capture":q.tolist(),
          "gripper_m_capture":.06,
          "depth_scale_m":.001,"color_intrinsics":intr,"depth_intrinsics":intr,"T_color_depth":np.eye(4).tolist(),
          "note":"Synthetic mask/class. Neural segmentation and real hardware are NOT tested by this demo.",
          "demo_support_z_m":cfg["grasp"]["support_z_m"]}
    snap=Snapshot(rgb,xyz,np.c_[u.ravel(),v.ravel()],np.rint(z/.001).astype(np.uint16),meta,
                  [Detection("bottle",.99,mask)]).validate()
    return snap,cal
