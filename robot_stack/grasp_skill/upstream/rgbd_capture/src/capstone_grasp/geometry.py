from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(value) -> np.ndarray:
    t = np.asarray(value, dtype=float)
    if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1], atol=1e-8):
        raise ValueError("Expected finite homogeneous 4x4 transform")
    r = t[:3,:3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1, atol=1e-6):
        raise ValueError("Rotation must be right-handed and orthonormal")
    return t.copy()


def pose(xyz=(0,0,0), rpy=(0,0,0)):
    t = np.eye(4)
    t[:3,:3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3,3] = xyz
    return transform(t)


def inverse(t):
    t = transform(t)
    out = np.eye(4)
    out[:3,:3] = t[:3,:3].T
    out[:3,3] = -out[:3,:3] @ t[:3,3]
    return out


def points_in(t, points):
    t = transform(t)
    return np.asarray(points) @ t[:3,:3].T + t[:3,3]


def pose_error(a,b):
    a,b = transform(a),transform(b)
    return float(np.linalg.norm(a[:3,3]-b[:3,3])), float(Rotation.from_matrix(a[:3,:3].T @ b[:3,:3]).magnitude())


class PiperModel:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        info = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.info = info
        self.mdh = np.asarray(info["mdh"], float)
        self.limits = np.asarray(info["limits_rad"], float)
        if self.mdh.shape != (6,4) or self.limits.shape != (6,2) or not np.isfinite(self.mdh).all() or not np.isfinite(self.limits).all():
            raise ValueError("Invalid PiPER model")
        if np.any(self.limits[:,0] >= self.limits[:,1]):
            raise ValueError("Invalid joint limits")

    def validate_q(self,q):
        q = np.asarray(q,float)
        if q.shape != (6,) or not np.isfinite(q).all() or np.any(q < self.limits[:,0]-1e-7) or np.any(q > self.limits[:,1]+1e-7):
            raise ValueError("Joint vector violates PiPER model limits")
        return q

    def chain(self,q):
        q = self.validate_q(q)
        t = np.eye(4)
        frames = [t.copy()]
        for angle,(d,a,alpha,offset) in zip(q,self.mdh):
            ct,st = math.cos(angle+offset), math.sin(angle+offset)
            ca,sa = math.cos(alpha),math.sin(alpha)
            link = np.array([[ct,-st,0,a],[ca*st,ca*ct,-sa,-sa*d],
                             [sa*st,sa*ct,ca,ca*d],[0,0,0,1]])
            t = t @ link
            frames.append(t.copy())
        return frames

    def fk(self,q):
        return self.chain(q)[-1]

    def ik(self,target,seed,position_tolerance=.002,rotation_tolerance=.02):
        target = transform(target)
        seed = self.validate_q(seed)
        def residual(q):
            t = self.fk(q)
            return np.r_[t[:3,3]-target[:3,3], .15*Rotation.from_matrix(target[:3,:3].T @ t[:3,:3]).as_rotvec()]
        lo,hi = self.limits[:,0]+1e-9,self.limits[:,1]-1e-9
        seeds = [np.clip(seed,lo,hi)]
        middle = (lo+hi)/2
        seeds.append(.75*seeds[0]+.25*middle)
        for wrist in (math.pi/2,-math.pi/2):
            seeds.append(np.clip([math.atan2(target[1,3],target[0,3]),1.9,-1.3,0,.8,wrist],lo,hi))
        for start in seeds:
            sol = least_squares(residual,start,bounds=(lo,hi),max_nfev=120,ftol=1e-8,xtol=1e-8,gtol=1e-8)
            pos,rot = pose_error(self.fk(sol.x),target)
            if pos <= position_tolerance and rot <= rotation_tolerance:
                return sol.x
        raise ValueError(f"No IK within tolerances (position={pos:.4f}m, rotation={rot:.3f}rad)")


class Calibration:
    def __init__(self,handeye,tcp,model,serial,*,allow_synthetic=False):
        self.handeye,self.tcp = handeye,tcp
        for name,record in (("handeye",handeye),("tcp",tcp)):
            if record.get("verified") is not True:
                raise ValueError(f"{name} calibration is not verified")
            if record.get("synthetic",False) and not allow_synthetic:
                raise ValueError("Synthetic calibration cannot be used for real devices")
            if record.get("model_sha256") != model.digest:
                raise ValueError(f"{name} calibration does not match robot model")
            if record.get("units") != "m_rad":
                raise ValueError(f"{name}: expected m_rad units")
        if handeye.get("camera_serial") != serial or handeye.get("camera_frame") != "color_optical":
            raise ValueError("Hand-eye camera serial/frame mismatch")
        self.T_E_C = transform(handeye["T_E_C"])
        self.T_E_G = transform(tcp["T_E_G"])

    @classmethod
    def load(cls,cfg,model,serial):
        h = json.loads(Path(cfg["paths"]["handeye"]).read_text())
        t = json.loads(Path(cfg["paths"]["tcp"]).read_text())
        return cls(h,t,model,serial)

    def camera_in_base(self,model,q):
        return model.fk(q) @ self.T_E_C

    def flange_goal(self,T_B_G):
        return transform(T_B_G) @ inverse(self.T_E_G)
