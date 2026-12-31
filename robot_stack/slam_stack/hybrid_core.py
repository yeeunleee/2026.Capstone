"""Planar, bounded complementary correction. No ROS or robot commands."""
import math
import numpy as np

def wrap(x):return math.atan2(math.sin(x),math.cos(x))
def matrix(p):
    x,y,a=p;c,s=math.cos(a),math.sin(a)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1]],float)
def pose(T):return np.array([T[0,3],T[1,3],math.atan2(T[1,0],T[0,0])])
def delta(a,b):
    d=np.array(a)-np.array(b);d[2]=wrap(d[2]);return d

def interpolate(history,stamp,max_gap=.12):
    """Interpolate only measured wheel samples, never extrapolate through loss."""
    if not history:return None
    for i in range(len(history)-1,0,-1):
        t1,p1=history[i];t0,p0=history[i-1]
        if t0<=stamp<=t1:
            if t1-t0>max_gap or t1<=t0:return None
            p=np.array(p0)+delta(p1,p0)*(stamp-t0)/(t1-t0);p[2]=wrap(p[2]);return p
    # An exact timestamp match is also valid (including the first sample).
    for t,p in (history[0],history[-1]):
        if abs(t-stamp)<1e-6:return np.array(p)
    return None

class Correction:
    def __init__(self):
        self.current=np.zeros(3);self.target=np.zeros(3);self.last_stamp=None
    def corrected(self,wheel):return pose(matrix(self.current)@matrix(wheel))
    def step(self,stamp,wheel):
        dt=0 if self.last_stamp is None else max(0,min(.1,stamp-self.last_stamp));self.last_stamp=stamp
        d=delta(self.target,self.current);norm=np.linalg.norm(d[:2])
        if norm>0:d[:2]*=min(1.,.1*dt/norm)
        d[2]=np.clip(d[2],-.12*dt,.12*dt)
        self.current+=d;self.current[2]=wrap(self.current[2]);return self.corrected(wheel)
    def observe(self,visual,wheel,translation_gate=.20,yaw_gate=.18):
        innovation=delta(visual,self.corrected(wheel))
        if not np.all(np.isfinite(innovation)) or np.linalg.norm(innovation[:2])>translation_gate or abs(innovation[2])>yaw_gate:return False
        candidate=pose(matrix(visual)@np.linalg.inv(matrix(wheel)))
        self.target+=.35*delta(candidate,self.target);self.target[2]=wrap(self.target[2]);return True

def visual_base_pose(reference_pose,reference_mount,current_mount,R,t):
    """PnP maps reference camera points into current camera coordinates."""
    cur_from_ref=np.eye(4);cur_from_ref[:3,:3]=R;cur_from_ref[:3,3]=t
    base_cur_from_ref=current_mount@cur_from_ref@np.linalg.inv(reference_mount)
    absolute=matrix(reference_pose)@np.linalg.inv(base_cur_from_ref)
    # Reject a planar constraint violation rather than hiding bad PnP with projection.
    tilt=math.acos(float(np.clip(absolute[2,2],-1,1)))
    if abs(absolute[2,3])>.12 or tilt>math.radians(8):return None
    return pose(absolute)
