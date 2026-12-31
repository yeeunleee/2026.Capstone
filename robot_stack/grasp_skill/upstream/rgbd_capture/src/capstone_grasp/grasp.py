from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial import cKDTree

from .geometry import inverse, points_in, transform
from .perception import eligible, object_cloud, mask_indices, voxelize


def point_segment_distance(points,a,b):
    d=b-a
    alpha=np.clip((points-a)@d/max(float(d@d),1e-15),0,1)
    return np.linalg.norm(points-(a+alpha[:,None]*d),axis=1)


def segment_samples(a,b,step=.01):
    return a+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/step))+1))[:,None]*(b-a)


def tool_boxes(width,g):
    f,th,dep,palm=g["finger_length_m"],g["finger_thickness_m"],g["finger_depth_m"],g["palm_height_m"]
    half=g["max_width_m"]/2+th
    boxes=[(np.array([-half,-dep/2,-f-palm]),np.array([half,dep/2,-f]))]
    for side in (-1,1):
        x=side*(width/2+th/2)
        boxes.append((np.array([x-th/2,-dep/2,-f]),np.array([x+th/2,dep/2,0])))
    return boxes


def remove_robot_points(points,q,width,model,calibration,cfg):
    """Self-filter using the same physically measured primitives as planning."""
    points=np.asarray(points).reshape(-1,3)
    own=np.zeros(len(points),bool)
    frames=model.chain(q)
    for a,b,r in zip(frames[:-1],frames[1:],cfg["collision"]["link_radii_m"]):
        own|=point_segment_distance(points,a[:3,3],b[:3,3])<r+.003
    T_B_G=frames[-1]@calibration.T_E_G
    local=points_in(inverse(T_B_G),points)
    for lo,hi in tool_boxes(width,cfg["grasp"]):
        own|=np.all((local>=lo-.003)&(local<=hi+.003),axis=1)
    camera=(frames[-1]@calibration.T_E_C)[:3,3]
    own|=np.linalg.norm(points-camera,axis=1)<cfg["collision"]["camera_radius_m"]+.003
    return points[~own]


@dataclass
class Candidate:
    T_B_G: np.ndarray
    T_C_G: np.ndarray
    width_m: float
    object_width_m: float
    label: str
    category: str
    confidence: float

    def record(self):
        return {"T_B_G":self.T_B_G.tolist(),"T_C_G":self.T_C_G.tolist(),"width_m":self.width_m,
                "object_width_m":self.object_width_m,"label":self.label,"category":self.category,"confidence":self.confidence}


@dataclass
class Plan:
    candidate: Candidate
    waypoints: list[dict]
    q_start: np.ndarray
    T_B_C: np.ndarray
    target_points: np.ndarray
    world: object
    rejected: list[str]
    frame_host_s: float
    synthetic: bool
    model_sha256: str

    def record(self):
        return {"candidate":self.candidate.record(),"q_start":self.q_start.tolist(),"T_B_C":self.T_B_C.tolist(),
                "waypoints":self.waypoints,"rejected":self.rejected,"frame_host_s":self.frame_host_s,
                "synthetic":self.synthetic,"model_sha256":self.model_sha256}


class CollisionWorld:
    """Conservative capsule/box approximation. Validation is required on hardware.

    Scene points only describe observed surfaces. This is not a complete model
    of occluded space; use a measured, uncluttered workspace for initial trials.
    """
    def __init__(self,cfg,model,calibration,environment,target):
        self.cfg,self.model,self.calibration=cfg,model,calibration
        self.environment=np.asarray(environment,float).reshape(-1,3)
        self.target=np.asarray(target,float).reshape(-1,3)
        self.environment_tree=cKDTree(self.environment) if len(self.environment) else None
        self.margin=cfg["collision"]["margin_m"]
        self.radii=np.array(cfg["collision"]["link_radii_m"])+self.margin
        self.attachment=None

    def _capsule_points(self,tree,points,a,b,radius):
        if tree is None:
            return False
        idx=tree.query_ball_point((a+b)/2,np.linalg.norm(b-a)/2+radius)
        return bool(idx) and bool(np.any(point_segment_distance(points[idx],a,b)<radius))

    def _obb(self,points,T_B_G,lo,hi):
        if not len(points):
            return False
        local=points_in(inverse(T_B_G),points)
        return bool(np.any(np.all((local>=np.array(lo)-self.margin)&(local<=np.array(hi)+self.margin),axis=1)))

    def _body_box(self,T_B_G,lo,hi,include_target):
        corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        corners=points_in(T_B_G,corners)
        if np.min(corners[:,2]) < self.cfg["grasp"]["support_z_m"]+self.margin:
            raise ValueError("Tool intersects support plane")
        for box in self.cfg["collision"].get("boxes",[]):
            if np.all(corners.max(0)+self.margin>=box["min"]) and np.all(corners.min(0)-self.margin<=box["max"]):
                raise ValueError("Tool intersects measured fixture/base box")
        if self._obb(self.environment,T_B_G,lo,hi) or (include_target and self._obb(self.target,T_B_G,lo,hi)):
            raise ValueError("Tool intersects observed scene")

    def check(self,q,width,phase,T_B_G):
        g,c=self.cfg["grasp"],self.cfg["collision"]
        frames=self.model.chain(q)
        origins=np.array([t[:3,3] for t in frames])
        target_tree=cKDTree(self.target) if len(self.target) and phase!="lift" else None
        segments=[]
        for i,(a,b,r) in enumerate(zip(origins[:-1],origins[1:],self.radii)):
            if np.linalg.norm(a-b)<1e-6:
                continue
            segments.append((i,a,b,r))
            if min(a[2],b[2])-r < g["support_z_m"]:
                raise ValueError("Arm capsule intersects support plane")
            if self._capsule_points(self.environment_tree,self.environment,a,b,r) or self._capsule_points(target_tree,self.target,a,b,r):
                raise ValueError("Arm capsule intersects observed scene")
            samples=segment_samples(a,b)
            for box in c.get("boxes",[]):
                if np.any(np.all((samples>=np.array(box["min"])-r-.005)&(samples<=np.array(box["max"])+r+.005),axis=1)):
                    raise ValueError("Arm capsule intersects measured fixture/base box")
        for i,a,b,r in segments:
            for j,d,e,s in segments:
                if j<=i+2:
                    continue
                if np.min(point_segment_distance(segment_samples(a,b),d,e)) < r+s+.005:
                    raise ValueError("Arm self collision")
        T_B_C=frames[-1]@self.calibration.T_E_C
        center=T_B_C[:3,3]
        radius=c["camera_radius_m"]+self.margin
        if center[2]-radius < g["support_z_m"] or self._capsule_points(self.environment_tree,self.environment,center,center,radius):
            raise ValueError("Wrist camera intersects scene/support")
        if self._capsule_points(target_tree,self.target,center,center,radius):
            raise ValueError("Wrist camera intersects target")
        for box in c.get("boxes",[]):
            nearest=np.clip(center,box["min"],box["max"])
            if np.linalg.norm(center-nearest)<radius:
                raise ValueError("Wrist camera intersects fixture")
        for i,a,b,r in segments:
            if i<4 and point_segment_distance(center[None,:],a,b)[0] < radius+r:
                raise ValueError("Wrist camera intersects arm")
        # G: x closes jaws; z points towards the object; TCP is fingertip center.
        for index,(lo,hi) in enumerate(tool_boxes(width,g)):
            include_target=phase!="lift" if index==0 else phase not in ("contact","lift")
            self._body_box(T_B_G,lo,hi,include_target)
            for i,a,b,r in segments:
                if i>=4: # Adjacent wrist/tool mounting is intentional.
                    continue
                local=points_in(inverse(T_B_G),segment_samples(a,b))
                if np.any(np.all((local>=lo-r-.005)&(local<=hi+r+.005),axis=1)):
                    raise ValueError("Gripper intersects non-adjacent arm link")
        if phase=="lift" and self.attachment is not None:
            lo,hi=self.attachment
            self._body_box(T_B_G,lo,hi,False)
            for i,a,b,r in segments:
                local=points_in(inverse(T_B_G),segment_samples(a,b))
                if np.any(np.all((local>=lo-r-.005)&(local<=hi+r+.005),axis=1)):
                    raise ValueError("Attached object intersects arm")


def candidates(points_B,T_B_C,detection,cfg):
    g=cfg["grasp"]
    lo,hi=np.quantile(points_B,[.01,.99],axis=0)
    support=g["support_z_m"]
    if hi[2]-support < g["min_height_m"] or lo[2]<support-.01:
        raise ValueError("Object too thin or support plane is inconsistent")
    center=(lo+hi)/2
    covariance=np.cov(points_B[:,:2].T)
    _,vectors=np.linalg.eigh(covariance)
    direction=vectors[:,0]
    angle=math.atan2(direction[1],direction[0])
    for yaw in (angle,angle+math.pi,angle+math.pi/2,angle-math.pi/2):
        x=np.array([math.cos(yaw),math.sin(yaw),0.])
        z=np.array([0.,0.,-1.])
        y=np.cross(z,x)
        projected=points_B@x
        low,high=np.quantile(projected,[.01,.99])
        object_width=float(high-low)
        width=object_width+2*g["clearance_m"]
        if not g["min_width_m"]<=object_width or width>g["max_width_m"]:
            continue
        position=center.copy()
        position[:2] += x[:2]*((low+high)/2-center@x)
        # At least 15mm fingertip clearance and enough insertion below top.
        position[2]=max(support+.015,hi[2]-min(.03,(hi[2]-support)*.6))
        if np.any(position<g["workspace_min"]) or np.any(position>g["workspace_max"]):
            continue
        T=np.eye(4)
        T[:3,:3]=np.column_stack([x,y,z])
        T[:3,3]=position
        yield Candidate(T,inverse(T_B_C)@T,float(width),object_width,detection.label,detection.category,detection.confidence)


def build_path(candidate,q_start,model,calibration,world,cfg):
    g=cfg["grasp"]
    T_grasp=candidate.T_B_G
    T_pre=T_grasp.copy()
    T_pre[2,3]+=g["pregrasp_m"]
    T_lift=T_grasp.copy()
    T_lift[2,3]+=g["lift_m"]
    for t in (T_pre,T_grasp,T_lift):
        if np.any(t[:3,3]<g["workspace_min"]) or np.any(t[:3,3]>g["workspace_max"]):
            raise ValueError("Approach/lift leaves configured workspace")
    q_pre=model.ik(calibration.flange_goal(T_pre),q_start)
    count=max(2,int(np.ceil(np.max(np.abs(q_pre-q_start))/g["joint_step_rad"]))+1)
    waypoints=[]
    for q in np.linspace(q_start,q_pre,count):
        T=model.fk(q)@calibration.T_E_G
        world.check(q,candidate.width_m,"approach",T)
        waypoints.append({"phase":"approach","q":q.tolist(),"T_B_G":T.tolist()})
    previous=q_pre
    for phase,start,finish in (("descend",T_pre,T_grasp),("lift",T_grasp,T_lift)):
        if phase=="lift":
            local=points_in(inverse(T_grasp),world.target)
            lo,hi=local.min(0),local.max(0)
            # Complete the visible target envelope down to its support plane.
            hi[2]=max(hi[2],T_grasp[2,3]-g["support_z_m"])
            world.attachment=(lo,hi)
        n=max(2,int(np.ceil(np.linalg.norm(finish[:3,3]-start[:3,3])/g["cartesian_step_m"]))+1)
        for alpha in np.linspace(0,1,n)[1:]:
            T=start.copy()
            T[:3,3]=(1-alpha)*start[:3,3]+alpha*finish[:3,3]
            q=model.ik(calibration.flange_goal(T),previous)
            if np.max(np.abs(q-previous))>g["max_joint_jump_rad"]:
                raise ValueError("IK branch jump")
            contact=phase=="descend" and T[2,3]-T_grasp[2,3]<.02
            width=candidate.object_width_m if phase=="lift" else candidate.width_m
            # Check intermediate joint configurations, not only TCP endpoints.
            samples=max(2,int(np.ceil(np.max(np.abs(q-previous))/g["joint_step_rad"]))+1)
            for qi in np.linspace(previous,q,samples)[1:]:
                actual=model.fk(qi)@calibration.T_E_G
                world.check(qi,width,"contact" if contact else phase,actual)
                waypoints.append({"phase":phase,"q":qi.tolist(),"T_B_G":actual.tolist()})
            previous=q
    # Also check the closed/contact configuration before lifting.
    grasp_q=next(w["q"] for w in reversed(waypoints) if w["phase"]=="descend")
    world.check(grasp_q,candidate.object_width_m,"contact",T_grasp)
    return waypoints


def plan_snapshot(snapshot,cfg,model,calibration):
    snapshot.validate()
    q=model.validate_q(snapshot.meta.get("q_capture"))
    T_B_C=calibration.camera_in_base(model,q)
    rejected=[]
    for detection in eligible(snapshot.detections,cfg):
        try:
            target=points_in(T_B_C,object_cloud(snapshot,detection,cfg["vision"]))
            full_mask=mask_indices(snapshot,detection.mask,{**cfg["vision"],"erosion_px":0})
            valid=(snapshot.xyz[:,2]>=cfg["vision"]["min_depth_m"])&(snapshot.xyz[:,2]<=cfg["vision"]["max_depth_m"])
            environment=points_in(T_B_C,voxelize(snapshot.xyz[valid&~full_mask],cfg["vision"]["voxel_m"]))
            width=snapshot.meta.get("gripper_m_capture")
            if width is None:
                width=cfg["grasp"]["max_width_m"]
            environment=remove_robot_points(environment,q,width,model,calibration,cfg)
            found=False
            for candidate in candidates(target,T_B_C,detection,cfg):
                found=True
                world=CollisionWorld(cfg,model,calibration,environment,target)
                try:
                    path=build_path(candidate,q,model,calibration,world,cfg)
                    return Plan(candidate,path,q,T_B_C,target,world,rejected,float(snapshot.meta["host_monotonic_s"]),
                                bool(snapshot.meta.get("synthetic",False)),model.digest)
                except ValueError as exc:
                    rejected.append(f"{detection.label}: {exc}")
            if not found:
                rejected.append(f"{detection.label}: no candidate fits gripper/workspace")
        except ValueError as exc:
            rejected.append(f"{detection.label}: {exc}")
    raise ValueError("No executable grasp candidate: "+("; ".join(rejected) if rejected else "no eligible detections"))
