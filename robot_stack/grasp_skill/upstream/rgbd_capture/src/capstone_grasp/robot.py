from __future__ import annotations

from contextlib import ExitStack
import time
import numpy as np
from scipy.spatial import cKDTree

from .config import mobile_modules
from .geometry import pose_error, points_in
from .perception import object_cloud, eligible, mask_indices, voxelize
from .grasp import remove_robot_points


class PiperConnection:
    """Opening the connection queries feedback only; execute() enables motion."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.stack=ExitStack()
        self.session=None

    def __enter__(self):
        mobile_modules(self.cfg)
        from capstone_mobile.config import load_config
        from capstone_mobile.canbus import adapter_lock,find_adapter,require_link
        from capstone_mobile.piper import PiperSession
        config=load_config(self.cfg["paths"]["mobile_config"])
        config["piper"]["freshness_s"]=self.cfg["robot"]["freshness_s"]
        try:
            serial=config["piper"]["adapter_serial"]
            self.stack.enter_context(adapter_lock(serial))
            interface=find_adapter(serial)
            require_link(interface,config["piper"]["bitrate"])
            self.session=PiperSession(interface,config)
            self.stack.callback(self.session.disconnect)
            self.session.connect()
            self.session.preflight()
            return self
        except BaseException:
            self.stack.close()
            raise

    def stable_pose(self,settle_s=None):
        first=self.session.pose()
        started=time.monotonic()
        while time.monotonic()-started<(settle_s or self.cfg["robot"]["settle_s"]):
            time.sleep(.02)
            current=self.session.pose()
            if np.max(np.abs(np.array(current.joints)-first.joints))>.003:
                raise ValueError("Arm is moving; stop and settle before RGB-D capture")
        return self.session.pose()

    def __exit__(self,*args):
        self.stack.close()


def validate_execution(plan,snapshot,cfg,model,calibration,current,now=None):
    now=time.monotonic() if now is None else now
    if plan.synthetic or snapshot.meta.get("synthetic",False) or not snapshot.live:
        raise ValueError("Execution requires a new LIVE observation; replay/demo cannot move hardware")
    if now-plan.frame_host_s>cfg["robot"]["plan_max_age_s"] or now<plan.frame_host_s:
        raise ValueError("Grasp plan is stale")
    if np.max(np.abs(np.array(current.joints)-plan.q_start))>.01:
        raise ValueError("Robot moved since capture")
    if not cfg["collision"]["geometry_verified"] or not cfg["collision"]["workspace_verified"]:
        raise ValueError("Measure/validate tool-camera collision geometry and workspace before execute")
    if model.digest!=plan.model_sha256:
        raise ValueError("Plan/robot model mismatch")
    for record in (calibration.handeye,calibration.tcp):
        if record.get("synthetic",False) or record.get("verified") is not True:
            raise ValueError("Execution requires measured and validated calibration")
    # Check current SDK FK against our pinned model and intersect read-back limits
    # in Executor before enabling. Offline replay never substitutes for this.


def verify_target(snapshot,plan,cfg,model,calibration,segmenter,*,lifted=False):
    if not snapshot.live or time.monotonic()-snapshot.meta["host_monotonic_s"]>cfg["robot"]["freshness_s"]*4:
        raise ValueError("Target verification requires a fresh live frame")
    snapshot.detections=segmenter(snapshot)
    T=calibration.camera_in_base(model,snapshot.meta["q_capture"])
    reference=np.median(plan.target_points,axis=0)
    if lifted:
        reference=reference+[0,0,cfg["grasp"]["lift_m"]]
    choices=[]
    for d in eligible(snapshot.detections,cfg):
        if d.label==plan.candidate.label:
            try:
                p=points_in(T,object_cloud(snapshot,d,cfg["vision"]))
                error=float(np.linalg.norm(np.median(p,axis=0)-reference))
                choices.append((error,d,p))
            except ValueError:
                pass
    if not choices:
        raise ValueError("Target is not visible for verification")
    error,d,points=min(choices,key=lambda item:item[0])
    tolerance=cfg["robot"]["target_tolerance_m"]
    if not lifted:
        tolerance=min(tolerance,cfg["grasp"]["clearance_m"]/2)
    if error>tolerance:
        raise ValueError(f"Target position changed or identity is ambiguous ({error:.3f}m)")
    if not lifted:
        full=mask_indices(snapshot,d.mask,{**cfg["vision"],"erosion_px":0})
        z=snapshot.xyz[:,2]
        v=cfg["vision"]
        environment=points_in(T,voxelize(snapshot.xyz[~full&(z>=v["min_depth_m"])&(z<=v["max_depth_m"])],v["voxel_m"]))
        environment=remove_robot_points(environment,snapshot.meta["q_capture"],snapshot.meta["gripper_m_capture"],model,calibration,cfg)
        # Newly observed surfaces enter the collision world, including surfaces
        # revealed by the wrist camera after reaching pre-grasp.
        plan.world.environment=voxelize(np.vstack([plan.world.environment,environment]),v["voxel_m"])
        plan.world.environment_tree=cKDTree(plan.world.environment)
        plan.world.target=points
        for w in plan.waypoints:
            near=w["phase"]=="descend" and w["T_B_G"][2][3]-plan.candidate.T_B_G[2,3]<.02
            phase="contact" if near else w["phase"]
            width=plan.candidate.object_width_m if phase=="lift" else plan.candidate.width_m
            plan.world.check(w["q"],width,phase,np.array(w["T_B_G"]))
    return {"matched_label":d.label,"centroid_error_m":error,"point_count":len(points)}


class Executor:
    def __init__(self,session,cfg,model,calibration,*,clock=time.monotonic,sleep=time.sleep):
        self.session,self.cfg,self.model,self.calibration=session,cfg,model,calibration
        self.clock,self.sleep=clock,sleep
        self.armed=False
        self.events=[]

    def event(self,state,**details):
        self.events.append({"state":state,"host_monotonic_s":self.clock(),**details})

    def hold(self):
        # A fresh measured pose may be held; no torque-off on a mounted arm.
        p=self.session.pose()
        self.session.command(p.joints,p.gripper_m,self.cfg["robot"]["force_n"],move_gripper=False)

    def arm(self,q):
        from .geometry import pose,pose_error
        p=self.session.preflight()
        if np.max(np.abs(np.array(p.joints)-q))>.01:
            raise ValueError("Robot moved before enabling")
        self.session.driver.set_speed_percent(self.cfg["robot"]["speed_percent"])
        self.session.driver.set_motion_mode(self.session.driver.OPTIONS.MOTION_MODE.J)
        if not hasattr(self.session.driver,"fk"):
            raise ValueError("Installed SDK must expose FK for robot-model cross-check")
        sdk=self.session.driver.fk(list(p.joints))
        pos,angle=pose_error(self.model.fk(p.joints),pose(sdk[:3],sdk[3:]))
        if pos>.002 or angle>.02:
            raise ValueError("Pinned robot FK and installed SDK disagree")
        self.armed=True
        # PiPER arm.enable() enables joints, not the gripper. A width-mode
        # command holds the measured gap and enables its driver (status_code=1).
        self.session.command(p.joints,p.gripper_m,self.cfg["robot"]["force_n"],move_gripper=True)
        self.session.driver.enable()
        started=self.clock()
        deadline=started+3
        last_enable=started
        while self.clock()<deadline:
            try:
                p=self.session.pose(enabled_after=started)
            except RuntimeError as exc:
                if "Waiting for fresh post-enable" not in str(exc):
                    raise
                if self.clock()-last_enable>=.2:
                    self.session.driver.enable()
                    last_enable=self.clock()
                self.sleep(.05)
                continue
            if all(p.enabled) and p.gripper_enabled:
                self.event("ARMED")
                return
            if self.clock()-last_enable>=.2:
                self.session.driver.enable()
                last_enable=self.clock()
            self.sleep(.05)
        raise TimeoutError("Arm enable feedback timeout")

    def move(self,q,width):
        self.session.validate_pose(q,width)
        self.session.command(q,width,self.cfg["robot"]["force_n"],move_gripper=False)
        deadline=self.clock()+self.cfg["robot"]["waypoint_timeout_s"]
        stable_since=None
        while self.clock()<deadline:
            p=self.session.pose(require_enabled=True)
            reached=np.max(np.abs(np.array(p.joints)-q))<self.cfg["robot"]["position_tolerance_rad"]
            position,rotation=pose_error(self.model.fk(p.joints),self.model.fk(q))
            reached=bool(reached and position<=.002 and rotation<=.02)
            if reached:
                stable_since=self.clock() if stable_since is None else stable_since
                if self.clock()-stable_since>=.06:
                    return p
            else:
                stable_since=None
            self.sleep(.02)
        raise TimeoutError("Joint waypoint was not reached")

    def grip(self,width):
        p=self.session.pose(require_enabled=True)
        self.session.command(p.joints,width,self.cfg["robot"]["force_n"],move_gripper=True)
        deadline=self.clock()+3
        history=[]
        while self.clock()<deadline:
            p=self.session.pose(require_enabled=True)
            history.append(p.gripper_m)
            if len(history)>=15 and np.ptp(history[-15:])<.0005:
                return p.gripper_m
            self.sleep(.03)
        raise TimeoutError("Gripper did not settle")

    def execute(self,plan,snapshot,verify_before,verify_after):
        try:
            p=self.session.preflight()
            validate_execution(plan,snapshot,self.cfg,self.model,self.calibration,p,now=self.clock())
            # Intersect actual firmware bounds BEFORE any torque/gripper command.
            for w in plan.waypoints:
                self.session.validate_pose(w["q"],plan.candidate.width_m)
            for opening in np.linspace(p.gripper_m,plan.candidate.width_m,8):
                plan.world.check(p.joints,float(opening),"approach",self.model.fk(p.joints)@self.calibration.T_E_G)
            verify_before()
            self.arm(plan.q_start)
            opening=self.grip(plan.candidate.width_m)
            if abs(opening-plan.candidate.width_m)>.003:
                raise ValueError("Gripper did not reach planned opening")
            last_phase=None
            closed=False
            gap=None
            for w in plan.waypoints:
                phase=w["phase"]
                if phase!=last_phase:
                    self.event(phase.upper())
                    if phase=="descend":
                        self.sleep(self.cfg["robot"]["settle_s"])
                        verify_before()
                    elif phase=="lift":
                        gap=self.grip(0.)
                        if gap<.002 or gap>plan.candidate.width_m-.002:
                            raise ValueError("Gripper feedback gives no evidence of an object")
                        for lift in plan.waypoints:
                            if lift["phase"]=="lift":
                                plan.world.check(lift["q"],gap,"lift",np.array(lift["T_B_G"]))
                        closed=True
                        self.event("CLOSED",measured_gap_m=gap)
                    last_phase=phase
                self.move(np.array(w["q"]),gap if closed else opening)
            self.sleep(self.cfg["robot"]["settle_s"])
            try:
                visual=verify_after()
                final_gap=self.session.pose(require_enabled=True).gripper_m
                success=final_gap>.002 and final_gap<opening-.002
                result={"status":"success" if success else "unknown","visual_evidence":visual,"gripper_gap_m":final_gap}
            except (ValueError,TimeoutError) as exc:
                result={"status":"unknown","reason":str(exc),"gripper_gap_m":gap}
            self.hold()
            self.event("DONE",**result)
            return {**result,"events":self.events}
        except BaseException as exc:
            self.event("FAULT",reason=str(exc))
            if self.armed:
                try:
                    self.hold()
                except Exception as hold_error:
                    self.event("HOLD_UNAVAILABLE",reason=str(hold_error))
            raise
