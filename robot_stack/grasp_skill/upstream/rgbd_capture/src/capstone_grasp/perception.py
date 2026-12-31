from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import numpy as np
import cv2
from scipy.spatial import cKDTree

from .config import mobile_modules


@dataclass
class Detection:
    label: str
    confidence: float
    mask: np.ndarray
    category: str = "unselected"


@dataclass
class Snapshot:
    rgb: np.ndarray
    xyz: np.ndarray                 # metric points in COLOR optical frame
    uv: np.ndarray                  # corresponding RGB pixel coordinates
    depth_raw: np.ndarray
    meta: dict
    detections: list[Detection] = field(default_factory=list)
    live: bool = False

    def validate(self):
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 HxWx3 RGB")
        if self.xyz.ndim != 2 or self.xyz.shape[1:] != (3,) or self.uv.shape != (len(self.xyz),2):
            raise ValueError("Point/pixel correspondence shape mismatch")
        if self.meta.get("camera_frame") != "color_optical" or self.meta.get("units") != "m_rad":
            raise ValueError("Expected metric color_optical point cloud")
        if self.depth_raw.ndim!=2 or self.depth_raw.dtype!=np.uint16:
            raise ValueError("Expected original uint16 Z16 depth image")
        if not np.isfinite(self.meta.get("host_monotonic_s",np.nan)) or not self.meta.get("camera_serial"):
            raise ValueError("Missing capture timestamp/camera identity")
        if not np.isfinite(self.xyz).all() or not np.isfinite(self.uv).all() or np.any(self.xyz[:,2] <= 0):
            raise ValueError("Point cloud contains invalid depth/coordinates")
        h,w = self.rgb.shape[:2]
        if np.any(self.uv < 0) or np.any(self.uv[:,0] >= w) or np.any(self.uv[:,1] >= h):
            raise ValueError("Point pixels are outside the RGB image")
        for d in self.detections:
            if d.mask.shape != (h,w) or d.mask.dtype != bool or not 0 <= d.confidence <= 1:
                raise ValueError("Invalid recorded detection")
        return self

    def save(self,path):
        self.validate()
        masks = np.stack([d.mask for d in self.detections]) if self.detections else np.empty((0,*self.rgb.shape[:2]),bool)
        labels = [{"label":d.label,"confidence":float(d.confidence),"category":d.category} for d in self.detections]
        np.savez_compressed(path,rgb=self.rgb,xyz=self.xyz,uv=self.uv,depth_raw=self.depth_raw,
                            meta=json.dumps(self.meta,allow_nan=False),masks=masks,detections=json.dumps(labels))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            ds = json.loads(str(f["detections"]))
            masks = f["masks"]
            if len(ds) != len(masks):
                raise ValueError("Recorded masks and labels differ")
            out = cls(f["rgb"],f["xyz"],f["uv"],f["depth_raw"],json.loads(str(f["meta"])),
                      [Detection(d["label"],d["confidence"],m.astype(bool),d.get("category","unselected")) for d,m in zip(ds,masks)])
        # Serialized host timestamps never authorize physical execution.
        return out.validate()


def voxelize(points,size):
    points = np.asarray(points,float).reshape(-1,3)
    if not len(points):
        return points
    _,idx = np.unique(np.floor(points/size).astype(np.int64),axis=0,return_index=True)
    return points[np.sort(idx)]


def mask_indices(snapshot,mask,vision):
    if mask.shape != snapshot.rgb.shape[:2]:
        raise ValueError("Segmentation mask must match original RGB resolution")
    radius = vision["erosion_px"]
    if radius:
        mask = cv2.erode(mask.astype(np.uint8),np.ones((2*radius+1,2*radius+1),np.uint8)).astype(bool)
    uv = snapshot.uv.astype(int)
    selected = mask[uv[:,1],uv[:,0]]
    selected &= (snapshot.xyz[:,2] >= vision["min_depth_m"]) & (snapshot.xyz[:,2] <= vision["max_depth_m"])
    return selected


def object_cloud(snapshot,detection,vision):
    selected = mask_indices(snapshot,detection.mask,vision)
    points = voxelize(snapshot.xyz[selected],vision["voxel_m"])
    if len(points) >= 10:
        # A mask can contain remote background through depth holes.
        tree = cKDTree(points)
        distances,_ = tree.query(points,k=min(8,len(points)))
        mean = distances[:,1:].mean(axis=1)
        points = points[mean <= np.median(mean)+3*max(float(np.std(mean)),.001)]
    if len(points) < vision["min_points"]:
        raise ValueError("Too few valid object depth points")
    return points


def eligible(detections,cfg):
    v = cfg["vision"]
    out = []
    for d in detections:
        if d.label not in v["classes"] or d.confidence < v["confidence"]:
            continue
        d.category = ("trash_candidate" if d.label in v["trash_candidates"] else
                      "lost_candidate" if d.label in v["lost_candidates"] else "unselected")
        if d.category != "unselected":
            out.append(d)
    return sorted(out,key=lambda d:d.confidence,reverse=True)


def map_color_cloud(xyz_depth,texture,T_color_depth,width,height):
    """Map native depth geometry to color, rejecting out-of-FOV/occluded points."""
    from .geometry import points_in
    xyz_depth=np.asarray(xyz_depth,float).reshape(-1,3)
    texture=np.asarray(texture,float).reshape(-1,2)
    if len(xyz_depth)!=len(texture):
        raise ValueError("Depth vertices/texture coordinates length mismatch")
    valid=(xyz_depth[:,2]>0)&np.isfinite(xyz_depth).all(axis=1)&np.isfinite(texture).all(axis=1)
    xyz=points_in(T_color_depth,xyz_depth[valid])
    uv=np.rint(texture[valid]*[width,height]).astype(np.int32)
    inside=(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)&(xyz[:,2]>0)
    xyz,uv=xyz[inside],uv[inside]
    zbuffer=np.full(height*width,np.inf)
    idx=uv[:,1]*width+uv[:,0]
    np.minimum.at(zbuffer,idx,xyz[:,2])
    visible=xyz[:,2]<=zbuffer[idx]+.003
    return xyz[visible],uv[visible]


def load_native_snapshot(path):
    """Read an atomic hardware-worker packet without importing native drivers."""
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f["meta"]))
        h,w=f["rgb"].shape[:2]
        xyz,uv=map_color_cloud(f["vertices"],f["texture"],meta["T_color_depth"],w,h)
        return Snapshot(f["rgb"],xyz,uv,f["depth_raw"],meta,live=True).validate()


class Segmenter:
    def __init__(self,cfg):
        path = Path(cfg["paths"]["weights"])
        if not path.is_file():
            raise ValueError(f"Local segmentation weights missing: {path}. No automatic download is performed.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the vision extra with a Torch build matching Jetson/CUDA; see README.ko.md") from exc
        self.model = YOLO(str(path),task="segment")
        self.cfg = cfg

    def __call__(self,snapshot):
        v = self.cfg["vision"]
        # Ultralytics ndarray input is BGR; RGB capture is converted explicitly.
        result = self.model.predict(snapshot.rgb[...,::-1].copy(),conf=v["confidence"],
                      device=v["device"],retina_masks=True,verbose=False)[0]
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy()
        boxes = result.boxes
        out=[]
        for mask,cls,conf in zip(masks,boxes.cls.cpu().numpy(),boxes.conf.cpu().numpy()):
            if mask.shape != snapshot.rgb.shape[:2]:
                mask = cv2.resize(mask,(snapshot.rgb.shape[1],snapshot.rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
            out.append(Detection(result.names[int(cls)],float(conf),mask>.5))
        return out


class RealSenseSource:
    """One background capture thread; retain only the newest frameset."""
    def __init__(self,cfg,pose_reader=None):
        self.cfg,self.pose_reader = cfg,pose_reader
        self.lock = threading.Condition()
        self.latest = None
        self.error = None
        self.stop = threading.Event()
        self.thread = None
        self.pipeline = None

    def __enter__(self):
        mobile_modules(self.cfg)
        from capstone_mobile.config import load_config
        from capstone_mobile.camera import CameraSettings, _selected_device
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise RuntimeError("pyrealsense2 is not installed in this environment; see hardware extra") from exc
        self.rs = rs
        self.settings = CameraSettings.from_dict(load_config(self.cfg["paths"]["mobile_config"])["camera"])
        # Same serial-specific cooperative lock as the other hardware adapters.
        from capstone_mobile.canbus import adapter_lock
        self.device_lock = adapter_lock("camera-"+self.settings.serial)
        self.device_lock.__enter__()
        try:
            ctx = rs.context({"inherit":False})
            _selected_device(rs,ctx,self.settings)
            self.pipeline = rs.pipeline(ctx)
            conf=rs.config()
            conf.enable_device(self.settings.serial)
            conf.enable_stream(rs.stream.color,self.settings.width,self.settings.height,rs.format.rgb8,self.settings.fps)
            conf.enable_stream(rs.stream.depth,self.settings.width,self.settings.height,rs.format.z16,self.settings.fps)
            profile=self.pipeline.start(conf)
            self.scale=profile.get_device().first_depth_sensor().get_depth_scale()
            if not np.isfinite(self.scale) or self.scale <= 0:
                raise ValueError("Invalid device depth scale")
            self.thread=threading.Thread(target=self._capture,daemon=True)
            self.thread.start()
            time.sleep(self.settings.warmup_s)
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def _capture(self):
        try:
            last_color=last_depth=None
            while not self.stop.is_set():
                frames=self.pipeline.wait_for_frames(timeout_ms=1000)
                color,depth=frames.get_color_frame(),frames.get_depth_frame()
                if not color or not depth:
                    raise ValueError("Frameset is missing RGB/Depth")
                cn,dn=color.get_frame_number(),depth.get_frame_number()
                if cn==last_color or dn==last_depth:
                    continue
                last_color,last_depth=cn,dn
                host=time.monotonic()
                feedback=None if self.pose_reader is None else self.pose_reader()
                robot=None if feedback is None else {"q":tuple(feedback.joints),"gripper_m":float(feedback.gripper_m)}
                with self.lock:
                    self.latest=(frames,host,robot)
                    self.lock.notify_all()
        except Exception as exc:
            if not self.stop.is_set():
                with self.lock:
                    self.error=exc
                    self.lock.notify_all()

    def read(self,after=0.0,timeout=3.0):
        deadline=time.monotonic()+timeout
        with self.lock:
            while self.latest is None or self.latest[1] <= after:
                if self.error:
                    raise RuntimeError(f"RGB-D capture failed: {self.error}") from self.error
                remaining=deadline-time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Fresh RGB-D frame timeout")
                self.lock.wait(min(remaining,.1))
            if self.error:
                raise RuntimeError(f"RGB-D capture failed: {self.error}") from self.error
            frames,host,robot=self.latest
        color,depth=frames.get_color_frame(),frames.get_depth_frame()
        if not color or not depth:
            raise ValueError("Frameset missing RGB or depth")
        if str(color.get_frame_timestamp_domain()) != str(depth.get_frame_timestamp_domain()):
            raise ValueError("RGB/Depth timestamps have different domains")
        if abs(color.get_timestamp()-depth.get_timestamp()) > 1000/self.settings.fps:
            raise ValueError("RGB/Depth frame skew exceeds one period")
        pc=self.rs.pointcloud()
        pc.map_to(color)
        points=pc.calculate(depth)
        xyz=np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1,3).copy()
        tex=np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1,2)
        ex=depth.profile.get_extrinsics_to(color.profile)
        t=np.eye(4)
        t[:3,:3]=np.array(ex.rotation).reshape(3,3,order="F")
        t[:3,3]=ex.translation
        h,w=self.settings.height,self.settings.width
        # Exclude depth points occluded in RGB, rather than applying a mask to
        # unrelated depth pixels or deprojecting a resampled depth with wrong K.
        xyz,uv=map_color_cloud(xyz,tex,t,w,h)
        intr=color.profile.as_video_stream_profile().get_intrinsics()
        di=depth.profile.as_video_stream_profile().get_intrinsics()
        def intr_dict(i):
            return {"width":i.width,"height":i.height,"fx":i.fx,"fy":i.fy,"ppx":i.ppx,"ppy":i.ppy,
                    "coeffs":list(i.coeffs),"model":str(i.model)}
        meta={"units":"m_rad","camera_frame":"color_optical","camera_serial":self.settings.serial,
              "camera_model":self.settings.model,"host_monotonic_s":host,"captured_utc":datetime.now(timezone.utc).isoformat(),
              "color_timestamp_ms":color.get_timestamp(),"depth_timestamp_ms":depth.get_timestamp(),
              "color_frame_number":color.get_frame_number(),"depth_frame_number":depth.get_frame_number(),
              "timestamp_domain":str(color.get_frame_timestamp_domain()),"q_capture":None if robot is None else robot["q"],
              "gripper_m_capture":None if robot is None else robot["gripper_m"],
              "depth_scale_m":self.scale,"color_intrinsics":intr_dict(intr),"depth_intrinsics":intr_dict(di),
              "T_color_depth":t.tolist(),"synthetic":False}
        return Snapshot(np.asanyarray(color.get_data()).copy(),xyz,uv,
                        np.asanyarray(depth.get_data()).copy(),meta,live=True).validate()

    def __exit__(self,*args):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1.5)
        try:
            if self.pipeline:
                self.pipeline.stop()
        finally:
            self.device_lock.__exit__(*args)
