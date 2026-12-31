"""Official URDF/STL geometry for display; independent of motion execution."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import pose


def origin(node):
    if node is None:return np.eye(4)
    return pose([float(v) for v in node.get("xyz","0 0 0").split()],
                [float(v) for v in node.get("rpy","0 0 0").split()])


def stl_vertices(path):
    raw=Path(path).read_bytes()
    count=int.from_bytes(raw[80:84],"little") if len(raw)>=84 else 0
    if count and len(raw)==84+50*count:
        dtype=np.dtype([("normal","<f4",3),("vertices","<f4",(3,3)),("attr","<u2")])
        faces=np.frombuffer(raw,dtype,offset=84,count=count)["vertices"].astype(float)
    else:
        values=re.findall(rb"vertex\s+([-+\deE.]+)\s+([-+\deE.]+)\s+([-+\deE.]+)",raw)
        faces=np.asarray(values,float).reshape(-1,3,3)
    if not len(faces) or not np.isfinite(faces).all():raise ValueError(f"Invalid STL {path}")
    # Spatial vertex clustering keeps closed silhouettes far better than taking
    # every nth triangle. Preserve upstream originals; only display is reduced.
    vertices=faces.reshape(-1,3)
    keys=np.floor(vertices/.002).astype(np.int32)
    _,inv=np.unique(keys,axis=0,return_inverse=True)
    counts=np.bincount(inv)
    clustered=np.column_stack([np.bincount(inv,weights=vertices[:,i])/counts for i in range(3)])
    indices=inv.reshape(-1,3)
    valid=(indices[:,0]!=indices[:,1])&(indices[:,1]!=indices[:,2])&(indices[:,0]!=indices[:,2])
    faces=clustered[indices[valid]]
    normals=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
    length=np.linalg.norm(normals,axis=1)
    valid=length>1e-12
    faces=faces[valid]
    normals=normals[valid]/length[valid,None]
    return faces.astype("<f4").ravel(),np.repeat(normals[:,None,:],3,axis=1).astype("<f4").ravel()


class VisualRobot:
    def __init__(self,root):
        self.root=Path(root)
        self.manifest=json.loads((self.root/"manifest.json").read_text())
        arm=ET.parse(self.root/"piper/urdf/piper_description.urdf").getroot()
        gripper=ET.parse(self.root/"piper/urdf/piper_with_gripper_description.xacro").getroot()
        self.joints=[]
        self.meshes=[]
        for tree in (arm,gripper):
            for j in tree.findall("joint"):
                mimic=j.find("mimic")
                self.joints.append({"name":j.get("name"),"type":j.get("type"),
                  "parent":j.find("parent").get("link"),"child":j.find("child").get("link"),
                  "origin":origin(j.find("origin")).ravel().tolist(),
                  "axis":[float(v) for v in j.find("axis").get("xyz").split()] if j.find("axis") is not None else [0,0,1],
                  "mimic":None if mimic is None else {"joint":mimic.get("joint"),"multiplier":float(mimic.get("multiplier","1")),"offset":float(mimic.get("offset","0"))}})
            for link in tree.findall("link"):
                collision=link.find("collision")
                if collision is None:continue
                mesh=collision.find("geometry/mesh")
                if mesh is None:continue
                relative=mesh.get("filename").split("agx_arm_urdf/",1)[1]
                vertices,normals=stl_vertices(self.root/relative)
                self.meshes.append({"link":link.get("name"),"origin":origin(collision.find("origin")).ravel().tolist(),
                    "vertices":base64.b64encode(vertices.tobytes()).decode(),"normals":base64.b64encode(normals.tobytes()).decode(),
                    "vertex_count":len(vertices)//3,"color":[.88,.48,.12] if link.get("name") in ("link2","link3","gripper_base") else [.72,.77,.82]})

    def frames(self,q,width=.04):
        frames={"world":np.eye(4)}
        values={f"joint{i+1}":float(v) for i,v in enumerate(q)}
        values["gripper"]=float(width)
        pending=list(self.joints)
        while pending:
            before=len(pending)
            for j in pending[:]:
                if j["parent"] not in frames:continue
                value=values.get(j["name"],0.)
                if j["mimic"]:
                    m=j["mimic"]
                    value=values[m["joint"]]*m["multiplier"]+m["offset"]
                t=np.array(j["origin"]).reshape(4,4)
                delta=np.eye(4)
                if j["type"]=="revolute":delta[:3,:3]=Rotation.from_rotvec(np.array(j["axis"])*value).as_matrix()
                elif j["type"]=="prismatic":delta[:3,3]=np.array(j["axis"])*value
                frames[j["child"]]=frames[j["parent"]]@t@delta
                pending.remove(j)
            if len(pending)==before:raise ValueError("URDF joint graph is disconnected")
        return frames

    def packet(self):
        return {"source":self.manifest["source"],"commit":self.manifest["commit"],"joints":self.joints,"meshes":self.meshes}
