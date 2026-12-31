"""Incident geometry; reported pixels correspond to costmap cells, not proven provenance."""
import numpy as np

def depth_array(m):
 kind,scale={'16UC1':('u2',.001),'32FC1':('f4',1.)}[m.encoding]
 dt=np.dtype(('>' if m.is_bigendian else '<')+kind)
 if m.step<m.width*dt.itemsize or len(m.data)<m.height*m.step:raise ValueError('Malformed depth')
 a=np.ndarray((m.height,m.width),dt,buffer=m.data,strides=(m.step,dt.itemsize)).astype(np.float32)*scale
 return np.clip(np.nan_to_num(a,nan=0,posinf=0,neginf=0)*1000,0,65535).astype(np.uint16)

def corresponding_pixels(depth_mm,K,T,cells,resolution):
 z=depth_mm.astype(np.float32)*.001;ys,xs=np.indices(z.shape);K=np.asarray(K)
 camera=np.stack([(xs-K[0,2])*z/K[0,0],(ys-K[1,2])*z/K[1,1],z],-1)
 p=camera@T[:3,:3].T+T[:3,3];valid=(z>=.25)&(z<=4)&(p[...,2]>=.08)&(p[...,2]<=1.5)
 hit=np.zeros(z.shape,bool)
 for cell in cells:
  if len(cell)<3 or cell[2]<254:continue
  hit|=(abs(p[...,0]-cell[0])<=resolution/2+1e-7)&(abs(p[...,1]-cell[1])<=resolution/2+1e-7)&valid
 return hit
