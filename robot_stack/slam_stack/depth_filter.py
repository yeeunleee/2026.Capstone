"""Spatial depth support only: no filling, averaging, persistence or motion output."""
import numpy as np
from pathlib import Path
import ctypes
from wrist_mask import mask as wrist_mask
_NATIVE=None
try:
    _NATIVE=ctypes.CDLL(str(Path(__file__).with_name('depth_filter_native.so')))
    _NATIVE.depth_support_mask.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.POINTER(ctypes.c_uint8),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]
    _NATIVE.depth_support_mask.restype=ctypes.c_int
except OSError:
    pass

def filter_depth(depth_m, min_support=5, radius=2):
    z=np.ascontiguousarray(depth_m,dtype=np.float32)
    if z.ndim!=2:raise ValueError('Depth must be a 2D array')
    valid=np.isfinite(z)&(z>0)
    if _NATIVE is not None:
        mask=np.empty(z.shape,dtype=np.uint8)
        result=_NATIVE.depth_support_mask(z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),z.shape[0],z.shape[1],min_support,radius)
        if result!=0:raise ValueError('Invalid native filter parameters')
        keep=mask.view(np.bool_)
        return keep,{'valid_pixels':int(valid.sum()),'removed_pixels':int((valid&~keep).sum()),'min_support':min_support,'window_px':radius*2+1,'tolerance_m':'0.015 + 0.01 * depth_m','implementation':'native'}
    count=valid.astype(np.uint8)
    # Within 15mm + 1% of distance: preserve foreground/background edges.
    tolerance=.015+.01*z
    h,w=z.shape
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if dx==0 and dy==0:continue
            ya,yb=max(0,-dy),min(h,h-dy);xa,xb=max(0,-dx),min(w,w-dx)
            if ya>=yb or xa>=xb:continue
            center=(slice(ya,yb),slice(xa,xb));neighbor=(slice(ya+dy,yb+dy),slice(xa+dx,xb+dx))
            count[center]+=(valid[center]&valid[neighbor]&(np.abs(z[center]-z[neighbor])<=tolerance[center]))
    keep=valid&(count>=min_support)
    return keep,{'valid_pixels':int(valid.sum()),'removed_pixels':int((valid&~keep).sum()),'min_support':min_support,'window_px':radius*2+1,'tolerance_m':'0.015 + 0.01 * depth_m','implementation':'numpy'}

def filter_message(message):
    import copy
    types={'16UC1':('u2',.001),'32FC1':('f4',1.)}
    if message.encoding not in types:raise ValueError('Unsupported depth encoding')
    kind,scale=types[message.encoding];dtype=np.dtype(('>' if message.is_bigendian else '<')+kind)
    if message.step<message.width*dtype.itemsize or len(message.data)<message.step*message.height:raise ValueError('Truncated depth image')
    raw=np.ndarray((message.height,message.width),dtype=dtype,buffer=message.data,strides=(message.step,dtype.itemsize))
    keep,stats=filter_depth(raw.astype(np.float32)*scale)
    out=copy.copy(message);clean=raw.copy();clean[~keep]=0
    self_mask=wrist_mask(raw.shape);stats['self_mask_removed_pixels']=int(((clean>0)&self_mask).sum());stats['self_mask_area_pixels']=int(self_mask.sum());stats['self_mask_profile']='wrist_d435_bottom_25_percent';clean[self_mask]=0
    out.step=message.width*dtype.itemsize;out.data=clean.tobytes();return out,stats
