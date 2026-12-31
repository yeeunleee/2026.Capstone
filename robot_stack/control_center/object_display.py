"""Read-only camera projection for operator overlays, never a control input."""
import math

def project_position(position, info, frame_id):
    if info is None or info.header.frame_id != frame_id or info.width <= 0 or info.height <= 0:
        return None
    x,y,z = position.x,position.y,position.z
    if not all(math.isfinite(v) for v in (x,y,z)) or z <= .01: return None
    if info.distortion_model not in ('', 'plumb_bob', 'rational_polynomial'): return None
    if info.k[0] <= 0 or info.k[4] <= 0: return None
    x,y=x/z,y/z;r2=x*x+y*y
    d=list(info.d)+[0.]*8;k1,k2,p1,p2,k3,k4,k5,k6=d[:8]
    denominator=1+k4*r2+k5*r2*r2+k6*r2*r2*r2
    if abs(denominator)<1e-8:return None
    radial=(1+k1*r2+k2*r2*r2+k3*r2*r2*r2)/denominator
    xd=x*radial+2*p1*x*y+p2*(r2+2*x*x)
    yd=y*radial+p1*(r2+2*y*y)+2*p2*x*y
    u=info.k[0]*xd+info.k[1]*yd+info.k[2]
    v=info.k[3]*xd+info.k[4]*yd+info.k[5]
    if not math.isfinite(u+v) or not 0<=u<info.width or not 0<=v<info.height:return None
    return {'u':u/info.width,'v':v/info.height}

def observation_key(identifier, stamp, index):
    return identifier or f'{stamp:.9f}:{index}'
