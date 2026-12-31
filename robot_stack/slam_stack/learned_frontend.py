"""Offline, receive-only comparison; pairwise RGB-D odometry, not full SLAM.

Identical PnP/depth checks for both matchers. No ground-truth trajectory is
available: geometric acceptance is not proof of correct global localization.
"""
import math
import cv2
import numpy as np

def pct(x):
    return {k:float(np.percentile(x,p)) for k,p in [('p50',50),('p95',95),('p99',99)]} if x else {}

def geometry(p0,p1,d0,d1,K,dt):
    out={'matches':len(p0),'accepted':False,'reason':'too_few_matches'}
    if len(p0)<15:return out
    uv=np.rint(p0).astype(int);uv[:,0]=np.clip(uv[:,0],0,d0.shape[1]-1);uv[:,1]=np.clip(uv[:,1],0,d0.shape[0]-1)
    z=d0[uv[:,1],uv[:,0]].astype(float)*.001
    valid=(z>.25)&(z<6.0);p0=p0[valid];p1=p1[valid];z=z[valid]
    out['depth_matches']=len(z)
    if len(z)<15:out['reason']='too_few_valid_depth';return out
    xyz=np.column_stack(((p0[:,0]-K[0,2])*z/K[0,0],(p0[:,1]-K[1,2])*z/K[1,1],z))
    cv2.setRNGSeed(42)
    ok,r,t,idx=cv2.solvePnPRansac(xyz,p1.astype(np.float64),K,None,iterationsCount=300,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    n=0 if idx is None else len(idx);out.update(inliers=n,inlier_ratio=n/len(z))
    if not ok or n<15 or n/len(z)<.25:out['reason']='pnp_inliers';return out
    ids=idx[:,0];r,t=cv2.solvePnPRefineLM(xyz[ids],p1[ids].astype(np.float64),K,None,r,t)
    R=cv2.Rodrigues(r)[0];pred=(R@xyz[ids].T+t).T
    proj=cv2.projectPoints(xyz[ids],r,t,K,None)[0][:,0]
    err=np.linalg.norm(proj-p1[ids],axis=1)
    uv1=np.rint(p1[ids]).astype(int);uv1[:,0]=np.clip(uv1[:,0],0,d1.shape[1]-1);uv1[:,1]=np.clip(uv1[:,1],0,d1.shape[0]-1)
    obs=d1[uv1[:,1],uv1[:,0]]*.001;good=(obs>.25)&(obs<6.)&(pred[:,2]>0)
    residual=np.abs(pred[good,2]-obs[good]);consistent=residual<np.maximum(.06,.03*obs[good])
    fraction=float(np.mean(consistent)) if len(residual) else 0.
    grid=np.unique(np.floor(p1[ids]/[d1.shape[1]/4,d1.shape[0]/3]).astype(int),axis=0).shape[0]
    trans=float(np.linalg.norm(t));angle=float(np.linalg.norm(r)*180/np.pi)
    out.update(reprojection_median_px=float(np.median(err)),depth_consistency=fraction,depth_checks=len(residual),spatial_bins=int(grid),translation_m=trans,rotation_deg=angle,R=R.tolist(),t=t[:,0].tolist())
    if len(residual)<10 or fraction<.6:out['reason']='depth_inconsistent'
    elif grid<3:out['reason']='poor_spatial_coverage'
    elif trans>1.5*dt+.03 or angle>180*dt+3:out['reason']='implausible_motion'
    elif np.median(err)>2.:out['reason']='reprojection_error'
    else:out.update(accepted=True,reason='ok')
    return out

class Classic:
    def __init__(self):
        self.det=cv2.GFTTDetector_create(maxCorners=1000,qualityLevel=.01,minDistance=3,blockSize=3)
        self.orb=cv2.ORB_create(nfeatures=1000);self.bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    def extract(self,img,depth=None):
        mask=None if depth is None else (((depth[:img.shape[0]]>250)&(depth[:img.shape[0]]<6000))*255).astype(np.uint8)
        kp,desc=self.orb.compute(img,self.det.detect(img,mask));return {'keypoints':np.array([k.pt for k in kp],np.float32).reshape(-1,2),'descriptors':desc}
    def match(self,a,b):
        if a['descriptors'] is None or b['descriptors'] is None or len(b['keypoints'])<2:return np.empty((0,2),np.float32),np.empty((0,2),np.float32)
        pairs=self.bf.knnMatch(a['descriptors'],b['descriptors'],k=2)
        good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.8*n.distance]
        good=sorted(good,key=lambda m:m.distance);used=set();unique=[]
        for m in good:
            if m.trainIdx not in used:unique.append(m);used.add(m.trainIdx)
        return a['keypoints'][[m.queryIdx for m in unique]],b['keypoints'][[m.trainIdx for m in unique]]
    def sync(self):pass

class Learned:
    def __init__(self,kpts):
        import torch
        from lightglue import LightGlue,SuperPoint
        self.torch=torch;torch.set_num_threads(2)
        self.extractor=SuperPoint(max_num_keypoints=kpts).eval().cuda()
        self.matcher=LightGlue(features='superpoint',flash=True).eval().cuda()
    def extract(self,img,depth=None):
        t=self.torch.from_numpy(img.copy()).cuda().float()[None]/255.
        with self.torch.inference_mode():f=self.extractor.extract(t,resize=None)
        if depth is not None:
            uv=f['keypoints'][0].round().long();d=self.torch.from_numpy(depth.astype(np.int32)).cuda()[uv[:,1],uv[:,0]];keep=(d>250)&(d<6000)
            for k in ['keypoints','keypoint_scores','descriptors']:
                f[k]=f[k][:,keep]
        return f
    def match(self,a,b):
        with self.torch.inference_mode():o=self.matcher({'image0':a,'image1':b})
        m=o['matches'][0];return a['keypoints'][0][m[:,0]].cpu().numpy(),b['keypoints'][0][m[:,1]].cpu().numpy()
    def sync(self):self.torch.cuda.synchronize()
