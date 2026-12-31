import cv2,numpy as np

def verify(p0,p1,d0,d1,K0,K1,roi=(640,352)):
 out={'matches':len(p0),'accepted':False,'reason':'too_few_matches'};empty=np.zeros(len(p0),bool)
 if len(p0)<20:return out,empty
 good=np.isfinite(p0).all(1)&np.isfinite(p1).all(1)&(p0[:,0]>=0)&(p0[:,0]<roi[0])&(p0[:,1]>=0)&(p0[:,1]<roi[1])&(p1[:,0]>=0)&(p1[:,0]<roi[0])&(p1[:,1]>=0)&(p1[:,1]<roi[1]);original=np.flatnonzero(good);a=p0[good];b=p1[good]
 if len(a)<20:return out,empty
 uv=np.rint(a*np.array([d0.shape[1]/640,d0.shape[0]/480])).astype(int);uv[:,0]=uv[:,0].clip(0,d0.shape[1]-1);uv[:,1]=uv[:,1].clip(0,d0.shape[0]-1);z=d0[uv[:,1],uv[:,0]]*.001;valid=(z>.25)&(z<6.);a=a[valid];b=b[valid];original=original[valid];z=z[valid];out['valid_reference_depth_matches']=len(z)
 if len(z)<20:out['reason']='too_few_valid_depth';return out,empty
 rays=np.column_stack([a,np.ones(len(a))])@np.linalg.inv(K0).T;xyz=rays*z[:,None]
 cv2.setRNGSeed(42);ok,r,t,idx=cv2.solvePnPRansac(xyz.astype(np.float64),b.astype(np.float64),K1,None,iterationsCount=500,reprojectionError=3.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
 n=0 if idx is None else len(idx);out.update(inliers=n,inlier_ratio=n/len(z))
 if not ok or n<20 or n/len(z)<.25:out['reason']='pnp_inliers';return out,empty
 ids=idx[:,0];r,t=cv2.solvePnPRefineLM(xyz[ids].astype(np.float64),b[ids].astype(np.float64),K1,None,r,t);rotation=cv2.Rodrigues(r)[0];pred=(rotation@xyz[ids].T+t).T;proj=cv2.projectPoints(xyz[ids],r,t,K1,None)[0][:,0];errors=np.linalg.norm(proj-b[ids],axis=1);grid=np.unique(np.floor(b[ids]/[roi[0]/4,roi[1]/3]).astype(int),axis=0).shape[0];empty[original[ids]]=True
 out.update(reprojection_median_px=float(np.median(errors)),spatial_bins=int(grid),translation_m=float(np.linalg.norm(t)),rotation_deg=float(np.linalg.norm(r)*180/np.pi),R=rotation.tolist(),t=t[:,0].tolist())
 if d1 is None:out['reason']='query_depth_unavailable';return out,empty
 uv=np.rint(b[ids]*np.array([d1.shape[1]/640,d1.shape[0]/480])).astype(int);uv[:,0]=uv[:,0].clip(0,d1.shape[1]-1);uv[:,1]=uv[:,1].clip(0,d1.shape[0]-1);obs=d1[uv[:,1],uv[:,0]]*.001;valid=(obs>.25)&(obs<6.)&(pred[:,2]>0);fraction=float(np.mean(np.abs(pred[valid,2]-obs[valid])<np.maximum(.06,.03*obs[valid]))) if valid.any() else 0.;out.update(depth_consistency=fraction,depth_checks=int(valid.sum()))
 if valid.sum()<15 or fraction<.6:out['reason']='depth_inconsistent'
 elif grid<4:out['reason']='poor_spatial_coverage'
 elif np.median(errors)>2.:out['reason']='reprojection_error'
 else:out.update(accepted=True,reason='ok')
 return out,empty

def pose_error(reference,query,g):
 if 'R' not in g or query.get('map_from_camera') is None:return {}
 relative=np.eye(4);relative[:3,:3]=g['R'];relative[:3,3]=g['t'];estimate=np.array(reference['map_from_camera'])@np.linalg.inv(relative);truth=np.array(query['map_from_camera']);delta=np.linalg.inv(truth)@estimate;translation=float(np.linalg.norm(delta[:3,3]));angle=float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))
 return {'map_pose_translation_error_m':translation,'map_pose_rotation_error_deg':angle,'map_pose_consistent':translation<=1. and angle<=15.,'pose_reference':'saved optimized map graph; not external ground truth'}
