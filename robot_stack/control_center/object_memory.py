"""Passive object memory: Bernoulli existence, Gaussian CI, gated GNN association.

This is an approximate multi-object filter, not a full joint PMBM/GLMB filter.
Probabilities are conditional on configured, uncalibrated sensor parameters.
No visibility model is available: an unmatched track receives no miss evidence.
"""
import hashlib,json,math,threading,time,uuid
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULTS=dict(detection_probability=.75,clutter_per_m2=.10,birth_per_m2=.02,
             map_sigma_m=.15,measurement_sigma_m=.10,process_variance_m2_s=1e-5,
             survival_time_s=86400.,gate_chi2=9.210340371976184,
             confirmation_probability=.95,stale_after_s=10.,
             correlation_distance_m=.35,correlation_angle_rad=math.radians(15),
             max_tracks=250,max_viewpoints=512)

def covariance(value,fallback=.01):
    try:
        p=np.asarray(value,dtype=float).reshape(2,2);p=(p+p.T)*.5
        if not np.isfinite(p).all() or np.linalg.eigvalsh(p)[0]<=0:raise ValueError()
        return p
    except (ValueError,TypeError):return np.eye(2)*fallback

def ci(a,p,b,r):
    """Equal-weight covariance intersection; no independence assumption."""
    ia,ib=np.linalg.inv(p),np.linalg.inv(r)
    c=np.linalg.inv(.5*ia+.5*ib)
    return c@(.5*ia@a+.5*ib@b),c

def correlation_weight(view,history,cfg):
    if not history:return 1.
    v=np.asarray(view,dtype=float);best=0.
    for old in history:
        o=np.asarray(old);q=abs(float(v[3:]@o[3:]));angle=2*math.acos(min(1.,max(0.,q)))
        d=float(np.sum((v[:3]-o[:3])**2))/cfg['correlation_distance_m']**2
        best=max(best,math.exp(-.5*(d+(angle/cfg['correlation_angle_rad'])**2)))
    return max(0.,1.-best)

def valid_view(view):
    try:
        v=np.asarray(view,dtype=float)
        return v.shape==(7,) and np.isfinite(v).all() and abs(np.linalg.norm(v[3:])-1)<.01
    except (TypeError,ValueError):return False

class ObjectMemory:
    def __init__(self,root,config=None,clock=time.time):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.cfg={**DEFAULTS,**(config or {})}
        for k in ('clutter_per_m2','birth_per_m2','map_sigma_m','measurement_sigma_m','survival_time_s','correlation_distance_m','correlation_angle_rad','stale_after_s','gate_chi2'):
            if not math.isfinite(self.cfg[k]) or self.cfg[k]<=0:raise ValueError('Invalid object memory parameter: '+k)
        for k in ('detection_probability','confirmation_probability'):
            if not 0<self.cfg[k]<1:raise ValueError('Invalid object memory probability: '+k)
        self.clock=clock;self.lock=threading.RLock()
        self.context=None;self.key=None;self.tracks=[];self.last_stamp=0.;self.last_save=0.
        self.dirty=False;self.note='저장 지도·VPR 위치 검증 대기';self.rejected=0

    def select(self,context):
        with self.lock:
            key=hashlib.sha256(json.dumps({'context':context,'model':self.cfg},sort_keys=True).encode()).hexdigest() if context else None
            if key==self.key:return
            self.save(force=True);self.context=context;self.key=key;self.tracks=[];self.last_stamp=0.
            if key:
                try:
                    saved=json.loads((self.root/(key+'.json')).read_text())
                    if saved.get('version')!=1 or saved.get('context')!=context:raise ValueError('map mismatch')
                    for t in saved['tracks']:
                        if (not isinstance(t['label'],str) or not 0<=t['r']<=1 or
                            not np.isfinite(t['mean']).all() or len(t['mean'])!=2):raise ValueError('invalid track')
                        covariance(t['cov']);t['views']=[v for v in t.get('views',[]) if valid_view(v)]
                    self.tracks=saved['tracks'][:self.cfg['max_tracks']]
                    self.note='저장된 물체 기록 불러옴 · 새 관측 대기'
                except FileNotFoundError:self.note='확률 누적 관측 대기'
                except (OSError,ValueError,KeyError,TypeError):self.note='물체 기록 읽기 실패 · 새 관측부터 누적'

    def clear(self):
        """Forget every accumulated object for the current map (operator button / mission start)."""
        with self.lock:
            self.tracks=[];self.last_stamp=0.;self.dirty=True;self.save(force=True)
            self.note='누적 기록을 지웠습니다 · 새 관측부터 누적'

    def save(self,force=False):
        if not self.key or not self.dirty or (not force and self.clock()-self.last_save<1):return
        target=self.root/(self.key+'.json');temp=target.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(version=1,context=self.context,model=self.cfg,tracks=self.tracks),allow_nan=False))
        temp.replace(target);self.dirty=False;self.last_save=self.clock()

    def update(self,rows,stamp,view,context,verified):
        with self.lock:
            self.select(context);now=self.clock()
            if not context or not verified:
                self.note='지도 위치 미검증 · 기록 누적 보류';return
            if not valid_view(view):self.note='촬영 시각 카메라 자세 대기 · 누적 보류';return
            if not math.isfinite(stamp) or not -.05<=now-stamp<=.75 or stamp<=self.last_stamp:
                self.rejected+=1;return
            self.last_stamp=stamp;observations=[]
            for row in rows[:50]:
                try:
                    z=np.array([row['x'],row['y']],dtype=float)
                    if (not np.isfinite(z).all() or max(abs(z))>10000 or not isinstance(row['label'],str)
                        or not math.isfinite(row['score']) or not 0<=row['score']<=1):continue
                    r=covariance(row.get('covariance_xy'),self.cfg['measurement_sigma_m']**2)
                    r=r+np.eye(2)*self.cfg['map_sigma_m']**2
                    observations.append((row,z,r))
                except (KeyError,ValueError,TypeError):continue
            for t in self.tracks:
                dt=max(0.,stamp-t['predicted_at'])
                t['r']*=math.exp(-dt/self.cfg['survival_time_s'])
                t['cov']=(covariance(t['cov'])+np.eye(2)*min(dt,60)*self.cfg['process_variance_m2_s']).tolist()
                t['predicted_at']=stamp
            n,m=len(self.tracks),len(observations);cost=np.full((n,m+n),1e9);stats={}
            for i,t in enumerate(self.tracks):
                cost[i,m+i]=-math.log(max(1e-12,1-t['r']*self.cfg['detection_probability']))
                p=covariance(t['cov']);mean=np.asarray(t['mean'])
                for j,(row,z,r) in enumerate(observations):
                    if row['label']!=t['label']:continue
                    s=p+r;delta=z-mean
                    a,b,c=float(s[0,0]),float(s[0,1]),float(s[1,1]);det=a*c-b*b
                    dx,dy=float(delta[0]),float(delta[1])
                    d2=(c*dx*dx-2*b*dx*dy+a*dy*dy)/det
                    if d2>self.cfg['gate_chi2']:continue
                    g=math.exp(-.5*d2)/(2*math.pi*math.sqrt(det))
                    evidence=self.cfg['detection_probability']*g/self.cfg['clutter_per_m2']
                    cost[i,j]=-math.log(max(1e-12,t['r']*evidence));stats[i,j]=evidence
            assigned=set()
            if n:
                ii,jj=linear_sum_assignment(cost)
                for i,j in zip(ii,jj):
                    if j>=m or (i,j) not in stats:continue
                    assigned.add(j);t=self.tracks[i];row,z,r=observations[j]
                    alpha=correlation_weight(view,t['views'],self.cfg)
                    # Freeze existence information when correlation history is full;
                    # never evict old views and accidentally recount their evidence.
                    if len(t['views'])>=self.cfg['max_viewpoints']:alpha=0.
                    likelihood=1-self.cfg['detection_probability']+stats[i,j]
                    logit=math.log(max(1e-12,t['r'])/max(1e-12,1-t['r']))+alpha*math.log(max(likelihood,1e-12))
                    t['r']=1/(1+math.exp(-max(-27.,min(27.,logit))))
                    mean,p=ci(np.asarray(t['mean']),covariance(t['cov']),z,r)
                    t.update(mean=mean.tolist(),cov=p.tolist(),last_seen=stamp,last_score=float(row['score']),
                             source_id=row.get('id',''),observations=t['observations']+1,
                             effective_evidence=t['effective_evidence']+alpha)
                    if alpha>1e-6:t['views'].append(list(view))
            for j,(row,z,r) in enumerate(observations):
                if j in assigned or len(self.tracks)>=self.cfg['max_tracks']:continue
                birth=self.cfg['birth_per_m2']*self.cfg['detection_probability']
                self.tracks.append(dict(uid='object-'+uuid.uuid4().hex[:12],label=row['label'],mean=z.tolist(),cov=r.tolist(),
                    r=birth/(birth+self.cfg['clutter_per_m2']),created_at=stamp,last_seen=stamp,predicted_at=stamp,
                    last_score=float(row['score']),source_id=row.get('id',''),observations=1,effective_evidence=1.,views=[list(view)]))
            self.note='검증된 지도 좌표 누적 중 · 같은 카메라 위치·각도의 반복 영상은 추가 증거를 억제합니다.'
            self.dirty=True;self.save()

    def snapshot(self,context):
        with self.lock:
            self.select(context);now=self.clock();rows=[]
            for t in self.tracks:
                r=t['r']*math.exp(-max(0.,now-t['predicted_at'])/self.cfg['survival_time_s'])
                eigen,vectors=np.linalg.eigh(covariance(t['cov']));angle=math.atan2(vectors[1,1],vectors[0,1])
                age=max(0.,now-t['last_seen']);confirmed=r>=self.cfg['confirmation_probability']
                rows.append(dict(uid=t['uid'],label=t['label'],x=t['mean'][0],y=t['mean'][1],
                    existence_probability=r,state='historical' if age>self.cfg['stale_after_s'] else 'confirmed' if confirmed else 'tentative',
                    confirmed=confirmed,age_s=age,last_seen=t['last_seen'],observations=t['observations'],
                    effective_evidence=t['effective_evidence'],detector_score=t['last_score'],
                    covariance_xy=t['cov'],ellipse95={'major_m':math.sqrt(5.991464547*eigen[1]),
                    'minor_m':math.sqrt(5.991464547*eigen[0]),'angle_rad':angle}))
            return dict(context=self.context,objects=rows,model='Bernoulli existence + GNN association + Gaussian covariance intersection',
                        calibrated=False,confirmation_probability=self.cfg['confirmation_probability'],note=self.note,
                        negative_evidence='disabled: visibility/occlusion not verified',rejected=self.rejected,
                        counts={s:sum(o['state']==s for o in rows) for s in ('tentative','confirmed','historical')})
