"""Saved-map retrieval + RGB-D pose verification. No robot interfaces."""
from pathlib import Path
import functools,hashlib,json,os,sqlite3,struct,subprocess,sys,time,zlib
import cv2,numpy as np,torch

ROOT=Path(__file__).resolve().parent
NAV=ROOT.parent
BENCH=NAV/'relocalization_benchmark'
sys.path.insert(0,str(BENCH/'scripts'))
from bench_models import Crica,Efficient
from bench_geometry import verify
import fixes,verify_ext   # 2026-12-08 switchable fixes (F4, F6); all off = previous behaviour
from observation_store import extra_rows

def source_map(map_id):
    maps=NAV/'slam_stack/maps'; catalog=json.loads((maps/'catalog.json').read_text())
    entry=catalog.get(map_id)
    if not entry or entry.get('status')!='saved': raise ValueError('저장된 지도만 사용할 수 있습니다.')
    source=(maps/entry['file']).resolve()
    if source.parent!=maps.resolve(): raise ValueError('지도 경로 오류')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=entry['sha256']: raise ValueError('저장 지도 해시 불일치')
    return source,digest

def export(source,folder):
    folder.mkdir(parents=True,exist_ok=True); rows=[]
    with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as db:
        a,b=db.execute('select opt_ids,opt_poses from Admin').fetchone()
        ids=np.frombuffer(zlib.decompress(a),'<i4'); poses=np.frombuffer(zlib.decompress(b),'<f4').reshape(-1,3,4)
        if len(ids)!=len(poses): raise ValueError('지도 pose 배열 오류')
        optimized=dict(zip(ids,poses))
        for ident,stamp,weight,rgb,depth,cal in db.execute('select Node.id,Node.stamp,Node.weight,Data.image,Data.depth,Data.calibration from Node join Data using(id) order by Node.id'):
            if weight<0 or ident not in optimized or not rgb or not depth: continue
            header=struct.unpack('<11i',cal[:44])
            if header[3]!=0 or header[6]!=9 or header[10]!=12: raise ValueError('이 지도 카메라 형식은 지원하지 않습니다.')
            K=np.frombuffer(cal,'<f8',count=9,offset=44).reshape(3,3)
            B=np.eye(4);B[:3]=np.frombuffer(cal,'<f4',count=12,offset=44+8*sum(header[6:10])).reshape(3,4)
            T=np.eye(4);T[:3]=optimized[ident]
            image=folder/f'{ident}.jpg';dep=folder/f'{ident}.depth.bin';image.write_bytes(rgb);dep.write_bytes(depth)
            rows.append({'id':ident,'stamp':stamp,'rgb':str(image),'depth':str(folder/f'{ident}.depth.png'),'K':K.tolist(),'base_from_camera':B.tolist(),'map_from_camera':(T@B).tolist()})
    if len(rows)<8: raise ValueError('CricaVPR에 필요한 지도 키프레임이 부족합니다 (최소 8개).')
    subprocess.run([str(BENCH/'scripts/decode_depth'),str(folder)],check=True)
    return rows

@functools.lru_cache(maxsize=96)
def rgb(path):
    im=cv2.imread(path)
    if im is None or im.shape[:2]!=(480,640): raise ValueError('640×480 지도 영상이 필요합니다.')
    return im[:352]

@functools.lru_cache(maxsize=96)
def depth(path):
    d=cv2.imread(path,-1)
    if d is None or d.dtype!=np.uint16: raise ValueError('지도 depth 오류')
    return d

class Engine:
    def __init__(self,map_id,progress=lambda **kw:None,flags=None):
        self.flags=dict(fixes.DEFAULTS,**(flags or {}))
        cv2.setNumThreads(2);torch.set_num_threads(2)
        source,digest=source_map(map_id); self.sha256=digest
        entry=json.loads((source.parent/'catalog.json').read_text())[map_id]
        folder=ROOT/'assets'/digest;folder.mkdir(parents=True,exist_ok=True)
        rows_file=folder/'nodes.json'
        if rows_file.exists(): rows=json.loads(rows_file.read_text())
        else:
            old=BENCH/'data/source.json'
            if old.exists() and json.loads(old.read_text())['map_sha256']==digest:
                rows=json.loads((BENCH/'data/map.json').read_text())
            else:
                progress(state='exporting_map',message='저장 지도 RGB-D를 준비합니다.')
                rows=export(source,folder/'frames')
            rows_file.write_text(json.dumps(rows))
        self.rows=rows;self.n_base=len(rows)   # map keyframes come first; observation-session rows are appended below
        progress(state='loading_models',message='CricaVPR 모델을 불러옵니다.')
        self.crica=Crica()
        reuse=None;old_index=BENCH/'data/crica-map-index.npz'
        if old_index.exists():
            old=np.load(old_index,allow_pickle=False);metadata=json.loads(str(old['metadata']))
            if metadata['map_sha256']==digest:
                reuse=old;anchor_ids=metadata['anchors']
        if reuse is None:
            base_index=folder/'index.npz'
            if base_index.exists(): anchor_ids=np.load(base_index,allow_pickle=False)['anchors'].tolist()
            else: anchor_ids=[rows[i]['id'] for i in np.linspace(0,len(rows)-1,8).round().astype(int)]
        if entry.get('observation_sessions'):
            rows=list(rows)+extra_rows(source.parent,entry,max(r['id'] for r in rows)+1)
            revision=hashlib.sha256((digest+json.dumps(entry['observation_sessions'],sort_keys=True)).encode()).hexdigest()
            folder=ROOT/'assets'/revision;folder.mkdir(parents=True,exist_ok=True)
        self.rows=rows
        # planar base pose of every keyframe (x, y), for odometry-prior candidate selection (2026-11-27)
        self.base_xy=np.asarray([(np.asarray(r['map_from_camera'])@np.linalg.inv(np.asarray(r['base_from_camera'])))[:2,3] for r in rows])
        lookup={r['id']:r for r in rows}
        self.crica.anchors=self.crica.tokens([rgb(lookup[i]['rgb']) for i in anchor_ids])
        index=folder/'index.npz'; expected=[r['id'] for r in rows]
        if index.exists():
            saved=np.load(index,allow_pickle=False)
            if saved['ids'].tolist()!=expected or saved['anchors'].tolist()!=anchor_ids: raise ValueError('인덱스 메타데이터 불일치')
            self.vectors=saved['vectors']
        else:
            cache={} if reuse is None else dict(zip(reuse['ids'].tolist(),reuse['vectors']))
            missing=[r for r in rows if r['id'] not in cache]
            for start in range(0,len(missing),4):
                batch=missing[start:start+4];progress(state='indexing',message=f'지도 인덱스 생성 {len(cache)}/{len(rows)}')
                vectors=self.crica.encode(self.crica.tokens([rgb(r['rgb']) for r in batch])).cpu().numpy()
                cache.update((r['id'],v) for r,v in zip(batch,vectors))
            self.vectors=np.asarray([cache[i] for i in expected],dtype=np.float32)
            temp=folder/'index.tmp.npz';np.savez_compressed(temp,vectors=self.vectors,ids=expected,anchors=anchor_ids);temp.replace(index)
        progress(state='loading_models',message='EfficientLoFTR opt FP16 모델을 불러옵니다.')
        self.matcher=Efficient(opt=True)
        warm=rgb(rows[0]['rgb']);self.matcher.match(warm,warm)
        (folder/'ready.json').write_text(json.dumps({'map_id':map_id,'sha256':digest,'frames':len(rows),'anchors':anchor_ids,'mode':'opt_fp16'}))

    def mixed(self,order,scores,pool,k_top=4,k_map=2):
        """Top k_top of `order` plus the best k_map map keyframes (index < n_base) from `pool` not already chosen."""
        n_base=getattr(self,'n_base',len(self.rows));top=[int(i) for i in order[:k_top]]
        # F6 vpr_consistency: drop extra slots far below the top score or far from the top candidates (12/8 10 m jump)
        flags=getattr(self,'flags',fixes.DEFAULTS);ranked=pool[np.argsort(-scores[pool])]
        base=fixes.map_slots(top,ranked,scores,self.base_xy,n_base,k_map,flags['vpr_consistency'])
        if flags['log_extra'] and flags['vpr_consistency']:   # detailed log: slots F6 removed
            self.last_dropped+=[{'id':self.rows[i]['id'],'score':round(float(scores[i]),4),'kf_xy':[round(float(v),2) for v in self.base_xy[i]]}
                                for i in fixes.map_slots(top,ranked,scores,self.base_xy,n_base,k_map,False) if i not in base]
        return np.asarray(top+base,dtype=int)

    def candidates_near(self,scores,prior,k=5):
        """Keyframes whose base lies within prior['radius'] m of the odometry-predicted base position, best VPR score
        first. Parallel corridors and the opposite pass of the same corridor look alike globally; the motion prior
        removes them (offline replay 2026-11-26: >3 m errors 0.7 % -> 0 %)."""
        p=np.asarray(prior['map_base'])[:2,3];near=np.flatnonzero(np.hypot(*(self.base_xy-p).T)<float(prior['radius']))
        return self.mixed(near[np.argsort(-scores[near])],scores,near) if len(near) else near[:0]

    def query(self,image,dep,K,prior=None):
        if image.shape!=(480,640,3) or dep.shape!=(480,640) or dep.dtype!=np.uint16: raise ValueError('640×480 RGB-D 입력이 필요합니다.')
        _vpr_began=time.perf_counter()   # 2026-12-10 VPR log: retrieval (encode+score) time, see last_vpr_ms
        roi=image[:352];vector=self.crica.encode(self.crica.tokens([roi])).cpu().numpy()[0]
        log=getattr(self,'flags',fixes.DEFAULTS)['log_extra'];self.last_dropped=[];self.last_vpr=None
        scores=self.vectors@vector
        self.last_vpr_ms=round(1000*(time.perf_counter()-_vpr_began),1)   # 2026-12-10 VPR log
        if log:   # detailed log: whole-map VPR top 8 (did retrieval propose the right place at all?)
            self.last_vpr=[{'id':self.rows[i]['id'],'score':round(float(scores[i]),4),'kf_xy':[round(float(v),2) for v in self.base_xy[i]]}
                           for i in np.argsort(-scores)[:8]]
        order=self.candidates_near(scores,prior) if prior is not None else []
        mode='prior' if len(order) else 'global'
        if not len(order):order=self.mixed(np.argsort(-scores)[:4],scores,np.arange(min(getattr(self,'n_base',len(self.rows)),len(scores))))
        candidates=[];flags=getattr(self,'flags',fixes.DEFAULTS);misses=getattr(self,'global_misses',0)
        scope=fixes.relax_scope(flags['verify_relax'],mode,misses,flags['relax_global_after'])   # F4b
        escalated=scope!=flags['verify_relax']
        for rank,i in enumerate(order,1):
            began=time.perf_counter();ref=self.rows[int(i)];p0,p1,_=self.matcher.match(rgb(ref['rgb']),roi)
            g,_=verify_ext.verify(verify,p0,p1,depth(ref['depth']),dep,np.asarray(ref['K']),np.asarray(K),mode,
                                  scope,shadow=log)   # F4; 'off' = bench verify
            candidates.append({'id':ref['id'],'rank':rank,'score':float(scores[i]),'mode':mode,**{k:v for k,v in g.items() if k not in ('R','t')}})
            if escalated: candidates[-1].update(relax_escalated=True,global_misses=misses)
            if log:   # detailed log; '_map_camera' is popped by ros_node before anything is published
                candidates[-1].update(kf_xy=[round(float(v),2) for v in self.base_xy[int(i)]],ms=round(1000*(time.perf_counter()-began),1))
                if 'R' in g:
                    rel=np.eye(4);rel[:3,:3]=g['R'];rel[:3,3]=g['t'];candidates[-1]['_map_camera']=np.asarray(ref['map_from_camera'])@np.linalg.inv(rel)
            if g['accepted']:
                self.global_misses=fixes.next_global_misses(misses,mode,True)
                relative=np.eye(4);relative[:3,:3]=g['R'];relative[:3,3]=g['t']
                return np.asarray(ref['map_from_camera'])@np.linalg.inv(relative),candidates
        self.global_misses=fixes.next_global_misses(misses,mode,False)
        return None,candidates

if __name__=='__main__':
    engine=Engine(sys.argv[1],lambda **kw:print(json.dumps(kw,ensure_ascii=False),flush=True))
    print(json.dumps({'ready':True,'frames':len(engine.rows),'sha256':engine.sha256}),flush=True)
