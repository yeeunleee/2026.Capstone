"""Manage SLAM subprocesses and immutable saved maps. Never sends robot commands."""
from pathlib import Path
import datetime,hashlib,json,os,re,signal,sqlite3,subprocess,threading,time,uuid

def atomic_json(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(path)

def database_info(path):
    if not path.exists():return {'nodes':0,'valid':False}
    try:
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=2) as db:
            good=db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
            nodes=db.execute('SELECT COUNT(*) FROM Node').fetchone()[0]
        return {'nodes':nodes,'valid':good and nodes>0}
    except sqlite3.Error:return {'nodes':0,'valid':False}

class MapControl:
    def __init__(self,root):
        self.root=Path(root).resolve();self.maps=self.root/'maps';self.runs=self.root/'runs'
        self.maps.mkdir(exist_ok=True);self.runs.mkdir(exist_ok=True)
        self.catalog_path=self.maps/'catalog.json';self.state_path=self.runs/'map-control.json'
        self.lock=threading.RLock();self.busy=False;self.child=None
        self.catalog=json.loads(self.catalog_path.read_text()) if self.catalog_path.exists() else {}
        self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {'active':None,'message':'지도 만들기 또는 저장된 지도를 선택하세요.'}
        self.recover()
    def save(self):
        atomic_json(self.catalog_path,self.catalog);atomic_json(self.state_path,self.state)
    def process(self,pid):
        try:
            p=Path('/proc')/str(pid);args=(p/'cmdline').read_bytes().split(b'\0')
            stat=(p/'stat').read_text().split()
            if str(self.root/'launch/stack.launch.py').encode() not in args or stat[2]=='Z':return None
            return {'ticks':stat[21],'args':[x.decode() for x in args if x]}
        except (OSError,ValueError):return None
    def alive(self,active):
        p=self.process(active['pid']) if active else None
        return bool(p and p['ticks']==active['ticks'])
    def others(self):
        result=[]
        for p in Path('/proc').iterdir():
            if p.name.isdigit():
                proc=self.process(int(p.name))
                if proc:result.append((int(p.name),proc))
        return result
    def recover(self):
        a=self.state.get('active')
        if a and not self.alive(a):
            if a['mode']=='mapping' and a['map_id'] in self.catalog:self.catalog[a['map_id']]['status']='interrupted'
            self.state={'active':None,'message':'이전 SLAM이 종료되었습니다. 미완료 지도는 저장 완료로 표시하지 않습니다.'}
        if not self.state.get('active'):
            existing=self.others()
            if len(existing)==1:
                pid,proc=existing[0]
                # Adopt only the known default launch, without extra arguments.
                if proc['args'][-1]==str(self.root/'launch/stack.launch.py'):
                    ident='legacy-'+str(pid)
                    self.catalog.setdefault(ident,{'name':'기존 지도','file':'rtabmap.db','created':datetime.datetime.now().isoformat(timespec='seconds'),'status':'recording'})
                    self.state={'active':{'pid':pid,'ticks':proc['ticks'],'mode':'mapping','map_id':ident,'database':str(self.maps/'rtabmap.db')},'message':'기존 지도 생성 중 · 중단·저장 후 새 지도를 만들 수 있습니다.'}
        self.save()
    def snapshot(self):
        with self.lock:
            self.catalog=json.loads(self.catalog_path.read_text()) if self.catalog_path.exists() else self.catalog
            a=self.state.get('active')
            if a and not self.busy and not self.alive(a):self.recover();a=self.state.get('active')
            return {**self.state,'busy':self.busy,'maps':[dict(v,id=k) for k,v in reversed(list(self.catalog.items()))],
                    'odometry':a.get('odometry','wheel') if a else None,'default_odometry':'hybrid',
                    'loop_closure':a.get('loop_closure','rtabmap') if a else None,'default_loop_closure':'rtabmap',
                    'mode':a['mode'] if a else 'idle','active_name':self.catalog.get(a['map_id'],{}).get('name') if a else None}
    def request(self,action,data):
        with self.lock:
            if self.busy:raise ValueError('지도 작업 처리 중입니다. 완료 후 다시 시도하세요.')
            if action not in ('new','stop','localize'):raise ValueError('지원하지 않는 지도 작업')
            if action!='stop' and (self.state.get('active') or self.others()):raise ValueError('현재 지도를 먼저 중단·저장하세요.')
            if action=='stop' and not self.state.get('active'):raise ValueError('실행 중인 지도 작업이 없습니다.')
            if action!='stop':
                odometry=data.get('odometry','hybrid')
                if odometry not in ('hybrid','wheel','visual'):raise ValueError('지원하지 않는 위치 추정 방식')
                if odometry=='hybrid' and not (self.root.parent/'slam_benchmark/.venv/bin/python').exists():raise ValueError('영상 보정 실행 환경이 없습니다.')
            if action=='new':
                name=str(data.get('name','')).strip()
                if not name or len(name)>60 or any(ord(c)<32 for c in name):raise ValueError('지도 이름을 1~60자로 입력하세요.')
                loop=data.get('loop_closure','rtabmap')
                if loop not in ('rtabmap','crica'):raise ValueError('지원하지 않는 루프 클로저 방식')
                if loop=='crica':
                    bench=self.root.parent/'relocalization_benchmark/models'
                    if not (self.root.parent/'slam_benchmark/.venv/bin/python').exists() or not (bench/'CricaVPR.pth').exists() or not (bench/'eloftr_outdoor.ckpt').exists():
                        raise ValueError('CricaVPR · EfficientLoFTR 실행 환경 또는 모델이 없습니다.')
            if action=='localize':
                ident=data.get('map_id');entry=self.catalog.get(ident)
                if not entry or entry['status']!='saved':raise ValueError('저장 완료된 지도를 선택하세요.')
                if entry.get('observation_sessions'):raise ValueError('누적 관측 지도는 Nav2 화면에서 CricaVPR 방식으로 시작하세요. 기존 RTAB-Map 검색에는 추가 관측이 포함되지 않습니다.')
            self.busy=True;self.state['message']='지도 저장 중…' if action=='stop' else 'SLAM 시작 중…'
            thread=threading.Thread(target=self.work,args=(action,dict(data)),daemon=True);thread.start()
            return self.snapshot()
    def work(self,action,data):
        try:
            if action=='stop':self.stop()
            else:self.start(action,data)
        except Exception as e:
            with self.lock:self.state['message']='처리 실패: '+str(e)
        finally:
            with self.lock:self.busy=False;self.save()
    def start(self,action,data):
        now=datetime.datetime.now().isoformat(timespec='seconds');token=uuid.uuid4().hex[:12]
        odometry=data.get('odometry','hybrid')
        loop=data.get('loop_closure','rtabmap') if action=='new' else 'rtabmap'
        if action=='new':
            ident='map-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+token
            database=self.maps/(ident+'.db')
            # Write the new entry to catalog.json at once: snapshot() reloads the catalog from disk on every UI poll, so an
            # entry that only lives in memory is dropped while SLAM is starting (map then shows as "no running map" and
            # stopping it fails with KeyError).
            with self.lock:self.catalog[ident]={'name':str(data['name']).strip(),'file':database.name,'created':now,'status':'recording','odometry':odometry,'loop_closure':loop};self.save()
            mode='mapping'
        else:
            ident=data['map_id'];entry=self.catalog[ident];source=self.maps/entry['file']
            if source.parent!=self.maps or not database_info(source)['valid']:raise ValueError('저장된 지도 DB를 확인할 수 없습니다.')
            if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('저장된 지도 원본이 변경되었습니다.')
            sessions=self.maps/'.sessions';sessions.mkdir(exist_ok=True)
            database=sessions/(ident+'-'+token+'.db')
            # Use a private DB copy: localization can never change the saved master map.
            with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(database) as dst:src.backup(dst)
            # Keep only the newest 5 private copies; never removes this one, the Nav2 one, or open files.
            import importlib.util
            spec=importlib.util.spec_from_file_location('session_pruning',self.root/'session_pruning.py');pruning=importlib.util.module_from_spec(spec);spec.loader.exec_module(pruning)
            pruning.prune_sessions(sessions,keep=5,protect=[database])
            mode='localization'
        logpath=self.runs/('map-'+token+'.log')
        with logpath.open('ab') as log:
            extra=['loop_closure:='+loop] if mode=='mapping' else []
            child=subprocess.Popen(['bash',str(self.root/'run.bash'),mode,'database:='+str(database),'odometry:='+odometry,*extra],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        self.child=child
        proc=None
        for _ in range(40):
            if child.poll() is not None:raise RuntimeError('SLAM 시작 실패. 로그: '+str(logpath))
            proc=self.process(child.pid)
            if proc:break
            time.sleep(.1)
        if not proc:raise RuntimeError('SLAM 프로세스 시작을 확인하지 못했습니다. 로그: '+str(logpath))
        with self.lock:
            self.state={'active':{'pid':child.pid,'ticks':proc['ticks'],'mode':mode,'odometry':odometry,'loop_closure':loop,'map_id':ident,'database':str(database),'log':str(logpath)},
                        'message':('지도 생성 중 · CricaVPR + EfficientLoFTR 루프 보조 사용 · ' if loop=='crica' else '지도 생성 중 · ')+'입력 허용 상태에서 관측을 저장합니다.' if mode=='mapping' else '저장된 지도에서 위치 추정 중 · 지도 원본은 유지됩니다.'}
            self.save()
    def stop(self):
        with self.lock:a=dict(self.state['active'])
        if not self.alive(a):raise RuntimeError('프로세스가 이미 종료되었습니다. 정상 저장 여부를 확인해야 합니다.')
        os.kill(a['pid'],signal.SIGINT)
        deadline=time.monotonic()+45
        while self.alive(a) and time.monotonic()<deadline:time.sleep(.2)
        if self.alive(a):raise RuntimeError('정상 종료 대기 시간이 초과되었습니다. 강제 종료하지 않았습니다.')
        if self.child and self.child.pid==a['pid']:self.child.wait(timeout=2)
        with self.lock:
            self.state['active']=None
            if a['mode']=='mapping':
                path=Path(a['database']);info=database_info(path)
                # Never lose a finished map because its catalog entry went missing: rebuild it from the active state.
                entry=self.catalog.setdefault(a['map_id'],{'name':'이름 없는 지도 '+a['map_id'][4:19],'file':path.name,
                    'created':datetime.datetime.now().isoformat(timespec='seconds'),'status':'recording','odometry':a.get('odometry','hybrid')})
                entry.update(info);entry['status']='saved' if info['valid'] else 'empty'
                if info['valid']:
                    entry['saved_at']=datetime.datetime.now().isoformat(timespec='seconds');entry['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                self.state['message']='지도 저장 완료 · 목록에서 선택해 위치 추정에 사용할 수 있습니다.' if info['valid'] else '관측이 없어 사용할 지도가 없습니다. 입력 차단 이유를 확인한 뒤 새 지도를 만드세요.'
            else:self.state['message']='위치 추정 중단 완료 · 저장된 지도 원본은 유지됩니다.'
            self.save()
