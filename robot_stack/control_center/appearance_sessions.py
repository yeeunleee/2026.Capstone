"""Dashboard control for versioned appearance memory; never starts/stops robot services."""
from pathlib import Path
import copy, datetime, hashlib, json, sys, time, uuid
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'localization_runtime'))
from observation_store import PROTOCOL, atomic_json, load, read_frames, safe_folder, session_digest, session_lock

class AppearanceSessions:
    def __init__(self, control):
        self.control = control; self.maps = control.maps.resolve()
        self.root = self.maps / '.observations'; self.root.mkdir(exist_ok=True)
        self.pointer = self.root / 'current.json'
        self.status_file = control.root.parent / 'localization_runtime/runs/status.json'

    def inherit(self, parent, child):
        """Copy the parent's LiDAR navgrid and named places to the new appearance map (never overwrites)."""
        import shutil, os
        grid = self.maps / f'{parent}.navgrid.npz'; dst = self.maps / f'{child}.navgrid.npz'
        if grid.is_file() and not dst.exists(): shutil.copyfile(grid, dst)
        places = self.control.root.parent / 'brain/places.json'
        if places.is_file():
            raw = places.read_text(encoding='utf8'); data = json.loads(raw)
            if parent in data and child not in data:
                lines = raw.splitlines(); ind = (len(lines[1]) - len(lines[1].lstrip())) if len(lines) > 1 else 0
                data[child] = copy.deepcopy(data[parent]); tmp = places.with_suffix('.inherit.tmp')
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=ind or None), encoding='utf8'); os.replace(tmp, places)

    def catalog(self):
        self.control.catalog = load(self.control.catalog_path, {})
        return self.control.catalog

    def current(self):
        ident = load(self.pointer, {}).get('id')
        if not ident: return None
        folder = safe_folder(self.maps, ident)
        with session_lock(folder):
            m = load(folder/'manifest.json'); frames = read_frames(folder)
        return dict(m, count=len(frames), bytes=sum(f.get('bytes',0) for f in frames))

    def snapshot(self):
        with self.control.lock:
            status = load(self.status_file, {})
            age = time.time() - status.get('stamp', 0)
            ready = (-.1 <= age < 2 and status.get('capture_protocol') == PROTOCOL and status.get('shadow') is False)
            current = self.current()
            if current and current['status'] == 'recording' and (not ready or current['runtime_session'] != status.get('session')):
                message = '수집기 연결 대기 · 새 관측은 저장되지 않습니다. 세션을 종료하거나 위치추정을 확인하세요.'
            elif current and current['status']=='recording': message = '위치 검증을 통과한 프레임만 수집 중 · '+status.get('capture_note','새 관측 대기')
            else: message = status.get('capture_note', '누적 OFF') if ready else '수집 기능 준비 대기 · Nav2 화면에서 CricaVPR + EfficientLoFTR opt FP16 방식으로 위치추정을 시작하세요.'
            return {'ready':ready, 'localized':bool(ready and status.get('verified') and status.get('input_healthy')),
                    'runtime_map_id':status.get('map_id') if ready else None,
                    'current':current, 'message':message}

    def request(self, action, data):
        with self.control.lock:
            if self.control.busy: raise ValueError('지도 작업이 끝난 뒤 다시 시도하세요.')
            catalog = self.catalog()
            if action in ('hide', 'restore'):
                ident = data.get('map_id')
                if ident not in catalog: raise ValueError('지도를 찾을 수 없습니다.')
                catalog[ident]['hidden'] = action == 'hide'
                atomic_json(self.control.catalog_path, catalog)
                return self.snapshot()
            current = self.current()
            if action == 'begin':
                if current and current['status'] in ('recording','paused','review'):
                    raise ValueError('기존 누적 세션을 저장하거나 폐기하세요.')
                snap = self.snapshot(); status = load(self.status_file, {})
                ident = data.get('map_id'); entry = catalog.get(ident)
                if not entry or entry.get('status') != 'saved' or entry.get('hidden'): raise ValueError('사용할 저장 지도를 선택하세요.')
                if not snap['ready']: raise ValueError(snap['message'])
                if not snap['localized'] or status.get('map_id') != ident: raise ValueError('선택한 지도로 CricaVPR 위치추정을 시작하고 위치 검증 완료 후 누적하세요.')
                source = (self.maps/entry['file']).resolve()
                if source.parent != self.maps or hashlib.sha256(source.read_bytes()).hexdigest() != entry['sha256']:
                    raise ValueError('원본 지도 무결성 오류')
                token = uuid.uuid4().hex; folder = self.root/token; folder.mkdir()
                name = str(data.get('name','')).strip() or '추가 관측'
                if len(name)>60 or any(ord(x)<32 for x in name): raise ValueError('세션 이름은 1~60자로 입력하세요.')
                manifest = {'id':token,'name':name,'source_map_id':ident,'source_sha256':entry['sha256'],
                            'source_revision':copy.deepcopy(entry.get('observation_sessions',[])),
                            'runtime_session':status['session'],'status':'recording','created_at':datetime.datetime.now().isoformat(timespec='seconds')}
                atomic_json(folder/'frames.json', []); atomic_json(folder/'manifest.json', manifest)
                atomic_json(self.pointer, {'id':token})
            else:
                if not current: raise ValueError('누적 세션이 없습니다.')
                if data.get('session_id') != current['id']: raise ValueError('세션이 바뀌었습니다. 화면을 새로고침하세요.')
                folder = safe_folder(self.maps, current['id'])
                with session_lock(folder):
                    m = load(folder/'manifest.json'); state = m['status']
                    if action == 'pause' and state == 'recording': m['status']='paused'
                    elif action == 'resume' and state == 'paused':
                        status = load(self.status_file,{})
                        if (status.get('capture_protocol') != PROTOCOL or not status.get('verified') or not status.get('input_healthy')
                            or not -.1 <= time.time()-status.get('stamp',0) < 2 or status.get('session') != m['runtime_session']):
                            raise ValueError('원래 위치추정 세션이 유효할 때만 재개할 수 있습니다. 종료 후 새 누적을 시작하세요.')
                        m['status']='recording'
                    elif action == 'finish' and state in ('recording','paused'): m['status']='review'
                    elif action == 'discard' and state in ('recording','paused','review'):
                        m['status']='discarded'
                    elif action == 'save' and state == 'review':
                        frames = read_frames(folder)
                        if not frames: raise ValueError('검증되어 저장된 관측이 없습니다. 폐기하거나 새 세션을 시작하세요.')
                        base = catalog.get(m['source_map_id'])
                        if not base or base['sha256'] != m['source_sha256'] or base.get('observation_sessions',[]) != m['source_revision']:
                            raise ValueError('기준 지도 버전이 변경되었습니다.')
                        new_id = 'map-appearance-' + m['id']
                        entry = copy.deepcopy(base)
                        name = str(data.get('name','')).strip() or base['name']+' · '+m['name']
                        if len(name)>100 or any(ord(x)<32 for x in name):raise ValueError('지도 이름이 너무 길거나 올바르지 않습니다.')
                        entry.update(name=name, parent_id=m['source_map_id'], hidden=False, appearance_only=True,
                                     saved_at=datetime.datetime.now().isoformat(timespec='seconds'))
                        entry['observation_sessions'] = base.get('observation_sessions',[]) + [{'id':m['id'],'sha256':session_digest(folder),'count':len(frames)}]
                        entry['appearance_frames'] = sum(x['count'] for x in entry['observation_sessions'])
                        m['status']='saved';m['saved_map_id']=new_id
                        # Freeze the session before publishing its catalog entry; retry is idempotent below.
                        m['saved_entry']=entry
                        atomic_json(folder/'manifest.json',m)
                        catalog[new_id] = entry; atomic_json(self.control.catalog_path,catalog)
                        self.inherit(m['source_map_id'], new_id)
                    elif action == 'save' and state == 'saved':
                        if m.get('saved_map_id') not in catalog:
                            catalog[m['saved_map_id']]=m['saved_entry'];atomic_json(self.control.catalog_path,catalog)
                        self.inherit(m['source_map_id'], m['saved_map_id'])
                    else: raise ValueError('현재 상태에서 할 수 없는 누적 작업입니다.')
                    atomic_json(folder/'manifest.json', m)
            return self.snapshot()
