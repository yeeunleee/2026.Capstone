"""Opt-in appearance sessions. No ROS, motion, TF or model loading here."""
from pathlib import Path
from contextlib import contextmanager
import fcntl, hashlib, json, math, os, queue, shutil, threading, time, uuid

PROTOCOL = 1

def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    temp.replace(path)

def load(path, default=None):
    try: return json.loads(Path(path).read_text())
    except FileNotFoundError: return default

@contextmanager
def session_lock(folder):
    with (Path(folder) / '.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)

def safe_folder(maps, ident):
    if not isinstance(ident, str) or len(ident) != 32 or any(c not in '0123456789abcdef' for c in ident):
        raise ValueError('관측 세션 ID 오류')
    folder = Path(maps).resolve() / '.observations' / ident
    if folder.resolve() != folder or not folder.is_dir(): raise ValueError('관측 세션 경로 오류')
    return folder

def read_frames(folder):
    return load(Path(folder) / 'frames.json', [])

def session_digest(folder):
    return hashlib.sha256((Path(folder) / 'frames.json').read_bytes()).hexdigest()

def extra_rows(maps, entry, first_id):
    """Load immutable committed sessions, preserving capture order and provenance."""
    result = []
    for ref in entry.get('observation_sessions', []):
        folder = safe_folder(maps, ref['id']); manifest = load(folder / 'manifest.json')
        if manifest['status'] != 'saved' or session_digest(folder) != ref['sha256']:
            raise ValueError('저장 관측 세션 무결성 오류')
        if manifest['source_sha256'] != entry['sha256']: raise ValueError('관측의 기준 지도 불일치')
        for frame in read_frames(folder):
            row = dict(frame)
            for key in ('rgb', 'depth'):
                p = (folder / row[key]).resolve()
                if not p.is_relative_to(folder) or not p.is_file(): raise ValueError('관측 파일 경로 오류')
                row[key] = str(p)
            row['id'] = first_id + len(result); row['observation_session'] = ref['id']
            result.append(row)
    return result

class CaptureWriter:
    """Bounded background disk writer; runs only after accepted geometric verification."""
    def __init__(self, maps, map_id, source_sha256, runtime_session):
        self.maps = Path(maps); self.map_id = map_id; self.sha = source_sha256
        self.runtime_session = runtime_session; self.pointer = self.maps / '.observations' / 'current.json'
        self.queue = queue.Queue(maxsize=1); self.closed = threading.Event()
        self.last_pose = None; self.last_stamp = 0.; self.session_id = None; self.note = '누적 OFF'
        self.thread = threading.Thread(target=self.work, daemon=True); self.thread.start()

    def offer(self, image, depth, K, map_camera, base_camera, stamp):
        current = load(self.pointer, {})
        ident = current.get('id')
        if not ident: return
        folder = safe_folder(self.maps, ident); manifest = load(folder / 'manifest.json')
        if (manifest['status'] != 'recording' or manifest['source_map_id'] != self.map_id
            or manifest['source_sha256'] != self.sha or manifest['runtime_session'] != self.runtime_session): return
        import numpy as np
        if self.session_id != ident:
            self.session_id = ident; self.last_pose = None; self.last_stamp = 0.
        if stamp <= self.last_stamp or stamp - self.last_stamp < 1.: return
        if self.last_pose is not None:
            delta = np.linalg.inv(self.last_pose) @ map_camera
            angle = math.acos(float(np.clip((np.trace(delta[:3, :3])-1)/2, -1., 1.)))
            if np.linalg.norm(delta[:3, 3]) < .20 and angle < math.radians(10): return
        if not all(np.isfinite(x).all() for x in (K, map_camera, base_camera)): return
        if np.count_nonzero((depth > 250) & (depth < 6000)) < depth.size * .10:
            self.note = '유효 depth 부족: 관측 제외'; return
        item = (folder, image.copy(), depth.copy(), K.tolist(), map_camera.tolist(), base_camera.tolist(), stamp)
        try: self.queue.put_nowait(item)
        except queue.Full: self.note = '저장 대기열 가득 참: 프레임 제외'; return
        self.last_pose = map_camera.copy(); self.last_stamp = stamp

    def work(self):
        import cv2
        while not self.closed.is_set() or not self.queue.empty():
            try: item = self.queue.get(timeout=.2)
            except queue.Empty: continue
            folder, image, depth, K, pose, B, stamp = item
            token = uuid.uuid4().hex; temp = folder / ('.frame-' + token)
            try:
                temp.mkdir()
                if not cv2.imwrite(str(temp/'rgb.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 95]): raise IOError('RGB 저장 실패')
                if not cv2.imwrite(str(temp/'depth.png'), depth): raise IOError('depth 저장 실패')
                with session_lock(folder):
                    m = load(folder/'manifest.json')
                    if m['status'] != 'recording': continue
                    frames = read_frames(folder)
                    if len(frames) >= 3000: self.note = '세션 최대 3000개 관측 도달'; continue
                    dest = folder / ('frame-' + token); temp.replace(dest)
                    frames.append({'bytes':sum((dest/k).stat().st_size for k in ('rgb.jpg','depth.png')), 'stamp':stamp, 'rgb':dest.name+'/rgb.jpg', 'depth':dest.name+'/depth.png',
                                   'K':K, 'map_from_camera':pose, 'base_from_camera':B})
                    atomic_json(folder/'frames.json', frames)
                    self.note = f'검증 관측 {len(frames)}개 저장'
            except Exception as exc:
                self.note = '관측 저장 오류: ' + str(exc)[:160]
            finally:
                if temp.exists(): shutil.rmtree(temp)
                self.queue.task_done()

    def close(self):
        self.closed.set(); self.thread.join(timeout=3)
