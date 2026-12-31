"""Select an RGB/Depth target; SAM3 inference runs in an isolated worker."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2
import numpy as np

from .diagnostics import atomic_json
from .frames import surface_in_mask


PAGE = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>파지할 물체 선택</title><style>
body{margin:0;background:#141b26;color:#edf4ff;font:16px system-ui,sans-serif}
main{max-width:1360px;margin:auto;padding:28px}h1{font-size:26px;margin:0 0 10px}
p{color:#b8c8de;line-height:1.6}.images{display:flex;gap:18px;flex-wrap:wrap}
figure{margin:0;flex:1;min-width:300px}figcaption{margin:12px 0;color:#c8d6e9}
img{width:100%;display:block;border-radius:12px;cursor:crosshair;background:#202b3c}
.status{padding:16px;background:#202d41;border-radius:10px;margin:22px 0}
button{padding:12px 20px;margin-right:10px;border:0;border-radius:8px;font:inherit;cursor:pointer}
#confirm{background:#54d8b5;color:#102a25;font-weight:700}button:disabled{opacity:.35;cursor:default}
a{color:#8bc7ff}#cancel{background:#35445a;color:white}
</style><main><h1>파지할 물체를 선택하세요</h1>
<p id="instructions">촬영된 장면에서 색칠된 물체를 클릭하세요. 주황색으로 선택된 영역만 파지 후보를 계산합니다.<br>
회색 영역은 유효한 3D 점이 부족합니다. RGB와 깊이 영상의 시야는 서로 다릅니다.</p>
<div class="images"><figure id="rgbFigure"><figcaption>RGB — 실제 물체를 클릭</figcaption>
<img id="rgb" alt="선택 가능한 물체를 표시한 RGB 영상"></figure>
<figure><figcaption>원본 깊이 영상 — RGB 밖의 영역도 확인 가능</figcaption>
<img id="depth" alt="선택 가능한 물체를 표시한 원본 깊이 영상"></figure></div>
<div id="status" class="status" role="status">원하는 물체를 클릭하세요.</div>
<button id="confirm" disabled>이 물체로 계획</button><button id="cancel">취소</button>
<p id="next"></p></main><script>
const TOKEN=__TOKEN__;let revision=0,selecting=false;
const status=document.getElementById('status'),confirm=document.getElementById('confirm');
function images(){for(const view of ['rgb','depth'])document.getElementById(view).src='/image/'+view+'?token='+TOKEN+'&v='+(revision++);}
async function send(path,data){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Picker-Token':TOKEN},body:JSON.stringify(data)});const d=await r.json();if(!r.ok)throw Error(d.error);return d;}
async function state(){const r=await fetch('/state?token='+TOKEN);const d=await r.json();document.getElementById('rgbFigure').hidden=!d.has_rgb;if(d.rgb_note)status.textContent=d.rgb_note;if(d.segmentation==='sam3')document.getElementById('instructions').textContent='RGB에서 잡을 물체를 클릭하세요. SAM3가 만든 주황색 마스크를 확인한 뒤 이 물체로 계획을 누르세요. 다른 곳을 클릭하면 새로 선택합니다.';images();}
for(const view of ['rgb','depth']){const image=document.getElementById(view);image.onclick=async e=>{
if(selecting)return;selecting=true;const box=image.getBoundingClientRect();const x=Math.floor((e.clientX-box.left)*image.naturalWidth/box.width),y=Math.floor((e.clientY-box.top)*image.naturalHeight/box.height);
confirm.disabled=true;status.textContent='선택 영역을 계산하고 있습니다…';try{const d=await send('/click',{view,x,y});status.textContent=d.message;confirm.disabled=!d.selectable;images();}catch(e){status.textContent=e.message;}finally{selecting=false;}};}
confirm.onclick=async()=>{confirm.disabled=true;try{const d=await send('/confirm',{});status.textContent='선택 완료 — 선택한 물체의 파지 계획을 계산합니다.';for(const v of ['rgb','depth'])document.getElementById(v).onclick=null;document.getElementById('cancel').disabled=true;if(d.review_url){const a=document.createElement('a');a.href=d.review_url;a.textContent='3D 계획 / 진단 보기';document.getElementById('next').append(a);}}catch(e){status.textContent=e.message;}};
document.getElementById('cancel').onclick=async()=>{try{await send('/cancel',{});status.textContent='선택을 취소했습니다.';confirm.disabled=true;}catch(e){status.textContent=e.message;}};
state().catch(e=>{status.textContent=e.message;});</script></html>'''


def rgb_labels(frame, depth_labels):
    """Project native-depth object IDs into RGB with calibrated occlusion handling."""
    source = Path(frame.meta.get('source_file', ''))
    if not source.is_file():
        raise ValueError('촬영 RGB 파일이 없어 원본 깊이 영상에서 선택합니다.')
    with np.load(source, allow_pickle=False) as data:
        rgb = data['rgb'].copy()
        meta = json.loads(str(data['meta']))
    intr = meta['color_intrinsics']
    if any(abs(value) > 1e-12 for value in intr.get('coeffs', [])):
        raise ValueError('이 RGB 보정은 클릭 투영을 지원하지 않아 깊이 영상에서 선택합니다.')
    points, uv = frame.points()
    local = (points-frame.T_world_depth[:3, 3]) @ frame.T_world_depth[:3, :3]
    transform = np.asarray(meta['T_color_depth'])
    color = local @ transform[:3, :3].T + transform[:3, 3]
    valid = color[:, 2] > 0
    color, uv = color[valid], uv[valid]
    x = np.rint(intr['fx']*color[:, 0]/color[:, 2]+intr['ppx']).astype(int)
    y = np.rint(intr['fy']*color[:, 1]/color[:, 2]+intr['ppy']).astype(int)
    h, w = rgb.shape[:2]
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y, uv, z = x[valid], y[valid], uv[valid], color[valid, 2]
    # Choose the nearest observation at every RGB pixel, including background IDs.
    pixel_ids = y*w+x
    order = np.lexsort((z, pixel_ids))
    first = np.r_[True, pixel_ids[order][1:] != pixel_ids[order][:-1]]
    order = order[first]
    labels = np.full((h, w), -1, dtype=np.int32)
    labels[y[order], x[order]] = depth_labels[uv[order, 1], uv[order, 0]]
    return rgb, labels


class ObjectPicker:
    def __init__(self, frame, objects, surface, out: Path, *, allow_empty=False):
        self.out = Path(out)
        self.objects = objects
        self.frame = frame
        self.counts = [len(surface_in_mask(surface, frame, obj['mask'])) for obj in objects]
        if not allow_empty and not any(count >= 100 for count in self.counts):
            raise ValueError('선택 가능한 물체에 유효한 3D 표면 점이 100개 이상 필요합니다.')
        labels = np.full(frame.depth_m.shape, -1, dtype=np.int32)
        for index, obj in enumerate(objects):
            mask = np.asarray(obj['mask'])
            if mask.dtype != bool or mask.shape != labels.shape or np.any((labels >= 0) & mask):
                raise ValueError('Object picker requires disjoint native-depth segmentation masks')
            labels[mask] = index
        depth = cv2.applyColorMap(np.clip((frame.depth_m-.15)/1.35*255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        depth[frame.depth_m == 0] = 0
        self.images = {'depth': depth[:, :, ::-1]}
        self.labels = {'depth': labels}
        self.rgb_note = None
        try:
            image, label_image = rgb_labels(frame, labels)
            self.images['rgb'], self.labels['rgb'] = image, label_image
        except (OSError, ValueError, KeyError) as exc:
            self.rgb_note = str(exc)
        self.highlighted = None
        self.click = None
        self.confirmed = None
        self.cancelled = False
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.server = None
        self.url = None
        self.segmentation = 'depth_clusters'

    def image(self, view):
        with self.lock:
            result = self.images[view].copy()
            labels = self.labels[view]
            for index, count in enumerate(self.counts):
                mask = (labels == index).astype(np.uint8)
                if view == 'rgb' and self.segmentation != 'sam3':
                    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
                mask = mask.astype(bool)
                color = (255, 155, 45) if index == self.highlighted else (70, 200, 235) if count >= 100 else (155, 155, 155)
                result[mask] = (.50*result[mask]+.50*np.asarray(color)).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(result, contours, -1, color, 1)
        ok, encoded = cv2.imencode('.png', result[:, :, ::-1])
        if not ok:
            raise ValueError('선택 화면을 만들지 못했습니다.')
        return encoded.tobytes()

    def choose(self, view, x, y):
        with self.lock:
            if self.done.is_set() or self.confirmed is not None:
                raise ValueError('이미 선택이 완료됐습니다.')
            self.highlighted = None
            if view not in self.labels or type(x) is not int or type(y) is not int:
                raise ValueError('올바른 영상 좌표가 필요합니다.')
            labels = self.labels[view]
            if not (0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]):
                raise ValueError('영상 안의 물체를 클릭하세요.')
            # RGB projection can leave subpixel holes. Select an existing mask
            # within 3 pixels; never grow the actual segmentation sent to planning.
            radius = 3 if view == 'rgb' else 0
            lo_x, lo_y = max(0, x-radius), max(0, y-radius)
            patch = labels[lo_y:y+radius+1, lo_x:x+radius+1]
            v, u = np.nonzero(patch >= 0)
            if not len(u):
                return dict(selectable=False, message='색칠된 물체 영역을 클릭하세요.')
            nearest = np.argmin((u+lo_x-x)**2+(v+lo_y-y)**2)
            index = int(patch[v[nearest], u[nearest]])
            if self.counts[index] < 100:
                return dict(selectable=False, message=f'이 영역은 유효한 3D 점이 {self.counts[index]}개라 선택할 수 없습니다. 다른 물체를 선택하세요.')
            self.highlighted = index
            self.click = dict(view=view, pixel=[x, y])
            return dict(selectable=True, object_index=index, surface_points=self.counts[index],
                        message=f'주황색 물체를 선택했습니다. 이 영역의 3D 점 {self.counts[index]}개만 파지 계산에 사용합니다.')

    def confirm(self):
        with self.lock:
            if self.highlighted is None or self.done.is_set() or self.confirmed is not None:
                raise ValueError('먼저 파지할 물체를 클릭하세요.')
            self.confirmed = self.highlighted
            atomic_json(self.out/'target-selection.json', dict(mode='click', object_index=self.confirmed,
                **self.click, surface_points=self.counts[self.confirmed],
                segmentation=self.segmentation,
                mask_pixels=int(self.objects[self.confirmed]['mask'].sum()),
                source_file=self.frame.meta.get('source_file'),
                capture_monotonic_s=self.frame.meta.get('host_monotonic_s')))
            review = self.out.parent/'viewer.json'
            try:
                url = json.loads(review.read_text()).get('url')
            except (OSError, ValueError):
                url = None
            return dict(object_index=self.confirmed, review_url=url)

    def start(self, *, open_browser=True):
        picker = self

        class Handler(BaseHTTPRequestHandler):
            def send(self, value, status=200, content_type='application/json'):
                body = json.dumps(value, ensure_ascii=False).encode() if isinstance(value, dict) else value
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parsed = urlparse(self.path)
                if parse_qs(parsed.query).get('token') != [picker.token]:
                    self.send(dict(error='Invalid picker session'), 403)
                    return
                if parsed.path == '/':
                    self.send(PAGE.replace('__TOKEN__', json.dumps(picker.token)).encode(), content_type='text/html; charset=utf-8')
                elif parsed.path == '/state':
                    self.send(dict(has_rgb='rgb' in picker.images, rgb_note=picker.rgb_note,
                                   segmentation=picker.segmentation))
                elif parsed.path.startswith('/image/') and parsed.path[7:] in picker.images:
                    self.send(picker.image(parsed.path[7:]), content_type='image/png')
                else:
                    self.send(dict(error='Not found'), 404)

            def do_POST(self):
                if self.headers.get('X-Picker-Token') != picker.token or self.headers.get('Content-Type') != 'application/json':
                    self.send(dict(error='Invalid picker session'), 403)
                    return
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 <= length <= 1024:
                        raise ValueError('Invalid request size')
                    data = json.loads(self.rfile.read(length))
                    if self.path == '/click':
                        self.send(picker.choose(data.get('view'), data.get('x'), data.get('y')))
                    elif self.path == '/confirm':
                        self.send(picker.confirm())
                        picker.done.set()
                    elif self.path == '/cancel':
                        with picker.lock:
                            if picker.confirmed is not None:
                                raise ValueError('이미 선택이 완료됐습니다.')
                            picker.cancelled = True
                        self.send(dict(cancelled=True))
                        picker.done.set()
                    else:
                        self.send(dict(error='Not found'), 404)
                except (ValueError, TypeError, AttributeError, RuntimeError, OSError) as exc:
                    self.send(dict(error=str(exc)), 400)

            def log_message(self, *_args):
                pass

        self.out.mkdir(parents=True, exist_ok=True)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{self.server.server_port}/?token={self.token}'
        self.url = url
        atomic_json(self.out/'selection-viewer.json', dict(url=url, status='waiting'))
        print(f'물체를 클릭해 선택하세요: {url}', flush=True)
        if open_browser:
            webbrowser.open(url)
        return url

    def wait(self, timeout=300.):
        if not self.done.wait(timeout):
            raise ValueError('물체 선택 시간이 초과됐습니다.')
        if self.cancelled:
            raise ValueError('물체 선택을 취소했습니다.')
        return self.confirmed

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            atomic_json(self.out/'selection-viewer.json', dict(
                status='selected' if self.confirmed is not None else 'cancelled' if self.cancelled else 'closed',
                object_index=self.confirmed, url=self.url))


class Sam3ObjectPicker(ObjectPicker):
    def __init__(self, frame, objects, surface, out, *, excluded=None, segmenter=None):
        from .segmentation import RgbDepthProjection
        from .sam3_runtime import Sam3Session
        super().__init__(frame, objects, surface, out, allow_empty=True)
        self.projection = RgbDepthProjection(frame)
        self.images['rgb'] = self.projection.exclusion.overlay(self.projection.rgb)
        self.labels['rgb'] = np.full(self.projection.rgb.shape[:2], -1, np.int32)
        self.surface = surface
        self.excluded = ((np.zeros(frame.depth_m.shape, bool) if excluded is None else excluded)
                         | self.projection.excluded_depth)
        self.segmentation = 'sam3'
        self.projection.exclusion.publish(out, self.projection.rgb, depth_mask=self.projection.excluded_depth)
        self.segmenter = segmenter if segmenter is not None else Sam3Session(
            self.projection.exclusion.input_rgb(self.projection.rgb), Path(out))

    def choose(self, view, x, y):
        with self.lock:
            if self.done.is_set() or self.confirmed is not None:
                raise ValueError('이미 선택이 완료됐습니다.')
            self.highlighted = None
            if (view not in self.images or type(x) is not int or type(y) is not int
                    or not 0 <= y < self.images[view].shape[0]
                    or not 0 <= x < self.images[view].shape[1]):
                raise ValueError('영상 안의 물체를 클릭하세요.')
            color_x, color_y = self.projection.color_pixel(x, y) if view == 'depth' else (x, y)
            if self.projection.exclusion.mask[color_y, color_x]:
                return dict(selectable=False, message='그리퍼·베이스의 고정 제외 영역은 선택할 수 없습니다.')
            rgb_mask, details = self.segmenter.predict(color_x, color_y)
            filtered, fixed = self.projection.exclusion.filter_masks(np.asarray(rgb_mask)[None])
            if fixed['rejected'][0]:
                return dict(selectable=False, message='고정 로봇 영역이 대부분인 SAM3 마스크는 제외합니다.')
            rgb_mask = filtered[0]
            mask = self.projection.depth_mask(rgb_mask) & ~self.excluded
            from .object_cloud import observed_object_cloud
            try:
                cloud = observed_object_cloud(self.frame, mask, rgb_mask=rgb_mask, projection=self.projection)
            except ValueError as exc:
                return dict(selectable=False, message=str(exc))
            points = cloud.points
            raw_points, uv = self.frame.points(mask)
            count = len(points)
            box = [*uv.min(0).tolist(), *(uv.max(0)+1).tolist()]
            center = points.mean(0)
            seed = uv[np.argmin(np.linalg.norm(raw_points-center, axis=1))].tolist()
            obj = dict(mask=mask, points=points, box=box, seed=seed,
                       segmentation='sam3', sam3=details, centroid_m=center.tolist(), object_cloud=cloud)
            self.objects[:] = [obj]
            self.counts = [count]
            self.labels['depth'] = np.where(mask, 0, -1)
            self.labels['rgb'] = np.where(rgb_mask, 0, -1)
            self.highlighted = 0
            self.click = dict(view=view, pixel=[x, y], rgb_pixel=[color_x, color_y])
            np.savez_compressed(self.out/'selected-mask.npz', rgb_mask=rgb_mask, depth_mask=mask,
                                cleaned_depth_mask=cloud.mask)
            return dict(selectable=True, object_index=0, surface_points=count,
                        message=f'SAM3 마스크를 확인하세요. 깊이 정리 후 {count}개 점을 후보 생성과 충돌 검사에 함께 사용합니다.')

    def close(self):
        super().close()
        if hasattr(self, 'segmenter'):
            self.segmenter.close()


def select_object_interactively(frame, objects, surface, out, *, excluded=None, use_runtime=False):
    segmenter = None
    if use_runtime:
        from .runtime_client import Sam3ServiceSession
        from .segmentation import RgbDepthProjection
        projection = RgbDepthProjection(frame)
        segmenter = Sam3ServiceSession(projection.exclusion.input_rgb(projection.rgb), out)
    try:
        picker = Sam3ObjectPicker(frame, objects, surface, out, excluded=excluded, segmenter=segmenter)
    except BaseException:
        if segmenter is not None:
            segmenter.close()
        raise
    try:
        picker.start()
        return picker.wait()
    finally:
        picker.close()
