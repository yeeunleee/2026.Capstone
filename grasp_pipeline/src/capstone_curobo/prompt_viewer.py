"""Persistent, read-only 2D SAM3 review. No robot, camera or model imports."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from urllib.parse import parse_qs, urlparse
import webbrowser

from .diagnostics import atomic_json, load_json


PAGE = r'''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>object · SAM3 이미지 마스크</title><style>
*{box-sizing:border-box}body{margin:0;background:#111924;color:#ecf2fc;font:16px system-ui,sans-serif}
main{max-width:1560px;margin:auto;padding:28px}h1{font-size:27px;margin:0 0 10px}
p{color:#bac8db;line-height:1.6}.bar{display:flex;align-items:center;gap:20px;flex-wrap:wrap;margin:16px 0}
.status{background:#203047;padding:14px 18px;border-radius:10px;line-height:1.7;white-space:pre-wrap;overflow-wrap:anywhere}
.images{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;margin:18px 0}
.mask-main{max-width:1100px;margin:22px auto}.mask-main figure{padding:16px}
details{margin:18px 0}summary{cursor:pointer;color:#b7cbe4;padding:12px 0}
figure{margin:0;background:#192636;padding:12px;border-radius:12px}figcaption{font-weight:650;margin:0 0 10px}
img{width:100%;display:block;border-radius:6px}.empty{padding:70px 12px;text-align:center;color:#93a8c3}
label{cursor:pointer}input{accent-color:#64d6bd}a{color:#91c9ff}table{border-collapse:collapse;width:100%}
th,td{padding:11px 12px;text-align:left;border-bottom:1px solid #30415a}th{color:#aebfd5;font-size:14px}
.accepted{color:#73e0b4}.low{color:#ff91a1}.table{overflow:auto;background:#192636;border-radius:10px}
small{color:#aebfd5}.foot{overflow-wrap:anywhere;font-size:13px}
@media(max-width:1050px){.images{grid-template-columns:1fr}main{padding:16px}}
</style><main><h1>RGB 위 SAM3 마스크</h1>
<p>촬영된 장면의 분할 결과입니다. 화면을 확인하는 동안에도 명령은 설정된 방식으로 계속 진행합니다.</p>
<div class="bar"><strong id="settings">촬영을 기다리는 중…</strong>
<label><input id="thresholdOnly" type="checkbox" disabled> 검출 기준 통과 마스크만 보기</label>
<a id="review" target="_blank" hidden>3D 계획 / 진단 열기</a></div>
<div id="status" class="status" role="status">분할 결과를 기다리는 중…</div>
<div class="mask-main"><figure><figcaption id="rawTitle">object 프롬프트 마스크 — 촬영 이미지 위에 표시</figcaption><a id="rawLink" target="_blank"><img id="raw" hidden alt="RGB 원본 위에 후보 번호와 물체별 반투명 마스크를 겹친 영상"></a><div id="rawEmpty" class="empty">SAM3 마스크 계산 대기</div></figure></div>
<p><small>M1, M2는 SAM3 마스크 후보 번호이며 이미지와 목록에 동일하게 표시합니다. 물체마다 다른 색을 사용하고, 빨간 윤곽선은 검출 기준 미달 후보입니다. #1, #2는 거리순 파지 순서입니다.</small></p>
<details><summary>원본 이미지 / 최종 파지 대상 비교</summary><div class="images">
<figure><figcaption>1. 촬영 RGB 원본</figcaption><a id="originalLink" target="_blank"><img id="original" hidden alt="촬영한 RGB 원본"></a><div id="originalEmpty" class="empty">촬영 대기</div></figure>
<figure><figcaption>2. 필터 후 파지 대상 / 거리 순서</figcaption><a id="acceptedLink" target="_blank"><img id="accepted" hidden alt="필터를 통과한 물체와 거리 순서"></a><div id="acceptedEmpty" class="empty">대상 계산 대기</div></figure>
<figure><figcaption>3. 고정 제외 영역 — 회색 내부는 후보에서 제외</figcaption><a id="exclusionLink" target="_blank"><img id="exclusion" hidden alt="그리퍼와 베이스의 고정 픽셀 제외 영역"></a><div id="exclusionEmpty" class="empty">고정 제외 영역 없음</div></figure>
</div></details>
<details><summary>마스크별 점수 / 제외 이유</summary><div class="table"><table><thead><tr><th>마스크 후보</th><th>SAM3 점수</th><th>픽셀 수</th><th>거리 / 순서</th><th>결과</th></tr></thead><tbody id="rows"></tbody></table></div></details>
<p id="path" class="foot"></p></main><script>
const TOKEN=__TOKEN__;let last='',current=null;const thresholdOnly=document.getElementById('thresholdOnly');
function showImages(d){for(const name of ['original','raw','accepted','exclusion']){const view=name==='raw'&&!thresholdOnly.checked?'overlay':name;const exists=d.images[view];const img=document.getElementById(name);img.hidden=!exists;document.getElementById(name+'Empty').hidden=exists;if(exists){const url='/image/'+view+'?token='+encodeURIComponent(TOKEN)+'&cycle='+encodeURIComponent(d.cycle)+'&v='+encodeURIComponent(d.revision);img.src=url;document.getElementById(name+'Link').href=url;}}document.getElementById('rawTitle').textContent=d.prompt+' 프롬프트 마스크 — '+(thresholdOnly.checked?'검출 기준 통과 결과':'점수 미달 후보 포함');}
thresholdOnly.onchange=()=>{if(current)showImages(current);};
async function refresh(){try{const r=await fetch('/state?token='+encodeURIComponent(TOKEN));if(!r.ok)throw Error('화면 상태를 읽지 못했습니다.');const d=await r.json();current=d;document.getElementById('settings').textContent='프롬프트: '+d.prompt+' · 검출 기준: '+d.confidence;
let text=d.stage_label+' · '+d.cycle_label+'\n검출 기준 통과 '+d.raw_count+'개 → 파지 대상 '+d.accepted_count+'개';if(d.initial_sam3_reused)text+='\n초기 SAM3 대상 · 새 촬영으로 위치와 경로 재검증';if(d.diagnostic_available)text+=' · 화면 표시 후보 '+d.proposal_count+'개 (>'+d.diagnostic_confidence+')';if(d.error)text+='\n'+d.error;if(d.ready&&d.raw_count===0)text+='\n파지 기준을 통과한 마스크가 없습니다. 점수가 낮은 후보는 아래 이미지에 표시됩니다.';
document.getElementById('status').textContent=text;document.getElementById('path').textContent=d.run;
thresholdOnly.disabled=!d.diagnostic_available;const review=document.getElementById('review');review.hidden=!d.review_url;if(d.review_url)review.href=d.review_url;
if(last!==d.revision){last=d.revision;showImages(d);const body=document.getElementById('rows');body.replaceChildren();for(const row of d.rows){const tr=document.createElement('tr');if(row.status==='accepted')tr.className='accepted';if(row.status==='below_confidence')tr.className='low';const values=['M'+row.mask_id,Number(row.score).toFixed(3),row.pixels,row.rank==null?'—':'#'+row.rank+' · '+Number(row.distance_m).toFixed(3)+' m',row.status_label+(row.chosen?' · 현재 계획 대상':'')+(row.error?' · '+row.error:'')];for(const value of values){const td=document.createElement('td');td.textContent=String(value);tr.append(td);}body.append(tr);}}}catch(e){document.getElementById('status').textContent=e.message;}finally{setTimeout(refresh,750);}}
refresh();</script></html>'''

STAGES = {'waiting': '촬영 / 분할 대기', 'segmented': '분할 결과 준비', 'capture': '촬영 중', 'map': '충돌 지도 생성 중',
          'lookahead_wait': '다음 물체 선행 계획 확인', 'lookahead_validate': '선행 계획과 새 장면 재검증',
          'select': 'SAM3 물체 분할 중', 'grasp': '파지 후보 생성 중', 'plan': '경로 계획 중',
          'planning_map': '경로 지도 생성 중', 'gripper_collision': '그리퍼 충돌 검사 중',
          'execute': '로봇 실행 중', 'return': '촬영 자세 복귀', 'preview': '계획 미리보기 완료',
          'complete': '계획 완료', 'completed': '연속 파지 완료', 'empty': '검출 대상 없음',
          'incomplete': '연속 파지 미완료', 'failed': '실행 실패', 'interrupted': '중단됨',
          'running': '실행 중', 'blocked': '실행 차단'}


def locations(run, cycle=None):
    run = Path(run).resolve()
    if cycle is None:
        cycle = load_json(run/'batch.json').get('active_cycle', '')
    if not isinstance(cycle, str):
        raise ValueError('Invalid cycle')
    current = (run/cycle).resolve() if cycle else run
    if cycle and (not current.is_relative_to(run/'cycles') or not current.is_dir()):
        raise ValueError('Cycle must be inside this run')
    pipeline = current if (current/'prompt-detection.json').is_file() else current/'pipeline'
    return run, current, pipeline, cycle


def image_paths(current, pipeline):
    original = pipeline/'prompt-rgb.png'
    if not original.is_file():
        original = current/'rgb.png'
    accepted = pipeline/'prompt-accepted.png'
    if not accepted.is_file():
        accepted = pipeline/'objects.png'
    raw, diagnostic = pipeline/'prompt-raw.png', pipeline/'prompt-low-confidence.png'
    return dict(original=original, raw=raw, diagnostic=diagnostic, accepted=accepted,
                exclusion=pipeline/'rgb-exclusion-overlay.png',
                overlay=diagnostic if diagnostic.is_file() else raw)


def read_state(run):
    root, current, pipeline, cycle = locations(run)
    batch, pick = load_json(root/'batch.json'), load_json(current/'pick.json')
    detection, review = load_json(pipeline/'prompt-detection.json'), load_json(pipeline/'prompt-review.json')
    selection, result = load_json(pipeline/'selection.json'), load_json(pipeline/'pipeline.json')
    live = max((load_json(current/'live.json'), load_json(pipeline/'live.json')),
               key=lambda item: item.get('updated_at', 0))
    stage = batch.get('status') if batch.get('status') not in (None, 'running') else pick.get('status') or live.get('stage', 'waiting')
    if stage == 'waiting' and (review or detection):
        stage = 'segmented'
    rows = [dict(row) for row in review.get('rows', [])]
    for row in rows:
        index = row.get('rank')
        row['chosen'] = index is not None and index-1 == selection.get('selected_index')
        if index is not None and index-1 in selection.get('skipped_indices', []):
            row.update(status='attempt_limit', status_label='시도 횟수 상한')
    paths = image_paths(current, pipeline)
    files = [root/'batch.json', root/'viewer.json', current/'pick.json', current/'live.json',
             pipeline/'prompt-detection.json', pipeline/'prompt-review.json', pipeline/'selection.json',
             pipeline/'pipeline.json', pipeline/'live.json', *paths.values()]
    signature = []
    for path in files:
        try:
            stat = path.stat()
            signature.append(f'{path}:{stat.st_mtime_ns}:{stat.st_size}')
        except OSError:
            pass
    return dict(run=str(current), cycle=cycle, cycle_label=f'회차 {current.name}' if cycle else current.name,
        stage=stage, stage_label=STAGES.get(stage, stage), ready=bool(review or detection),
        prompt=review.get('prompt', detection.get('prompt', batch.get('prompt', 'object'))),
        confidence=review.get('confidence', detection.get('confidence', batch.get('object_confidence', '—'))),
        raw_count=review.get('raw_count', detection.get('raw_count', 0)),
        accepted_count=review.get('accepted_count', len(detection.get('candidates', []))),
        proposal_count=review.get('proposal_count', 0), diagnostic_available=review.get('diagnostic_available', False),
        diagnostic_confidence=review.get('diagnostic_confidence'), rows=rows,
        initial_sam3_reused=review.get('initial_sam3_reused', False),
        error=detection.get('error') or detection.get('visualization_error') or pick.get('error')
              or result.get('error') or batch.get('message') or batch.get('error'),
        review_url=load_json(root/'viewer.json').get('url'),
        images={name: path.is_file() for name, path in paths.items()}, revision='|'.join(signature))


class PromptReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, run, *, port=0):
        self.run = Path(run).resolve()
        self.token = secrets.token_urlsafe(24)
        super().__init__(('127.0.0.1', port), Handler)

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_port}/?token={self.token}'


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200, content_type='application/json; charset=utf-8'):
        body = json.dumps(value, ensure_ascii=False).encode() if isinstance(value, dict) else value
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        if query.get('token') != [self.server.token]:
            self.send(dict(error='Invalid review session'), 403)
            return
        try:
            if parsed.path == '/':
                self.send(PAGE.replace('__TOKEN__', json.dumps(self.server.token)).encode(),
                          content_type='text/html; charset=utf-8')
            elif parsed.path == '/state':
                self.send(read_state(self.server.run))
            elif parsed.path.startswith('/image/'):
                _, current, pipeline, _ = locations(self.server.run, query.get('cycle', [None])[0])
                path = image_paths(current, pipeline).get(parsed.path[7:])
                if path is None or not path.is_file():
                    self.send(dict(error='Image not ready'), 404)
                else:
                    self.send(path.read_bytes(), content_type='image/png')
            else:
                self.send(dict(error='Not found'), 404)
        except (ValueError, OSError) as exc:
            self.send(dict(error=str(exc)), 400)

    def do_POST(self):
        self.send(dict(error='This viewer is read-only'), 405)

    def log_message(self, *_args):
        pass


def serve(run, *, port=0, open_browser=True):
    run = Path(run).resolve()
    if not run.is_dir():
        raise ValueError(f'Run directory does not exist: {run}')
    server = PromptReviewServer(run, port=port)
    record = dict(url=server.url, pid=os.getpid(), run=str(run), status='running')
    atomic_json(run/'prompt-viewer.json', record)
    print(f'SAM3 segmentation review: {server.url}', flush=True)
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        atomic_json(run/'prompt-viewer.json', dict(record, status='stopped'))


def main():
    parser = argparse.ArgumentParser(description='Read-only SAM3 segmentation review')
    parser.add_argument('run', type=Path)
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    serve(args.run, port=args.port, open_browser=not args.no_browser)


if __name__ == '__main__':
    main()
