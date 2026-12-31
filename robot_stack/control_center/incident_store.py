"""Authenticated incident routes, strict file allowlist and execution association."""
from pathlib import Path
import json,html
ROOT=Path(__file__).resolve().parent/'runs/incidents'
FILES={'rgb.jpg':'image/jpeg','depth_preview.jpg':'image/jpeg','collision_pixels.jpg':'image/jpeg','depth_raw.png':'image/png','depth_used.png':'image/png','metadata.json':'application/json; charset=utf-8'}
def rows():
 try:return json.loads((ROOT/'index.json').read_text())
 except (OSError,ValueError):return []
def find(execution,map_id):
 if not execution or not execution.get('started_at'):return None
 start=execution['started_at'];end=execution.get('completed_at',start+600)
 matches=[x for x in rows() if x.get('map_id')==map_id and start-.1<=x['event_stamp']<=end+.5]
 if not matches:return None
 row=matches[-1];return dict(row,url='/api/nav2/incident/'+row['id']+'/view')
def route(h,path):
 prefix='/api/nav2/incident/'
 if path=='/api/nav2/incidents':
  if not h.session():h.reply(401,{'error':'로그인 필요'});return True
  from datetime import datetime
  items=''.join('<li><a href="/api/nav2/incident/'+x['id']+'/view">'+html.escape(datetime.fromtimestamp(x['event_stamp']).astimezone().isoformat())+'</a> · '+('영상 확보' if x.get('image_available') else '당시 영상 없음')+'</li>' for x in reversed(rows()) if str(x.get('id','')).isdigit())
  h.reply(200,('<!doctype html><meta charset="utf-8"><title>충돌 기록</title><h1>충돌 기록</h1><ul>'+items+'</ul>').encode(),'text/html; charset=utf-8',{'Cache-Control':'no-store'});return True
 if not path.startswith(prefix):return False
 if not h.session():h.reply(401,{'error':'로그인 필요'});return True
 parts=path[len(prefix):].split('/')
 if len(parts)!=2 or not parts[0].isdigit() or len(parts[0])>24 or parts[1] not in (*FILES,'view'):
  h.reply(404,{'error':'기록 경로 없음'});return True
 folder=ROOT/parts[0];name=parts[1]
 if name!='view':
  p=folder/name
  if p.is_file():h.reply(200,p.read_bytes(),FILES[name])
  else:h.reply(404,{'error':'당시 확보하지 못한 자료입니다.'})
  return True
 try:meta=json.loads((folder/'metadata.json').read_text())
 except (OSError,ValueError):h.reply(404,{'error':'기록 없음'});return True
 esc=lambda x:html.escape(str(x))
 msg=meta.get('image_unavailable') or meta.get('projection_unavailable') or ('현재 관측에서 충돌 격자에 대응하는 픽셀이 없습니다. 이전 관측이 누적된 격자일 수 있습니다.' if not meta.get('matching_used_pixels') else '빨간 부분은 당시 충돌 격자에 대응하는 깊이 픽셀입니다.')
 panels=[]
 for f,label in [('rgb.jpg','당시 RGB'),('collision_pixels.jpg','충돌 격자에 대응하는 픽셀'),('depth_preview.jpg','원본 깊이 미리보기 · 0.25~3.5m · 검정: 무효/범위 밖')]:
  if (folder/f).is_file():panels.append('<figure><figcaption>'+label+'</figcaption><img src="'+f+'" alt="'+label+'"></figure>')
 links=' · '.join('<a href="'+f+'" download>'+label+'</a>' for f,label in [('depth_raw.png','원본 깊이 PNG · uint16 mm'),('depth_used.png','처리에 사용한 깊이 PNG · uint16 mm'),('metadata.json','시각·보정값·충돌 격자 JSON')] if (folder/f).is_file())
 body='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>충돌 당시 기록</title><style>body{background:#101c24;color:#e3edf1;font:15px system-ui;margin:24px auto;max-width:1200px;padding:0 18px}a{color:#8edbff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}figure{margin:0;background:#192b36;padding:12px;border-radius:10px}img{width:100%;height:auto}figcaption{margin-bottom:9px}p{line-height:1.6}.note{color:#b6c9d2}</style><h1>충돌 당시 기록</h1>'''
 body+='<p>충돌 시각(epoch): '+esc(meta.get('event_time_iso',meta['event_stamp']))+' · 영상 시차: '+esc(round(meta.get('event_image_delta_s',0)*1000,1))+'ms</p><p>'+esc(msg)+'</p><p class="note">'+esc(meta['projection_meaning'])+'</p><p>'+links+'</p><div class="grid">'+''.join(panels)+'</div>'
 h.reply(200,body.encode(),'text/html; charset=utf-8',{'Cache-Control':'no-store'});return True
