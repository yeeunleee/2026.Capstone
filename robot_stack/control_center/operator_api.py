"""HTTP GET routes for the operator dashboard."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from missions.stationary_sort import sam3_decision_markup


STATIC_DIR = Path(__file__).resolve().parent / 'static' / 'operator'
ASSETS = {
    '/operator/app.js': ('app.js', 'text/javascript'),
    '/operator/arm3d.js': ('arm3d.js', 'text/javascript'),
    '/operator/calibration/': ('calibration.html', 'text/html; charset=utf-8'),
    '/operator/calibration.js': ('calibration.js', 'text/javascript'),
    '/operator/calibration.css': ('calibration.css', 'text/css'),
    '/operator/style.css': ('style.css', 'text/css'),
}


def require_session(handler):
    if handler.session():
        return True
    handler.reply(401, {'error': '로그인 필요'})
    return False


def route_operator_get(operator, handler, path):
    """Reply to operator routes. Return false for routes owned by the main server."""
    if path.startswith('/api/operator/object-review/'):
        if not require_session(handler):
            return True
        try:
            parts = path.split('/')
            state, images = operator.collection_jobs.inspect(parts[4])
            if len(parts) == 5:
                handler.reply(200, state)
            elif len(parts) == 6 and parts[5] in ('scene', 'target'):
                image = images[('scene', 'target').index(parts[5])]
                handler.reply(200, image, 'image/jpeg')
            else:
                raise ValueError('잘못된 관측 요청')
        except (ValueError, OSError, IndexError) as exc:
            handler.reply(409, {'error': str(exc)})
        return True

    if path == '/operator/calibration':
        handler.reply(302, b'', 'text/plain', {'Location': '/operator/calibration/'})
        return True
    if path.startswith('/api/operator/calibration'):
        if not require_session(handler):
            return True
        if operator.calibration is None:
            handler.reply(503, {'error': '캘리브레이션 기능을 불러오지 못했습니다.'})
            return True
        try:
            parts = path.split('/')
            if len(parts) == 7 and parts[4] == 'image':
                handler.reply(200, operator.calibration.image(parts[5], parts[6]), 'image/jpeg')
            else:
                run_id = parts[4] if len(parts) == 5 else None
                handler.reply(200, operator.calibration.snapshot(run_id))
        except (ValueError, OSError) as exc:
            handler.reply(400, {'error': str(exc)})
        return True

    if path.startswith('/api/operator/sort/sam3/'):
        if not require_session(handler):
            return True
        parts = path.split('/')
        if len(parts) != 8:
            handler.reply(404, {'error': 'SAM3 관측 이미지가 없습니다.'})
            return True
        try:
            handler.reply(200, operator.sort_jobs.sam3_image(*parts[5:]), 'image/png')
        except OSError:
            handler.reply(404, {'error': 'SAM3 관측 이미지가 없습니다.'})
        return True

    if path.startswith('/api/operator/grasp/image/'):
        if not require_session(handler):
            return True
        parts = path.split('/')
        try:
            handler.reply(200, operator.grasp_jobs.image(parts[5], parts[6]), 'image/png')
        except (ValueError, OSError, IndexError, AttributeError) as exc:
            handler.reply(404, {'error': str(exc)})
        return True

    if path == '/operator':
        handler.reply(302, b'', 'text/plain', {'Location': '/operator/'})
        return True
    if path == '/operator/':
        page = (STATIC_DIR / 'index.html').read_text()
        if handler.session():
            rows = sam3_decision_markup(operator.sort_jobs.snapshot().get('sam3'))
            page = page.replace('<!--SAM3_DECISION_ROWS-->', rows)
        handler.reply(200, page.encode(), 'text/html; charset=utf-8')
        return True
    if path in ASSETS:
        name, content_type = ASSETS[path]
        handler.reply(200, (STATIC_DIR / name).read_bytes(), content_type)
        return True

    if path == '/api/operator/detection-frame':
        if require_session(handler):
            handler.reply(200, operator.detection_view.snapshot())
        return True
    if path == '/api/operator/drive-depth':
        if require_session(handler):
            depth_input = getattr(operator, 'depth_input', None)
            after = parse_qs(urlsplit(handler.path).query).get('after', [''])[0]
            preview = depth_input.preview(after) if depth_input else {'reason': '주행 Depth 미션이 꺼져 있습니다.'}
            handler.reply(200, preview)
        return True
    if path == '/api/operator/path-state':
        if require_session(handler):
            jobs = operator.physical.jobs
            with jobs.lock:
                job = jobs.job or {'state': 'idle'}
                result = job.get('result', {})
                meta = {key: job[key] for key in ('id', 'state', 'message') if key in job}
                meta.update({
                    key: result[key]
                    for key in ('status', 'duration_s', 'calculation_s', 'captured_at', 'target_kind')
                    if key in result
                })
            handler.reply(200, meta)
        return True
    if path == '/api/operator/delivery-motion':
        if require_session(handler):
            with operator.lock:
                state = dict(operator.delivery_state)
            handler.reply(200, state)
        return True
    if path == '/api/operator/state':
        session_id = handler.session()
        if session_id:
            handler.reply(200, operator.snapshot(session_id))
        else:
            handler.reply(401, {'error': '로그인 필요'})
        return True
    return False
