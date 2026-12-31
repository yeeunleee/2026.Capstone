"""RGB overlays and score/rejection records; never changes grasp selection."""
from pathlib import Path

import cv2
import numpy as np

from .diagnostics import atomic_json


STATUS_LABELS = {
    'accepted': '파지 대상', 'below_confidence': '점수 미달',
    'empty_or_low_confidence': '빈 마스크 / 점수 미달', 'duplicate': '중복 마스크',
    'robot_excluded': '로봇 영역', 'insufficient_depth': '유효 깊이 부족',
    'insufficient_clean_depth': '정제 후 깊이 부족',
    'outside_workspace_support_or_basket': '작업영역 / 지지면 / 바구니 필터',
    'object_too_large': '관측 크기 범위 초과', 'not_selected': '대상 제외',
    'attempt_limit': '시도 횟수 상한',
    'fixed_robot_excluded': '고정 로봇 픽셀 제외',
}
COLORS = [(255, 155, 45), (65, 215, 140), (85, 165, 255), (215, 105, 230), (245, 210, 70)]


def _save_png(path, rgb):
    ok, encoded = cv2.imencode('.png', rgb[:, :, ::-1])
    if not ok:
        raise ValueError('Could not encode prompt visualization')
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(encoded.tobytes())
    temporary.replace(path)


def _overlay(rgb, masks, annotations):
    result = rgb.copy()
    for annotation in annotations:
        index, label, color = annotation[:3]
        border = annotation[3] if len(annotation) > 3 else color
        mask = masks[index]
        if not np.any(mask):
            continue
        result[mask] = (.55*result[mask]+.45*np.asarray(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, border, 2)
        y, x = np.nonzero(mask)
        scale = .6
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        origin = (max(4, min(int(x.min()), result.shape[1]-width-8)), max(height+8, int(y.min())-7))
        cv2.rectangle(result, (origin[0]-4, origin[1]-height-4),
                      (origin[0]+width+4, origin[1]+baseline+3), (16, 23, 33), -1)
        cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return result


def publish_prompt_review(out, rgb, masks, scores, objects, details, *, exclusion=None):
    """Include low-score proposals only in diagnostic images, never in targets."""
    out = Path(out)
    masks, scores = np.asarray(masks), np.asarray(scores)
    if masks.dtype != bool or masks.shape != (len(scores), *rgb.shape[:2]) or not np.isfinite(scores).all():
        raise ValueError('Invalid prompt visualization arrays')
    diagnostic_masks, diagnostic_scores = masks, scores
    selected_indices = np.arange(len(scores))
    runtime = details.get('runtime', {})
    source = Path(runtime.get('mask_file', ''))
    diagnostic_available = False
    if source.is_file():
        with np.load(source, allow_pickle=False) as data:
            if all(key in data for key in ('diagnostic_masks', 'diagnostic_scores', 'selected_indices')):
                diagnostic_masks, diagnostic_scores = data['diagnostic_masks'].copy(), data['diagnostic_scores'].copy()
                selected_indices = data['selected_indices'].copy()
                diagnostic_available = True
    if (diagnostic_masks.dtype != bool or diagnostic_masks.shape != (len(diagnostic_scores), *rgb.shape[:2])
            or not np.isfinite(diagnostic_scores).all() or selected_indices.shape != (len(scores),)
            or not np.issubdtype(selected_indices.dtype, np.integer)
            or np.any(selected_indices < 0) or np.any(selected_indices >= len(diagnostic_scores))
            or not np.allclose(diagnostic_scores[selected_indices], scores)):
        raise ValueError('Diagnostic proposals do not match selection results')
    fixed = None
    if exclusion is not None:
        diagnostic_masks, fixed = exclusion.filter_masks(diagnostic_masks)
    selected = {int(diag): index for index, diag in enumerate(selected_indices)}
    accepted = {obj['source_index']: (rank+1, obj) for rank, obj in enumerate(objects)}
    rejected = {item['source_index']: item for item in details.get('rejected', [])}
    rows, primary_annotations, diagnostic_annotations, accepted_annotations = [], [], [], []
    for index, score in enumerate(diagnostic_scores):
        source_index = selected.get(index)
        row = dict(mask_id=index+1, source_index=source_index, score=float(score),
                   pixels=int(diagnostic_masks[index].sum()), rank=None, distance_m=None)
        if fixed is not None and fixed['rejected'][index]:
            row.update(status='fixed_robot_excluded',
                       original_pixels=int(fixed['original_pixels'][index]),
                       excluded_pixels=int(fixed['excluded_pixels'][index]))
        elif source_index in accepted:
            rank, obj = accepted[source_index]
            row.update(status='accepted', rank=rank, distance_m=obj['distance_m'])
        elif source_index is None:
            row['status'] = 'below_confidence'
        else:
            rejection = rejected.get(source_index, {})
            row.update(status=rejection.get('reason', 'not_selected'), error=rejection.get('error'))
        row['status_label'] = STATUS_LABELS.get(row['status'], row['status'])
        rows.append(row)
        color = COLORS[index % len(COLORS)]
        row['color_rgb'] = list(color)
        label = f'M{index+1} {float(score):.3f}'
        diagnostic_annotations.append((index, label, color) if source_index is not None
                                      else (index, label, color, (245, 85, 100)))
        if source_index is not None:
            primary_annotations.append((index, label, color))
        if row['rank'] is not None:
            accepted_annotations.append((index, f"M{index+1} / #{row['rank']} {row['distance_m']:.3f}m", color))
    _save_png(out/'prompt-rgb.png', rgb)
    background = rgb if exclusion is None else exclusion.overlay(rgb)
    _save_png(out/'prompt-raw.png', _overlay(background, diagnostic_masks, primary_annotations))
    _save_png(out/'prompt-low-confidence.png', _overlay(background, diagnostic_masks, diagnostic_annotations))
    _save_png(out/'prompt-accepted.png', _overlay(background, diagnostic_masks, accepted_annotations))
    atomic_json(out/'prompt-review.json', dict(prompt=details['prompt'], confidence=details['confidence'],
        raw_count=len(scores), accepted_count=len(objects), proposal_count=len(diagnostic_scores), rows=rows,
        diagnostic_available=diagnostic_available,
        diagnostic_confidence=runtime.get('diagnostic_confidence', details['confidence'])))
