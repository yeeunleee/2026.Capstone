"""Explain measured planner diagnostics without claiming exhaustive impossibility."""
def describe(d):
    reasons={
        'start_footprint_blocked':'출발 자세의 차체 외곽이 장애물 또는 미관측 영역에 걸립니다.',
        'goal_footprint_blocked':'검사한 목표 방향 모두에서 차체 외곽이 장애물 또는 미관측 영역에 걸립니다.',
        'search_limit':'탐색 시간 제한에 도달했습니다. 물리적으로 통과 불가하다고 확정한 결과는 아닙니다.',
        'no_path_in_checked_candidates':'검사한 전진·정렬 후보에서 경로를 찾지 못했습니다.',
    }
    reason=reasons.get(d.get('reason'),'경로 검사 결과를 확인하세요.')
    width=float(d.get('width_m',0))*100
    length=float(d.get('length_m',0))*100
    safe=int(d.get('safe_alignments',0));blocked=int(d.get('blocked_alignments',0))
    elapsed=float(d.get('duration_s',0));limit=float(d.get('limit_s',5))
    return (f'{reason} [검사 외곽 {length:.1f}×{width:.1f}cm, '
        f'정렬 후보 안전 {safe}·차단 {blocked}, 경로 탐색 {int(d.get("attempts",0))}회, '
        f'{elapsed:.2f}/{limit:.1f}초]')
