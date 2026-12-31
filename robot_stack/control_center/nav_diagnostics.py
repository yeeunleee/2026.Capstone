"""Explain observed failures without inferring unmeasured causes."""
import re

def explain(state):
    control=state.get('control',{});drive=state.get('drive',{});guard=state.get('guard',{});hybrid=state.get('hybrid',{})
    evidence=control.get('diagnostic_log','')
    translations={'planning timeout':'실행용 경로 계산 대기 시간 초과','first controller command timeout':'경로 추종 제어기의 첫 속도 명령 수신 시간 초과','arm feedback unavailable':'팔 좌표 피드백 없음 또는 잘못된 관절값','cloud stale':'장애물 depth 점군 수신 지연','odom stale':'현재 위치 odometry 수신 지연','hybrid stale':'혼합 odometry 상태 수신 지연','guard stale':'카메라·팔 상태 수신 지연','CAN feedback stale':'CAN 차체 피드백 수신 지연','camera / arm default pose not ready':'카메라 입력 또는 팔 좌표 피드백 조건 미충족','wheel odometry invalid':'바퀴 odometry 연속성 오류','chassis fault or CAN control lost':'차체 오류 또는 CAN 제어권 상실','map transform unavailable':'지도와 차체 사이 좌표 변환 없음','localization status stale':'선택한 위치 인식 상태 수신 지연','map transform stale':'지도와 차체 사이 좌표 변환 지연','Nav2 command timeout':'Nav2 속도 명령 수신 중단','stop requested':'정지 요청','driver / collision monitor connection pending':'차체 드라이버 또는 충돌 감시 연결 대기'}
    reason=state.get('reason','상태 확인 중');detail='';action='';raw=drive.get('reason')
    if control.get('state')!='active':
        reason=control.get('last_error') or '파이프라인이 실행 중이 아닙니다.';action='저장 지도를 선택하고 파이프라인을 시작하세요.'
    elif drive.get('input_wait',{}).get('active') and not drive.get('latch'):
        waiting=drive['input_wait'];reason='센서·TF 회복 대기 · 차체 정지'
        detail=translations.get(waiting.get('reason'),waiting.get('reason','입력 지연'))+' · '+str(round(waiting.get('elapsed_s',0),1))+' / 2초'
        action='입력이 0.2초 안정적으로 회복되면 새 경로를 확인하고 자동으로 이어갑니다.'
    elif raw and raw!='saved-map localization not confirmed':
        reason=translations.get(raw,raw);detail=guard.get('reason','') if 'camera' in raw or 'guard' in raw else hybrid.get('fault') or '';action='해당 입력이 정상으로 돌아온 뒤 경로를 다시 계산하세요.'
    elif not hybrid:
        reason='odometry 상태 수신 대기';detail='아직 상태 메시지를 받지 못했습니다. odometry 오류로 확정한 것은 아닙니다.';action='연결 직후에는 잠시 기다리고, 계속되면 odometry 노드 실행 상태를 확인하세요.'
    elif not state.get('localized') and state.get('localization_backend')=='cricavpr_efficientloftr_opt_fp16':
        loc=state.get('localization') or {}
        if loc.get('age_s') is None or loc['age_s']>3:reason='CricaVPR 위치 인식 상태 수신 대기';detail='모델 준비 또는 위치 인식 프로세스 상태를 확인하세요.'
        else:
            reason=loc.get('message') or 'CricaVPR 지도 후보 검증 중'
            candidates=loc.get('candidates') or []
            detail=' · '.join(f"#{x['id']} {x.get('inliers',0)} inliers / {x.get('reason','대기')}" for x in candidates)
        action='동기 RGB-D와 팔·바퀴 피드백을 확인하세요. 위치 확정에는 일관된 관측 2회가 필요합니다.'
        evidence=__import__('json').dumps(loc,ensure_ascii=False,indent=2)
    elif not state.get('localized'):
        matches=re.findall(r'Not enough inliers\s+(\d+)/(\d+)\s*\(matches=(\d+)\)',evidence)
        if matches:
            found,required,candidates=matches[-1];reason='저장 지도 매칭의 기하 검증 실패';detail=f'최근 로그: 특징 대응 {candidates}개 중 검증 통과 {found}개 / 최소 {required}개. 이것은 최근 실패 기록이며 현재 프레임의 측정값은 아닙니다.'
        elif 'Rejected loop closure' in evidence:reason='저장 지도 매칭 후보가 검증에서 거절됐습니다.';detail='구체적인 거절 사유는 아래 진단 로그를 확인하세요.'
        elif hybrid.get('wheel_valid') is False:reason='바퀴 odometry가 유효하지 않아 위치를 확정할 수 없습니다.';detail=hybrid.get('fault') or hybrid.get('reason','')
        else:
            loc=state.get('localization',{});stats=loc.get('stats') or {}
            if loc.get('age_s') is None or loc['age_s']>3:
                reason='지도 매칭 상태 수신 대기';detail='RTAB-Map의 최신 매칭 결과가 아직 도착하지 않았습니다.'
            elif stats.get('Loop/Highest_hypothesis_id/',0)>0:
                reason='지도 매칭 후보 관측 중 · 위치 확정 안 됨'
                detail=f"최근 후보 노드 {int(stats['Loop/Highest_hypothesis_id/'])}, 후보 점수 {stats.get('Loop/Highest_hypothesis_value/',0):.3f}. 후보가 있다는 것만으로 현재 위치가 검증된 것은 아닙니다."
                if 'Localization was good, but waiting' in evidence:detail+=' 최근 로그: 정확도를 높이기 위한 추가 관측 대기.'
            else:
                reason='저장 지도에서 일치하는 위치 후보를 찾는 중';detail='영상·바퀴 입력과 별개로 저장 지도 매칭은 아직 성공하지 않았습니다.'
        action='선택한 지도와 현재 장소가 맞는지 확인하고, 지도에 촬영된 벽·문·주변 구조가 카메라에 보이도록 하세요.'
    elif state.get('ready'):
        reason='위치·센서 준비 완료';action='목표를 지정하고 경로를 계산하세요.'
    stopped=drive.get('latch');stop_text=translations.get(stopped,stopped) if stopped else None
    return {'reason':reason,'detail':detail,'next_action':action,'last_stop_reason':stop_text,'evidence':evidence}


STOP_REASONS={
 'planning timeout':'차체를 정지한 채 실행용 경로를 기다렸지만 20초 안에 추종 단계가 시작되지 않았습니다.',
 'first controller command timeout':'경로 추종이 시작된 뒤 첫 속도 명령이 1초 안에 도착하지 않았습니다.',
 'arm feedback unavailable':'팔 좌표 피드백이 없거나 관절값이 유효하지 않아 안전 정지했습니다.',
 'cloud stale':'장애물 깊이 점군 수신 지연으로 안전 정지했습니다.',
 'odom stale':'현재 위치 odometry 수신 지연으로 안전 정지했습니다.',
 'hybrid stale':'혼합 odometry 상태가 끊겨 안전 정지했습니다.',
 'guard stale':'카메라·팔 좌표 상태가 끊겨 안전 정지했습니다.',
 'CAN feedback stale':'차체 CAN 피드백이 끊겨 안전 정지했습니다.',
 'camera / arm default pose not ready':'카메라 입력 또는 팔 좌표 피드백 조건을 충족하지 못해 정지했습니다.',
 'saved-map localization not confirmed':'저장 지도에서 위치를 확인할 수 없어 정지했습니다.',
 'map transform unavailable':'지도와 차체 사이 좌표 변환이 없어 정지했습니다.',
 'map transform stale':'지도와 차체 사이 좌표 변환이 지연되어 정지했습니다.',
 'Nav2 command timeout':'Nav2 속도 명령 수신이 끊겨 정지했습니다.',
 'stop requested':'중지·취소 요청이 전달되어 이동을 종료했습니다.',
}
def execution_error(status,error,error_code,stop_reason=None,cancel_requested=False):
    if status==4:return '', 'success'
    if error:return error,'nav2'
    if stop_reason and stop_reason.startswith('input wait timeout:'):return '센서·TF 입력이 2초 안에 안정적으로 회복되지 않아 중단했습니다.','safety'
    if stop_reason:return STOP_REASONS.get(stop_reason,'안전 검사 정지: '+stop_reason),'safety'
    if cancel_requested:return STOP_REASONS['stop requested'],'cancel'
    if error_code:return f'Nav2 오류 코드 {error_code}로 이동이 종료됐습니다. 최근 실행 로그를 확인하세요.','code'
    return 'Nav2가 취소·실패 결과를 반환했지만 상세 사유가 비어 있습니다. 아래 최근 실행 로그를 확인하세요.','unknown'
