"""Explain observed failures without inferring unmeasured causes."""
import re

def explain(state):
    control=state.get('control',{});drive=state.get('drive',{});guard=state.get('guard',{});hybrid=state.get('hybrid',{})
    evidence=control.get('diagnostic_log','')
    translations={'cloud stale':'장애물 depth 점군 수신 지연','odom stale':'현재 위치 odometry 수신 지연','hybrid stale':'혼합 odometry 상태 수신 지연','guard stale':'카메라·팔 상태 수신 지연','CAN feedback stale':'CAN 차체 피드백 수신 지연','camera / arm default pose not ready':'카메라 입력 또는 팔 default 자세 조건 미충족','wheel odometry invalid':'바퀴 odometry 연속성 오류','chassis fault or CAN control lost':'차체 오류 또는 CAN 제어권 상실','map transform unavailable':'지도와 차체 사이 좌표 변환 없음','map transform stale':'지도와 차체 사이 좌표 변환 지연','Nav2 command timeout':'Nav2 속도 명령 수신 중단','stop requested':'정지 요청','driver / collision monitor connection pending':'차체 드라이버 또는 충돌 감시 연결 대기'}
    reason=state.get('reason','상태 확인 중');detail='';action='';raw=drive.get('reason')
    if control.get('state')!='active':
        reason=control.get('last_error') or '파이프라인이 실행 중이 아닙니다.';action='저장 지도를 선택하고 파이프라인을 시작하세요.'
        if ((control.get('chassis_preflight') or {}).get('system') or {}).get('control_mode')==3 and control.get('last_error'):
            action='차체를 정지하고 리모컨을 CAN/명령 제어 위치로 전환한 뒤 주행 연결을 다시 누르세요. 시작 점검이 통과하면 지도를 불러옵니다.'
    elif raw and raw!='saved-map localization not confirmed':
        reason=translations.get(raw,raw);detail=guard.get('reason','') if 'camera' in raw or 'guard' in raw else hybrid.get('fault') or '';action='해당 입력이 정상으로 돌아온 뒤 경로를 다시 계산하세요.'
    elif not hybrid:
        reason='odometry 상태 수신 대기';detail='아직 상태 메시지를 받지 못했습니다. odometry 오류로 확정한 것은 아닙니다.';action='연결 직후에는 잠시 기다리고, 계속되면 odometry 노드 실행 상태를 확인하세요.'
    elif not state.get('localized'):
        matches=re.findall(r'Not enough inliers\s+(\d+)/(\d+)\s*\(matches=(\d+)\)',evidence)
        if matches:
            found,required,candidates=matches[-1];reason='저장 지도 매칭의 기하 검증 실패';detail=f'최근 로그: 특징 대응 {candidates}개 중 검증 통과 {found}개 / 최소 {required}개. 이것은 최근 실패 기록이며 현재 프레임의 측정값은 아닙니다.'
        elif 'Rejected loop closure' in evidence:reason='저장 지도 매칭 후보가 검증에서 거절됐습니다.';detail='구체적인 거절 사유는 아래 진단 로그를 확인하세요.'
        elif hybrid.get('wheel_valid') is False:reason='바퀴 odometry가 유효하지 않아 위치를 확정할 수 없습니다.';detail=hybrid.get('fault') or hybrid.get('reason','')
        else:reason='저장 지도에서 현재 위치를 아직 확인하지 못했습니다.';detail='성공한 재위치추정 결과가 없습니다. 수집된 로그만으로 원인은 아직 확정할 수 없습니다.'
        action='선택한 지도가 현재 장소와 맞는지, 카메라 시야와 팔 default 자세를 확인하세요.'
    elif state.get('ready'):
        reason='위치·센서 준비 완료';action='목표를 지정하고 경로를 계산하세요.'
    stopped=drive.get('latch');stop_text=translations.get(stopped,stopped) if stopped else None
    return {'reason':reason,'detail':detail,'next_action':action,'last_stop_reason':stop_text,'evidence':evidence}
