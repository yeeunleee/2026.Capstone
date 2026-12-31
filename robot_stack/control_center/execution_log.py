import subprocess
PATTERN='NAV_SAFETY_STOP|observation buffer has not been updated|Latest source and current|Costmap timed out|Failed to make progress|plugin failed to plan|Failed to get.*frame transform|Goal failed|invalid source|detected collision ahead|Controller patience exceeded|Path is empty'
def query(started,completed,invocation=None):
 args=['journalctl','--user','-u','nav2-baseline.service','--since',f'@{started:.6f}','--until',f'@{completed+.5:.6f}','-n','60','--no-pager','-o','short-iso','--grep='+PATTERN]
 if invocation:args.append('_SYSTEMD_INVOCATION_ID='+invocation)
 try:p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=4)
 except subprocess.TimeoutExpired:return ''
 return p.stdout.strip() if p.returncode==0 else ''
def cause(log):
 if 'detected collision ahead' in log:
  return '전방 충돌이 예측되어 정지했고, 재계산에서도 우회 경로를 찾지 못했습니다.' if 'no valid path found' in log else '실행 중 전방 충돌이 예측되어 정지했습니다.'
 if 'Failed to make progress' in log:return '일정 시간 동안 필요한 이동 거리를 진행하지 못해 정지했습니다.'
 if 'Path is empty' in log:return '실행 제어기에 빈 경로가 전달되어 중단됐습니다.'
 if 'no valid path found' in log:return '현재 자세에서 목표까지 연결되는 실행 가능한 경로를 찾지 못했습니다.'
 return ''


def useful_lines(log):
    return '\n'.join(line for line in (log or '').splitlines()
                     if line.strip() and line.strip()!='-- No entries --'
                     and 'Begin navigating' not in line and 'Goal canceled' not in line
                     and 'Aborting handle' not in line and 'Rejected loop closure' not in line)

def format_result(execution,technical_log=''):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    primary=execution.get('error') or execution.get('root_cause')
    lines=[]
    if primary:lines.append('중단 원인: '+primary)
    elif execution.get('state')=='succeeded':lines.append('실행 결과: 목표 도착')
    elif execution.get('state') in ('failed','canceled'):lines.append('중단 원인: 상세 원인을 아직 확보하지 못했습니다.')
    if execution.get('stop_reason'):lines.append('정지 검사: '+execution['stop_reason'])
    c=execution.get('stop_context') or {};phase={'planning':'경로 계산 중','tracking':'경로 추종 중','awaiting_command':'첫 이동 명령 대기','idle':'대기','waiting_input':'센서·TF 회복 대기'}.get(c.get('phase'),c.get('phase'))
    if phase:lines.append('발생 단계: '+phase)
    started=execution.get('started_at');ended=execution.get('completed_at')
    if started and ended:lines.append('실행 시간: '+str(round(ended-started,2))+'초 · 종료 '+datetime.fromtimestamp(ended,ZoneInfo('Asia/Seoul')).strftime('%H:%M:%S'))
    def ms(x):
        try:return str(round(float(x)*1000))+'ms'
        except (TypeError,ValueError):return '미확보'
    if c:
        loc=c.get('localization_status') or {}
        if loc:lines.append('위치 인식: '+str(loc.get('state','미확보'))+' · '+str(loc.get('message','')))
        if c.get('last_verified_age_s') is not None:lines.append('마지막 지도 검증: '+str(round(c['last_verified_age_s'],2))+'초 전')
        a=c.get('input_age_s') or {};lines.append('입력 지연: 점군 '+ms(a.get('cloud'))+' / odometry '+ms(a.get('odom'))+' / 팔·영상 상태 '+ms(a.get('guard')))
        p=loc.get('input_ages_s') or {}
        if p:lines.append('위치 인식기 입력 지연: RGB-D '+ms(p.get('rgbd'))+' / odometry '+ms(p.get('odom')))
    elif execution.get('stop_reason'):lines.append('당시 상세 입력 상태: 기록 기능 적용 전 실행이라 미확보')
    raw=useful_lines(technical_log)
    if raw:lines+=['','[상세 로그]',raw]
    return '\n'.join(lines)
