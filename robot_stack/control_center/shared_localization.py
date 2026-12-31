"""Share the Operator's localization owner with the saved-map viewer.

No action goals or velocity publishers. Mapping remains owned by MapControl.
"""
import copy
import threading
import time

LABELS={'rtabmap':'기존 RTAB-Map','cricavpr_efficientloftr_opt_fp16':'CricaVPR + EfficientLoFTR opt FP16'}

class SharedLocalization:
    def __init__(self, nav, guard=lambda:None):
        self.nav,self.guard=nav,guard
        self.lock=threading.Lock()

    def view(self, control):
        n=self.nav.snapshot();runtime=n['control']
        if control.get('active'):return None
        if runtime.get('state') not in ('active','activating'):
            if not runtime.get('busy'):return None
            return {'read_only':True,'control':{**control,'busy':True,'shared_navigation':True,
                    'message':runtime.get('message','공유 위치추정 처리 중')},
                    'localization_confirmed':False,'reason':runtime.get('message'),
                    'pose_valid':False,'pose':None,'map':None,'tracking':{},
                    'guard':{},'guard_fresh':False,'guard_age_s':None,'odom':None,'odom_age_s':None}
        session=runtime.get('session') or {};ident=session.get('map_id')
        backend=session.get('localization_backend','rtabmap')
        active={'map_id':ident,'pid':runtime.get('pid'), 'source':'operator',
                'invocation':runtime.get('invocation'),'localization_backend':backend}
        c={**control,'active':active,'mode':'localization','active_name':session.get('map_name'),
           'busy':bool(runtime.get('busy') or runtime.get('state')=='activating'),
           'localization_backend':backend,'shared_navigation':True,
           'message':'Operator와 같은 위치추정 연결을 사용 중 · '+LABELS.get(backend,backend)}
        localizer=copy.deepcopy(getattr(self.nav,'localizer',{}))
        valid=bool(n.get('localized') and n.get('pose') and n.get('map'))
        guard_age=time.monotonic()-self.nav.guard_seen
        tracking={**copy.deepcopy(getattr(self.nav,'hybrid',{})), 'mode':'vpr',
                  'state':'verified' if valid else 'waiting',
                  'reason':localizer.get('message') or n.get('reason','위치 검증 대기'),
                  'backend_label':LABELS.get(backend,backend),
                  'latency_ms':localizer.get('inference_ms')}
        candidates=localizer.get('candidates') or []
        accepted=next((x for x in candidates if x.get('accepted')),None)
        tracking['inliers']=accepted.get('inliers') if accepted else None
        return {'read_only':True,'control':c,'localization_confirmed':bool(n.get('localized')),
                'localization_backend':backend,'reason':tracking['reason'],
                'guard':copy.deepcopy(n.get('guard') or {}),'guard_age_s':guard_age,
                'guard_fresh':guard_age<3.5,'map':copy.deepcopy(n.get('map')),
                'pose':copy.deepcopy(n.get('pose')),'pose_valid':valid,
                'odom':None,'odom_age_s':None,'tracking':tracking,'localizer':localizer}

    def request(self, action, data, control):
        with self.lock:
            self.guard()
            n=self.nav.snapshot();runtime=n['control']
            if (n.get('execution',{}).get('state') in ('requesting','running','canceling') or
                n.get('preview',{}).get('state')=='planning' or
                n.get('drive',{}).get('active_goal') or n.get('drive',{}).get('manual_active')):
                raise ValueError('진행 중인 주행·수동 조종·경로 계산을 종료한 뒤 위치추정 연결을 변경하세요.')
            if action=='localize':
                if control.get('active'):raise ValueError('현재 지도 작업을 중단·저장한 뒤 위치추정을 시작하세요.')
                backend=data.get('localization_backend','cricavpr_efficientloftr_opt_fp16')
                if backend not in LABELS:raise ValueError('지원하지 않는 위치 인식 방식')
                entry=next((m for m in control['maps'] if m['id']==data.get('map_id')),None)
                if not entry or entry.get('status')!='saved' or entry.get('hidden'):
                    raise ValueError('사용할 저장 지도를 선택하세요.')
                if entry.get('observation_sessions') and backend=='rtabmap':
                    raise ValueError('누적 관측 지도는 CricaVPR 방식으로 선택하세요.')
                session=runtime.get('session') or {}
                if runtime.get('state') in ('active','activating'):
                    if session.get('map_id')==entry['id'] and session.get('localization_backend','rtabmap')==backend:
                        return runtime
                    raise ValueError('Operator에서 실행 중인 위치추정을 먼저 중단하세요. 두 화면이 같은 연결을 공유합니다.')
                return self.nav.manager.request('start',entry['id'],backend)
            if action=='stop':return self.nav.manager.request('stop')
            raise ValueError('지원하지 않는 위치추정 작업')
