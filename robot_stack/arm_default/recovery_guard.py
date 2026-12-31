"""Monotonic clearance checks only; no device access."""
import numpy as np
class RecoveryGuard:
    def __init__(self,initial,tolerance_m=1e-6,keys=None,worsening_budget_m=0.):
        # worsening_budget_m=float('inf') is the operator's "초기 간섭 완전 허용": pairs that already
        # overlap at the start may worsen or re-touch without limit. Pairs clear at the start stay blocked.
        self.worsening_budget=float(worsening_budget_m);self.unlimited=self.worsening_budget==float('inf')
        if not (self.unlimited or 0<=self.worsening_budget<=.002):raise ValueError("Initial worsening budget exceeds 2mm")
        self.tolerance=float(tolerance_m);self.keys=keys
        if not 0<self.tolerance<=20e-6:raise ValueError("clearance tolerance exceeds 0.02mm")
        self.best=np.minimum(np.asarray(initial,dtype=float),0.)
        if self.best.ndim!=1 or not len(self.best) or not np.isfinite(self.best).all():raise ValueError('Invalid initial clearance')
        self.initial=self.best.copy();self.cleared=self.best>=0;self.initially_clear=self.cleared.copy()
    def check(self,gaps):
        gaps=np.asarray(gaps,dtype=float)
        if gaps.shape!=self.best.shape or not np.isfinite(gaps).all():raise ValueError('Invalid live clearance')
        if self.unlimited:
            hit=self.initially_clear & (gaps < -1e-8)
            if np.any(hit):self.fail('새 간섭: 정지',gaps,hit)
        else:
            if np.any(self.cleared & (gaps < -1e-8)):self.fail('새 간섭 또는 해소된 간섭 재진입: 정지',gaps,self.cleared & (gaps < -1e-8))
            floor=self.initial-self.worsening_budget if self.worsening_budget else self.best-self.tolerance
            bad=(~self.cleared) & (gaps < floor)
            if np.any(bad):self.fail('초기 간섭 악화 허용 범위 초과: 정지' if self.worsening_budget else '초기 간섭 악화: 정지',gaps,bad)
        self.best=np.maximum(self.best,np.minimum(gaps,0.));self.cleared |= gaps>= (self.tolerance if self.tolerance>1e-6 else 0)
    def fail(self,message,gaps,mask):
        i=int(np.flatnonzero(mask)[0]);exc=ValueError(message)
        exc.details={'pair':list(self.keys[i]) if self.keys is not None else i,'gap_m':float(gaps[i]),'best_gap_m':float(self.best[i]),'worsening_m':float(self.best[i]-gaps[i]),'tolerance_m':self.tolerance,'worsening_budget_m':None if self.unlimited else self.worsening_budget,'initial_gap_m':float(self.initial[i])}
        raise exc
    def finish(self):
        if not self.cleared.all():raise ValueError('목표에서 간섭 해소 미완료')
def validate_recovery(plan,allowed):
    if allowed is not True:raise ValueError('초기 간섭 탈출에 대한 별도 사람 허용 필요')
    if plan.get('target_kind')=='cartesian':raise ValueError('초기 간섭 탈출은 default 복귀만 허용')
    rule=plan.get('escape_rule',{})
    if not (rule.get('accepted_for_preview') is True and rule.get('final_clear') is True and rule.get('initially_in_violation') is True and rule.get('new_violation') is False and rule.get('worsened') is False):raise ValueError('간섭 해소 경로 검증 실패')
    checks=plan.get('sample_checks',[])
    if len(checks)!=len(plan.get('positions_deg',[])) or len(checks)<2 or not checks[0]['violations'] or checks[-1]['violations']:raise ValueError('간섭 검사 구간 불일치')
    def values(row):
        return {(v['kind'],v['link'],v['other']):float(v['clearance_m'])-float(v['required_m']) for v in row['violations']}
    initial=values(checks[0]);keys=list(initial);guard=RecoveryGuard([initial[k] for k in keys])
    for row in checks:
        gaps=values(row)
        if set(gaps)-set(keys):raise ValueError('새 간섭 부품 쌍 발생')
        guard.check([gaps.get(k,0.) for k in keys])
    guard.finish()

# Feedback only: bounded 20 micrometres (0.02mm), never cumulative per step.
# Planned target checks retain 1 micrometre; new offending pairs remain forbidden.
MEASURED_RECOVERY_TOLERANCE_M=20e-6
