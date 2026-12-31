"""Use the accepted navigation assembly and copied hand-eye, without altering them."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
NAV=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(NAV/'arm_default'))
from clearance import ClearanceGate

class Mount:
    def __init__(self):
        a=NAV/'arm_default'
        self.scene=json.loads((a/'assembly/scene.json').read_text())
        self.reference=json.loads((a/'config/default_pose.json').read_text())
        scout=json.loads((a/'assembly/scout-mini/scout-model.json').read_text())
        self.kin=ClearanceGate(a/'models/piper_physical.yml')
        self.offsets=np.asarray(self.scene['joint_offsets_rad'])
        self.handeye=np.asarray(self.scene['T_flange_color_optical'])
        # Navigation base_link is at ground level under Scout CAD XY origin.
        scout_x=scout['placement']['front_bumper_x_in_piper_frame_m']-scout['body_bounds_m'][1][0]
        base=np.asarray(self.scene['display_mount_adjustment']['translation_m'])
        self.base_piper=np.eye(4)
        self.base_piper[:3,3]=[base[0]-scout_x,base[1]-scout['placement']['lateral_offset_m'],self.scene['display_basket_support']['height_above_ground_m']]
        self.sources={str(p.relative_to(NAV)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a/'assembly/scene.json',a/'assembly/scout-mini/scout-model.json',a/'config/default_pose.json',a/'models/piper_physical.yml',a/'models/piper_nominal.urdf']}
    def optical(self,encoder_deg):
        q=np.radians(encoder_deg)+self.offsets
        return self.base_piper@self.kin.transforms(q)['flange_link']@self.handeye
    def gate(self,state):
        try:
            age=float(state.get('age'))
        except (TypeError,ValueError):
            return False,'팔 피드백 없음/지연'
        if not state.get('connected') or not np.isfinite(age) or not 0<=age<.7:
            return False,'팔 피드백 없음/지연'
        try:
            q=np.asarray(state.get('joints_deg',[]),dtype=float)
        except (TypeError,ValueError):
            return False,'관절값 오류'
        if q.shape!=(6,) or not np.isfinite(q).all():return False,'관절값 오류'
        return True,'실시간 팔 좌표 사용 · 자세 필터 없이 RGB-D 전달'

if __name__=='__main__':
    m=Mount();print(json.dumps({'base_frame':'base_link (Scout ground-projected CAD XY origin)','T_base_piper':m.base_piper.tolist(),'T_base_color_optical_at_default':m.optical(m.reference['joints_deg']).tolist(),'default_encoder_deg':m.reference['joints_deg'],'camera_serial':m.scene['camera_serial'],'sources':m.sources},indent=2))
