import ast,copy,math,types,unittest,os
from pathlib import Path
import numpy as np
from contract import CRICA,Confirmation,checked_backend,correction,planar,valid_status

def transform(x,y,angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])

class ContractTests(unittest.TestCase):
    def test_exact_time_transform_direction(self):
        M=transform(10,3,.8);O=transform(2,-1,-.3);B=np.eye(4);B[:3,3]=[.1,.02,.7]
        np.testing.assert_allclose(correction(M@O@B,O,B),M,atol=1e-10)
    def test_bad_height_and_tilt(self):
        t=np.eye(4);t[2,3]=.4
        with self.assertRaises(ValueError):planar(t)
        t=np.eye(4);a=.4;t[1:3,1:3]=[[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]
        with self.assertRaises(ValueError):planar(t)
    def test_temporal_confirmation_and_outlier(self):
        c=Confirmation();a=transform(1,2,.2)
        self.assertFalse(c.offer(a,10));self.assertFalse(c.offer(a,10))
        self.assertTrue(c.offer(transform(1.1,2,.21),10.5))
        self.assertFalse(c.offer(transform(8,2,.2),11));self.assertEqual(c.last_stamp,10.5)
        self.assertFalse(c.offer(a,41));self.assertTrue(c.offer(a,41.5))
    def test_reset_needs_two_observations(self):
        c=Confirmation();a=np.eye(4);c.offer(a,1);c.offer(a,1.5);c.clear()
        self.assertIsNone(c.transform);self.assertFalse(c.offer(a,2))
    def test_status_session_age_and_shadow(self):
        d=dict(backend=CRICA,session='private-db',verified=True,state='tracking',stamp=100.,last_verified_stamp=99.,shadow=False)
        self.assertTrue(valid_status(d,'private-db',100.))
        self.assertFalse(valid_status(d,'other-db',100.))
        self.assertFalse(valid_status(d,'private-db',102.))
        for change in [dict(shadow=True),dict(verified=False),dict(last_verified_stamp=60),dict(stamp=101),dict(stamp=float('nan'))]:
            self.assertFalse(valid_status({**d,**change},'private-db',100))
    def test_backend_validation(self):
        self.assertEqual(checked_backend('rtabmap'),'rtabmap')
        with self.assertRaises(ValueError):checked_backend('unknown')
    def test_gate_never_accepts_legacy_info_in_new_mode(self):
        # Exercise the real gate callback body without constructing ROS/CAN owners.
        path=Path(os.environ.get('TEST_GATE_SOURCE',str(Path(__file__).resolve().parent.parent/'nav2_baseline/drive_gate.py')))
        cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='DriveGate')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='on_info')
        ns={'time':types.SimpleNamespace(monotonic=lambda:123.)};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(path),'exec'),ns)
        obj=types.SimpleNamespace(localization_backend=CRICA,match_seen=0.,unmatched_motion_s=2.)
        msg=types.SimpleNamespace(loop_closure_id=100,proximity_detection_id=0)
        ns['on_info'](obj,msg);self.assertEqual(obj.match_seen,0.)
        obj.localization_backend='rtabmap';ns['on_info'](obj,msg);self.assertEqual(obj.match_seen,123.)

if __name__=='__main__':unittest.main()
