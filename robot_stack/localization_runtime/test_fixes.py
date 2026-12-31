"""Unit tests for the 2026-12-08 fixes (no ROS / torch). Run: python3 test_fixes.py
Key property: every flag off reproduces the pre-batch behaviour."""
import importlib.util, json, math, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract, fixes, verify_ext


def T(x, y, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.]])


def old_close(a, b, distance=.35, angle=math.radians(12.)):
    d = np.linalg.inv(a) @ b
    return np.linalg.norm(d[:2, 3]) <= distance and abs(math.atan2(d[1, 0], d[0, 0])) <= angle


class OldConfirmation:   # verbatim pre-batch logic
    def __init__(self): self.clear()
    def clear(self): self.transform = None; self.pending = None; self.last_stamp = 0.; self.pending_stamp = 0.
    def offer(self, transform, stamp):
        if stamp <= self.last_stamp: return False
        stale = self.transform is not None and stamp - self.last_stamp >= 30.
        if self.transform is not None and not stale:
            if not old_close(self.transform, transform, .75, math.radians(20.)): return False
            self.transform = transform; self.last_stamp = stamp; return True
        if self.pending is not None and .15 <= stamp - self.pending_stamp <= 3. and old_close(self.pending, transform):
            self.transform = transform; self.last_stamp = stamp; self.pending = None; return True
        if self.pending is None or stamp - self.pending_stamp >= .15:
            self.pending = transform; self.pending_stamp = stamp
        return False


class LoadTest(unittest.TestCase):
    def test_missing_bad_partial(self):
        d = Path(tempfile.mkdtemp())
        flags, note = fixes.load(d / 'none.json'); self.assertEqual(flags, fixes.DEFAULTS); self.assertNotEqual(note, 'ok')
        (d / 'bad.json').write_text('{oops'); flags, note = fixes.load(d / 'bad.json'); self.assertEqual(flags, fixes.DEFAULTS)
        (d / 'p.json').write_text(json.dumps({'close_at_robot': True, 'log_extra': 'yes', 'verify_relax': 'maybe', 'x': 1}))
        flags, note = fixes.load(d / 'p.json')
        self.assertTrue(flags['close_at_robot']); self.assertFalse(flags['log_extra']); self.assertEqual(flags['verify_relax'], 'off')
        for bad in (True, -3, 2.5, '20'):
            (d / 'r.json').write_text(json.dumps({'relax_global_after': bad}))
            self.assertEqual(fixes.load(d / 'r.json')[0]['relax_global_after'], 0)
        (d / 'r.json').write_text(json.dumps({'relax_global_after': 20}))
        self.assertEqual(fixes.load(d / 'r.json')[0]['relax_global_after'], 20)


class EscalateTest(unittest.TestCase):
    def test_scope(self):
        rs = fixes.relax_scope
        self.assertEqual(rs('prior', 'global', 19, 20), 'prior'); self.assertEqual(rs('prior', 'global', 20, 20), 'all')
        self.assertEqual(rs('prior', 'prior', 99, 20), 'prior'); self.assertEqual(rs('prior', 'global', 99, 0), 'prior')
        self.assertEqual(rs('off', 'global', 99, 20), 'off'); self.assertEqual(rs('all', 'global', 0, 20), 'all')

    def test_counter_sequence(self):
        n, seen = 0, []
        for mode, acc in [('global', False)] * 3 + [('global', True), ('global', False), ('prior', False), ('global', False)]:
            n = fixes.next_global_misses(n, mode, acc); seen.append(n)
        self.assertEqual(seen, [1, 2, 3, 0, 1, 0, 1])


class ConfirmationTest(unittest.TestCase):
    def test_off_matches_old_on_random_streams(self):
        rng = np.random.default_rng(1)
        for trial in range(300):
            new, old = contract.Confirmation(False), OldConfirmation(); t = 0.
            base = T(*rng.uniform(-20, 20, 2), rng.uniform(-3, 3))
            for k in range(40):
                t += rng.choice([.05, .2, .5, 2., 35.])
                fix = base @ T(*rng.normal(0, .3, 2), rng.normal(0, .15))
                ob = T(*rng.uniform(-15, 15, 2), rng.uniform(-3, 3))
                self.assertEqual(new.offer(fix, t, ob), old.offer(fix, t))
                self.assertEqual(new.last_stamp, old.last_stamp)

    def test_close_at_robot_accepts_small_yaw_far_from_origin(self):
        a = T(5, 2, .3); b = a @ T(0, 0, math.radians(3))     # same correction up to 3 deg of yaw
        robot = T(12, 0, 0)                                    # robot 12 m from the odom origin
        # at the robot, b differs from a by 3 deg and 12*sin(3 deg)=0.63 m -> was compared at the origin as 0 m...
        # build the realistic case: corrections that agree AT THE ROBOT but disagree at the origin
        c = a @ robot @ T(0, 0, math.radians(3)) @ np.linalg.inv(robot)
        self.assertFalse(old_close(a, c))                      # origin comparison: 0.63 m apart -> refused
        self.assertTrue(contract.close_at(a, c, robot))         # at the robot: same position, 3 deg -> accepted
        conf = contract.Confirmation(True); conf.offer(a, 1., robot); self.assertTrue(conf.offer(c, 1.5, robot))
        conf = contract.Confirmation(False); conf.offer(a, 1., robot); self.assertFalse(conf.offer(c, 1.5, robot))

    def test_reasons(self):
        c = contract.Confirmation(False); a = T(1, 1, 0)
        c.offer(a, 1.); self.assertEqual(c.last_reason, 'first')
        c.offer(a, 1.05); self.assertEqual(c.last_reason, 'pending_too_soon')
        c.offer(T(5, 5, 0), 1.5); self.assertEqual(c.last_reason, 'pending_far')
        c.offer(a, 6.); self.assertEqual(c.last_reason, 'pending_expired')
        self.assertTrue(c.offer(a, 6.5)); self.assertEqual(c.last_reason, 'confirmed')
        c.offer(T(9, 9, 0), 7.); self.assertEqual(c.last_reason, 'tracking_far')
        c.offer(a, 7.5); self.assertEqual(c.last_reason, 'tracking_ok')
        c.offer(a, 60.); self.assertEqual(c.last_reason, 'first_stale')
        c.offer(a, 5.); self.assertEqual(c.last_reason, 'old_stamp')

    def test_close_at_robot_still_refuses_real_jump(self):
        a = T(0, 0, 0); robot = T(10, 0, 0); jump = T(1.0, 0, 0) @ a
        self.assertFalse(contract.close_at(a, jump, robot))


class MapSlotsTest(unittest.TestCase):
    def test_off_matches_old(self):
        rng = np.random.default_rng(2)
        for _ in range(200):
            n = 60; n_base = 40; scores = rng.uniform(0, 1, n); xy = rng.uniform(-30, 30, (n, 2))
            order = np.argsort(-scores); top = [int(i) for i in order[:4]]; pool = np.arange(n_base)
            ps = pool[np.argsort(-scores[pool])]
            old = [int(i) for i in ps if i < n_base and int(i) not in top][:2]
            self.assertEqual(fixes.map_slots(top, ps, scores, xy, n_base, 2, False), old)

    def test_on_drops_far_or_low(self):
        scores = np.array([.90, .89, .88, .87, .86, .70, .885]); xy = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [10.5, 0], [1, 1], [4, 0]])
        top = [0, 1, 2, 3]; ps = np.array([6, 4, 5])
        self.assertEqual(fixes.map_slots(top, ps, scores, xy, 7, 2, True), [6])      # 4: 7.5 m away, 5: score gap
        self.assertEqual(fixes.map_slots(top, ps, scores, xy, 7, 2, False), [6, 4])


class VerifyExtTest(unittest.TestCase):
    def scene(self, scale=1.0, n=300, far=False, seed=0):
        rng = np.random.default_rng(seed); K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])
        z0 = rng.uniform(3.2, 5.5, n) if far else rng.uniform(1., 2.8, n)
        p0 = np.column_stack([rng.uniform(5, 635, n), rng.uniform(5, 347, n)])
        d0 = np.zeros((480, 640), np.uint16); uv = np.rint(p0).astype(int)
        d0[uv[:, 1], uv[:, 0]] = (z0 * 1000).astype(np.uint16); z0 = d0[uv[:, 1], uv[:, 0]] * .001
        xyz = np.column_stack([(p0 - K[:2, 2]) / K[0, 0], np.ones(n)]) * z0[:, None]
        R = np.eye(3); t = np.array([.05, 0, .1]); q = xyz @ R.T + t
        p1 = q[:, :2] / q[:, 2:] * K[0, 0] + K[:2, 2]
        d1 = np.zeros((480, 640), np.uint16); uv1 = np.rint(p1).astype(int).clip([0, 0], [639, 479])
        d1[uv1[:, 1], uv1[:, 0]] = (q[:, 2] * scale * 1000).astype(np.uint16)
        keep = (p1[:, 0] < 640) & (p1[:, 1] < 352) & (p1[:, 0] >= 0) & (p1[:, 1] >= 0)
        return p0[keep], p1[keep], d0, d1, K

    def bench(self):
        path = HERE.parent / 'relocalization_benchmark/scripts/bench_geometry.py'
        if not path.exists(): path = HERE.parent / 'bench_geometry.py'      # offline copy layout
        spec = importlib.util.spec_from_file_location('bench_geometry', path)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.verify

    def test_off_and_global_identical(self):
        bv = self.bench()
        for scale in (1., 1.045, 1.2):
            args = self.scene(scale)
            ref, _ = bv(*args, args[-1])
            for mode, scope in (('prior', 'off'), ('global', 'prior')):
                out, _ = verify_ext.verify(bv, *args, args[-1], mode, scope)
                self.assertEqual(json.dumps(out, sort_keys=True), json.dumps(ref, sort_keys=True))

    def test_relaxed_accepts_mild_scale_with_near_support(self):
        bv = self.bench(); args = self.scene(1.045)        # 4.5 % depth scale: outside the 3 % band for most points
        ref, _ = bv(*args, args[-1]); self.assertEqual(ref['reason'], 'depth_inconsistent')
        out, _ = verify_ext.verify(bv, *args, args[-1], 'prior', 'prior')
        self.assertTrue(out['accepted']); self.assertEqual(out['reason'], 'ok_relaxed_depth')

    def test_shadow_changes_no_decision(self):
        bv = self.bench()
        for scale in (1., 1.045, 1.2):
            args = self.scene(scale)
            for mode, scope in (('global', 'prior'), ('prior', 'off'), ('prior', 'prior'), ('global', 'all')):
                a, _ = verify_ext.verify(bv, *args, args[-1], mode, scope)
                b, _ = verify_ext.verify(bv, *args, args[-1], mode, scope, shadow=True)
                self.assertEqual((a['accepted'], a['reason']), (b['accepted'], b['reason']))
                self.assertTrue(set(a) <= set(b))
        b, _ = verify_ext.verify(bv, *self.scene(1.045), self.scene(1.045)[-1], 'global', 'prior', shadow=True)
        self.assertFalse(b['accepted']); self.assertTrue(b['shadow_relaxed_accept'])   # what F4 would do in global mode

    def test_relaxed_refuses_large_scale_and_far_only(self):
        bv = self.bench()
        out, _ = verify_ext.verify(bv, *self.scene(1.2), self.scene(1.2)[-1], 'prior', 'all')
        self.assertFalse(out['accepted']); self.assertEqual(out.get('relax_reason'), 'relative_depth')
        args = self.scene(1.045, n=200, far=True)
        out, _ = verify_ext.verify(bv, *args, args[-1], 'prior', 'all')
        self.assertFalse(out['accepted'])


class CameraModeTest(unittest.TestCase):
    def test_off_never_pauses(self):
        g = fixes.CameraModeGate(False, True); g.update({'mode': 'look_down', 'source': 'x', 'stamp': 0})
        self.assertEqual(g.pause(40., 0.), (False, None))

    def test_modes(self):
        g = fixes.CameraModeGate(True, False)
        self.assertEqual(g.pause(1., 0.), (False, None))                       # no message: angle check only
        g.update(fixes.parse_mode('{"mode": "approach", "source": "mission"}'))
        self.assertTrue(g.pause(10., 1.)[0])                                    # 10 deg < 12 deg would not pause
        g.update(fixes.parse_mode('{"mode": "drive"}'))
        self.assertFalse(g.pause(1., 2.)[0])
        self.assertFalse(g.pause(8., 3.)[0]); self.assertIn('drive', g.warning)  # missed flag warning
        self.assertTrue(fixes.CameraModeGate(True, True).pause(1., 0.)[0])      # unknown_means_pause

    def test_stuck_mode_released(self):
        g = fixes.CameraModeGate(True, False); g.update({'mode': 'look_down', 'source': 's', 'stamp': 0})
        self.assertTrue(g.pause(1., 0.)[0]); self.assertTrue(g.pause(1., 29.)[0])
        self.assertFalse(g.pause(1., 31.)[0]); self.assertIsNotNone(g.warning)
        self.assertTrue(g.pause(20., 32.)[0])                                    # camera really lowered again

    def test_parse(self):
        self.assertIsNone(fixes.parse_mode('nope')); self.assertIsNone(fixes.parse_mode('{"mode": ""}'))


if __name__ == '__main__':
    unittest.main(verbosity=1)
