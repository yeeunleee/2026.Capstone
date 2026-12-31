"""Gesture library for the brain: named arm motions as joint keyframes relative to the saved default pose.

Every gesture starts and ends at the default (drive) pose, stays within joint limits, 5 cm above the floor and
3 cm outside the Scout body box at every interpolated sample, and keeps joint speed <= MAX_SPEED_DEG_S.
validate() checks all of that offline; nothing here moves the arm. Execution is a separate, later step.

Keyframe format: (time_s, {joint_index: angle_deg}). Angles are ABSOLUTE for the listed joints, except the key
"yaw" which is an offset from the default base yaw (joint1 is -3.9 deg in the saved default, not 0); unlisted joints
keep the default value. Times are seconds from the start; the last keyframe returns to default.
"""
import math
import numpy as np
import arm_preview as arm_mod
import observe as obs

MAX_SPEED_DEG_S = 45.0
MAX_DURATION_S = 8.5
SAMPLE_S = 0.05
# cosine easing peaks at pi/2 x the average segment speed, so segment times below keep peaks under 45 deg/s

# raised: arm upright, hand ~1 m above the floor, wrist pitched so the camera still looks ahead at the person
RAISED = {1: 45.0, 2: -100.0, 4: 35.0}


def _wave():
    k = [(0.0, {}), (2.6, RAISED)]
    t = 2.6
    for side, dt in ((12, 0.5), (-12, 0.9), (12, 0.9), (0, 0.5)):   # base yaw swing = hand waving left/right
        t += dt; k.append((t, {**RAISED, "yaw": side}))
    k.append((t + 2.6, {}))
    return k


def _nod():                                             # wrist pitch: camera nods down twice
    return [(0.0, {}), (0.85, {4: 60.0}), (1.7, {4: 37.0}), (2.55, {4: 60.0}), (3.4, {})]


def _shake():                                           # base yaw small left/right: "no"
    return [(0.0, {}), (0.6, {"yaw": 15.0}), (1.7, {"yaw": -15.0}), (2.8, {"yaw": 15.0}), (3.4, {})]


def _point(direction_deg):
    """Arm out toward direction_deg (0 = straight ahead, + = left), hand ~0.45 m out at ~0.55 m height."""
    out = {0: direction_deg, 1: 70.0, 2: -80.0, 4: 10.0}          # joint1 absolute: 0 = robot front
    return [(0.0, {}), (2.4, out), (3.9, out), (6.3, {})]


GESTURES = {
    "wave": dict(description="손 흔들기: 팔을 들어 좌우로 두 번 흔들고 돌아옴 (인사, 작별)", build=_wave),
    "nod": dict(description="끄덕이기: 카메라(손목)를 두 번 아래로 숙임 (알겠다, 동의)", build=_nod),
    "shake": dict(description="고개 젓기: 팔 전체를 좌우로 작게 흔듦 (아니다, 모르겠다)", build=_shake),
    "point": dict(description="가리키기: direction_deg 방향(0=정면, +=왼쪽, -60~60)으로 팔을 뻗었다가 돌아옴", build=_point, arg="direction_deg"),
}


def keyframes(name, default_deg, direction_deg=0.0):
    if name not in GESTURES: raise ValueError(f"unknown gesture {name}")
    g = GESTURES[name]
    if g.get("arg"):
        if not -60 <= direction_deg <= 60: raise ValueError("direction_deg must be -60..60")
        raw = g["build"](direction_deg)
    else:
        raw = g["build"]()
    out = []
    for t, js in raw:
        q = list(default_deg)
        for i, v in js.items():
            if i == "yaw": q[0] = default_deg[0] + float(v)
            else: q[i] = float(v)
        out.append((float(t), q))
    return out


def sample(kfs, dt=SAMPLE_S):
    """Smooth (cosine-eased) interpolation between keyframes; returns times and joint samples."""
    ts, qs = [], []
    for (t0, q0), (t1, q1) in zip(kfs[:-1], kfs[1:]):
        n = max(1, int(round((t1 - t0) / dt)))
        for k in range(n):
            s = k / n; e = 0.5 - 0.5 * math.cos(math.pi * s)
            ts.append(t0 + s * (t1 - t0)); qs.append([a + e * (b - a) for a, b in zip(q0, q1)])
    ts.append(kfs[-1][0]); qs.append(list(kfs[-1][1]))
    return np.array(ts), np.array(qs)


def validate(assembly, placement, limits, default_deg, name, direction_deg=0.0):
    kfs = keyframes(name, default_deg, direction_deg)
    ts, qs = sample(kfs)
    problems, worst = [], None
    if not np.allclose(kfs[0][1], default_deg) or not np.allclose(kfs[-1][1], default_deg): problems.append("기본 자세에서 시작·끝나지 않음")
    if ts[-1] > MAX_DURATION_S: problems.append(f"너무 김 ({ts[-1]:.1f} s > {MAX_DURATION_S} s)")
    speed = np.abs(np.diff(qs, axis=0)) / np.maximum(np.diff(ts)[:, None], 1e-6)
    vmax = float(speed.max())
    if vmax > MAX_SPEED_DEG_S: problems.append(f"관절 속도 {vmax:.0f}°/s > {MAX_SPEED_DEG_S:.0f}°/s")
    min_floor = (None, 9.0); tcp_top = -9.0
    for t, q in zip(ts, qs):
        c = arm_mod.check(assembly, placement, list(q), limits)
        if c["min_floor_clearance"]["m"] < min_floor[1]: min_floor = (c["min_floor_clearance"]["part"], c["min_floor_clearance"]["m"])
        tcp_top = max(tcp_top, c["tcp"]["height_above_floor_m"])
        if not c["ok"] and worst is None: worst = dict(t=round(float(t), 2), problems=c["problems"])
    if worst: problems.append(f"t={worst['t']}s: " + "; ".join(worst["problems"]))
    return dict(gesture=name, ok=not problems, problems=problems, duration_s=round(float(ts[-1]), 2), samples=len(ts),
                max_joint_speed_deg_s=round(vmax, 1), min_floor_clearance=dict(part=min_floor[0], m=round(min_floor[1], 3)),
                max_hand_height_m=round(tcp_top, 3), keyframes=[dict(t=t, joints_deg=[round(v, 1) for v in q]) for t, q in kfs])


def filmstrip(assembly, placement, default_deg, name, direction_deg=0.0, cols=3):
    """Key poses as a grid of side/top drawings (start pose in grey under each)."""
    from PIL import Image as PImage
    import io
    kfs = keyframes(name, default_deg, direction_deg)
    tiles = []
    for t, q in kfs:
        png, _ = obs.render_robot(assembly, placement, q, ghost=default_deg, title=f"{name} t={t:.1f}s")
        tiles.append(PImage.open(io.BytesIO(png)).resize((420, 210)))
    rows = math.ceil(len(tiles) / cols); sheet = PImage.new("RGB", (420 * cols, 210 * rows), (255, 255, 255))
    for i, im in enumerate(tiles): sheet.paste(im, ((i % cols) * 420, (i // cols) * 210))
    b = io.BytesIO(); sheet.save(b, "PNG", optimize=True); return b.getvalue()
