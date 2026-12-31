"""Arm preview for the brain - nothing here moves the arm.

Quick geometric preview (always available, CPU only): forward kinematics of the assembly model, joint limits,
clearance to the floor and the Scout body box, TCP and camera placement, and a small damped-least-squares IK for
"put the hand at (forward, left, height)". It is approximate: no mesh collision, no basket, no trajectory.
The precise check is the existing offline planner (cuRobo IK + collision, arm_default/*_preview.py) behind the
control center's /api/assembly-preview, which needs live arm feedback (plan_check below).
"""
import math, sys, time
from pathlib import Path
import numpy as np
import observe as obs

sys.path.append(str(Path(__file__).resolve().parents[1] / 'control_center'))
from default_profiles import park_joints_deg

FLOOR_MARGIN = 0.05      # every link origin, the TCP and the camera at least 5 cm above the floor
BODY_MARGIN = 0.03       # and 3 cm outside the Scout body box (links after link2)


def named_poses(reference_deg):
    ref = list(reference_deg)
    return {"default": ref, "drive": ref, "look_down": park_joints_deg()}


def geometry(assembly, placement):
    front = placement.get("front_bumper_x_in_piper_frame_m", 0.255); floor = placement.get("floor_z_in_piper_frame_m", -0.24)
    width = placement.get("measured_outer_width_m", 0.56)
    return dict(front=front, floor=floor, body=dict(x=(front - 0.56, front), y=(-width / 2, width / 2), z=(floor, 0.0)))


def points(assembly, q_deg):
    T = obs.forward_kinematics(assembly, q_deg)
    names = ["link2", "link3", "link4", "link5", "link6", "flange_link", "grasp_tcp"]
    pts = {n: T[n][:3, 3] for n in names if n in T}
    if "flange_link" in T and assembly.get("T_flange_color_optical"):
        C = T["flange_link"] @ np.array(assembly["T_flange_color_optical"]); pts["camera"] = C[:3, 3]
    return T, pts


def check(assembly, placement, q_deg, limits_deg):
    """Approximate safety check of one arm configuration. Returns a dict with ok, problems and key numbers."""
    g = geometry(assembly, placement); problems = []
    for i, (v, (lo, hi)) in enumerate(zip(q_deg, limits_deg)):
        if not lo - 0.5 <= v <= hi + 0.5: problems.append(f"joint{i + 1} {v:.1f}° 한계 밖 ({lo:.0f}~{hi:.0f}°)")
    T, pts = points(assembly, q_deg)
    floor_cl = {n: float(p[2] - g["floor"]) for n, p in pts.items()}
    low = min(floor_cl, key=floor_cl.get)
    if floor_cl[low] < FLOOR_MARGIN: problems.append(f"{low}이(가) 바닥에 너무 가까움 ({floor_cl[low]:.2f} m)")
    b = g["body"]; inside = []
    for n, p in pts.items():
        if n == "link2": continue
        dx = max(b["x"][0] - p[0], 0, p[0] - b["x"][1]); dy = max(b["y"][0] - p[1], 0, p[1] - b["y"][1]); dz = max(b["z"][0] - p[2], 0, p[2] - b["z"][1])
        if math.sqrt(dx * dx + dy * dy + dz * dz) < BODY_MARGIN: inside.append(n)
    if inside: problems.append("차체 상자와 겹침: " + ", ".join(inside))
    tcp = pts.get("grasp_tcp", pts.get("flange_link"))
    return dict(ok=not problems, problems=problems,
                tcp=dict(forward_m=round(float(tcp[0]), 3), left_m=round(float(tcp[1]), 3), height_above_floor_m=round(float(tcp[2] - g["floor"]), 3),
                         ahead_of_front_bumper_m=round(float(tcp[0] - g["front"]), 3)),
                min_floor_clearance=dict(part=low, m=round(floor_cl[low], 3)), joints_deg=[round(float(v), 2) for v in q_deg])


def ik(assembly, placement, target, q0_deg, limits_deg, iters=300):
    """Position-only damped least squares for grasp_tcp. target = (forward, left, height above floor) in metres.
    Returns (q_deg, residual_m)."""
    g = geometry(assembly, placement); goal = np.array([target[0], target[1], target[2] + g["floor"]])
    lo = np.array([l for l, _ in limits_deg]); hi = np.array([h for _, h in limits_deg])
    q = np.clip(np.array(q0_deg, float), lo, hi)
    tcp = lambda q: obs.forward_kinematics(assembly, list(q))["grasp_tcp"][:3, 3]
    for _ in range(iters):
        p = tcp(q); e = goal - p
        if np.linalg.norm(e) < 0.002: break
        J = np.zeros((3, 6))
        for j in range(6):
            dq = np.zeros(6); dq[j] = 0.5; J[:, j] = (tcp(q + dq) - p) / math.radians(0.5)   # metres per radian
        step = np.degrees(J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e))
        q = np.clip(q + np.clip(step, -5, 5), lo, hi)
    return [float(v) for v in q], float(np.linalg.norm(goal - tcp(q)))


def plan_check(cc, target_xyz_base, timeout=180):
    """Precise offline plan via the control center (cuRobo IK + collision). Needs live arm feedback; no motion."""
    job = cc.post("/api/assembly-preview", {"target_tcp_m": [float(v) for v in target_xyz_base]})
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = cc.get("/api/assembly-preview")
        if j.get("id") == job.get("id") and j.get("state") in ("completed", "failed", "stale"): break
        time.sleep(1.0)
    else:
        raise RuntimeError("정밀 경로 계산 시간 초과")
    if j.get("state") != "completed": raise RuntimeError(j.get("message") or f"정밀 경로 계산 {j.get('state')}")
    r = j.get("result") or {}
    return dict(status=r.get("status"), self_collision_checked=r.get("self_collision_checked"),
                first_violation_sample=r.get("first_violation_sample"), duration_s=r.get("duration_s"),
                goal_deg=r.get("goal_deg"), tcp_base_m=r.get("tcp_base_m"), limitations=r.get("limitations"),
                positions_deg=r.get("positions_deg"), motion_commands_sent=r.get("motion_commands_sent"))
