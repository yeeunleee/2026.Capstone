"""Short base motions for the brain: Nav2 Spin / DriveOnHeading behaviours (same action servers the control center
uses for its fine approach). Velocity output still passes the nav2_baseline drive gate, so obstacle stops and the
operator stop lock keep working. Callers must run motion_blockers() first; this module only executes.
"""
import math, threading, time

STATUS = {1: "accepted", 2: "executing", 3: "canceling", 4: "succeeded", 5: "canceled", 6: "aborted"}


class Motion:
    def __init__(self):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from nav2_msgs.action import Spin, DriveOnHeading
        self.Spin, self.Drive = Spin, DriveOnHeading
        if not rclpy.ok(): rclpy.init(args=None)
        self.node = rclpy.create_node("brain_motion")
        self.spin = ActionClient(self.node, Spin, "/nav2_baseline/spin")
        self.drive = ActionClient(self.node, DriveOnHeading, "/nav2_baseline/drive_on_heading")
        ex = SingleThreadedExecutor(); ex.add_node(self.node)
        threading.Thread(target=ex.spin, daemon=True).start()

    def run(self, kind, value, cancelled, speed=0.1):
        """Blocking. kind 'spin' (value rad, relative) or 'drive' (value m forward). Returns a short result string."""
        client = self.spin if kind == "spin" else self.drive
        if not client.wait_for_server(timeout_sec=2.0): raise RuntimeError(f"{kind} 동작 서버(Nav2)가 응답하지 않습니다.")
        if kind == "spin":
            g = self.Spin.Goal(); g.target_yaw = float(value); g.time_allowance.sec = 20
        else:
            g = self.Drive.Goal(); g.target.x = float(value); g.speed = float(speed); g.time_allowance.sec = 30
        f = client.send_goal_async(g); t0 = time.time()
        while not f.done():
            if time.time() - t0 > 5: raise RuntimeError("동작 요청에 응답이 없습니다.")
            time.sleep(0.05)
        h = f.result()
        if not h.accepted: raise RuntimeError("Nav2가 동작 요청을 거절했습니다.")
        r = h.get_result_async()
        while not r.done():
            if cancelled.is_set():
                h.cancel_goal_async(); time.sleep(0.5); return "canceled"
            time.sleep(0.1)
        res = r.result(); status = STATUS.get(res.status, str(res.status))
        code = getattr(res.result, "error_code", 0); msg = getattr(res.result, "error_msg", "")
        if res.status != 4: raise RuntimeError(f"동작 {status}" + (f" (code {code} {msg})" if code or msg else ""))
        return "succeeded"


class SimMotion:
    """Same interface as Motion, for brain/sim/virtual_robot.py (spin/drive over its HTTP API)."""
    def __init__(self, cc): self.cc = cc

    def run(self, kind, value, cancelled, speed=0.1):
        self.cc.post("/sim/behavior", {"kind": kind, "value": float(value)})
        while True:
            if cancelled.is_set():
                self.cc.post("/sim/behavior_cancel", {}); return "canceled"
            b = self.cc.get("/api/nav2/state").get("behavior") or {}
            st = b.get("state")
            if st == "succeeded": return "succeeded"
            if st in ("aborted", "canceled", "failed"): raise RuntimeError(f"동작 {st}" + (f" ({b.get('error')})" if b.get("error") else ""))
            time.sleep(0.1)


LOSS_PHRASES = ("localization not confirmed", "위치 확인 안 됨", "위치가 확인되지 않아", "현재 위치 확인 대기", "위치를 확인할 수 없어")


def is_localization_loss(text):
    t = str(text or "").lower()
    return any(k in t for k in LOSS_PHRASES)


def nav_lost(nav):
    """The saved-map position is what blocks driving (control center reason or drive_gate reason)."""
    if nav.get("ready") and nav.get("drive_ready"): return False
    return is_localization_loss(nav.get("reason")) or is_localization_loss((nav.get("drive") or {}).get("reason"))


def explain_stop(reason):
    """drive_gate stop reasons in plain Korean (keeps the original for the record)."""
    r = str(reason or ""); known = {
        "saved-map localization not confirmed": "저장 지도에서 위치를 확인할 수 없어 정지",
        "localization status stale": "위치 인식기 상태가 끊겨 정지",
        "chassis fault or CAN control lost": "차체 오류 또는 CAN 제어권 상실로 정지",
        "CAN feedback stale": "차체 CAN 응답이 끊겨 정지",
        "map transform stale": "지도 좌표 변환이 끊겨 정지", "map transform unavailable": "지도 좌표 변환이 없어 정지",
        "stop requested": "정지 요청", "operator stop latched": "운영자 정지 잠금"}
    for k, v in known.items():
        if r.startswith(k): return f"{v} ({r})"
    return r


def recovery_move_ok(nav):
    """drive_gate lets a standalone Spin/DriveOnHeading run without saved-map localization (recovery moves: base speed,
    a distance/time budget per loss that a map match resets). True when the gate says one may start now."""
    d = nav.get("drive") or {}
    return bool(nav.get("physical_drive_enabled", True) and d.get("recovery_move_ready"))


def motion_blockers(cc, recovery=False, allow_lost=False, override=False):
    """Same preconditions as the control center's own behaviours/missions. Returns a list of reasons (empty = ok).
    recovery=True (turn / move_forward): the saved-map position may be missing if the gate allows recovery moves.
    allow_lost=True (go_to_place / patrol): a lost position is not a blocker - the task relocalizes before driving.
    override=True (brain gate override, 2026-12-08): only the SAFETY blockers below are kept (setup-only mode, stop
    lock, manual control, another mission / drive / behaviour running, Scout CAN off); the readiness / saved-map
    localization check at the end is skipped. The drive gate keeps its own CAN, sensor, arm and timeout checks."""
    st, op, nav = cc.get("/api/state"), cc.get("/api/operator/state"), cc.get("/api/nav2/state")
    out = []
    if st.get("setup_only"): out.append("대시보드가 설정 전용 모드라 이동 명령이 꺼져 있습니다.")
    if op.get("stopped"): out.append("전체 정지 잠금이 걸려 있습니다. 운영 화면에서 해제해야 합니다.")
    if op.get("manual_owned") or op.get("manual_other") or op.get("manual_active"): out.append("수동 조종 중입니다.")
    if (op.get("mission") or {}).get("active"): out.append("다른 미션이 진행 중입니다.")
    if not ((op.get("connections") or {}).get("selected") or {}).get("scout"): out.append("Scout CAN 연결이 꺼져 있습니다.")
    if (nav.get("execution") or {}).get("state") in ("requesting", "running", "canceling"): out.append("다른 주행이 진행 중입니다.")
    if (nav.get("behavior") or {}).get("state") in ("requesting", "running"): out.append("다른 회전/직진 동작이 진행 중입니다.")
    if override: return out
    # odom_drive_ready (control center): the drive gate would move the base without a confirmed saved-map position
    # (dead reckoning / recovery move). Before 2026-12-08 that case was refused when the localizer's progress message
    # ("... 검증 중") replaced the loss wording, so even turning to relocalize was blocked.
    odom_ok = (recovery or allow_lost) and nav.get("odom_drive_ready")
    if not (nav.get("ready") and nav.get("drive_ready")) and not odom_ok and not (recovery and recovery_move_ok(nav)) and not (allow_lost and nav_lost(nav)):
        if recovery and nav_lost(nav):
            d = nav.get("drive") or {}; lim = d.get("recovery_limits") or {}
            out.append("저장 지도에서 위치를 잃었고, 위치 없이 하는 기본 동작도 지금은 주행 게이트가 막고 있습니다 "
                       "(설정으로 꺼져 있거나 복구 한도를 정해 둔 경우, 또는 다른 주행이 남아 있음). 사람이 운영 화면에서 확인해 주세요.")
        else: out.append(explain(nav.get("reason")) or "주행 준비가 되지 않았습니다.")
    return out


LOCALIZATION_GATE_REASONS = ("saved-map localization not confirmed", "localization status stale", "map transform stale", "map transform unavailable")


def gate_details(cc):
    """Everything that can stop or refuse base motion, for the brain to judge (gate_status tool). `safety` lists what
    override_gates never bypasses; `overridable` what it does."""
    st, op, nav = cc.get("/api/state"), cc.get("/api/operator/state"), cc.get("/api/nav2/state")
    d = nav.get("drive") or {}; loc = nav.get("localization") or {}; m = op.get("mission") or {}
    last = nav.get("last_execution") or {}; ctx = d.get("stop_context") or {}
    safety = motion_blockers(cc, override=True)
    overridable = []
    if not (nav.get("ready") and nav.get("drive_ready")):
        overridable.append(dict(gate="control_center_readiness", reason=nav.get("reason"), ready=nav.get("ready"),
                                drive_ready=nav.get("drive_ready"), odom_drive_ready=nav.get("odom_drive_ready")))
    if d.get("reason") in LOCALIZATION_GATE_REASONS or d.get("overridden_reason"):
        overridable.append(dict(gate="drive_gate_localization", reason=d.get("reason") or d.get("overridden_reason")))
    if d.get("reason") and d.get("reason") not in LOCALIZATION_GATE_REASONS:
        safety = safety + [f"주행 게이트: {explain_stop(d.get('reason'))}"]
    return dict(
        can_move_now=not safety and not overridable, safety=safety, overridable=overridable,
        control_center=dict(ready=nav.get("ready"), drive_ready=nav.get("drive_ready"), odom_drive_ready=nav.get("odom_drive_ready"),
                            reason=nav.get("reason"), localized=nav.get("localized"), setup_only=st.get("setup_only"),
                            stop_lock=op.get("stopped"), manual=bool(op.get("manual_active") or op.get("manual_owned") or op.get("manual_other"))),
        drive_gate=dict(reason=d.get("reason"), latch=d.get("latch"), phase=d.get("phase"), input_wait=d.get("input_wait"),
                        dead_reckoning=d.get("dead_reckoning"), last_map_match_age_s=d.get("last_map_match_age_s"),
                        unmatched_motion_s=d.get("unmatched_motion_s"), recovery_move_ready=d.get("recovery_move_ready"),
                        gate_override=d.get("gate_override"), overridden_reason=d.get("overridden_reason"),
                        last_stop=dict(reason=ctx.get("reason"), phase=ctx.get("phase"), stamp=ctx.get("stamp")) if ctx else None),
        localizer=dict(state=loc.get("state"), message=loc.get("message"), verified=loc.get("verified"),
                       last_verified_stamp=loc.get("last_verified_stamp")),
        mission=dict(active=m.get("active"), phase=m.get("phase"), message=m.get("message"), camera=m.get("camera")),
        last_drive=dict(state=last.get("state"), error=last.get("error"), error_code=last.get("error_code"),
                        error_source=last.get("error_source"), root_cause=last.get("root_cause")) if last else None)


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


def explain(reason):
    """Plain-language version of known navigation readiness reasons (keeps unknown ones as they are)."""
    r = str(reason or "")
    if is_localization_loss(r):
        return ("저장 지도에서 위치를 잃었습니다 (지도와 오래 일치하지 않음). 목적지 이동은 안 되지만, turn·move_forward·step_to·face 같은 "
                "기본 동작은 위치 없이도 할 수 있습니다. 돌면서 지도 장면을 보여 주면 다시 찾을 수 있고, 안 되면 사람이 운영 화면에서 도와주세요.")
    return r
