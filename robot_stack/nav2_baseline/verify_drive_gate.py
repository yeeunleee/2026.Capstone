"""Command-boundary regression checks. No ROS graph, sockets or hardware created.

The gate is built without Node.__init__ (no CAN socket, no lock file); bare() mirrors the non-ROS state that
DriveGate.__init__ and OperatorGate.init_operator set, and stubs only the outputs (send, ready topic, clocks).
"""
import json,time
from types import SimpleNamespace as S
from geometry_msgs.msg import Twist
from drive_gate import DriveGate,checked_velocity
from input_wait import InputWait

results={}
def msg(v=0.,w=0.):
    m=Twist();m.linear.x=v;m.angular.z=w;return m
def blocked(m,mult=1.):
    try:checked_velocity(m,mult);return False
    except ValueError:return True
for name,m in [('reverse',msg(-.01)),('overspeed',msg(.11)),('fast_yaw',msg(0.,.21)),('nan',msg(float('nan')))]:
    results[name+'_blocked']=blocked(m)
m=msg();m.linear.y=.1;results['lateral_blocked']=blocked(m)
results['bounded_forward_allowed']=checked_velocity(msg(.1,.2))==(.1,.2)
results['speed_multiplier_scales_limits']=checked_velocity(msg(.2,.4),2)==(.2,.4) and blocked(msg(.21),2)
results['invalid_multiplier_blocked']=blocked(msg(.05),2.5)

sent=[];ready=[]
def bare():
    g=object.__new__(DriveGate);now=time.monotonic();wall=time.time()
    # DriveGate.__init__ state
    g.standalone_manual=False;g.localization_backend='rtabmap';g.localization_session=''
    g.localizer_seen=0.;g.verified_stamp=0.;g.localizer_raw={};g.localizer_raw_seen=0.;g.fine={};g.fine_exempt=False
    g.interface='test';g.can={'vehicle_state':0,'control_mode':1,'error_code':0};g.can_seen=wall;g.motion_seen=wall;g.running=True
    g.seen={k:now for k in ('odom','cloud','guard','hybrid')};g.guard={'allowed':True,'camera_age_s':.01};g.hybrid={'wheel_valid':True}
    g.match_seen=now;g.unmatched_motion_s=0.
    g.recovering=False;g.recovery_distance_m=0.;g.recovery_motion_s=0.
    g.behavior_goal=None;g.behaviors={};g.odom_twist=(0.,0.)
    g.goal=None;g.goal_start=0.;g.nav_goal_stamp=0.;g.follow_path_goal=None;g.follow_path_start=0.;g.planning_since=0.;g.latch_phase=None
    g.command=(0.,0.);g.command_seen=0.;g.command_received=False
    g.input_wait=InputWait();g.follow_after_stamp=0.
    g.latch=None;g.last_sent=(0.,0.);g.driver_connected=True
    # OperatorGate.init_operator state
    g.manual=False;g.manual_pause_since=None;g.manual_pause_reason='';g.operator_stopped=False
    g.manual_seen=0.;g.manual_safe_seen=0.;g.manual_velocity=(0.,0.);g.manual_stamp=0;g.arm_busy={};g.manual_topology=False
    # outputs / clocks
    def send(v):sent.append(v);g.last_sent=v
    g.send=send;g.input_ready_pub=S(publish=lambda m:ready.append(m.data))
    g.cancel_client=S(service_is_ready=lambda:False);g.behavior_cancel=[]
    g.get_clock=lambda:S(now=lambda:S(nanoseconds=time.time_ns()))
    def tf(*a):
        ns=time.time_ns();return S(header=S(stamp=S(sec=ns//10**9,nanosec=ns%10**9)))
    g.buffer=S(lookup_transform=tf)
    g.health=lambda manual=False:None
    return g
def tracking(g):
    """Active NavigateToPose goal with a FollowPath goal and a fresh command."""
    now=time.monotonic();g.goal='nav';g.goal_start=now;g.planning_since=now
    g.follow_path_goal='path';g.follow_path_start=now;g.command=(.1,0.);g.command_seen=now;g.command_received=True
    return g

# --- idle, forwarding, Nav2 command timeout, no automatic resume
g=bare();g.tick();results['idle_stops']=sent[-1]==(0.,0.)
results['idle_reports_inputs_ready']=ready[-1] is True
g.goal='nav';g.planning_since=time.monotonic();g.command=(.1,0.);g.command_seen=time.monotonic();g.command_received=True
g.tick();results['no_output_while_planning']=sent[-1]==(0.,0.) and not g.latch
g=tracking(bare());g.tick();results['fresh_active_forwards']=sent[-1]==(.1,0.)
g.command_seen-=.3;g.tick();results['timeout_stops_and_latches']=sent[-1]==(0.,0.) and g.latch=='Nav2 command timeout'
g.command_seen=time.monotonic();g.command=(.1,0.);g.tick();results['no_automatic_resume']=sent[-1]==(0.,0.) and ready[-1] is False
g=tracking(bare());g.planning_since=time.monotonic()-21;g.follow_path_goal=None;g.tick()
results['planning_timeout_latches']=g.latch=='planning timeout' and sent[-1]==(0.,0.)
g=tracking(bare());g.command_received=False;g.follow_path_start=time.monotonic()-1.1;g.tick()
results['first_command_timeout_latches']=g.latch=='first controller command timeout'

# --- bounded input wait (transient reasons): zero output, Nav2 paused via ready=False, resume after 0.2 s stable, latch after 2 s
g=tracking(bare());g.health=lambda manual=False:'odom stale';g.tick()
results['transient_input_waits_with_zero']=sent[-1]==(0.,0.) and not g.latch and g.input_wait.active and ready[-1] is False
results['transient_input_pauses_path']=g.follow_path_goal is None
g.health=lambda manual=False:None;g.tick();g.input_wait.recovered_since-=.25;g.tick()
results['transient_input_recovers']=not g.input_wait.active and not g.latch and ready[-1] is True
g.follow_path_goal='path2';g.follow_path_start=time.monotonic();g.command=(.1,0.);g.command_seen=time.monotonic();g.command_received=True
g.tick();results['forwards_again_on_new_path']=sent[-1]==(.1,0.)
g=tracking(bare());g.health=lambda manual=False:'cloud stale';g.tick();g.input_wait.started-=2.1;g.tick()
results['input_wait_timeout_latches']=g.latch=='input wait timeout: cloud stale' and sent[-1]==(0.,0.)
g=tracking(bare());g.health=lambda manual=False:'arm feedback unavailable';g.tick()
results['arm_feedback_loss_waits']=g.input_wait.active and sent[-1]==(0.,0.) and not g.latch

# --- hard faults latch at once
g=tracking(bare());g.health=lambda manual=False:'CAN feedback stale';g.tick()
results['can_loss_stops']=sent[-1]==(0.,0.) and g.latch=='CAN feedback stale'
g=tracking(bare());g.health=lambda manual=False:'chassis fault or CAN control lost';g.tick()
results['chassis_fault_stops']=sent[-1]==(0.,0.) and g.latch=='chassis fault or CAN control lost'
g=tracking(bare());g.stop(None,S());results['explicit_stop_zero']=sent[-1]==(0.,0.) and g.latch=='stop requested'

# --- operator gate
g=tracking(bare());g.operator_stopped=True;g.tick()
results['operator_stop_latches']=g.latch=='operator stop latched' and sent[-1]==(0.,0.) and ready[-1] is False
g=tracking(bare());g.arm_busy={'/skills/grasp':True};g.tick()
results['arm_action_blocks_navigation']=g.latch=='arm action active' and sent[-1]==(0.,0.)

# --- Spin / DriveOnHeading behaviors (object mission) pass the same checks
g=bare();g.behavior_goal='spin';g.command=(0.,.2);g.command_seen=time.monotonic();g.command_received=True;g.tick()
results['behavior_forwards']=sent[-1]==(0.,.2)
g.health=lambda manual=False:'odom stale';g.tick()
results['behavior_any_fault_latches']=g.latch=='odom stale' and sent[-1]==(0.,0.)
g=bare();g.behavior_goal='drive_on_heading';g.command=(.05,0.);g.command_seen=time.monotonic()-1.1;g.command_received=True;g.tick()
results['behavior_command_timeout']=g.latch=='behavior command timeout'

# --- recovery moves: standalone Spin/DriveOnHeading without saved-map localization (base speed, budget per loss)
LOST='saved-map localization not confirmed'
def lost_behavior(kind='spin',cmd=(0.,.2),state='visual_corrected',reason=LOST):
    g=bare();g.health=lambda manual=False:reason;g.hybrid['state']=state
    g.behavior_goal=kind;g.command=cmd;g.command_seen=time.monotonic();g.command_received=True;return g
g=lost_behavior();g.tick()
results['recovery_spin_without_localization']=sent[-1]==(0.,.2) and not g.latch and g.recovering and ready[-1] is True
g=lost_behavior('drive_on_heading',(.2,0.));g.tick()
results['recovery_drive_capped_at_base_speed']=sent[-1]==(.1,0.) and not g.latch
g=lost_behavior(state='wheel_only');g.tick()
results['recovery_on_wheel_only']=sent[-1]==(0.,.2) and not g.latch
g=lost_behavior(state='unavailable');g.tick()
results['native_moves_without_visual_odometry']=sent[-1]==(0.,.2) and not g.latch
g=lost_behavior(reason='localization status stale');g.tick()
results['native_moves_with_localizer_down']=sent[-1]==(0.,.2) and not g.latch
g=lost_behavior(reason='map transform unavailable');g.tick()
results['native_moves_without_map_tf']=sent[-1]==(0.,.2) and not g.latch
g=lost_behavior(reason='cloud stale');g.tick()
results['native_moves_still_stop_for_sensor_faults']=sent[-1]==(0.,0.) and g.latch=='cloud stale'
g=lost_behavior(reason='chassis fault or CAN control lost');g.tick()
results['native_moves_still_stop_for_chassis_faults']=sent[-1]==(0.,0.) and g.latch=='chassis fault or CAN control lost'
g=lost_behavior();g.recovery_distance_m=50.;g.recovery_motion_s=900.;g.tick()
results['native_moves_no_budget_by_default']=sent[-1]==(0.,.2) and not g.latch
g=lost_behavior();g.recovery_max_distance_m=3.;g.recovery_distance_m=3.;g.tick()
results['optional_distance_budget']=sent[-1]==(0.,0.) and g.latch==LOST
g=lost_behavior();g.recovery_max_motion_s=90.;g.recovery_motion_s=90.;g.tick()
results['optional_time_budget']=sent[-1]==(0.,0.) and g.latch==LOST
g=lost_behavior();g.behaviors_without_localization=False;g.tick()
results['old_lock_can_be_restored']=sent[-1]==(0.,0.) and g.latch==LOST
g=tracking(bare());g.health=lambda manual=False:LOST;g.hybrid['state']='visual_corrected';g.behavior_goal='spin';g.tick()
results['recovery_never_for_navigation_goals']=sent[-1]==(0.,0.) and not g.recovering
g=lost_behavior();g.recovering=True;g.motion_seen=t=time.time();g.count_motion(100,0,t+.2)
results['recovery_budget_counts_motion']=abs(g.recovery_distance_m-.02)<1e-5 and abs(g.recovery_motion_s-.2)<1e-5
g.recovering=False;g.count_motion(100,0,t+.4)
results['recovery_budget_only_while_recovering']=abs(g.recovery_distance_m-.02)<1e-5 and abs(g.unmatched_motion_s-.4)<1e-5
g.recovery_distance_m=3.;g.on_info(S(loop_closure_id=5,proximity_detection_id=0))
results['map_match_resets_recovery_budget']=g.recovery_distance_m==0. and g.recovery_motion_s==0. and g.unmatched_motion_s==0.
results['recovery_ready_reported']=DriveGate.recovery_ok(lost_behavior(),LOST) is True and DriveGate.recovery_ok(lost_behavior(),None) is False

# --- CricaVPR searching (tracking -> searching past the 30 s window, 2026-11-22 real run): the localizer is alive,
# so the earlier match is kept for dead reckoning; garbage / other-session status still clears it
CR='cricavpr_efficientloftr_opt_fp16'
def status(**kw):
    d=dict(backend=CR,session='s1',shadow=False,input_healthy=True,verified=False,pose_verified=False,state='searching',
           stamp=time.time(),last_verified_stamp=time.time()-40.);d.update(kw);return S(data=json.dumps(d))
def crica():
    g=bare();del g.health;g.localization_backend=CR;g.localization_session='s1';g.localizer_seen=time.monotonic()-5.
    g.verified_stamp=time.time()-40.;g.match_seen=time.monotonic()-40.;g.unmatched_motion_s=40.;g.hybrid['state']='visual_corrected';return g
g=crica();keep=g.match_seen;g.on_localizer(status())
results['crica_searching_keeps_earlier_match']=g.match_seen==keep and time.monotonic()-g.localizer_seen<.5
results['crica_dead_reckoning_while_searching']=DriveGate.health(g) is None and g.dead_reckoning and DriveGate.localization_confirmed(g) is False
g=crica();g.on_localizer(status(session='other'))
results['crica_other_session_clears_match']=g.match_seen==0.
g=crica();g.on_localizer(status(input_healthy=False))
results['crica_unhealthy_inputs_clear_match']=g.match_seen==0.
g=crica();g.on_localizer(status(stamp=time.time()-3.))
results['crica_stale_status_clears_match']=g.match_seen==0.
g=crica();g.match_seen=0.;g.verified_stamp=0.;g.on_localizer(status(last_verified_stamp=0.))
results['crica_never_matched_allows_recovery_moves']=DriveGate.health(g)==LOST and DriveGate.recovery_ok(g,LOST)
g=bare();del g.health;g.unmatched_motion_s=61.;g.hybrid['state']='wheel_only'
results['wheel_only_dead_reckoning_shorter_backstop']=DriveGate.health(g)==LOST
g.unmatched_motion_s=59.
results['wheel_only_dead_reckoning_within_60s']=DriveGate.health(g) is None and g.dead_reckoning

# --- health(): localization and feedback rules
g=bare();del g.health
results['healthy_inputs_pass']=DriveGate.health(g) is None
g.match_seen=time.monotonic()-1000
results['stationary_localization_retained']=DriveGate.health(g) is None
g.can_seen=time.time()-.4
results['measured_status_period_tolerated']=DriveGate.health(g) is None
g.can_seen=time.time()-.7
results['status_timeout_blocks_output']=DriveGate.health(g)=='CAN feedback stale'
g.can_seen=time.time();g.match_seen=time.monotonic();g.motion_seen=time.time()-.3
results['motion_feedback_timeout_still_strict']=DriveGate.health(g)=='CAN feedback stale'
g.motion_seen=time.time();g.match_seen=time.monotonic()
g.unmatched_motion_s=31.
results['unmatched_motion_bounded']=DriveGate.health(g)=='saved-map localization not confirmed'
# dead reckoning: keep driving on odometry after the 30 s rule, reported; never without an earlier match or odometry
g.hybrid['state']='visual_corrected'
results['dead_reckoning_continues_past_30s']=DriveGate.health(g) is None and g.dead_reckoning
g.hybrid['state']='wheel_only'
results['dead_reckoning_on_wheel_only']=DriveGate.health(g) is None and g.dead_reckoning
g.hybrid['state']='unavailable'
results['dead_reckoning_needs_odometry']=DriveGate.health(g)=='saved-map localization not confirmed' and not g.dead_reckoning
g.hybrid['state']='visual_corrected';g.unmatched_motion_s=300.
results['dead_reckoning_backstop']=DriveGate.health(g)=='saved-map localization not confirmed'
g.unmatched_motion_s=31.;g.dead_reckoning_max_s=0.
results['dead_reckoning_can_be_disabled']=DriveGate.health(g)=='saved-map localization not confirmed'
del g.dead_reckoning_max_s;keep=g.match_seen;g.match_seen=0.
results['dead_reckoning_needs_an_earlier_match']=DriveGate.health(g)=='saved-map localization not confirmed'
g.match_seen=keep;g.localization_backend='cricavpr_efficientloftr_opt_fp16';g.localizer_seen=time.monotonic()
g.unmatched_motion_s=10.;g.verified_stamp=time.time()-40.
results['dead_reckoning_crica_wall_rule']=DriveGate.health(g) is None and g.dead_reckoning and DriveGate.localization_confirmed(g) is False
g.localizer_seen=time.monotonic()-2.
results['crica_status_stale_still_stops']=DriveGate.health(g)=='localization status stale'
g.localization_backend='rtabmap';g.verified_stamp=0.;g.hybrid={'wheel_valid':True}
g.unmatched_motion_s=0.;g.seen['odom']-=1.
results['stale_odometry_blocks_output']=DriveGate.health(g)=='odom stale'
g.seen['odom']=time.monotonic()
results['continuous_odometry_recovery_retains_match']=DriveGate.health(g) is None
g.guard={'allowed':True,'arm_allowed':False}
results['arm_not_allowed_blocks_output']=DriveGate.health(g)=='arm feedback unavailable'
g.guard={'allowed':True};g.driver_connected=False;g.manual_topology=True
results['autonomous_health_uses_live_feedback']=DriveGate.health(g) is None
results['manual_health_requires_driver_connection']=DriveGate.health(g,manual=True)=='driver / manual connection pending'
g.driver_connected=True;g.can={'vehicle_state':0,'control_mode':0,'error_code':0}
results['can_mode_loss_blocks_output']=DriveGate.health(g)=='chassis fault or CAN control lost'
g.can={'vehicle_state':0,'control_mode':1,'error_code':0};g.match_seen=time.monotonic()
g.hybrid['wheel_valid']=False
results['broken_odometry_continuity_invalidates_match']=DriveGate.health(g)=='wheel odometry invalid' and not g.match_seen

# --- 2026-11-27: dead reckoning drives slower; 60 s backstop
def at2x(g):
    g.get_parameter=lambda name:S(value=2.);return g
g=at2x(tracking(bare()));g.command=(.2,.4);g.dead_reckoning=True;g.tick()
results['dead_reckoning_speed_capped_to_1x']=sent[-1]==(.1,.2)
g=at2x(tracking(bare()));g.command=(.2,.4);g.dead_reckoning=False;g.tick()
results['confirmed_localization_keeps_selected_speed']=sent[-1]==(.2,.4)
g=bare();del g.health;g.unmatched_motion_s=61.;g.hybrid['state']='visual_corrected'
results['dead_reckoning_backstop_60s']=DriveGate.health(g)=='saved-map localization not confirmed'
g.unmatched_motion_s=59.
results['dead_reckoning_within_60s']=DriveGate.health(g) is None and g.dead_reckoning

# --- 2026-11-27: BT recovery Spin inside a navigation goal (no FollowPath running): rotation only, all checks apply
def spinning(g):
    now=time.monotonic();g.goal='nav';g.goal_start=now;g.planning_since=now-15.;g.follow_path_goal=None
    g.behaviors={'spin':'s'};g.behavior_goal='s';g.command=(.05,.3);g.command_seen=now;g.command_received=True;return g
g=spinning(bare());g.tick()
results['recovery_spin_in_goal_rotates_only']=sent[-1]==(0.,.3) and g.latch is None
g=spinning(bare());g.planning_since=time.monotonic()-25.;g.tick()
results['recovery_spin_pauses_planning_timeout']=g.latch is None
g.behaviors={'spin':None};g.behavior_goal=None;g.command=(0.,0.);g.command_received=False;g.tick()
results['planning_timeout_restarts_after_spin']=g.latch is None and time.monotonic()-g.planning_since<.5 and sent[-1]==(0.,0.)
g=spinning(bare());g.health=lambda manual=False:'cloud stale';g.tick()
results['recovery_spin_keeps_health_checks']=g.latch=='cloud stale' and sent[-1]==(0.,0.)
g=spinning(bare());g.command_seen=time.monotonic()-1.5;g.tick()
results['recovery_spin_command_timeout']=g.latch=='behavior command timeout' and sent[-1]==(0.,0.)
g=spinning(bare());g.behaviors={'drive_on_heading':'d'};g.behavior_goal='d';g.tick()
results['drive_on_heading_inside_goal_still_blocked']=sent[-1]==(0.,0.)

print(json.dumps(dict(passed=all(results.values()),checks=results,physical_commands_sent=False),indent=2))
assert all(results.values()),{k:v for k,v in results.items() if not v}
