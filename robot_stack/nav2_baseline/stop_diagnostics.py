"""Capture immutable safety-stop evidence; never changes a control decision."""
import time,math

def capture(node,reason):
 now=time.monotonic();wall=time.time()
 age=lambda t:round(max(0.,now-t),4) if t else None
 message=getattr(node,'localizer_snapshot',{})
 return {'input_wait':node.input_wait.status(now),'health_at_stop':node.health(),'latency_trace':getattr(node,'latency_snapshot',{}),'stamp':wall,'reason':reason,'phase':node.phase(),'goal_id':node.goal,
         'input_age_s':{k:age(node.seen.get(k)) for k in ('odom','cloud','guard','hybrid')},
         'can_age_s':round(wall-node.can_seen,4),'motion_feedback_age_s':round(wall-node.motion_seen,4),
         'localization_backend':node.localization_backend,'localization_status':message,
         'last_verified_age_s':round(wall-node.verified_stamp,4) if getattr(node,'verified_stamp',0)>0 else None,
         'unmatched_motion_s':node.unmatched_motion_s,'arm_allowed':node.guard.get('arm_allowed'),
         'command_age_s':age(node.command_seen),'command_received':node.command_received}
