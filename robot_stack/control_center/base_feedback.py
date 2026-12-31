"""Pure base-stop feedback selection, independent of ROS callback scheduling."""
import math

MOTION_FEEDBACK_MAX_AGE_S = .25


def select_feedback(robot,seen,now,passive=None,wheel=None):
    issue = None
    if passive is not None:
        status=passive.get('status') or {}
        fresh=passive.get('fresh') is True and bool(status) and passive.get('feedback_issue') != 'invalid_can_feedback'
        observed=True;source='passive_can_v2';age=max(passive.get('frame_age_s',{}).values(),default=None)
        issue = passive.get('feedback_issue') if not fresh else None
        if not fresh and passive.get('wheel_fallback_allowed') is True and wheel is not None:
            if 0. <= wheel['age_s'] < MOTION_FEEDBACK_MAX_AGE_S:
                status, fresh, source, age = wheel, True, 'wheel_can_odom', wheel['age_s']
                issue = None
    else:
        status=robot or {};fresh=robot is not None and 0<=now-seen<.5
        observed=robot is not None;source='ros';age=now-seen if robot else None
    linear=status.get('linear_velocity');angular=status.get('angular_velocity')
    valid=all(isinstance(v,(int,float)) and math.isfinite(v) for v in (linear,angular))
    fresh=bool(fresh and valid)
    moving=bool(valid and (abs(linear)>=.01 or abs(angular)>=.02))
    return {'observed':observed,'fresh':fresh,'moving':moving,'source':source,'feedback_age_s':age,
            'feedback_issue':issue}
