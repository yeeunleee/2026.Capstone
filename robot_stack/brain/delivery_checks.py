"""Destination and feedback checks for a bag carried by SCOUT."""

import re


def resolve_destination(text, places):
    if text in places:
        return text

    def key(name):
        normalized = re.sub(r'\s+', '', name).casefold()
        return re.sub(r'^(\d+)호$', r'\1', normalized)

    matches = [name for name in places if key(name) == key(text)]
    if len(matches) != 1:
        raise ValueError('현재 지도에서 등록된 목적지를 찾을 수 없어요. 목적지 이름을 확인해 주세요.')
    return matches[0]


def gripper_is_open(operator):
    gripper = operator.get('gripper') or {}
    feedback = gripper.get('feedback') or {}
    age, width = gripper.get('feedback_age'), feedback.get('value')
    # Accept the 60 mm open pose (±1.5 mm) through the gripper's configured 70 mm stroke.
    return (type(age) in (int, float) and 0 <= age < .7
            and feedback.get('position_valid') is True and feedback.get('driver_enabled') is True
            and feedback.get('unit') == 'm' and type(width) in (int, float)
            and 58.5 <= width * 1000 <= 70.0)


def departure_problem(operator):
    if (operator.get('stopped') or not operator.get('base_stopped') or operator.get('manual_active')
            or (operator.get('mission') or {}).get('active')):
        return '로봇의 정지 상태를 확인한 뒤 배달을 시작해 주세요.'
    if not operator.get('arm_stopped') or (operator.get('sort') or {}).get('camera') != 'drive':
        return '로봇팔의 주행 기본자세를 확인할 수 없어요.'
    if not gripper_is_open(operator):
        return '그리퍼가 열린 상태를 확인할 수 없어요.'
    return None


def arrived(task, destination):
    return (task.get('state') == 'done' and not task.get('dry_run')
            and any(leg.get('place') == destination and leg.get('ok') is True
                    and leg.get('end') == 'point_reached' for leg in task.get('results', [])))
