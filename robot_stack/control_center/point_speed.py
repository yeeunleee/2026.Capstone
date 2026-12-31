"""Apply bounded Nav2 speed profiles before accepting a navigation goal."""
import math
import threading


def multiplier(value=1):
    if type(value) not in (int, float) or value not in (1, 1.5, 2, 3, 4):
        raise ValueError('목표점 속도는 1배, 1.5배, 2배, 3배, 4배 중 선택하세요.')
    return float(value)


def profile(value):
    m = multiplier(value)
    v, w = .1*m, .2*m
    return {
        '/nav2_baseline/controller_server': {
            'FollowPath.desired_linear_vel': v,
            'FollowPath.rotate_to_heading_angular_vel': w},
        '/nav2_baseline/velocity_smoother': {
            'max_velocity': [v, 0., w], 'min_velocity': [0., 0., -w]},  # forward-only, like drive_gate
        '/navigation/nav2_can_gate': {'point_speed_multiplier': m}}


def equivalent(a, b):
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return type(a) in (int,float) and math.isclose(a,b,abs_tol=1e-9)


def apply_profile(targets, value):
    desired = profile(value)
    before = {name: targets[name].get(list(params)) for name,params in desired.items()}
    attempted = []
    try:
        for name, params in desired.items():
            attempted.append(name)
            targets[name].set(params)
            actual = targets[name].get(list(params))
            if not all(equivalent(actual.get(k),v) for k,v in params.items()):
                raise RuntimeError(name+' 속도 설정 확인 실패')
    except Exception as exc:
        failures = []
        for name in reversed(attempted):
            try:
                targets[name].set(before[name])
                actual = targets[name].get(list(before[name]))
                if not all(equivalent(actual.get(k),v) for k,v in before[name].items()):
                    raise RuntimeError('복원 확인 실패')
            except Exception: failures.append(name)
        raise ValueError('주행 속도 적용 실패 · 이동 시작 차단: '+str(exc)+
                         (' · 복원 확인 필요: '+', '.join(failures) if failures else '')) from exc
    return {'multiplier': multiplier(value), 'forward_m_s': .1*value, 'yaw_rad_s': .2*value}


class RosTarget:
    def __init__(self, node, name, group):
        from rcl_interfaces.srv import GetParameters, SetParametersAtomically
        self.name = name
        self.getter = node.create_client(GetParameters, name+'/get_parameters', callback_group=group)
        self.setter = node.create_client(SetParametersAtomically, name+'/set_parameters_atomically', callback_group=group)

    def call(self, client, request):
        if not client.service_is_ready(): raise ValueError(self.name+' 속도 서비스 연결 대기')
        future = client.call_async(request)
        event = threading.Event()
        future.add_done_callback(lambda _:event.set())
        if not event.wait(5): raise ValueError(self.name+' 속도 서비스 응답 시간 초과')   # 2 s was too short under full load
        return future.result()

    def get(self, names):
        from rcl_interfaces.srv import GetParameters
        from rclpy.parameter import parameter_value_to_python
        response = self.call(self.getter, GetParameters.Request(names=names))
        return dict(zip(names, (parameter_value_to_python(v) for v in response.values)))

    def set(self, values):
        from rcl_interfaces.srv import SetParametersAtomically
        from rclpy.parameter import Parameter
        response = self.call(self.setter, SetParametersAtomically.Request(
            parameters=[Parameter(k,value=v).to_parameter_msg() for k,v in values.items()]))
        if not response.result.successful: raise ValueError(self.name+': '+response.result.reason)


class PointSpeed:
    def __init__(self, node, group):
        self.targets = {name:RosTarget(node,name,group) for name in profile(1)}

    def apply(self, value):
        return apply_profile(self.targets, value)
