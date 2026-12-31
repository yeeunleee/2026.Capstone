"""Detector input rate follows the wrist camera pose.

Looking down (object fine approach) relocalization pauses by itself (localization_runtime/ros_node.py), so the GPU it
used goes to the detector: the input gate forwards frames faster. In the drive pose (and while the wrist moves) the
rate goes back to the driving value. Only /perception/input/input_gate's max_hz changes; the YOLO model is not
reloaded, so there is no start-up peak. The value is re-sent periodically in case the detection service restarted.
"""
import time
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType

SERVICE = '/perception/input/input_gate/set_parameters'


class DetectorRate:
    def __init__(self, node, drive_hz=1.0, look_down_hz=4.0, service=SERVICE, clock=time.monotonic, refresh_s=15.):
        if not (0 < drive_hz <= 10 and 0 < look_down_hz <= 10): raise ValueError('detector rate must be in (0, 10] Hz')
        self.client = node.create_client(SetParameters, service)
        self.drive_hz, self.look_down_hz, self.clock, self.refresh_s = float(drive_hz), float(look_down_hz), clock, refresh_s
        self.applied = None; self.applied_at = 0.; self.pending = False; self.last_try = -1e9; self.message = '대기'

    def wanted(self, camera):
        return self.look_down_hz if camera == 'look_down' else self.drive_hz

    def update(self, camera):
        hz, now = self.wanted(camera), self.clock()
        if self.pending or now - self.last_try < 1.: return
        if hz == self.applied and now - self.applied_at < self.refresh_s: return
        if not self.client.service_is_ready(): self.message = '탐지 입력 노드 대기'; return
        self.last_try = now; self.pending = True
        req = SetParameters.Request()
        req.parameters = [Parameter(name='max_hz', value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=hz))]
        self.client.call_async(req).add_done_callback(lambda f, hz=hz: self.done(f, hz))

    def done(self, future, hz):
        self.pending = False
        try:
            result = future.result().results[0]
            if result.successful: self.applied = hz; self.applied_at = self.clock(); self.message = f'{hz:g} Hz'
            else: self.applied = None; self.message = '거절: ' + result.reason
        except Exception as exc:
            self.applied = None; self.message = '오류: ' + str(exc)[:80]

    def snapshot(self):
        return {'applied_hz': self.applied, 'drive_hz': self.drive_hz, 'look_down_hz': self.look_down_hz, 'message': self.message}
