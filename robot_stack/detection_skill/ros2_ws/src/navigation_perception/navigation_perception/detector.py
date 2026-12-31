"""Upstream detector with fail-fast, pre-inference vocabulary configuration."""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.lifecycle import State, TransitionCallbackReturn
from yolo_ros.yolo_node import YoloNode
from ultralytics import YOLO


class EngineYOLO(YOLO):
    """TensorRT engine: built for its GPU, so .to(device) is a no-op (ultralytics refuses it for engines)."""
    def __init__(self, model): super().__init__(model, task='detect')
    def to(self, *args, **kwargs): return self

class Detector(YoloNode):
    def __init__(self):
        super().__init__()
        self.declare_parameter('classes', ['bottle', 'can', 'cup', 'plastic bag', 'paper',
                                           'cardboard box', 'wallet', 'cell phone', 'keys'])
        self.type_to_model['YOLO'] = EngineYOLO

    def on_activate(self, state: State):
        result = super().on_activate(state)
        if result != TransitionCallbackReturn.SUCCESS: return result
        classes = list(self.get_parameter('classes').value)
        if self.model_type in ('World', 'YOLO'):
            names = self.yolo.names
            names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
            if names != classes:
                raise RuntimeError('Model vocabulary differs from config. Run prepare_model.py first.')
            self.get_logger().info(f'Using offline vocabulary (no CLIP at runtime, {self.model_type}: {self.model}): {names}')
        return result

def main():
    rclpy.init(); node = Detector()
    try:
        node.trigger_configure(); node.trigger_activate()
        if node._state_machine.current_state[1] != 'active':
            raise RuntimeError('detector failed to activate')
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
