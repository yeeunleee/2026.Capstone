"""Start perception only; camera, localization and actuators remain externally owned."""
import os
from pathlib import Path
import hashlib, json
import yaml
from launch import LaunchDescription
from launch.actions import RegisterEventHandler, EmitEvent, ExecuteProcess
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node

def generate_launch_description():
    root = Path(os.environ['NAV_DETECTION_ROOT'])
    cfg = yaml.safe_load((root / 'config/detection.yaml').read_text())
    python = str(root / '.venv/bin/python')
    def node(package, executable, name, namespace, parameters=None, remappings=None):
        return Node(package=package, executable=executable, name=name, namespace=namespace,
                    prefix=python, parameters=parameters or [], remappings=remappings or [], output='screen')
    # TensorRT engine (web/export_engine.py) only while it matches the current model file, size and classes
    model_type, model = 'World', root / 'models' / cfg['model']
    engine = root / 'models' / f"{model.stem}-{cfg['image_size']}.engine"
    try:
        m = json.loads(engine.with_suffix('.json').read_text())
        if (engine.exists() and m['source_sha256'] == hashlib.sha256(model.read_bytes()).hexdigest()
                and m['image_size'] == cfg['image_size'] and m['classes'] == list(cfg['classes'])):
            model_type, model = 'YOLO', engine
    except (OSError, ValueError, KeyError): pass
    gate = node('navigation_perception', 'input_gate', 'input_gate', '/perception/input', [{'max_hz': cfg['max_hz'],'enabled':cfg.get('input_enabled',True)}])
    detector = node('navigation_perception', 'detector', 'yolo_node', '/perception/yolo', [{
        'model_type': model_type, 'model': str(model), 'device': 'cuda:0',
        'classes': cfg['classes'], 'image_reliability': 1, 'half': cfg['half'],
        'imgsz_height': cfg['image_size'], 'imgsz_width': cfg['image_size'],
        'threshold': cfg['confidence'], 'max_det': cfg['max_det'], 'enable': True,
    }], [('image_raw', '/perception/input/rgb')])
    tracker = node('navigation_perception', 'strict_tracking', 'tracking_node', '/perception/yolo',
                   [{'image_reliability': 1}], [('image_raw', '/perception/input/rgb')])
    depth = node('navigation_perception', 'strict_depth', 'detect_3d_node', '/perception/yolo', [{
        'target_frame': cfg['optical_frame'], 'depth_image_units_divisor': 1000,
        'depth_image_reliability': 1, 'depth_info_reliability': 1, 'enable_orientation': False,
    }], [('depth_image', '/perception/input/depth'), ('depth_info', '/perception/input/camera_info'),
         ('detections', '/perception/yolo/tracking')])
    adapter = node('navigation_perception', 'standard_adapter', 'standard_adapter', '/perception',
                   [{'max_age_s': cfg['max_observation_age_s']}])
    nodes = [gate, detector, tracker, depth, adapter]
    handlers = [RegisterEventHandler(OnProcessExit(target_action=n,
                on_exit=[EmitEvent(event=Shutdown(reason='perception child exited'))])) for n in nodes]
    viewer=ExecuteProcess(cmd=[python,str(root/'web/detection_visualizer.py')],output='screen')
    return LaunchDescription(handlers + nodes + [viewer])
