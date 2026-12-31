"""Start only vendor CAN driver and leased manual gate. Mapping may keep running."""
from pathlib import Path
import os,sys,time,json
import rclpy
from transport_reservation import reserve
ROOT=Path(__file__).resolve().parent
reservation=reserve(ROOT)
rclpy.init();node=rclpy.create_node('scout_manual_preflight')
try:
    end=time.monotonic()+2.
    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
    conflicts=[name for name,ns in node.get_node_names_and_namespaces() if name in ('nav2_can_gate','scout_can_driver') or ns=='/nav2_baseline']
    output_owners=node.get_publishers_info_by_topic('/scout_driver/cmd_vel')
    if conflicts or output_owners:raise RuntimeError('기존 차체 제어 연결을 먼저 끄세요: '+str(conflicts))
finally:node.destroy_node();rclpy.shutdown()
# /map, /odom and mapping nodes are intentionally not conflicts.
sys.path.insert(0,str(ROOT.parent/'slam_stack'))
from wheel_odometry import resolve_interface
from can_startup import initialize
interface=resolve_interface('REPLACE_WITH_DEVICE_SERIAL')
chassis=initialize(interface)
if not chassis['healthy']:raise RuntimeError('차체 CAN 시작 점검 실패: '+str(chassis))
(ROOT/'runs/manual-session.json').write_text(json.dumps({'interface':interface,'started_at':time.time(),'standalone_manual':True,'navigation_started':False,'nonzero_commands_sent':0},indent=2))
os.execvp('ros2',['ros2','launch',str(ROOT/'launch/manual.launch.py'),'can_interface:='+interface])
