"""Headless saved-map entry point. Copies the immutable map; sends no robot goals."""
from pathlib import Path
import hashlib,json,os,socket,sqlite3,struct,sys,time,uuid
import rclpy
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'localization_runtime'))
from contract import checked_backend
ROOT=Path(__file__).resolve().parent
maps=ROOT.parent/'slam_stack/maps'
catalog=json.loads((maps/'catalog.json').read_text())
if len(sys.argv) not in (2,3) or sys.argv[1]=='--list':
    for ident,entry in catalog.items():
        if entry.get('status')=='saved':print(ident,entry['name'])
    raise SystemExit(0 if len(sys.argv)==2 else 2)
from transport_reservation import reserve
reservation=reserve(ROOT)
ident=sys.argv[1]
backend=checked_backend(sys.argv[2] if len(sys.argv)==3 else 'rtabmap')
entry=catalog.get(ident)
if not entry or entry.get('status')!='saved':raise SystemExit('Select a saved map ID from --list')
source=(maps/entry['file']).resolve()
if source.parent!=maps.resolve():raise SystemExit('Map outside the catalog directory')
if hashlib.sha256(source.read_bytes()).hexdigest()!=entry['sha256']:raise SystemExit('Saved map checksum mismatch')
# Read-only graph checks: do not start a second map/odom owner.
rclpy.init();node=rclpy.create_node('nav2_baseline_preflight')
end=time.monotonic()+2.
while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
conflicts=[t for t in ['/map','/odom','/navigation/visual_odom'] if node.count_publishers(t)]
existing=[name for name,ns in node.get_node_names_and_namespaces() if ns=='/nav2_baseline' or name in ('nav2_can_gate','scout_can_driver')]
node.destroy_node();rclpy.shutdown()
if conflicts or existing:raise SystemExit(f'Existing pipeline detected: {conflicts}, {existing}. Stop its owner first.')
# Resolve the chassis adapter by serial; negotiate CAN mode while stationary.
# Manufacturer reset is attempted once only for RC-loss alone, never masking it.
sys.path.insert(0,str(ROOT.parent/'slam_stack'))
from wheel_odometry import resolve_interface
from can_startup import initialize
interface=resolve_interface('REPLACE_WITH_DEVICE_SERIAL')
chassis=initialize(interface)
if not chassis['healthy']:
    raise SystemExit(f'Chassis not ready (CAN-only startup): {chassis}')

sessions=maps/'.sessions';sessions.mkdir(exist_ok=True)
database=sessions/f'{ident}-nav2-{uuid.uuid4().hex[:12]}.db'
with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(database) as dst:
    src.backup(dst)
# Keep only the newest 5 private copies (this one and the active one are never removed).
sys.path.insert(0,str(maps.parent))
from session_pruning import prune_sessions
prune_sessions(sessions,keep=5,protect=[database])
manifest={'map_id':ident,'map_name':entry['name'],'source':str(source),'source_sha256':entry['sha256'],
          'session_database':str(database),'command_output':'/nav2_baseline/cmd_vel',
          'physical_driver_configured':True,'physical_driver_connected':False,'control_mode':'CAN','started_at':time.time(),'localization_backend':backend,'localization_session':str(database)}
(ROOT/'runs').mkdir(exist_ok=True)
(ROOT/'runs/session.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
os.execvp('ros2',['ros2','launch',str(ROOT/'launch/localization.launch.py'),'database:='+str(database),'can_interface:='+interface,'localization_backend:='+backend,'map_id:='+ident])
