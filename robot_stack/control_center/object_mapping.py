"""Read-only ROS adapter for map-scoped object evidence."""
import json
from pathlib import Path
from rclpy.time import Time
from object_memory import ObjectMemory

class ObjectMapping:
    def __init__(self,nav,root):
        self.nav=nav
        config=Path(root)/'object_memory_config.json'
        self.memory=ObjectMemory(Path(root)/'runs/object-maps',json.loads(config.read_text()) if config.exists() else None)
        self.timer=nav.node.create_timer(1.,self.flush)
    def flush(self):
        try:
            with self.memory.lock:self.memory.save(force=True)
        except OSError as exc:self.nav.node.get_logger().error('Object memory persistence: '+str(exc))
    def context(self):
        control=self.nav.manager.snapshot();session=control.get('session') or {}
        if control.get('state')!='active' or not session.get('map_id') or not session.get('source_sha256'):return None
        return {'map_id':session['map_id'],'map_sha256':session['source_sha256'],'frame':'map'}
    def observe(self,msg,rows,camera_info):
        context=self.context()
        status=self.nav.snapshot();session=status.get('control',{}).get('session') or {}
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        verified=bool(status.get('localized') and stamp>=session.get('started_at',float('inf')))
        view=None
        if verified and camera_info is not None:
            try:
                t=self.nav.buffer.lookup_transform('map',camera_info.header.frame_id,Time.from_msg(msg.header.stamp)).transform
                view=[t.translation.x,t.translation.y,t.translation.z,t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]
            except Exception:pass
        self.memory.update(rows,stamp,view,context,verified)
    def clear(self):self.memory.select(self.context());self.memory.clear()
    def snapshot(self):return self.memory.snapshot(self.context())
