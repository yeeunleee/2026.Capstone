"""Read-only annotated JPEG receiver. Joins metadata and image by exact exposure."""
import base64,json,math,threading,time
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
class DetectionView:
    def __init__(self,node,enabled=lambda:True,clock=time.monotonic):
        self.node=node;self.enabled=enabled;self.clock=clock;self.lock=threading.RLock();self.images={};self.metas={};self.current=None;self.latest_stamp=-1
        node.create_subscription(CompressedImage,'/perception/annotated_rgb/compressed',self.image,1)
        node.create_subscription(String,'/perception/annotated_rgb/meta',self.meta,1)
    def clear(self):
        with self.lock:self.images.clear();self.metas.clear();self.current=None;self.latest_stamp=-1
    def image(self,msg):
        if not self.enabled():return
        stamp=msg.header.stamp;number=stamp.sec*10**9+stamp.nanosec;key=f'{stamp.sec}.{stamp.nanosec:09d}'
        age=(self.node.get_clock().now().nanoseconds-number)/1e9
        if not -.1<=age<=1.5 or 'jpeg' not in msg.format:return
        data=bytes(msg.data)
        if not 4<=len(data)<=2_000_000 or not data.startswith(b'\xff\xd8'):return
        with self.lock:
            self.images[key]={'jpeg':data,'capture_mono':self.clock()-max(0,age),'number':number,'frame_id':msg.header.frame_id}
            self.trim(self.images);self.join(key)
    def meta(self,msg):
        if not self.enabled() or len(msg.data)>65536:return
        try:
            data=json.loads(msg.data);key=data['stamp'];count=data['count'];objects=data['objects']
            if not isinstance(key,str) or type(count) is not int or not 0<=count<=100 or not isinstance(objects,list) or len(objects)!=count:return
            for row in objects:
                if not isinstance(row['label'],str) or len(row['label'])>64 or not math.isfinite(row['score']) or not 0<=row['score']<=1:return
            if data.get('synchronization')!='exact_rgb_detection' or not isinstance(data.get('frame_id'),str):return
        except (ValueError,TypeError,KeyError):return
        with self.lock:self.metas[key]=data;self.trim(self.metas);self.join(key)
    @staticmethod
    def trim(values):
        while len(values)>10:values.pop(next(iter(values)))
    def join(self,key):
        if key not in self.images or key not in self.metas:return
        image=self.images[key];meta=self.metas[key]
        if image['frame_id']!=meta['frame_id'] or image['number']<=self.latest_stamp:return
        self.latest_stamp=image['number'];self.current={'image':base64.b64encode(image['jpeg']).decode(),'meta':meta,'capture_mono':image['capture_mono']}
    def fresh(self):
        if not self.enabled():return False
        with self.lock:return bool(self.current and 0<=self.clock()-self.current['capture_mono']<=1.5)
    def snapshot(self):
        if not self.enabled():return {'ready':False,'message':'카메라 수신과 물체 탐지를 켜 주세요.'}
        with self.lock:
            if self.current is None:return {'ready':False,'message':'탐지에 사용된 RGB 영상과 결과를 기다리고 있습니다.'}
            age=self.clock()-self.current['capture_mono'];fresh=0<=age<=1.5
            return {'ready':fresh,'age_s':round(age,3),'key':self.current['meta']['stamp'],'meta':self.current['meta'],'image':self.current['image'] if fresh else None,'message':'실시간 탐지 RGB' if fresh else '탐지 영상 입력 지연 · 최신 결과를 기다리고 있습니다.'}
