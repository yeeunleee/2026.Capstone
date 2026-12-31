"""Cached read-only memory telemetry. Never imports Torch or creates CUDA contexts."""
from pathlib import Path
import threading,time

def shared_memory(text):
    rows={}
    for line in text.splitlines():
        key,_,value=line.partition(':');parts=value.split()
        if key in ('MemTotal','MemAvailable') and parts:rows[key]=int(parts[0])*1024
    total=rows.get('MemTotal',0);available=rows.get('MemAvailable',-1)
    if total<=0 or not 0<=available<=total:raise ValueError('Invalid MemTotal/MemAvailable')
    return {'kind':'shared_system','label':'CPU·GPU 공유 메모리','used_bytes':total-available,'total_bytes':total,'available_bytes':available,'source':'/proc/meminfo','note':'Thor의 CPU와 GPU가 공유하는 시스템 메모리 사용량입니다. 현재 드라이버는 GPU 단독 사용량을 제공하지 않습니다.'}

class MemoryMonitor:
    def __init__(self,interval=2.,path=Path('/proc/meminfo'),clock=time.monotonic):
        self.interval=interval;self.path=path;self.clock=clock;self.lock=threading.Lock();self.state={'available':False,'message':'메모리 수신 대기'};self.seen=None;self.nvml=None;self.gpu=None
        threading.Thread(target=self.run,daemon=True,name='operator-memory-monitor').start()
    def probe_gpu(self):
        try:
            import pynvml
            pynvml.nvmlInit();handle=pynvml.nvmlDeviceGetHandleByIndex(0);info=pynvml.nvmlDeviceGetMemoryInfo(handle)
            if 0<info.total<2**60 and 0<=info.used<=info.total:self.nvml=pynvml;self.gpu=handle
            else:pynvml.nvmlShutdown()
        except Exception:
            try:pynvml.nvmlShutdown()
            except Exception:pass
    def sample(self):
        value=None
        if self.nvml is not None:
            try:
                info=self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                if 0<info.total<2**60 and 0<=info.used<=info.total:value={'kind':'gpu','label':'GPU 메모리','used_bytes':int(info.used),'total_bytes':int(info.total),'available_bytes':int(info.total-info.used),'source':'NVML','note':'NVIDIA 드라이버가 보고한 GPU 메모리 사용량입니다.'}
            except Exception:self.nvml=None
        if value is None:value=shared_memory(self.path.read_text())
        value.update(available=True,used_percent=round(value['used_bytes']/value['total_bytes']*100,1),interval_s=self.interval)
        with self.lock:self.state=value;self.seen=self.clock()
    def run(self):
        self.probe_gpu()
        while True:
            try:self.sample()
            except Exception:
                with self.lock:self.state={'available':False,'message':'메모리 정보를 읽을 수 없습니다.'}
            time.sleep(self.interval)
    def snapshot(self):
        with self.lock:
            result=dict(self.state);age=None if self.seen is None else self.clock()-self.seen
            result['age_s']=None if age is None else round(age,2)
            if age is not None and age>self.interval*4:result.update(available=False,message='메모리 정보 갱신 지연')
            return result
