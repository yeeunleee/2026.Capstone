"""Bounded metadata telemetry. Never substitutes timestamps or changes validity."""
from collections import defaultdict,deque
import json,logging,logging.handlers,queue,threading,time
from pathlib import Path

class Metrics:
    def __init__(self,window=10.):
        self.window=window;self.samples=defaultdict(lambda:deque(maxlen=1024));self.counts=defaultdict(int)
        self.last={};self.max_gap=defaultdict(float);self.arrivals={};self.stages=defaultdict(lambda:deque(maxlen=512))
    def observe(self,name,stamp,now,wall):
        previous=self.last.get(name);gap=now-previous[0] if previous else None
        stamp_gap=stamp-previous[1] if previous else None
        self.last[name]=(now,stamp);self.counts[name]+=1
        if gap is not None:self.max_gap[name]=max(self.max_gap[name],gap)
        self.samples[name].append((now,wall-stamp,gap,stamp_gap))
        key=round(stamp,6);row=self.arrivals.setdefault(key,{})
        row[name]=now
        for a,b in [('native_depth','raw_depth'),('raw_depth','filtered_depth'),('filtered_depth','raw_cloud'),('raw_cloud','odom_cloud')]:
            if name==b and a in row:self.stages[a+'->'+b].append((now,now-row[a]))
        while len(self.arrivals)>1024:self.arrivals.pop(next(iter(self.arrivals)))
        return {'topic':name,'recv_mono':now,'stamp':stamp,'age_s':wall-stamp,'recv_gap_s':gap,'stamp_gap_s':stamp_gap}
    def summary(self,now):
        def p95(xs):
            xs=sorted(xs);return xs[int((len(xs)-1)*.95)] if xs else None
        topics={}
        for name,data in self.samples.items():
            rows=[r for r in data if now-r[0]<=self.window];ages=[r[1] for r in rows];gaps=[r[2] for r in rows if r[2] is not None]
            topics[name]={'count':self.counts[name],'last_receive_age_s':max(0.,now-self.last[name][0]),
                          'recent_age_p95_s':p95(ages),'recent_max_gap_s':max(gaps) if gaps else None,
                          'lifetime_max_gap_s':self.max_gap[name],'recent_gaps_over_500ms':sum(x>.5 for x in gaps)}
        return {'window_s':self.window,'topics':topics,'stage_p95_ms':{name:1000*p95([v for t,v in values if now-t<=self.window]) for name,values in self.stages.items() if any(now-t<=self.window for t,v in values)}}

class TraceWriter:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.queue=queue.Queue(maxsize=2048);self.dropped=0;self.closed=threading.Event()
        self.logger=logging.Logger('latency-'+str(path));self.handler=logging.handlers.RotatingFileHandler(self.path,maxBytes=8*1024*1024,backupCount=4)
        self.handler.setFormatter(logging.Formatter('%(message)s'));self.logger.addHandler(self.handler)
        self.thread=threading.Thread(target=self.work,daemon=True);self.thread.start()
    def put(self,item):
        try:self.queue.put_nowait(item)
        except queue.Full:self.dropped+=1
    def work(self):
        while not self.closed.is_set() or not self.queue.empty():
            try:item=self.queue.get(timeout=.2)
            except queue.Empty:continue
            try:self.logger.info(json.dumps(item,ensure_ascii=False,allow_nan=False))
            finally:self.queue.task_done()
    def close(self):
        self.closed.set();self.thread.join(timeout=3);self.handler.close()
