"""Runtime inference smoke test on previously saved RGB-D only."""
import json,time
from pathlib import Path
import cv2,numpy as np
from engine import Engine,NAV
engine=Engine('map-20261113-163248-7c55ab521f6a')
video=NAV/'slam_benchmark/data/corridor-live-02';frames=[json.loads(s) for s in (video/'frames.jsonl').read_text().splitlines()]
out=[]
for index in [0,1382,1433]:
    f=frames[index];start=time.perf_counter();pose,pairs=engine.query(cv2.imread(str(video/f['rgb'])),cv2.imread(str(video/f['depth']),-1),np.asarray(f['K']).reshape(3,3))
    if pose is not None:
        assert pose.shape==(4,4) and np.isfinite(pose).all()
    out.append({'saved_frame':index,'geometry_pass':pose is not None,'ms':(time.perf_counter()-start)*1000,'candidates':pairs})
print(json.dumps({'gallery':len(engine.rows),'queries':out,'motion_or_ros':False},ensure_ascii=False))
