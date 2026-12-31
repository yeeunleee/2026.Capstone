from pathlib import Path
import sqlite3,struct,json,zlib,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1];source=R.parent/'slam_stack/maps/map-20261113-163248-7c55ab521f6a.db';out=R/'data/map-v3';out.mkdir(exist_ok=True)
hash_before=hashlib.sha256(source.read_bytes()).hexdigest();db=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)
a,b=db.execute('select opt_ids,opt_poses from Admin').fetchone();ids=np.frombuffer(zlib.decompress(a),'<i4');poses=np.frombuffer(zlib.decompress(b),'<f4').reshape(-1,3,4);assert len(ids)==len(poses)
optimized={int(i):p for i,p in zip(ids,poses)};rows=[]
for ident,stamp,weight,pose,rgb,depth,cal in db.execute('select Node.id,Node.stamp,Node.weight,Node.pose,Data.image,Data.depth,Data.calibration from Node join Data using(id) order by Node.id'):
 if weight<0 or ident not in optimized or not rgb or not depth:continue
 header=struct.unpack('<11i',cal[:44]);assert header[3]==0 and header[6]==9 and header[10]==12
 K=np.frombuffer(cal,'<f8',count=9,offset=44).reshape(3,3);offset=44+8*sum(header[6:10]);B=np.eye(4);B[:3]=np.frombuffer(cal,'<f4',count=12,offset=offset).reshape(3,4);T=np.eye(4);T[:3]=optimized[ident]
 assert abs(np.linalg.det(T[:3,:3])-1)<1e-3 and abs(np.linalg.det(B[:3,:3])-1)<1e-3
 image=out/(str(ident)+'.jpg');dep=out/(str(ident)+'.depth.bin');image.write_bytes(rgb);dep.write_bytes(depth)
 rows.append({'id':ident,'stamp':stamp,'weight':weight,'rgb':str(image),'depth':str(out/(str(ident)+'.depth.png')),'K':K.tolist(),'base_from_camera':B.tolist(),'map_from_base':T.tolist(),'map_from_camera':(T@B).tolist(),'source':'saved_map'})
db.close();assert hashlib.sha256(source.read_bytes()).hexdigest()==hash_before
(R/'data/map.json').write_text(json.dumps(rows));(R/'data/source.json').write_text(json.dumps({'map':str(source),'map_sha256':hash_before,'valid_keyframes':len(rows),'map_poses':'saved optimized graph; not independent ground truth','query_capture':str(R.parent/'slam_benchmark/data/corridor-live-02'),'roi':[0,0,640,352]},indent=2));print(json.dumps({'exported_map_keyframes':len(rows),'source_unchanged':True}),flush=True)
