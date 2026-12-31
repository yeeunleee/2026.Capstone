"""Export existing robot visuals for a read-only browser viewer. No robot I/O."""
from pathlib import Path
import hashlib,json,sys,xml.etree.ElementTree as ET
import numpy as np
root=Path(__file__).resolve().parents[3]
out=root/'robot_stack/arm_default/assembly'
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'grasp_pipeline/src'))
from capstone_curobo.profiles import active_profile
from capstone_curobo.calibration import load_handeye
import yaml
profile=active_profile(root/'grasp_pipeline')
urdf=Path(yaml.safe_load(profile['robot'].read_text())['robot_cfg']['kinematics']['urdf_path'])
handeye=profile['handeye_file']
setupfile=profile['setup']
setup=json.loads(setupfile.read_text())
robot=ET.parse(urdf).getroot()
sources={}
def record(p):
    sources[str(p.relative_to(root))]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'mtime_ns':p.stat().st_mtime_ns}
for p in [urdf,handeye,setupfile]:record(p)
def nums(e,key,default):return [float(x) for x in (e.get(key,default) if e is not None else default).split()]
def origin(e):return {'xyz':nums(e,'xyz','0 0 0'),'rpy':nums(e,'rpy','0 0 0')}
chunks=[];links=[];offset=0
for link in robot.findall('link'):
    entry={'name':link.get('name'),'visuals':[]}
    for v in link.findall('visual'):
        mesh=v.find('geometry/mesh')
        if mesh is None:continue
        path=Path(mesh.get('filename'))
        if not path.is_absolute():path=urdf.parent/path
        record(path)
        raw=path.read_bytes()
        count=int.from_bytes(raw[80:84],'little')
        if 84+50*count==len(raw):
            faces=np.frombuffer(raw,dtype=np.dtype([('normal','<f4',(3,)),('v','<f4',(3,3)),('attr','<u2')]),offset=84)['v'].copy()
        else:
            verts=[[float(x) for x in line.split()[1:]] for line in raw.decode().splitlines() if line.strip().startswith('vertex ')]
            faces=np.asarray(verts,dtype='<f4').reshape(-1,3,3)
        faces*=np.asarray(nums(mesh,'scale','1 1 1'),dtype=np.float32)
        assert np.isfinite(faces).all()
        packed=faces.astype('<f4').tobytes()
        entry['visuals'].append({**origin(v.find('origin')),'float_offset':offset,'float_count':faces.size})
        chunks.append(packed);offset+=faces.size
    links.append(entry)
joints=[]
for j in robot.findall('joint'):
    joints.append({'name':j.get('name'),'type':j.get('type'),'parent':j.find('parent').get('link'),'child':j.find('child').get('link'),**origin(j.find('origin')),'axis':nums(j.find('axis'),'xyz','0 0 1')})
h=load_handeye(handeye)
previous=json.loads((out/'scene.json').read_text()) if (out/'scene.json').is_file() else {}
data={**previous,'schema':'navigation.assembly.v1','links':links,'joints':joints,'T_flange_color_optical':h['T_E_C'],
      'joint_offsets_rad':setup['joint_offsets']['offsets_rad'],'camera_serial':h['camera_serial'],
      'handeye_verified':h['verified'],'handeye_accepted':setup.get('handeye_acceptance',{}).get('accepted',False),
      'basket':json.loads((out/'basket-measurements.json').read_text()),'source_files':sources,
      'gripper_opening_m':.08,'hardware_connected':False,'preview_only':True}
if h.get('fk_backend')=='urdf':record(Path(h['fk_urdf_path']))
data.update(robot_profile=profile['name'],fk_backend=h.get('fk_backend','mdh'))
(out/'meshes.bin').write_bytes(b''.join(chunks))
(out/'scene.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
print(json.dumps({'links':len(links),'triangles':offset//9,'mesh_bytes':sum(map(len,chunks)),'sources':len(sources)}))
