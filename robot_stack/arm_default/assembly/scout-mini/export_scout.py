from pathlib import Path
import xml.etree.ElementTree as ET,json,numpy as np,hashlib,math
root=Path(__file__).parent
ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
def read_dae(name):
    xml=ET.parse(root/name).getroot();meshes=[]
    assert not any(xml.findall('.//c:visual_scene//c:'+t,ns) for t in ['matrix','rotate','translate','scale'])
    for geometry in xml.findall('c:library_geometries/c:geometry',ns):
        mesh=geometry.find('c:mesh',ns);sources={}
        for source in mesh.findall('c:source',ns):
            accessor=source.find('c:technique_common/c:accessor',ns)
            sources[source.get('id')]=np.fromstring(source.find('c:float_array',ns).text,sep=' ').reshape(-1,int(accessor.get('stride')))
        vertices={v.get('id'):v.find("c:input[@semantic='POSITION']",ns).get('source')[1:] for v in mesh.findall('c:vertices',ns)}
        for tri in mesh.findall('c:triangles',ns):
            inputs=tri.findall('c:input',ns);stride=max(int(i.get('offset')) for i in inputs)+1
            inp=next(i for i in inputs if i.get('semantic')=='VERTEX')
            idx=np.fromstring(tri.find('c:p',ns).text,sep=' ',dtype=int).reshape(-1,stride)[:,int(inp.get('offset'))]
            points=sources[vertices[inp.get('source')[1:]]][idx,:3]
            symbol=tri.get('material');material=xml.find(".//c:instance_material[@symbol='"+symbol+"']",ns)
            mat=xml.find("c:library_materials/c:material[@id='"+material.get('target')[1:]+"']",ns)
            effect=xml.find("c:library_effects/c:effect[@id='"+mat.find('c:instance_effect',ns).get('url')[1:]+"']",ns)
            color=effect.find('.//c:diffuse/c:color',ns)
            meshes.append({'positions':points,'color':[float(x) for x in color.text.split()[:3]] if color is not None else [.3,.3,.3]})
    bounds=np.concatenate([m['positions'] for m in meshes])
    print(name,'raw_bounds',bounds.min(0).tolist(),bounds.max(0).tolist())
    return meshes
body=read_dae('scout_mini_base_link.dae');wheel=read_dae('wheel.dae')
def rot(x,y,z):
    rx=np.array([[1,0,0],[0,math.cos(x),-math.sin(x)],[0,math.sin(x),math.cos(x)]])
    ry=np.array([[math.cos(y),0,math.sin(y)],[0,1,0],[-math.sin(y),0,math.cos(y)]])
    rz=np.array([[math.cos(z),-math.sin(z),0],[math.sin(z),math.cos(z),0],[0,0,1]])
    return rz@ry@rx
# Preserve authored mesh coordinates and apply official URDF rotations directly.
# These CAD coordinates are intentionally reoriented by the URDF (long body axis is raw Z).
parts=[]
for m in body:parts.append({'positions':m['positions']@rot(1.5707,0,-1.5707).T,'color':m['color'],'name':'body'})
for prefix,x,y,roll in [('front_right',.463951/2,-.416503/2,1.57),('front_left',.463951/2,.416503/2,-1.57),('rear_left',-.463951/2,.416503/2,-1.57),('rear_right',-.463951/2,-.416503/2,1.57)]:
    for m in wheel:parts.append({'positions':m['positions']@rot(roll,0,0).T+np.array([x,y,-.100998]),'color':m['color'],'name':prefix})
positions=np.concatenate([p['positions'] for p in parts]);bodypoints=np.concatenate([p['positions'] for p in parts if p['name']=='body'])
offset=0;metadata=[];chunks=[]
for part in parts:
    p=part['positions'].astype('<f4');chunks.append(p.tobytes());metadata.append({'name':part['name'],'float_offset':offset,'float_count':p.size,'color':part['color']});offset+=p.size
data={'source_url':'https://github.com/agilexrobotics/scout_ros','commit':'01e07881cdc566c3a657e288c59a75577992d13e','variant':'Scout Mini skid / conventional tires','license':'BSD (scout_description/package.xml)','parts':metadata,'bounds_m':[positions.min(0).tolist(),positions.max(0).tolist()],'body_bounds_m':[bodypoints.min(0).tolist(),bodypoints.max(0).tolist()],'source_sha256':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['scout_mini_base_link.dae','wheel.dae','scout_mini.urdf.xacro','scout_mini_wheel.xacro']},'placement':{'front_bumper_x_in_piper_frame_m':.255,'floor_z_in_piper_frame_m':-.24,'lateral_offset_m':0,'lateral_offset_measured':False,'yaw_measured':False,'collision_applied':False}}
(root/'scout-mesh.bin').write_bytes(b''.join(chunks));(root/'scout-model.json').write_text(json.dumps(data))
print('ASSEMBLED',json.dumps({k:data[k] for k in ['bounds_m','body_bounds_m']}));print('triangles',offset//9)
