"""Transform a controller's measured collision diagnostic; never infer old contacts."""
import math

def overlay(event, tx, ty, yaw, map_id):
    def number(value):
        value=float(value)
        if not math.isfinite(value):raise ValueError("Nonfinite collision diagnostic")
        return value
    stamp=number(event['stamp']);resolution=number(event['resolution'])
    if not 0<resolution<=1:raise ValueError("Invalid grid resolution")
    c,s=math.cos(yaw),math.sin(yaw)
    def point(p):
        x,y=number(p[0]),number(p[1])
        return [tx+c*x-s*y,ty+s*x+c*y]
    footprint=event['footprint']
    if not 3<=len(footprint)<=64:raise ValueError("Invalid collision footprint")
    pose=event['pose']
    cells=[]
    for row in event.get('cells',[])[:256]:
        x,y,cost=number(row[0]),number(row[1]),number(row[2])
        if cost<254:continue
        h=resolution/2
        cells.append({'center':point([x,y]),'cost':int(cost),
            'polygon':[point([x-h,y-h]),point([x+h,y-h]),point([x+h,y+h]),point([x-h,y+h])]})
    return {'event_id':str(event['event_id']),'stamp':stamp,'frame':'map','map_id':map_id,
        'source':'controller_collision_snapshot','resolution_m':resolution,
        'pose':[*point(pose),number(pose[2])+yaw],
        'footprint':[point(p) for p in footprint],'cells':cells}
