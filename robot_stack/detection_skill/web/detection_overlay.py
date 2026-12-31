"""Pure 2D visualization. No ROS, device access, model inference or control."""
import math,hashlib
import cv2
import numpy as np

def annotate(image,detections):
    if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:raise ValueError('BGR8 image required')
    out=image.copy();height,width=out.shape[:2];rows=[]
    for detection in detections[:100]:
        box=detection.bbox;cx,cy=box.center.position.x,box.center.position.y;w,h=box.size.x,box.size.y;score=float(detection.score)
        if not all(math.isfinite(x) for x in (cx,cy,w,h,score)) or w<=0 or h<=0 or not 0<=score<=1:continue
        x0=max(0,min(width-1,math.floor(cx-w/2)));y0=max(0,min(height-1,math.floor(cy-h/2)))
        x1=max(0,min(width-1,math.ceil(cx+w/2)));y1=max(0,min(height-1,math.ceil(cy+h/2)))
        if x1<=x0 or y1<=y0:continue
        label=str(detection.class_name)[:64] or 'object'
        color=[(120,225,85),(60,200,255),(255,185,100),(210,130,245)][hashlib.sha256(label.encode()).digest()[0]%4]
        cv2.rectangle(out,(x0,y0),(x1,y1),color,2,cv2.LINE_AA)
        text=f'{label} {score:.0%}';scale=.48
        (tw,th),baseline=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        if tw>width-12:scale*=max(.25,(width-12)/tw);(tw,th),baseline=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        tx=max(0,min(x0,width-tw-12));ty=y0-th-12 if y0>=th+12 else y0
        cv2.rectangle(out,(tx,ty),(tx+tw+12,ty+th+12),(30,48,36),-1)
        cv2.putText(out,text,(tx+6,ty+th+5),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        rows.append({'label':label,'score':score,'bbox':[x0/width,y0/height,(x1-x0)/width,(y1-y0)/height]})
    return out,rows
