"""Manual, stationary hand-eye sample collection; no robot motion commands."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import numpy as np
import cv2

from .calibration import append_record,board_observation,detect_board
from .config import ROOT,write_json
from .geometry import pose_error


def print_board(path,columns=9,rows=6,square_mm=25.):
    if columns<3 or rows<3 or not np.isfinite(square_mm) or square_mm<=0:
        raise ValueError("Invalid checkerboard dimensions")
    w,h=(columns+1)*square_mm,(rows+1)*square_mm
    if w>277 or h>185:raise ValueError("Board does not fit landscape A4 at true scale")
    unit=72/25.4
    page_w,page_h=297*unit,210*unit
    x0,y0=(297-w)/2*unit,(210-h)/2*unit
    commands=["1 g 0 0 %.5f %.5f re f"%(page_w,page_h),"0 g"]
    for y in range(rows+1):
        for x in range(columns+1):
            if (x+y)%2==0:
                commands.append("%.5f %.5f %.5f %.5f re f"%(x0+x*square_mm*unit,y0+y*square_mm*unit,square_mm*unit,square_mm*unit))
    text=f"INNER CORNERS {columns} x {rows} | SQUARE {square_mm:g} mm | PRINT ACTUAL SIZE 100% | MEASURE AFTER PRINTING"
    commands.append(f"BT /F1 8 Tf 35 14 Td ({text}) Tj ET")
    stream="\n".join(commands).encode("ascii")
    objects=[b"<< /Type /Catalog /Pages 2 0 R >>",b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.5f} {page_h:.5f}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode()+stream+b"\nendstream"]
    out=bytearray(b"%PDF-1.4\n")
    offsets=[0]
    for i,obj in enumerate(objects,1):
        offsets.append(len(out));out.extend(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
    start=len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:out.extend(f"{offset:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(out)
    return path


def check_snapshot(snapshot,model,cfg,out,columns,rows,square_m):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    overlay=snapshot.rgb.copy()
    report={"board_detected":False,"robot_feedback_available":snapshot.meta.get("q_capture") is not None,
            "robot_stationary":snapshot.meta.get("robot_stationary"),"sample_ready":False,
            "camera_serial":snapshot.meta["camera_serial"],"captured_utc":snapshot.meta["captured_utc"]}
    try:
        board=detect_board(snapshot,columns,rows,square_m)
        report.update(board_detected=True,reprojection_px=board["reprojection_px"],board=board["board"])
        corners=np.array(board["corners_px"],np.float32).reshape(-1,1,2)
        cv2.drawChessboardCorners(overlay,(columns,rows),corners,True)
        p0=tuple(np.rint(corners[0,0]).astype(int))
        cv2.putText(overlay,"0",p0,cv2.FONT_HERSHEY_SIMPLEX,.8,(255,30,30),2)
        report["sample_ready"]=bool(report["robot_feedback_available"] and report["robot_stationary"] is True and
                                 board["reprojection_px"]<=cfg["calibration"]["max_reprojection_px"])
    except ValueError as exc:report["error"]=str(exc)
    cv2.imwrite(str(out/"board-check.png"),overlay[...,::-1])
    write_json(out/"board-check.json",report)
    return report


def capture_sample(cfg,model,columns,rows,square_m,samples):
    from .perception import load_native_snapshot
    stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out=Path(cfg["paths"]["handeye"]).parent/"samples"/stamp
    out.mkdir(parents=True,exist_ok=False)
    native_python=Path(cfg["paths"]["mobile_root"])/".venv/bin/python"
    command=[str(native_python),str(Path(__file__).with_name("hardware_worker.py")),"--mobile-root",cfg["paths"]["mobile_root"],
             "--mobile-config",cfg["paths"]["mobile_config"],"--out",str(out),"--frames","5","--hz","2","--robot-feedback"]
    with (out/"capture.log").open("w") as log:
        subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=45)
    snapshot=load_native_snapshot(out/"native.npz")
    snapshot.save(out/"snapshot.npz")
    report=check_snapshot(snapshot,model,cfg,out,columns,rows,square_m)
    if not report["sample_ready"]:
        raise ValueError(f"Hand-eye sample unavailable: {json.dumps(report,ensure_ascii=False)}; inspect {out}")
    record=board_observation(snapshot,model,columns,rows,square_m)
    record["snapshot"]=str(out/"snapshot.npz")
    existing=json.loads(Path(samples).read_text()) if Path(samples).exists() else []
    for r in existing:
        translation,angle=pose_error(r["T_B_E"],record["T_B_E"])
        if translation<.01 and angle<np.deg2rad(8):
            raise ValueError("Pose is too close to an existing observation; change viewpoint and rotation")
    count=append_record(samples,record)
    write_json(out/"record.json",record)
    return {"sample_count":count,"samples":str(samples),"capture_dir":str(out),"reprojection_px":record["reprojection_px"]}
