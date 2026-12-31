"""Call copied upstream functions without changing the grasp algorithms."""
import json,os,sys,time,traceback
from pathlib import Path

def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)

def main():
    request_path=Path(sys.argv[1]);r=json.loads(request_path.read_text());out=request_path.parent
    root=Path(r['skill_root']);core=root/'upstream/grasp_pipeline';execution_started=False
    result={'success':False,'code':'FAILED','motion_commands_sent':False,'completed_phase':'',
            'motion_state':'not_requested','output_dir':str(out),'grasps_path':'','plan_path':''}
    def phase(name,message):write(out/'feedback.json',{'phase':name,'message':message,'updated_unix':time.time()})
    try:
        from capstone_curobo import app
        from capstone_curobo.execution import dispatch
        if Path(app.__file__).resolve().parent != core/'src/capstone_curobo':raise RuntimeError('Wrong upstream import: refusing to use another team checkout')
        op=r['operation'];robot=core/'models/physical/piper_physical.yml'
        phase('validate','Checking frame and input artifacts')
        if op in ('generate','plan'):
            import numpy as np
            with np.load(r['object_path'],allow_pickle=False) as data:
                points=data['points'];meta=json.loads(str(data['meta']))
                if points.ndim!=2 or points.shape[1]!=3 or len(points)<100 or not np.isfinite(points).all():raise ValueError('Object requires at least 100 finite XYZ points in metres')
                if meta.get('world_frame') not in ('base_link','base_link_inspection','synthetic_base'):raise ValueError('Object must already use the PiPER planning base frame')
            phase('generate','Running the copied GraspGenX implementation')
            args=['grasp',r['object_path'],'--threshold',str(r['confidence_threshold']),'--out',str(out/'candidates')]
            if r['fast']:args.append('--fast')
            if app.main(args)!=0:raise RuntimeError('GraspGenX failed; see candidates/error.json and worker.log')
            result['grasps_path']=str(out/'candidates/grasps.npz')
            if op=='plan':
                phase('plan','Planning approach, grasp and lift with the copied cuRobo implementation')
                args=['plan-grasp',result['grasps_path'],'--map',r['scene_path'],'--robot',str(robot),
                      '--q',*map(str,r['start_joints']),'--graspbase-to-tool',str(robot.parent/'graspbase_to_tcp.json'),'--out',str(out/'plan')]
                if app.main(args)!=0:raise RuntimeError('cuRobo planning failed; see plan/error.json and worker.log')
                result['plan_path']=str(out/'plan/plan.json')
            result.update(success=True,code='PLANNED' if op=='plan' else 'GENERATED',message='Offline artifacts created; no robot commands sent')
        else:
            plan=Path(r['plan_path']);result['plan_path']=str(plan)
            phase('check','Running the original physical-model and execution-readiness checks')
            report=dispatch(core,plan,robot,move=False,stop_after=r['stop_after'],max_age=r['max_age_s'])
            # Expose the existing downstream execution restriction before opening CAN.
            import tomllib
            cfg=tomllib.loads((root/'upstream/piper_realsense/config/mobile.toml').read_text())
            if cfg['piper'].get('gripper_required',True) is not True:
                report['reasons'].append('copied mobile.toml has gripper_required=false; the original normal grasp executor requires gripper feedback')
                report['ready']=False
            write(out/'readiness.json',report);result['readiness']=report
            if not report['ready']:
                result.update(code='NOT_READY',message='; '.join(report['reasons']))
            elif op=='check':result.update(success=True,code='READY',message='Original execution checks passed; no hardware opened')
            else:
                phase('execute','Executing the copied PiPER executor; cancellation requests its hold path')
                execution_started=True
                report=dispatch(core,plan,robot,move=True,stop_after=r['stop_after'],out=out/'execution.json',max_age=r['max_age_s'])
                result.update(success=report.get('status')=='completed',code='COMPLETED',message='Requested execution phase completed',
                              motion_commands_sent=report.get('motion_commands_sent',False),completed_phase=r['stop_after'],execution=report)
                result['motion_state']='sent' if result['motion_commands_sent'] else 'not_sent'
    except KeyboardInterrupt:
        result.update(success=False,code='CANCELED',message='Worker interrupted; see execution report for any hold outcome')
    except Exception as exc:
        result.update(success=False,code='FAILED',message=f'{type(exc).__name__}: {exc}');traceback.print_exc()
    finally:
        if execution_started:
            p=out/'execution.json'
            if p.exists():
                execution=json.loads(p.read_text());result['execution']=execution
                result['motion_commands_sent']=bool(execution.get('motion_commands_sent'))
                result['motion_state']='sent' if result['motion_commands_sent'] else 'not_sent'
            else:result['motion_state']='unknown'
        write(out/'result.json',result)
    return 0 if result['success'] else 2

if __name__=='__main__':sys.exit(main())
