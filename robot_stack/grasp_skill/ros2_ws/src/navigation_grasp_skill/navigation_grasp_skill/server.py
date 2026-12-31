"""Single-flight ROS action server with isolated workers and cooperative cancel."""
import fcntl,json,os,signal,subprocess,threading,time,uuid
from pathlib import Path
import rclpy
from rclpy.action import ActionServer,GoalResponse,CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import ParameterDescriptor
from navigation_skill_interfaces.action import Grasp
from std_srvs.srv import Trigger
from .contract import validate

def request_dict(goal):
    return {k:list(getattr(goal,k)) if k=='start_joints' else getattr(goal,k)
            for k in goal.get_fields_and_field_types()}

class GraspServer(Node):
    def __init__(self):
        super().__init__('grasp_skill',namespace='navigation')
        immutable=ParameterDescriptor(read_only=True)
        self.declare_parameter('skill_root',os.environ.get('NAV_GRASP_ROOT',os.path.abspath('grasp_skill')),immutable)
        self.declare_parameter('allow_motion',False,immutable)
        self.declare_parameter('planning_timeout_s',600.0,immutable)
        self.root=Path(self.get_parameter('skill_root').value).resolve()
        self.allow_motion=bool(self.get_parameter('allow_motion').value)
        self.timeout=float(self.get_parameter('planning_timeout_s').value)
        if self.timeout<=0:raise ValueError('planning_timeout_s must be positive')
        self.core=self.root/'upstream/grasp_pipeline'
        if not (self.root/'source_manifest.json').is_file():raise RuntimeError('Missing isolated source snapshot')
        (self.root/'runs').mkdir(exist_ok=True)
        domain=os.environ.get('ROS_DOMAIN_ID','0')
        self.lockfile=(self.root/'runs'/f'server-domain-{domain}.lock').open('a')
        fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.mutex=threading.RLock();self.busy=False;self.process=None;self.stopping=False
        group=ReentrantCallbackGroup()
        self.action=ActionServer(self,Grasp,'/skills/grasp',execute_callback=self.execute,
            goal_callback=self.goal,cancel_callback=self.cancel,callback_group=group)
        self.health_service=self.create_service(Trigger,'/skills/grasp/health',self.health,callback_group=group)
        self.get_logger().info(f'/skills/grasp ready; source=grasp_pipeline snapshot; allow_motion={self.allow_motion}')

    def goal(self,request):
        try:validate(request_dict(request),self.root.parent,self.allow_motion)
        except (ValueError,TypeError,KeyError) as exc:
            self.get_logger().warning(f'Rejected goal: {exc}');return GoalResponse.REJECT
        with self.mutex:
            if self.busy or self.stopping:return GoalResponse.REJECT
            self.busy=True
        return GoalResponse.ACCEPT

    def cancel(self,handle):
        return CancelResponse.ACCEPT

    def environment(self):
        env=dict(os.environ);cache=self.root/'.cache';cache.mkdir(exist_ok=True)
        package=Path(__file__).resolve().parent.parent
        paths=[package,self.core/'src',self.root/'upstream/rgbd_capture/src',
               self.root/'upstream/piper_realsense/src',self.core/'vendor/curobo',
               self.core/'vendor/GraspGenX',self.root/'upstream/piper_realsense/vendor/pyAgxArm']
        env.update(PYTHONPATH=os.pathsep.join(map(str,paths)),PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                   CUROBO_GRASP_ROOT=str(self.core),CAPSTONE_MOBILE_ROOT=str(self.root/'upstream/piper_realsense'),
                   CAPSTONE_MOBILE_CONFIG=str(self.root/'upstream/piper_realsense/config/mobile.toml'),
                   XDG_CACHE_HOME=str(cache),WARP_CACHE_PATH=str(cache/'warp'),TRITON_CACHE_DIR=str(cache/'triton'),
                   TORCHINDUCTOR_CACHE_DIR=str(cache/'torchinductor'),TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'),
                   HF_HOME=str(cache/'huggingface'),MPLCONFIGDIR=str(cache/'matplotlib'),
                   GRASPGENX_CHECKPOINT_DIR=str(self.core/'assets/checkpoints'),GRASPGENX_GRIPPER_CFG_DIR=str(self.core/'assets'),
                   GRASPGENX_CPP_RUNTIME_LIBRARY=str(self.core/'build/lib/libgraspgenx_runtime.so'),
                   GRASPGENX_CPP_RUNTIME_ARTIFACTS=str(self.core/'assets/native/thor-sm110'))
        return env

    def health(self,request,response):
        import tomllib
        cfg=tomllib.loads((self.root/'upstream/piper_realsense/config/mobile.toml').read_text())
        response.success=True
        response.message=json.dumps({'skill':'grasp','action':'/skills/grasp','operations':['generate','plan','check','execute'],
          'planning_frame':'piper_base_link','source':'grasp_pipeline (2026-11-11 snapshot)',
          'allow_motion':self.allow_motion,'busy':self.busy,'gripper_required':cfg['piper'].get('gripper_required'),
          'note':'Full grasp/lift requires the original closing-sweep/held-object checks; READY does not mean a grasp was executed'})
        return response

    def execute(self,handle):
        started=time.monotonic();out=self.root/'runs'/('goal-'+uuid.uuid4().hex)
        out.mkdir();r=request_dict(handle.request);r['skill_root']=str(self.root)
        (out/'request.json').write_text(json.dumps(r,indent=2))
        payload={};process=None;interrupted=None;stop_time=None;last_feedback=0.
        try:
            if handle.is_cancel_requested:
                payload={'success':False,'code':'CANCELED','message':'Canceled before worker start'}
            else:
                with (out/'worker.log').open('wb') as log:
                    process=subprocess.Popen([str(self.core/'.venv/bin/python'),'-B','-m','navigation_grasp_skill.worker',str(out/'request.json')],
                        cwd=self.core,env=self.environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                with self.mutex:self.process=process
                while process.poll() is None:
                    now=time.monotonic()
                    reason='CANCELED' if handle.is_cancel_requested or self.stopping else ('TIMEOUT' if r['operation']!='execute' and now-started>self.timeout else None)
                    if reason and interrupted is None:
                        interrupted=reason;stop_time=now
                        try:os.killpg(process.pid,signal.SIGINT)
                        except ProcessLookupError:pass
                    # Hardware execution is only interrupted cooperatively. The upstream
                    # executor must finish its hold/finally path before cancellation returns.
                    if interrupted and r['operation']!='execute' and now-stop_time>10:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    if now-last_feedback>=.5:
                        phase={'phase':'starting','message':'Loading isolated grasp runtime'}
                        try:phase=json.loads((out/'feedback.json').read_text())
                        except (OSError,ValueError):pass
                        feedback=Grasp.Feedback();feedback.phase='canceling' if interrupted else phase['phase']
                        feedback.message='Waiting for worker to stop' if interrupted else phase['message']
                        feedback.elapsed_s=now-started;handle.publish_feedback(feedback);last_feedback=now
                    time.sleep(.05)
                try:payload=json.loads((out/'result.json').read_text())
                except (OSError,ValueError):payload={'success':False,'code':interrupted or 'WORKER_FAILED','message':f'Worker exited {process.returncode}; inspect worker.log','motion_state':'unknown' if r['operation']=='execute' else 'not_requested'}
                if interrupted:payload.update(success=False,code=interrupted)
        except Exception as exc:
            payload={'success':False,'code':'SERVER_ERROR','message':str(exc),'motion_state':'unknown' if r['operation']=='execute' else 'not_requested'}
            if process and process.poll() is None:
                os.killpg(process.pid,signal.SIGINT);process.wait()
        finally:
            with self.mutex:self.process=None;self.busy=False
        if handle.is_cancel_requested:payload.update(success=False,code='CANCELED')
        payload['output_dir']=str(out);payload['elapsed_s']=time.monotonic()-started
        (out/'action_result.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2))
        result=Grasp.Result()
        for name in ['success','code','message','output_dir','grasps_path','plan_path','motion_commands_sent','completed_phase']:
            if name in payload:setattr(result,name,payload[name])
        result.report_json=json.dumps(payload,ensure_ascii=False)
        if handle.is_cancel_requested:handle.canceled()
        elif result.success:handle.succeed()
        else:handle.abort()
        return result

    def stop(self):
        self.stopping=True
        with self.mutex:process=self.process
        if process and process.poll() is None:
            try:os.killpg(process.pid,signal.SIGINT)
            except ProcessLookupError:pass
            process.wait()

def main(args=None):
    def terminate(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,signal.default_int_handler)
    signal.signal(signal.SIGTERM,terminate)
    rclpy.init(args=args,signal_handler_options=SignalHandlerOptions.NO);node=GraspServer();executor=MultiThreadedExecutor(num_threads=4);executor.add_node(node)
    try:
        # A bounded wait lets Python signal handlers run even while DDS is idle.
        while rclpy.ok():executor.spin_once(timeout_sec=.2)
    except KeyboardInterrupt:pass
    finally:
        node.stop()
        # Wake pending ROS waitables before joining the executor's worker pool.
        if rclpy.ok():rclpy.shutdown()
        executor.shutdown(timeout_sec=3.0);node.destroy_node()
