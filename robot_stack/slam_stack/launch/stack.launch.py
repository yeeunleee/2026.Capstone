from pathlib import Path
import os,sys,sqlite3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,OpaqueFunction,ExecuteProcess,RegisterEventHandler,EmitEvent
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node

ROOT=Path(__file__).resolve().parents[1]
# ArUco wall markers as RTAB-Map landmarks (2026-11-25): 12 printed markers, DICT_4X4_50 IDs 0-11, 15.0 cm black square,
# centre ~0.75 m above the floor (wrist camera height at the default pose). Unique IDs give loop closures that are
# never false and work from both corridor directions (oblique view); in localization mode a seen marker relocalizes.
# Map grid depth is used up to 3 m (Grid/RangeMax, was 4 m until 2026-11-25): far, oblique corridor-wall depth was
# thickening walls (40 % of pixels beyond 4 m in blurred areas).
# Detections farther than 4 m are ignored (15 cm marker at 640x480: corner noise grows quickly with range).
MARKERS={'RGBD/MarkerDetection':'true','Marker/Dictionary':'0','Marker/Length':'0.15','Marker/MinRange':'0.3','Marker/MaxRange':'4.0'}


def setup(context):
    value=lambda name:LaunchConfiguration(name).perform(context)
    synthetic=value('synthetic')=='true';localization=value('localization')=='true';odom=value('odometry')
    backend=value('localization_backend')
    if backend not in ('rtabmap','cricavpr_efficientloftr_opt_fp16'):raise ValueError('Unsupported localization backend')
    if backend!='rtabmap' and not localization:raise ValueError('Crica mode requires a saved map')
    if synthetic and os.environ.get('ROS_DOMAIN_ID')!='91':raise RuntimeError('Synthetic launch requires ROS_DOMAIN_ID=91')
    if odom=='auto':odom='visual' if synthetic else 'hybrid'
    if odom not in ('visual','wheel','hybrid'):raise RuntimeError('odometry must be visual, wheel or hybrid')
    database=Path(value('database')).resolve()
    if not database.is_relative_to(ROOT/'maps'):raise RuntimeError('Database must remain under slam_stack/maps')
    if localization and not database.exists():raise RuntimeError('Localization requires an existing RTAB-Map database')
    if localization:
        with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
            if db.execute('SELECT COUNT(*) FROM Node').fetchone()[0]==0:
                raise RuntimeError('No mapped observations in database. Create a real map before localization.')
    image_remaps=[('rgb/image','/navigation/input/rgb'),('depth/image','/navigation/input/depth'),('rgb/camera_info','/navigation/input/camera_info')]
    odom_topic='/navigation/visual_odom' if odom=='visual' else '/odom'
    common={'frame_id':'base_link','subscribe_depth':True,'approx_sync':True,'approx_sync_max_interval':.03,'sync_queue_size':10,'qos':2,'qos_image':2,'qos_camera_info':2,'wait_for_transform':.2}
    actions=[ExecuteProcess(cmd=[sys.executable,str(ROOT/'input_guard.py'),'--ros-args','-p','synthetic:='+str(synthetic).lower()],output='screen'),
             ExecuteProcess(cmd=[sys.executable,str(ROOT/'latency_trace.py')],output='screen',additional_env={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})]
    if odom in ('wheel','hybrid') and value('wheel_can')=='true':
        if synthetic:raise RuntimeError('Passive CAN cannot be used with synthetic input')
        wheel_args=['--ros-args','-p','publish_tf:=false','-p','odom_topic:=/navigation/wheel_odom','-p','odom_frame:=wheel_odom'] if odom=='hybrid' else []
        wheel=ExecuteProcess(cmd=[sys.executable,str(ROOT/'wheel_odometry.py'),*wheel_args],output='screen')
        actions += [wheel,RegisterEventHandler(OnProcessExit(target_action=wheel,on_exit=[EmitEvent(event=Shutdown(reason='Wheel odometry process exited'))]))]
    if odom=='hybrid':
        python=ROOT.parent/'slam_benchmark/.venv/bin/python'
        if not python.exists():raise RuntimeError('Hybrid inference environment missing')
        hybrid=ExecuteProcess(cmd=[str(python),str(ROOT/'hybrid_odometry.py'),'--ros-args','-p','synthetic:='+str(synthetic).lower()],output='screen',additional_env={'TORCH_HOME':str(ROOT.parent/'slam_benchmark/models'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
        actions += [hybrid,RegisterEventHandler(OnProcessExit(target_action=hybrid,on_exit=[EmitEvent(event=Shutdown(reason='Hybrid odometry process exited'))]))]
    if odom=='visual':
        actions.append(Node(package='rtabmap_odom',executable='rgbd_odometry',name='rgbd_odometry',namespace='navigation',output='screen',parameters=[common,{'odom_frame_id':'odom','publish_tf':True,'wait_imu_to_init':False,'Reg/Force3DoF':'true','Vis/MinInliers':'15','Odom/Strategy':'0','OdomF2M/MaxSize':'1500'}],remappings=image_remaps+[('odom',odom_topic)]))
    actions.append(Node(package='rtabmap_slam',executable='rtabmap',name='rtabmap',namespace='navigation',output='screen',parameters=[common,{'database_path':str(database),'map_frame_id':'map','odom_frame_id':'','publish_tf':backend=='rtabmap','subscribe_odom_info':odom=='visual','qos_odom':2,'map_always_update':not localization,'Rtabmap/DetectionRate':'2.0','Reg/Force3DoF':'true','RGBD/LinearUpdate':'0.10','RGBD/AngularUpdate':'0.10','Grid/Sensor':'1','Grid/3D':'false','Grid/CellSize':'0.05','Grid/RangeMin':'0.25','Grid/RangeMax':'3.0','Grid/MaxGroundHeight':'0.08','Grid/MaxObstacleHeight':'1.8','Grid/FootprintLength':'0.624','Grid/FootprintWidth':'0.56','Grid/FootprintHeight':'0.80','Mem/IncrementalMemory':'false' if localization else 'true','Mem/InitWMWithAllNodes':'true' if localization else 'false','Mem/LocalizationDataSaved':'false',**MARKERS}],remappings=image_remaps+[('odom',odom_topic),('odom_info','/navigation/odom_info'),('map','/map'),('info','/navigation/info' if backend=='rtabmap' else '/navigation/rtabmap_info')]))
    # Optional extra loop closures while mapping (RTAB-Map's own BoW detection keeps running either way).
    # crica: CricaVPR retrieval + graph-near candidates, verified with EfficientLoFTR + depth (loop_assist.py / loop_core.py).
    # The helper is not tied to the stack lifetime: if it fails, mapping continues with RTAB-Map loops only.
    loop=value('loop_closure')
    if loop not in ('rtabmap','crica','proximity'):raise RuntimeError('loop_closure must be rtabmap, crica or proximity')
    if loop!='rtabmap' and not localization:
        python=ROOT.parent/'slam_benchmark/.venv/bin/python'
        if not python.exists():raise RuntimeError('Loop assist inference environment missing')
        bench=ROOT.parent/'relocalization_benchmark'
        actions.append(ExecuteProcess(cmd=[str(python),'-u',str(ROOT/'loop_assist.py'),'--ros-args','-p','mode:='+loop],output='screen',
            additional_env={'PYTHONPATH':str(bench/'deps')+os.pathsep+os.environ.get('PYTHONPATH',''),'TORCH_HOME':str(bench/'models/torch'),
                            'CUDA_CACHE_PATH':str(bench/'.cache/cuda'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}))
    actions.append(Node(package='rtabmap_util',executable='point_cloud_xyz',name='depth_cloud',namespace='navigation',output='screen',parameters=[{'approx_sync':False,'topic_queue_size':2,'sync_queue_size':5,'qos':1,'qos_camera_info':1,'decimation':4,'voxel_size':.05,'noise_filter_radius':.08,'noise_filter_min_neighbors':2,'max_depth':4.0,'min_depth':.25}],remappings=[('depth/image','/navigation/obstacle_input/depth'),('depth/camera_info','/navigation/obstacle_input/camera_info'),('cloud','/navigation/depth_cloud')]))
    collision_cloud=ExecuteProcess(cmd=[sys.executable,str(ROOT/'collision_cloud.py')],output='screen')
    actions += [collision_cloud,RegisterEventHandler(OnProcessExit(target_action=collision_cloud,on_exit=[EmitEvent(event=Shutdown(reason='Collision cloud transform process exited'))]))]
    if value('nav2')=='true':
        from nav2_common.launch import RewrittenYaml
        params=RewrittenYaml(source_file=str(ROOT/'config/nav2.yaml'),root_key='navigation_preview',param_rewrites={'odom_topic':odom_topic},convert_types=True)
        nodes=[('nav2_planner','planner_server'),('nav2_smoother','smoother_server')]
        if value('full_nav2')=='true':nodes += [('nav2_controller','controller_server'),('nav2_behaviors','behavior_server'),('nav2_bt_navigator','bt_navigator'),('nav2_waypoint_follower','waypoint_follower')]
        for package,name in nodes:
            actions.append(Node(package=package,executable=name,name=name,namespace='navigation_preview',output='screen',parameters=[params],remappings=[('cmd_vel','/navigation_preview/cmd_vel'),('cmd_vel_nav','/navigation_preview/cmd_vel'),('odom',odom_topic)]))
        actions.append(Node(package='nav2_lifecycle_manager',executable='lifecycle_manager',name='lifecycle_manager',namespace='navigation_preview',parameters=[{'autostart':value('autostart')=='true','node_names':[name for _,name in nodes],'bond_timeout':0.0}],output='screen'))
    return actions

def generate_launch_description():
    defaults={'localization_backend':'rtabmap','synthetic':'false','localization':'false','odometry':'auto','wheel_can':'true','database':str(ROOT/'maps/rtabmap.db'),'nav2':'true','full_nav2':'false','autostart':'true','loop_closure':'rtabmap'}
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],OpaqueFunction(function=setup)])
