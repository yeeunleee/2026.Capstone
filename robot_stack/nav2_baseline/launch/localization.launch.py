"""Existing RTAB-Map localization + the unmodified upstream Nav2 navigation bringup."""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import OpaqueFunction, DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess, RegisterEventHandler, EmitEvent
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node
import sys,os

def optional_localizer(context):
    root=Path(__file__).resolve().parents[1]
    backend=LaunchConfiguration('localization_backend').perform(context)
    if backend=='rtabmap':return []
    if backend!='cricavpr_efficientloftr_opt_fp16':raise ValueError('Unsupported localization backend')
    runtime=root.parent/'localization_runtime';bench=root.parent/'relocalization_benchmark'
    node=ExecuteProcess(cmd=[str(root.parent/'slam_benchmark/.venv/bin/python'),'-B',str(runtime/'ros_node.py'),
        '--map-id',LaunchConfiguration('map_id'),'--session',LaunchConfiguration('database')],output='screen',
        additional_env={'PYTHONPATH':str(bench/'deps')+':'+str(runtime)+':'+os.environ.get('PYTHONPATH',''),'TORCH_HOME':str(bench/'models/torch'),
            'CUDA_CACHE_PATH':str(bench/'.cache/cuda'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'})
    # Nav2 starts only after relocalization publishes map->base_link (deferred_startup.py); until then the pipeline
    # stays up for manual driving so the operator can move the robot until the saved map is recognised.
    starter=ExecuteProcess(cmd=[sys.executable,str(root/'deferred_startup.py')],output='screen')
    return [node,starter,RegisterEventHandler(OnProcessExit(target_action=node,on_exit=[EmitEvent(event=Shutdown(reason='Crica localizer exited'))]))]

def nav2_bringup(context):
    root=Path(__file__).resolve().parents[1]
    crica=LaunchConfiguration('localization_backend').perform(context)=='cricavpr_efficientloftr_opt_fp16'
    return [IncludeLaunchDescription(PythonLaunchDescriptionSource(str(root/'launch/navigation.launch.py')),
        launch_arguments={'autostart':'false' if crica else 'true'}.items())]

def generate_launch_description():
    root=Path(__file__).resolve().parents[1]
    driver=Node(package='scout_base',executable='scout_base_node',name='scout_can_driver',output='screen',
        parameters=[{'port_name':LaunchConfiguration('can_interface'),'is_scout_mini':True,
                     'is_omni_wheel':False,'odom_topic_name':'/scout_driver/odom'}],
        remappings=[('/cmd_vel','/scout_driver/cmd_vel'),('/tf','/scout_driver/tf'),
                    ('/tf_static','/scout_driver/tf_static'),('/light_control','/scout_driver/light_control')],
        sigterm_timeout='2',sigkill_timeout='2')
    gate=ExecuteProcess(cmd=[sys.executable,str(root/'drive_gate.py'),'--ros-args','-p',
        ['can_interface:=',LaunchConfiguration('can_interface')],'-p',
        ['localization_backend:=',LaunchConfiguration('localization_backend')],'-p',
        ['localization_session:=',LaunchConfiguration('database')]],output='screen')
    return LaunchDescription([
        DeclareLaunchArgument('database', description='Private copy of a saved RTAB-Map database'),
        DeclareLaunchArgument('localization_backend',default_value='rtabmap'),
        DeclareLaunchArgument('map_id',default_value=''),
        DeclareLaunchArgument('can_interface', description='Chassis CAN adapter resolved by serial'),
        driver,gate,
        ExecuteProcess(cmd=[sys.executable,str(root/'incident_recorder.py')],output='screen',additional_env={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}),
        Node(package='nav2_collision_monitor', executable='collision_monitor',
             name='collision_monitor', namespace='navigation_manual', output='screen',
             parameters=[str(root/'config/manual.yaml')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager', namespace='navigation_manual', output='screen',
             parameters=[{'autostart':True,'node_names':['collision_monitor']}]),
        RegisterEventHandler(OnProcessExit(target_action=driver,on_exit=[EmitEvent(event=Shutdown(reason='Scout driver exited'))])),
        RegisterEventHandler(OnProcessExit(target_action=gate,on_exit=[EmitEvent(event=Shutdown(reason='CAN output gate exited'))])),
        OpaqueFunction(function=optional_localizer),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(root.parent/'slam_stack/launch/stack.launch.py')),
            launch_arguments={'localization':'true','odometry':'hybrid','nav2':'false',
                              'database':LaunchConfiguration('database'),'localization_backend':LaunchConfiguration('localization_backend')}.items()),
        OpaqueFunction(function=nav2_bringup),
    ])
