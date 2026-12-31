"""Mapping-time teleoperation: no map, odometry, camera, localizer or Nav2 server."""
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess,RegisterEventHandler,EmitEvent
from launch.events import Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    root=Path(__file__).resolve().parents[1]
    driver=Node(package='scout_base',executable='scout_base_node',name='scout_can_driver',output='screen',
        parameters=[{'port_name':LaunchConfiguration('can_interface'),'is_scout_mini':True,
                     'is_omni_wheel':False,'odom_topic_name':'/scout_driver/odom'}],
        remappings=[('/cmd_vel','/scout_driver/cmd_vel'),('/tf','/scout_driver/tf'),
                    ('/tf_static','/scout_driver/tf_static'),('/light_control','/scout_driver/light_control')],
        sigterm_timeout='2',sigkill_timeout='2')
    gate=ExecuteProcess(cmd=[sys.executable,str(root/'drive_gate.py'),'--ros-args','-p',
        ['can_interface:=',LaunchConfiguration('can_interface')],'-p','standalone_manual:=true'],output='screen')
    return LaunchDescription([DeclareLaunchArgument('can_interface'),driver,gate,
        RegisterEventHandler(OnProcessExit(target_action=driver,on_exit=[EmitEvent(event=Shutdown(reason='Manual driver exited'))])),
        RegisterEventHandler(OnProcessExit(target_action=gate,on_exit=[EmitEvent(event=Shutdown(reason='Manual gate exited'))]))])
