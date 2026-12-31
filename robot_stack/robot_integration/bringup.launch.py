"""Composable bringup: existing camera/localization are not started twice."""
import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():
    root=Path(os.environ['NAV_INTEGRATION_ROOT']); nav=root.parent
    args=[DeclareLaunchArgument('start_perception',default_value='true'),
          DeclareLaunchArgument('start_navigation',default_value='false'),
          DeclareLaunchArgument('start_grasp',default_value='false')]
    # Use child run scripts so each component retains its environment and lock.
    for flag, folder, command in [('start_perception','detection_skill','start'),
                                  ('start_navigation','nav2_baseline','navigation'),
                                  ('start_grasp','grasp_skill','server')]:
        args.append(ExecuteProcess(cmd=['bash',str(nav/folder/'run.bash'),command],
                                   condition=IfCondition(LaunchConfiguration(flag)),output='screen'))
    args.append(ExecuteProcess(cmd=['python3',str(root/'supervisor.py')],output='screen'))
    return LaunchDescription(args)
