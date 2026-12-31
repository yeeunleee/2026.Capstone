"""Official Nav2 bringup, isolated command namespace, existing RTAB-Map inputs."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import PushRosNamespace, SetRemap
import sys

def generate_launch_description():
    root=Path(__file__).resolve().parents[1]
    upstream=Path(get_package_share_directory('nav2_bringup'))/'launch/navigation_launch.py'
    # Hardware output is attached only by localization.launch.py through drive_gate.
    # Global scoped remaps precede the upstream /tf -> tf rules (first match wins).
    return LaunchDescription([
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('map_filter', default_value='true', description='Remove obstacle speckles from /map for Nav2 (false: relay unchanged)'),
        # Nav2's static layer reads /map_nav (build_config.py); the control center keeps the raw /map.
        ExecuteProcess(cmd=[sys.executable, '-B', str(root/'map_filter.py'), '--ros-args', '-p', ['enabled:=', LaunchConfiguration('map_filter')]],
                       output='screen', respawn=True, respawn_delay=2.0),
        GroupAction([
            PushRosNamespace('nav2_baseline'),
            SetRemap(src='/tf',dst='/tf'), SetRemap(src='/tf_static',dst='/tf_static'),
            # Docking is unused by point goals, but must not bypass smoothing/monitoring.
            SetRemap(src='docking_server:cmd_vel',dst='cmd_vel_nav'),
            IncludeLaunchDescription(PythonLaunchDescriptionSource(str(upstream)), launch_arguments={
                'namespace':'nav2_baseline', 'params_file':str(root/'config/scout.yaml'),
                'use_composition':'False', 'use_respawn':'False',
                'autostart':LaunchConfiguration('autostart'),
                'use_sim_time':LaunchConfiguration('use_sim_time'),
            }.items()),
        ]),
    ])
