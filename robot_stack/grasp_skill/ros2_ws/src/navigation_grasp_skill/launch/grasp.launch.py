import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('skill_root',default_value=os.environ.get('NAV_GRASP_ROOT',os.path.abspath('grasp_skill'))),
        DeclareLaunchArgument('allow_motion',default_value='false'),
        Node(package='navigation_grasp_skill',executable='grasp_server',output='screen',
             parameters=[{'skill_root':LaunchConfiguration('skill_root'),
                          'allow_motion':ParameterValue(LaunchConfiguration('allow_motion'),value_type=bool)}])])
