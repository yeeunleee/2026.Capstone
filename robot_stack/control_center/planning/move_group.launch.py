"""Planning-only server. Does not enable motors or execute trajectories.
Installation geometry must be added before deployment validation is marked.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import math
from launch import LaunchDescription
from launch_ros.actions import Node

ROOT=Path(__file__).resolve().parents[1]

def generate_launch_description():
    robot=ET.parse(ROOT/'models/piper.urdf').getroot()
    meshroot=ROOT.parents[1]/'rgbd_capture/models/piper_visual/piper/meshes'
    for mesh in robot.iter('mesh'):
        name=Path(mesh.attrib['filename']).stem
        path=meshroot/(name+'.stl')
        if not path.exists():raise FileNotFoundError(path)
        mesh.set('filename',path.as_uri())
    # Conservative planning limits: low speed, gripper unchanged.
    limits={}
    for i in range(1,7):
        j=robot.find(f"joint[@name='joint{i}']");limit=j.find('limit')
        limit.set('velocity',str(math.radians(8)))
        if i==6:
            limit.set('lower',str(-math.radians(120)));limit.set('upper',str(math.radians(120)))
        limits[f'joint{i}']={'has_velocity_limits':True,'max_velocity':math.radians(8),'has_acceleration_limits':True,'max_acceleration':math.radians(10)}
    semantic=ET.Element('robot',name='piper');group=ET.SubElement(semantic,'group',name='piper_arm')
    ET.SubElement(group,'chain',base_link='base_link',tip_link='link6')
    for j in robot.findall('joint'):
        ET.SubElement(semantic,'disable_collisions',link1=j.find('parent').get('link'),link2=j.find('child').get('link'),reason='Adjacent')
    urdf=ET.tostring(robot,encoding='unicode');srdf=ET.tostring(semantic,encoding='unicode')
    params={'robot_description':urdf,'robot_description_semantic':srdf,
        'robot_description_planning':{'joint_limits':limits},
        'planning_pipelines':['ompl'],'default_planning_pipeline':'ompl',
        'ompl':{'planning_plugins':['ompl_interface/OMPLPlanner'],
            'request_adapters':['default_planning_request_adapters/ResolveConstraintFrames','default_planning_request_adapters/ValidateWorkspaceBounds','default_planning_request_adapters/CheckStartStateBounds','default_planning_request_adapters/CheckStartStateCollision'],
            'response_adapters':['default_planning_response_adapters/AddTimeOptimalParameterization','default_planning_response_adapters/ValidateSolution'],
            'planner_configs':{'RRTConnect':{'type':'geometric::RRTConnect','range':0.0}},
            'piper_arm':{'planner_configs':['RRTConnect'],'longest_valid_segment_fraction':.005}},
        'allow_trajectory_execution':False,
        'disable_capabilities':'move_group/MoveGroupMoveAction move_group/MoveGroupExecuteTrajectoryAction','publish_robot_description':True,'publish_robot_description_semantic':True,
        'publish_planning_scene':True,'publish_geometry_updates':True,'publish_state_updates':True,'publish_transforms_updates':True}
    return LaunchDescription([
        Node(package='robot_state_publisher',executable='robot_state_publisher',parameters=[{'robot_description':urdf}],output='screen'),
        Node(package='moveit_ros_move_group',executable='move_group',parameters=[params],output='screen')])
