"""Derive robot settings from the installed Nav2 defaults; never edit /opt/ros."""
from pathlib import Path
import copy, hashlib, json
import yaml

ROOT = Path(__file__).resolve().parent
source = ROOT / 'upstream/nav2_params.yaml'
original = yaml.safe_load(source.read_text())
config = copy.deepcopy(original)
def params(name):
    return config[name]['ros__parameters']

footprint = '[[0.31193,0.36],[0.31193,-0.36],[-0.31193,-0.36],[-0.31193,0.36]]'
depth = dict(topic='/navigation/depth_cloud', data_type='PointCloud2', marking=True,
             clearing=True, min_obstacle_height=0.08, max_obstacle_height=1.5,
             obstacle_min_range=0.25, obstacle_max_range=3.5,
             raytrace_min_range=0.25, raytrace_max_range=4.0,
             expected_update_rate=0.5)
for name, layer in [('local_costmap', 'voxel_layer'), ('global_costmap', 'obstacle_layer')]:
    p = config[name][name]['ros__parameters']
    p.pop('robot_radius', None)
    p.update(footprint=footprint, footprint_padding=0.03, transform_tolerance=0.3)
    p[layer].pop('scan', None)
    # depth_clear: same cloud, clearing only, floor points kept. The height filter runs before raytracing, so
    # without it rays only reach obstacle points and marks left on empty floor (people, moved objects) never clear.
    floor=dict(copy.deepcopy(depth),marking=False,clearing=True,min_obstacle_height=-0.5)
    p[layer].update(observation_sources='depth depth_clear', depth=copy.deepcopy(depth), depth_clear=floor)
    p['static_layer']['map_topic'] = '/map_nav'   # /map with depth-noise speckles removed (map_filter.py, launched by navigation.launch.py)
    if name == 'local_costmap':
        p.update(width=4, height=4)
        p[layer].update(z_resolution=0.1, z_voxels=16, max_obstacle_height=1.5)

params('planner_server')['GridBased'].update(allow_unknown=False, tolerance=0.15)
# wider berth from walls / inner corners (2026-12-03): slower cost fall-off over 1.0 m, planner weighs cost more
config['global_costmap']['global_costmap']['ros__parameters']['inflation_layer'].update(inflation_radius=1.0, cost_scaling_factor=2.0)
params('controller_server').update(odom_topic='/odom')
params('controller_server')['progress_checker'].update(required_movement_radius=0.1, movement_time_allowance=15.0)
# Planner: position-only Smac 2D (A*, smoothed). Scout turns in place, so no turning-radius lattice.
# Previous Lattice + RPP setup: git tag before-planner-mppi.
params('planner_server')['GridBased']={'plugin': 'navigation_rpp_debug::PositionGoalPlanner2D', 'tolerance': 0.15,
    'downsample_costmap': False, 'downsampling_factor': 1, 'allow_unknown': False, 'max_iterations': 1000000,
    'max_on_approach_iterations': 1000, 'max_planning_time': 2.0, 'cost_travel_multiplier': 3.0,
    'use_final_approach_orientation': False,
    'smoother': {'max_iterations': 1000, 'w_smooth': 0.3, 'w_data': 0.2, 'tolerance': 1e-10}}
# Controller: custom RPP (git tag before-planner-mppi) with the object-mission sim values (mission_sim v4):
# min approach / regulated speed 0.04. Rotate-to-heading threshold 10 deg -> 35 deg (2026-12-03): 10 deg made the robot
# stop and pivot on every small heading change of the 1 Hz replanned grid path (drive-turn-drive); smaller errors are
# now corrected by curvature while driving.
# MPPI + RotationShim setup: git tag before-v4-real.
# desired_linear_vel / rotate_to_heading_angular_vel are rewritten per goal by control_center/point_speed.py.
params('controller_server')['FollowPath']={'plugin': 'navigation_rpp_debug::RegulatedPurePursuitController', 'desired_linear_vel': 0.1,
    'lookahead_dist': 0.5, 'min_lookahead_dist': 0.2, 'max_lookahead_dist': 0.6, 'lookahead_time': 1.5,
    'rotate_to_heading_angular_vel': 0.2, 'transform_tolerance': 0.3, 'use_velocity_scaled_lookahead_dist': False,
    'min_approach_linear_velocity': 0.04, 'approach_velocity_scaling_dist': 0.5, 'use_collision_detection': True,
    'max_allowed_time_to_collision_up_to_carrot': 2.0, 'use_regulated_linear_velocity_scaling': True,
    'use_cost_regulated_linear_velocity_scaling': True, 'cost_scaling_dist': 0.6, 'cost_scaling_gain': 1.0,
    'inflation_cost_scaling_factor': 3.0, 'regulated_linear_scaling_min_radius': 0.5, 'regulated_linear_scaling_min_speed': 0.04,
    'use_rotate_to_heading': True, 'rotate_to_heading_min_angle': 0.6, 'max_angular_accel': 0.5, 'allow_reversing': False,
    'position_goal_only': True}
params('controller_server')['progress_checker'].update(plugin='nav2_controller::PoseProgressChecker',required_movement_angle=.15)
params('bt_navigator')['plugin_lib_names']=['navigation_input_wait_bt_node']
params('bt_navigator')['default_nav_to_pose_bt_xml']=str(ROOT/'config/navigate_safe.xml')
params('bt_navigator')['error_code_names']=['compute_path_error_code','follow_path_error_code','spin_error_code']   # recovery Spin (2026-11-27)
params('bt_navigator')['default_nav_through_poses_bt_xml']=str(ROOT/'config/navigate_through_safe.xml')
# spin: the object mission's in-place facing turn (drive_gate forwards it like FollowPath). No backup: reverse is gated off.
params('behavior_server')['behavior_plugins']=[p for p in params('behavior_server')['behavior_plugins'] if p!='backup']
params('behavior_server')['behavior_plugins'].append('fine_drive_on_heading')
params('behavior_server')['fine_drive_on_heading']={'plugin': 'navigation_rpp_debug::FineDriveOnHeading'}
params('behavior_server')['behavior_plugins'].append('fine_spin')
params('behavior_server')['fine_spin']={'plugin': 'navigation_rpp_debug::FineSpin'}
params('controller_server')['general_goal_checker']={'plugin': 'nav2_controller::PositionGoalChecker', 'xy_goal_tolerance': 0.5, 'stateful': True}
params('behavior_server').update(max_rotational_vel=0.2, min_rotational_vel=0.1, rotational_acc_lim=0.3)
params('velocity_smoother').update(odom_topic='/odom', max_velocity=[0.1,0.0,0.2],
    min_velocity=[0.0,0.0,-0.2], max_accel=[0.2,0.0,0.5], max_decel=[-0.2,0.0,-0.5])   # yaw 0.3 -> 0.5 (2026-12-03)
cm = params('collision_monitor')
cm.update(base_frame_id='base_link', observation_sources=['depth'], source_timeout=0.5)
cm.pop('scan', None)
cm['depth'] = dict(type='pointcloud', topic='/navigation/collision_cloud', min_height=0.08,
                   max_height=1.5, enabled=True)
cm['FootprintApproach']['footprint_topic'] = 'local_costmap/published_footprint'
# navigation_launch also starts docking. Keep its commands on the same monitored chain.
params('docking_server')['controller'].update(v_linear_min=0.05, v_linear_max=0.1)
for name in ['controller_server','behavior_server','velocity_smoother','collision_monitor','docking_server']:
    params(name)['enable_stamped_cmd_vel'] = False

def changes(a, b, path=''):
    out=[]
    for key in sorted(set(a)|set(b)):
        p=f'{path}.{key}' if path else key
        if isinstance(a.get(key),dict) and isinstance(b.get(key),dict):
            out.extend(changes(a[key],b[key],p))
        elif a.get(key)!=b.get(key):
            out.append(dict(parameter=p, original=a.get(key), scout=b.get(key)))
    return out
(ROOT/'config').mkdir(exist_ok=True)
(ROOT/'config/scout.yaml').write_text('# Generated from installed Nav2 defaults by build_config.py\n'+yaml.safe_dump(config,sort_keys=False))
(ROOT/'config/changes.json').write_text(json.dumps(dict(upstream_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),changes=changes(original,config)),indent=2)+'\n')
print('Generated Scout parameters; position-only Smac 2D planning, RPP tracking, spin for object facing')
