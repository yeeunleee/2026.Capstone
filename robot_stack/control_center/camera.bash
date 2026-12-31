#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source ../scout/activate.bash
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$PWD/../nav2_baseline/config/dds_large_images.xml}"
: "${RS_SERIAL:?Set RS_SERIAL to the RealSense serial before starting the camera}"
exec ros2 launch realsense2_camera rs_launch.py serial_no:=_${RS_SERIAL} enable_color:=true enable_depth:=true align_depth.enable:=true enable_sync:=true rgb_camera.color_profile:=640x480x30 depth_module.depth_profile:=640x480x30 temporal_filter.enable:=true config_file:=$(pwd)/realsense_filters.yaml
