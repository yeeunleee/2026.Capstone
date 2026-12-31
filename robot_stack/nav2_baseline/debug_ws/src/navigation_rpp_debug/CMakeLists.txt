cmake_minimum_required(VERSION 3.5)
project(navigation_rpp_debug)

find_package(ament_cmake REQUIRED)
find_package(angles REQUIRED)
find_package(nav2_common REQUIRED)
find_package(nav2_behaviors REQUIRED)
find_package(nav2_core REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(nav2_util REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav2_smac_planner REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

nav2_package()
set(CMAKE_CXX_STANDARD 17)

include_directories(
  include
)

set(dependencies
  rclcpp
  geometry_msgs
  std_msgs
  sensor_msgs
  nav2_behaviors
  nav2_smac_planner
  nav2_costmap_2d
  pluginlib
  nav_msgs
  angles
  nav2_util
  nav2_core
  tf2
  tf2_geometry_msgs
)

set(library_name navigation_rpp_debug)

add_library(${library_name} SHARED
        src/regulated_pure_pursuit_controller.cpp
        src/collision_checker.cpp
        src/fine_drive_on_heading.cpp
        src/parameter_handler.cpp
        src/path_handler.cpp
        src/position_goal_planner.cpp
        src/position_goal_planner_2d.cpp
        src/collision_event.cpp)

ament_target_dependencies(${library_name}
  ${dependencies}
)

install(TARGETS ${library_name}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  set(ament_cmake_copyright_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
  add_subdirectory(test)
endif()

ament_export_include_directories(include)
ament_export_libraries(${library_name})
ament_export_dependencies(${dependencies})

pluginlib_export_plugin_description_file(nav2_core navigation_rpp_debug.xml)

ament_package()

