SCOUT Mini standard-wheel (skid-steer) environment
Ubuntu 24.04 arm64 / ROS 2 Jazzy / Python 3.12

Activate:
  source ~/capstone_release/robot_stack/scout/activate.bash
Rebuild:
  ~/capstone_release/robot_stack/scout/scripts/build.bash

Hardware steps (not run during environment setup):
  ~/capstone_release/robot_stack/scout/scripts/can-up.bash
  candump can0
Start driver only when ready for hardware control:
  ~/capstone_release/robot_stack/scout/scripts/start-base.bash

The driver may enable CAN command mode. Do not run it alongside another controller.
No robot driver or motion command was executed during setup.

.venv uses system-site-packages to access apt-installed ROS dependencies.
C++ SDK and driver are built in ros2_ws, not installed as Python modules.
Asio 1.28.1 headers were extracted from Ubuntu libasio-dev into deps/local.
Upstream repositories and exact revisions are recorded in sources.lock.json.
Jazzy compatibility was verified by build and import/launch-description checks;
hardware communication and driving have not been tested.
