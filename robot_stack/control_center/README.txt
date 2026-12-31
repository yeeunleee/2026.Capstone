SCOUT Control Center
URL: http://127.0.0.1:8080 (ZeroTier clients)
Local: http://127.0.0.1:8080
Wi-Fi: use the board current Wi-Fi IP, port 8080.
Access code: cat ~/capstone_release/robot_stack/control_center/.access-code

Start camera: ./camera.bash
Start dashboard: ./run.bash
SCOUT base driver must run separately with the correct CAN interface.
The dashboard never automatically starts a base driver or activates motion.
User service management:
  systemctl --user start scout-dashboard.service scout-camera.service
  systemctl --user stop scout-dashboard.service scout-camera.service
  journalctl --user -u scout-dashboard.service -f
Services are started now but NOT enabled for automatic boot/login.

Control:
Login, confirm chassis normal/CAN mode, then enable control.
Hold direction buttons or W/A/S/D or arrow keys. Release stops.
Space or the red stop button stops and releases control.
Speed limited to 0.2 m/s and 0.4 rad/s server-side (UI turn 0.25).
350 ms command timeout, stale chassis/fault/RC mode disarms.
Another /cmd_vel publisher prevents arming; stop it before browser control.
Use a physical emergency stop if network or host fails. Application watchdog
requires a running server and functioning ROS/CAN link; it is not a certified
hardware emergency stop or protection against server/driver process failure.

Camera depth is visualized in a fixed 0-5m range; black is invalid depth.
Depth is aligned to the RGB optical frame with align_depth.enable=true.
Driver enable_sync=true. Exact-time message_filters pairing is used; both images and overlay are
returned atomically and decoded together in the browser.

For read-only measurements, open RGB-D → 거리 측정 in the operator console.
The measurement service reuses the dashboard login and the existing ROS camera feeds.
From the navigation directory, start it with:
  source scout/activate.bash
  python -B control_center/rgbd_measurement.py --host 127.0.0.1

HTTP is intended for trusted LAN or encrypted ZeroTier only. Do not expose
port 8080 to the public Internet. Access code is local and not in source control.

Verified: safety unit tests, authenticated APIs, actual ROS chassis status,
RGB and depth JPEG frame retrieval. Browser automation host unavailable;
visual browser layout and real movement have not been tested.

Piper panel:
Reads standard feedback IDs 0x2A1-0x2A8 from can4 using a receive-only
SocketCAN socket. No Piper SDK connection, enable, gripper or motion command.
CAN ID filter excludes extended/RTR frames; 0x20000000 is not in its mask.
Joint unit 0.001 degree; XYZ unit 0.001 mm per local vendor protocol.
URDF source copied from rgbd_capture/models/piper_visual/piper/urdf/piper_description.urdf.
FK visualization represents joint origins and flange frame, not a mesh or
collision model. Arm base mounting and wrist-camera extrinsic calibration
are not applied. Controller-reported end pose and URDF flange have potentially
different reference points; displayed separately, no equivalence asserted.
Default-pose capture stores J1-J6 with URDF hash only after fresh, normal,
stationary feedback. Saving does not move or hold the arm. Return-to-default
trajectory planning/execution and collision checking are not implemented.
No default pose has been chosen automatically. Browser visual QA unavailable.

Return-to-default workflow (current status):
Web preview returns a quintic joint interpolation with sampled URDF frames.
This is explicitly display-only until all validation prerequisites pass.
Actual planning integration: /plan_kinematic_path (MoveIt GetMotionPlan).
Execution integration: /piper_controller/follow_joint_trajectory.
No Piper motor enable, SDK session or direct CAN transmit is implemented.
The trajectory controller must be provided and tested separately; the old
Piper ROS topic controller is NOT a FollowJointTrajectory action server.
Current machine has no MoveIt packages or trajectory action server.
Install package prerequisites: planning/install-dependencies.bash
Planning-only launch: planning/start-planner.bash (not hardware-verified).
Restart scout-dashboard.service after installing message packages.
Arm-only planning configuration is provided; it is NOT the complete mobile
robot, camera, gripper, payload or environmental collision model.
Do not flip planning/validation.json flags just to unlock execution. They
represent real measured geometry and validated controller stop behavior.
Existing hand-eye calibration is unverified. Actual motion has NOT been tested.
Plan ownership, 30s validity, current-start/target consistency, joint limits,
8deg/s sampled speed limit, base-stationary and arm mode checks are enforced.
During execution browser heartbeat loss, faults, mode changes and base motion
request action cancellation. The external controller must stop on cancellation
and protect against loss of this application itself; the physical E-stop is
still required. Arrival requires measured <0.5deg error and stationary feedback.
Movement cannot be guaranteed from every pose or through unseen obstacles.
Tests cover blockers, previews, trajectory validation and stale/changed plans;
no real MoveIt planning/action execution or browser UI was available to test.

MoveIt installed and connected (2026-11-10):
Planning server: systemctl --user status scout-planner.service
Current and saved default poses passed arm-only GetStateValidity checks.
A real RRTConnect + time parameterization + ValidateSolution plan was computed
from measured joints to the saved default; no execution was performed.
Planning previews now use MoveIt when connected, even if execution remains
blocked by installation/controller validation. Display-only interpolation is
used only when no planner is connected.
MoveGroupMoveAction and MoveGroupExecuteTrajectoryAction capabilities are
disabled in this planning-only service. No automatic start at boot was enabled.
Camera TF tree remains disconnected from the arm until mounting extrinsic is
verified. No assumption is made that the scene is empty or collision-free.
At last check the SCOUT base driver was not running, so base-stationary
feedback was unavailable. Preview is permitted; hardware execution is not.

Mounting clarification (user confirmed):
Piper is fixed to a separate FLOOR STAND, not mounted on SCOUT.
planning/mount.json records the topology with unknown dimensions left null.
SCOUT stationary feedback is not a dependency for this fixed arm.
SCOUT control and stationary-arm planning are independent; the global Stop
button still stops SCOUT and requests cancellation of any arm action.
No stand/floor/workbench dimensions were invented. Ground and stand collision
geometry remain unverified until physical measurements are supplied.

CORRECTION after user photograph and clarification:
Piper is mounted on SCOUT via the tray/support structure, not an independent
floor stand. Mounting mode is MOBILE again. SCOUT stationary feedback and
manual-control release are mandatory for arm execution. Earlier fixed-stand
notes above are superseded. Saved default joint angles are unchanged.
Primary obstacles identified by user: the two side tray lips. Dimensions are
unknown and explicitly null in planning/tray_geometry.json. The current
MoveIt arm-only plan does not yet include these lips. Scene and mounting
validation remain false. No geometry was inferred metrically from a photo.
