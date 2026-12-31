RASKOG single tray model (2026-11-11)

Source: Vector-Wangel/XLeRobot, Apache-2.0 (LICENSE included).
Exact commit and SHA256: source.json and tray_model.json.
Modified: isolated bottom basket component, transformed to tray-local frame,
converted with the source URDF nonuniform scale (0.0009, 0.001, 0.0009).
Original STL and URDF are retained for reproducibility.

XLeRobot identifies IKEA RASKOG:
https://xlerobot.readthedocs.io/en/latest/hardware/hardware_intro/
IKEA current whole-cart size is 35 x 45 x 77 cm, NOT basket dimensions:
https://www.ikea.com/gb/en/p/raskog-trolley-beige-30629711/
The source raw mesh bottom basket measures 460.751 x 360.983 x 90.077
raw coordinate units. Source simulation applies 0.9 horizontal scaling,
yielding 414.676 x 324.885 x 90.077 mm. Neither value is a manufacturer
basket measurement. Product revision and real dimensions remain unverified.

Files:
  tray_bottom.stl: 1726 triangles, coordinates in METRES, rounded tapered rim
  tray.urdf: standalone visual + collision mesh, tray_link only
  tray_model.json: dimension/provenance metadata
  tray_mesh.json: indexed vertices/faces for viewers
  tray_preview.png: three views
  extract_tray.py: regenerate with Python + numpy
  preview_tray.py: regenerate preview with Python + numpy + cv2

Origin: bottom basket underside bounding-box center. X long, Y short, Z up.
No base_link transform is inferred. Do not use the whole mesh's convex hull:
that would fill the open basket. No collision geometry has been published to
MoveIt. Existing tray measurement and execution blockers remain in effect.
Before integration: confirm actual basket width/length/rim height and Piper
base center x/y, flange height above basket floor, and orientation relative
to basket. Also model wrist camera, gripper and equipment in the tray.
