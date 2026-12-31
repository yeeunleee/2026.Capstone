"""One-frame tap on the server's synchronized color/depth callback (server.py Bridge.image_pair).
calibration.Calibration sets `listener` only while a capture waits for a frame; otherwise it is None and costs nothing."""
listener = None   # callable(color_bgr: HxWx3 uint8, depth: HxW uint16, header) or None
