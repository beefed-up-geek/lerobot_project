#!/usr/bin/env python3
"""
Gripper 6D pose tracker with live visualization.

Detects ArUco markers on gripper cubes, computes cube center pose,
then applies a fixed offset to get the gripper tip position.

Gripper is at (+11cm, 0cm, -3cm) from cube center in cube frame,
tilted 25 degrees forward (nose down around Y axis).

Coordinate system (robotics convention):
  +X: Forward (camera hole direction)
  +Y: Left
  +Z: Up

Marker assignments:
  ID 0:   Reference origin (flat on table)
  ID 1-4: Left gripper cube
  ID 5-8: Right gripper cube

Usage:
  python3 gripper_pose_tracker.py [--camera INDEX]
"""

import atexit
import argparse
import glob
import os
import signal
import threading
import time
import webbrowser

import cv2
import numpy as np
from flask import Flask, Response, render_template_string, jsonify

PORT = 8081
MARKER_SIZE = 0.036  # 36mm in meters
CUBE_HALF = 0.018    # 18mm, half of cube size

ORIGIN_ID = 0
LEFT_CUBE_IDS = {1, 2, 3, 4}
RIGHT_CUBE_IDS = {5, 6, 7, 8}

# ============================================================
# ArUco marker → Cube coordinate transformation
# ============================================================
# Each marker's ArUco axes (X+right, Y+up, Z+out) map to cube axes as:
#
# Face         | ArUco X+ → Cube | ArUco Y+ → Cube | ArUco Z+ → Cube
# -------------|-----------------|-----------------|------------------
# Right  (1/5) |  -X             |  +Z             |  +Y
# Back   (2/6) |  -Y             |  +Z             |  -X
# Left   (3/7) |  +X             |  +Z             |  -Y
# Top    (4/8) |  +Y             |  -X             |  +Z
#
# Rotation matrix columns = [ArUco_X_in_cube, ArUco_Y_in_cube, ArUco_Z_in_cube]
#
# Cube center offset from any marker in ArUco coords = (0, 0, -CUBE_HALF)

FACE_TO_CUBE_ROTATION = {
    # ID: rotation matrix (3x3), columns are ArUco X,Y,Z expressed in cube frame
    # Right face (ID 1, 5)
    1: np.array([[-1, 0, 0],
                 [ 0, 0, 1],
                 [ 0, 1, 0]], dtype=float),
    5: np.array([[-1, 0, 0],
                 [ 0, 0, 1],
                 [ 0, 1, 0]], dtype=float),
    # Back face (ID 2, 6)
    2: np.array([[ 0, 0,-1],
                 [-1, 0, 0],
                 [ 0, 1, 0]], dtype=float),
    6: np.array([[ 0, 0,-1],
                 [-1, 0, 0],
                 [ 0, 1, 0]], dtype=float),
    # Left face (ID 3, 7)
    3: np.array([[ 1, 0, 0],
                 [ 0, 0,-1],
                 [ 0, 1, 0]], dtype=float),
    7: np.array([[ 1, 0, 0],
                 [ 0, 0,-1],
                 [ 0, 1, 0]], dtype=float),
    # Top face (ID 4, 8)
    4: np.array([[ 0,-1, 0],
                 [ 1, 0, 0],
                 [ 0, 0, 1]], dtype=float),
    8: np.array([[ 0,-1, 0],
                 [ 1, 0, 0],
                 [ 0, 0, 1]], dtype=float),
}

# Cube center offset in ArUco marker frame (always 18mm behind marker surface)
CUBE_CENTER_OFFSET_ARUCO = np.array([[0], [0], [-CUBE_HALF]], dtype=float)

# ============================================================
# Cube center → Gripper tip transformation
# ============================================================
# Gripper tip is at (+11cm, 0cm, -3cm) from cube center in cube frame
GRIPPER_OFFSET_CUBE = np.array([[0.14], [0.0], [-0.045]], dtype=float)

# Gripper is tilted 25 degrees forward (nose down) around cube Y axis
GRIPPER_TILT_DEG = -25.0  # negative = nose down around Y
_tilt_rad = np.radians(GRIPPER_TILT_DEG)
GRIPPER_TILT_ROTATION = np.array([
    [np.cos(_tilt_rad),  0, np.sin(_tilt_rad)],
    [0,                  1, 0],
    [-np.sin(_tilt_rad), 0, np.cos(_tilt_rad)],
], dtype=float)  # Rotation around Y axis


def discover_cameras():
    working = []
    for dev in sorted(glob.glob("/dev/video*")):
        try:
            idx = int(dev.replace("/dev/video", ""))
        except ValueError:
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            ret, _ = cap.read()
            cap.release()
            if ret:
                working.append(idx)
    return working


def estimate_marker_pose(corners, camera_matrix, dist_coeffs):
    half = MARKER_SIZE / 2
    obj_points = np.array([
        [-half, half, 0], [half, half, 0],
        [half, -half, 0], [-half, -half, 0]
    ], dtype=np.float32)
    ok, rvec, tvec = cv2.solvePnP(
        obj_points, corners.astype(np.float32), camera_matrix, dist_coeffs)
    if ok:
        return rvec, tvec
    return None, None


def marker_to_cube_pose(marker_id, rvec, tvec):
    """
    Convert a marker's ArUco pose to the cube center pose in camera frame,
    with cube orientation in robotics convention.

    Returns: (cube_rvec, cube_tvec) in camera frame
    """
    if marker_id not in FACE_TO_CUBE_ROTATION:
        return None, None

    R_aruco, _ = cv2.Rodrigues(rvec)  # marker rotation in camera frame

    # Cube center position in camera frame
    cube_tvec = tvec + R_aruco @ CUBE_CENTER_OFFSET_ARUCO

    # Cube orientation: R_cube_in_cam = R_aruco_in_cam @ R_aruco_to_cube
    # R_aruco_to_cube transforms from ArUco frame to cube frame
    # But we want cube axes in camera frame:
    # R_cube_in_cam = R_aruco_in_cam @ inv(FACE_TO_CUBE_ROTATION)
    # Because FACE_TO_CUBE_ROTATION maps ArUco→Cube, so inv maps Cube→ArUco
    R_face = FACE_TO_CUBE_ROTATION[marker_id]
    R_cube = R_aruco @ R_face.T  # cube axes expressed in camera frame

    cube_rvec, _ = cv2.Rodrigues(R_cube)
    return cube_rvec, cube_tvec


def cube_to_gripper_pose(cube_rvec, cube_tvec):
    """
    Convert cube center pose to gripper tip pose in camera frame.

    Gripper is at (+11cm, 0cm, -3cm) from cube center in cube frame,
    tilted 25 degrees nose-down around cube Y axis.

    Returns: (gripper_rvec, gripper_tvec) in camera frame
    """
    R_cube, _ = cv2.Rodrigues(cube_rvec)

    # Gripper position: cube center + offset rotated to camera frame
    gripper_tvec = cube_tvec + R_cube @ GRIPPER_OFFSET_CUBE

    # Gripper orientation: cube rotation + 25deg tilt around Y
    R_gripper = R_cube @ GRIPPER_TILT_ROTATION
    gripper_rvec, _ = cv2.Rodrigues(R_gripper)

    return gripper_rvec, gripper_tvec


def relative_pose(ref_rvec, ref_tvec, target_rvec, target_tvec):
    """Compute target pose relative to reference frame."""
    R_ref, _ = cv2.Rodrigues(ref_rvec)
    R_target, _ = cv2.Rodrigues(target_rvec)
    rel_tvec = R_ref.T @ (target_tvec - ref_tvec)
    rel_R = R_ref.T @ R_target
    rel_rvec, _ = cv2.Rodrigues(rel_R)
    return rel_rvec, rel_tvec


def rotation_to_euler(rvec):
    """Convert rvec to euler angles (roll, pitch, yaw) in degrees."""
    R, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy > 1e-6:
        roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    else:
        roll = np.degrees(np.arctan2(-R[1, 2], R[1, 1]))
        pitch = np.degrees(np.arctan2(-R[2, 0], sy))
        yaw = 0
    return roll, pitch, yaw


def pose_to_dict(rvec, tvec):
    pos = tvec.flatten() * 100  # m → cm
    roll, pitch, yaw = rotation_to_euler(rvec)
    return {
        "x": round(float(pos[0]), 1),
        "y": round(float(pos[1]), 1),
        "z": round(float(pos[2]), 1),
        "roll": round(roll, 1),
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
    }


def draw_cube_axes(frame, rvec, tvec, camera_matrix, dist_coeffs, length=0.03):
    """Draw cube coordinate axes (X=red, Y=green, Z=blue) on frame."""
    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, length)


def draw_topdown_map(poses, width=300, height=300):
    """Draw a top-down 2D map of cube positions relative to origin."""
    img = np.ones((height, width, 3), dtype=np.uint8) * 30
    cx, cy = width // 2, height // 2
    scale = 4  # px per cm

    # Grid
    for i in range(-10, 11, 5):
        px = cx + i * scale
        py = cy + i * scale
        cv2.line(img, (px, 0), (px, height), (50, 50, 50), 1)
        cv2.line(img, (0, py), (width, py), (50, 50, 50), 1)

    # Origin
    cv2.drawMarker(img, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, "O", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # Cubes
    for name, color in [("left_gripper", (0, 255, 0)), ("right_gripper", (0, 140, 255))]:
        data = poses.get(name)
        if data and data.get("relative"):
            r = data["relative"]
            # Top-down: X=forward(up on screen), Y=left(left on screen)
            px = cx - int(r["y"] * scale)  # Y+ is left, screen left is -px
            py = cy - int(r["x"] * scale)  # X+ is forward, screen up is -py

            # Draw cube as rotated square
            cv2.circle(img, (px, py), 8, color, -1)
            cv2.circle(img, (px, py), 8, (255, 255, 255), 1)

            # Draw forward direction arrow
            if "yaw" in r:
                yaw_rad = np.radians(r["yaw"])
                arrow_len = 12
                ax = px - int(arrow_len * np.sin(yaw_rad))
                ay = py - int(arrow_len * np.cos(yaw_rad))
                cv2.arrowedLine(img, (px, py), (ax, ay), color, 2, tipLength=0.4)

            label = "L" if name == "left_gripper" else "R"
            cv2.putText(img, label, (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    cv2.putText(img, "Top-Down (cm)", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    cv2.putText(img, "+X fwd", (cx + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 200), 1)
    cv2.putText(img, "+Y left", (5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 0), 1)

    return img


class GripperPoseTracker:
    def __init__(self, video_index):
        self.video_index = video_index
        self.frame = None
        self.map_frame = None
        self.poses = {}
        self.lock = threading.Lock()
        self.running = True
        self.cap = None

        self.camera_matrix = np.array([
            [640, 0, 320], [0, 640, 240], [0, 0, 1]
        ], dtype=float)
        self.dist_coeffs = np.zeros(5)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(self.dictionary)

    def open(self):
        self.cap = cv2.VideoCapture(self.video_index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            return False
        for _ in range(10):
            self.cap.read()
        return True

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1)
                continue
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame, poses = self._process(frame)
            map_img = draw_topdown_map(poses)

            with self.lock:
                self.frame = frame
                self.map_frame = map_img
                self.poses = poses

    def _process(self, frame):
        corners, ids, _ = self.detector.detectMarkers(frame)
        poses = {"left_gripper": None, "right_gripper": None, "origin": None}

        if ids is None or len(ids) == 0:
            return frame, poses

        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Estimate pose for each detected marker
        marker_poses = {}
        for i, mid in enumerate(ids.flatten()):
            rvec, tvec = estimate_marker_pose(
                corners[i][0], self.camera_matrix, self.dist_coeffs)
            if rvec is not None:
                marker_poses[int(mid)] = (rvec, tvec)

        # Origin marker (ID 0)
        ref_rvec = ref_tvec = None
        if ORIGIN_ID in marker_poses:
            ref_rvec, ref_tvec = marker_poses[ORIGIN_ID]
            poses["origin"] = pose_to_dict(ref_rvec, ref_tvec)
            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                              ref_rvec, ref_tvec, 0.04)

        # For each gripper: marker → cube center → gripper tip
        for grip_name, cube_ids in [("left_gripper", LEFT_CUBE_IDS), ("right_gripper", RIGHT_CUBE_IDS)]:
            best_id = None
            best_area = 0
            for i, mid in enumerate(ids.flatten()):
                if int(mid) in cube_ids:
                    area = cv2.contourArea(corners[i][0])
                    if area > best_area:
                        best_area = area
                        best_id = int(mid)

            if best_id is None or best_id not in marker_poses:
                continue

            m_rvec, m_tvec = marker_poses[best_id]

            # Marker → Cube center
            cube_rvec, cube_tvec = marker_to_cube_pose(best_id, m_rvec, m_tvec)
            if cube_rvec is None:
                continue

            # Cube center → Gripper tip
            grip_rvec, grip_tvec = cube_to_gripper_pose(cube_rvec, cube_tvec)

            # Draw gripper axes (longer, thicker for visibility)
            cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                              grip_rvec, grip_tvec, 0.05)

            # Draw line from cube center to gripper tip
            color = (0, 255, 0) if grip_name == "left_gripper" else (0, 140, 255)
            cube_pt, _ = cv2.projectPoints(
                cube_tvec.reshape(1, 3), np.zeros(3), np.zeros(3),
                self.camera_matrix, self.dist_coeffs)
            grip_pt, _ = cv2.projectPoints(
                grip_tvec.reshape(1, 3), np.zeros(3), np.zeros(3),
                self.camera_matrix, self.dist_coeffs)
            p1 = (int(cube_pt[0][0][0]), int(cube_pt[0][0][1]))
            p2 = (int(grip_pt[0][0][0]), int(grip_pt[0][0][1]))
            cv2.line(frame, p1, p2, color, 2)
            cv2.circle(frame, p2, 5, color, -1)

            # Label at gripper tip
            label = "L-grip" if grip_name == "left_gripper" else "R-grip"
            cv2.putText(frame, f"{label} (ID:{best_id})", (p2[0] + 10, p2[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Compute relative pose to origin
            absolute = pose_to_dict(grip_rvec, grip_tvec)
            rel = None
            if ref_rvec is not None:
                rel_rvec, rel_tvec = relative_pose(
                    ref_rvec, ref_tvec, grip_rvec, grip_tvec)
                rel = pose_to_dict(rel_rvec, rel_tvec)

            poses[grip_name] = {
                "marker_id": best_id,
                "relative": rel,
                "absolute": absolute,
            }

        # Overlay text
        y = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        for name, color in [("left_gripper", (0, 255, 0)), ("right_gripper", (0, 140, 255))]:
            d = poses[name]
            if d and d.get("relative"):
                r = d["relative"]
                txt = f"{name}: x={r['x']:.0f} y={r['y']:.0f} z={r['z']:.0f}cm  R={r['roll']:.0f} P={r['pitch']:.0f} Y={r['yaw']:.0f}"
                cv2.putText(frame, txt, (10, y), font, 0.42, color, 1)
                y += 16
            elif d:
                cv2.putText(frame, f"{name}: visible (no origin)", (10, y), font, 0.42, color, 1)
                y += 16

        origin_txt = "Origin: detected" if poses["origin"] else "Origin: NOT visible"
        cv2.putText(frame, origin_txt, (10, y), font, 0.42, (0, 255, 255), 1)

        return frame, poses

    def get_frame(self):
        with self.lock:
            return self.frame

    def get_map(self):
        with self.lock:
            return self.map_frame

    def get_poses(self):
        with self.lock:
            return dict(self.poses)

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Cube Pose Tracker</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { background: #1a1a1a; color: #fff; font-family: monospace; padding: 16px; }
        h1 { text-align: center; margin-bottom: 16px; font-size: 20px; color: #aaa; }
        .main { display: flex; gap: 16px; justify-content: center; flex-wrap: wrap; }
        .cam-box, .map-box {
            background: #222; border: 1px solid #333; border-radius: 8px; overflow: hidden;
        }
        .cam-box .label, .map-box .label {
            padding: 6px 12px; font-size: 14px; background: #2a2a2a; border-bottom: 1px solid #333;
        }
        .cam-box img { display: block; width: 640px; height: 480px; object-fit: contain; }
        .map-box img { display: block; width: 300px; height: 300px; image-rendering: pixelated; }
        .side-panel { display: flex; flex-direction: column; gap: 16px; }
        .pose-box {
            background: #222; border: 1px solid #333; border-radius: 8px;
            padding: 12px; font-size: 12px; min-width: 300px;
        }
        .pose-box h3 { color: #aaa; margin-bottom: 8px; font-size: 13px; }
        .cube-info { margin-bottom: 10px; }
        .cube-info .title { font-weight: bold; margin-bottom: 2px; }
        .left .title { color: #0f0; }
        .right .title { color: #f90; }
        .val { color: #ccc; font-size: 11px; }
        .dim { color: #666; }
        .origin { color: #ff0; }
        .status { text-align: center; margin-top: 12px; font-size: 12px; color: #666; }
        .axes-legend { font-size: 10px; color: #888; margin-top: 6px; }
        .axes-legend span.ax { font-weight: bold; }
        .axes-legend .xc { color: #f44; }
        .axes-legend .yc { color: #4f4; }
        .axes-legend .zc { color: #66f; }
    </style>
</head>
<body>
    <h1>Gripper 6D Pose Tracker</h1>
    <div class="main">
        <div class="cam-box">
            <div class="label">Bird-eye Camera</div>
            <img src="/stream/camera" alt="camera">
        </div>
        <div class="side-panel">
            <div class="map-box">
                <div class="label">Top-Down Map</div>
                <img src="/stream/map" alt="map">
            </div>
            <div class="pose-box">
                <h3>Gripper Pose (relative to Origin ID:0)</h3>
                <div class="axes-legend">
                    Axes: <span class="ax xc">X</span>=forward
                    <span class="ax yc">Y</span>=left
                    <span class="ax zc">Z</span>=up
                </div>
                <hr style="border-color:#333; margin:6px 0;">
                <div id="pose-data">Waiting...</div>
            </div>
        </div>
    </div>
    <div class="status">http://localhost:{{ port }} | Press Ctrl+C to stop</div>
    <script>
        function fmt(v) { return v !== undefined ? v.toFixed(1) : '?'; }
        function updatePoses() {
            fetch('/api/poses')
                .then(r => r.json())
                .then(data => {
                    let html = '';
                    for (const [name, label, cls] of [['left_gripper','Left Grip Tip','left'],['right_gripper','Right Grip Tip','right']]) {
                        const d = data[name];
                        html += '<div class="cube-info ' + cls + '">';
                        html += '<div class="title">' + label + '</div>';
                        if (d && d.relative) {
                            const r = d.relative;
                            html += '<div class="val">';
                            html += 'pos: ' + fmt(r.x) + ', ' + fmt(r.y) + ', ' + fmt(r.z) + ' cm<br>';
                            html += 'rot: R=' + fmt(r.roll) + ' P=' + fmt(r.pitch) + ' Y=' + fmt(r.yaw) + ' deg<br>';
                            html += '<span class="dim">marker: ID ' + d.marker_id + '</span>';
                            html += '</div>';
                        } else if (d) {
                            html += '<div class="val">visible (no origin ref)<br><span class="dim">marker: ID ' + d.marker_id + '</span></div>';
                        } else {
                            html += '<div class="dim">not visible</div>';
                        }
                        html += '</div>';
                    }
                    html += '<div class="origin">' + (data.origin ? 'Origin ID:0 detected' : 'Origin ID:0 NOT visible') + '</div>';
                    document.getElementById('pose-data').innerHTML = html;
                })
                .catch(() => {});
            setTimeout(updatePoses, 150);
        }
        updatePoses();
    </script>
</body>
</html>
"""

app = Flask(__name__)
tracker = None


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, port=PORT)


@app.route("/stream/camera")
def stream_camera():
    def generate():
        while True:
            frame = tracker.get_frame() if tracker else None
            if frame is not None:
                _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            time.sleep(0.033)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream/map")
def stream_map():
    def generate():
        while True:
            img = tracker.get_map() if tracker else None
            if img is not None:
                _, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            time.sleep(0.1)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/poses")
def api_poses():
    if tracker:
        return jsonify(tracker.get_poses())
    return jsonify({})


def main():
    global tracker

    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=None, help="Video index for bird-eye camera")
    args = parser.parse_args()

    if args.camera is not None:
        cam_idx = args.camera
    else:
        print("Scanning for cameras...")
        indices = discover_cameras()
        if not indices:
            print("[ERROR] No cameras found.")
            return
        print(f"Found: {[f'/dev/video{i}' for i in indices]}")
        cam_idx = indices[-1]
        print(f"Using /dev/video{cam_idx} (override with --camera INDEX)")

    print(f"\nStarting gripper pose tracker on /dev/video{cam_idx}...")
    tracker = GripperPoseTracker(cam_idx)
    if not tracker.open():
        print(f"[ERROR] Cannot open /dev/video{cam_idx}")
        return
    tracker.start()

    def cleanup():
        print("\nReleasing camera...")
        tracker.stop()

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))

    print(f"Opening http://localhost:{PORT} in Chrome...")
    print("Press Ctrl+C to stop\n")

    threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True)


if __name__ == "__main__":
    main()
