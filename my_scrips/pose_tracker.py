#!/usr/bin/env python3
"""
ArUco cube 6D pose tracker with live visualization.

Detects all ArUco markers from the bird-eye camera, computes 6D pose
of each gripper cube relative to the ID:0 origin marker, and displays:
  - Camera feed with marker overlays and axes
  - Top-down 2D map showing cube positions relative to origin
  - Real-time 6D pose data panel

Marker assignments:
  ID 0:   Reference origin (on table)
  ID 1-4: Left gripper cube
  ID 5-8: Right gripper cube

Usage:
  python3 pose_tracker.py [--camera INDEX]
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
MARKER_SIZE = 0.036  # 36mm

ORIGIN_ID = 0
LEFT_CUBE_IDS = {1, 2, 3, 4}
RIGHT_CUBE_IDS = {5, 6, 7, 8}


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


def relative_pose(ref_rvec, ref_tvec, target_rvec, target_tvec):
    ref_rmat, _ = cv2.Rodrigues(ref_rvec)
    target_rmat, _ = cv2.Rodrigues(target_rvec)
    rel_tvec = ref_rmat.T @ (target_tvec - ref_tvec)
    rel_rmat = ref_rmat.T @ target_rmat
    rel_rvec, _ = cv2.Rodrigues(rel_rmat)
    return rel_rvec, rel_tvec


def pose_to_dict(rvec, tvec):
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rmat)[0]
    pos = tvec.flatten() * 100
    return {
        "x": round(float(pos[0]), 1),
        "y": round(float(pos[1]), 1),
        "z": round(float(pos[2]), 1),
        "rx": round(float(angles[0]), 1),
        "ry": round(float(angles[1]), 1),
        "rz": round(float(angles[2]), 1),
    }


def draw_topdown_map(poses, width=300, height=300):
    """Draw a top-down 2D map of cube positions relative to origin."""
    img = np.ones((height, width, 3), dtype=np.uint8) * 30

    cx, cy = width // 2, height // 2
    scale = 4  # pixels per cm

    # Grid lines
    for i in range(-10, 11, 5):
        px = cx + i * scale
        py = cy + i * scale
        cv2.line(img, (px, 0), (px, height), (50, 50, 50), 1)
        cv2.line(img, (0, py), (width, py), (50, 50, 50), 1)

    # Origin cross
    cv2.drawMarker(img, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, "O", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    # Draw cubes
    for name, color in [("left_cube", (0, 255, 0)), ("right_cube", (0, 140, 255))]:
        data = poses.get(name)
        if data and data.get("relative"):
            r = data["relative"]
            px = cx + int(r["x"] * scale)
            py = cy - int(r["y"] * scale)  # invert Y for screen coords
            cv2.circle(img, (px, py), 8, color, -1)
            cv2.circle(img, (px, py), 8, (255, 255, 255), 1)
            label = "L" if name == "left_cube" else "R"
            cv2.putText(img, label, (px + 10, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # Labels
    cv2.putText(img, "Top-Down View (cm)", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    return img


class PoseTracker:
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
        poses = {"left_cube": None, "right_cube": None, "origin": None}

        if ids is None or len(ids) == 0:
            return frame, poses

        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        marker_poses = {}
        for i, mid in enumerate(ids.flatten()):
            rvec, tvec = estimate_marker_pose(
                corners[i][0], self.camera_matrix, self.dist_coeffs)
            if rvec is not None:
                marker_poses[int(mid)] = (rvec, tvec)
                cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                  rvec, tvec, 0.02)

        ref_rvec = ref_tvec = None
        if ORIGIN_ID in marker_poses:
            ref_rvec, ref_tvec = marker_poses[ORIGIN_ID]
            poses["origin"] = pose_to_dict(ref_rvec, ref_tvec)

        for cube_name, cube_ids in [("left_cube", LEFT_CUBE_IDS), ("right_cube", RIGHT_CUBE_IDS)]:
            best_id = None
            best_area = 0
            for i, mid in enumerate(ids.flatten()):
                if int(mid) in cube_ids:
                    area = cv2.contourArea(corners[i][0])
                    if area > best_area:
                        best_area = area
                        best_id = int(mid)

            if best_id is not None and best_id in marker_poses:
                c_rvec, c_tvec = marker_poses[best_id]
                absolute = pose_to_dict(c_rvec, c_tvec)
                rel = None
                if ref_rvec is not None:
                    r_rvec, r_tvec = relative_pose(ref_rvec, ref_tvec, c_rvec, c_tvec)
                    rel = pose_to_dict(r_rvec, r_tvec)
                poses[cube_name] = {
                    "marker_id": best_id,
                    "relative": rel,
                    "absolute": absolute,
                }

        # Overlay text on frame
        y = 20
        font = cv2.FONT_HERSHEY_SIMPLEX
        for name, color in [("left_cube", (0, 255, 0)), ("right_cube", (0, 140, 255))]:
            d = poses[name]
            if d and d.get("relative"):
                r = d["relative"]
                txt = f"{name}: x={r['x']:.0f} y={r['y']:.0f} z={r['z']:.0f}cm  rx={r['rx']:.0f} ry={r['ry']:.0f} rz={r['rz']:.0f}"
                cv2.putText(frame, txt, (10, y), font, 0.45, color, 1)
                y += 18
            elif d:
                cv2.putText(frame, f"{name}: visible (no origin ref)", (10, y), font, 0.45, color, 1)
                y += 18

        origin_txt = "Origin ID:0: detected" if poses["origin"] else "Origin ID:0: NOT visible"
        cv2.putText(frame, origin_txt, (10, y), font, 0.45, (0, 255, 255), 1)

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
    <title>Pose Tracker</title>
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
        .pose-row { margin-bottom: 6px; }
        .pose-row .lbl { display: inline-block; min-width: 110px; }
        .left { color: #0f0; }
        .right { color: #f90; }
        .origin { color: #ff0; }
        .dim { color: #666; }
        .status { text-align: center; margin-top: 12px; font-size: 12px; color: #666; }
    </style>
</head>
<body>
    <h1>ArUco Cube 6D Pose Tracker</h1>
    <div class="main">
        <div class="cam-box">
            <div class="label">Bird-eye Camera (tracking)</div>
            <img src="/stream/camera" alt="camera">
        </div>
        <div class="side-panel">
            <div class="map-box">
                <div class="label">Top-Down Map</div>
                <img src="/stream/map" alt="map">
            </div>
            <div class="pose-box">
                <h3>6D Pose (relative to Origin ID:0)</h3>
                <div id="pose-data">Waiting for data...</div>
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
                    for (const [name, info] of [['left_cube', 'Left Gripper'], ['right_cube', 'Right Gripper']]) {
                        const cls = name === 'left_cube' ? 'left' : 'right';
                        const d = data[name];
                        if (d && d.relative) {
                            const r = d.relative;
                            html += '<div class="pose-row ' + cls + '">';
                            html += '<span class="lbl">' + info + ' (ID:' + d.marker_id + ')</span><br>';
                            html += '  pos: ' + fmt(r.x) + ', ' + fmt(r.y) + ', ' + fmt(r.z) + ' cm<br>';
                            html += '  rot: ' + fmt(r.rx) + ', ' + fmt(r.ry) + ', ' + fmt(r.rz) + ' deg';
                            html += '</div>';
                        } else if (d && d.absolute) {
                            html += '<div class="pose-row ' + cls + '">';
                            html += '<span class="lbl">' + info + '</span> visible (no origin)';
                            html += '</div>';
                        } else {
                            html += '<div class="pose-row dim">';
                            html += '<span class="lbl">' + info + '</span> not visible';
                            html += '</div>';
                        }
                    }
                    html += '<div class="pose-row origin">';
                    html += data.origin ? 'Origin ID:0 detected' : 'Origin ID:0 NOT visible';
                    html += '</div>';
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
                yield b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
            time.sleep(0.033)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream/map")
def stream_map():
    def generate():
        while True:
            img = tracker.get_map() if tracker else None
            if img is not None:
                _, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                yield b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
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
        cam_idx = indices[-1]  # usually the last one is bird-eye
        print(f"Using /dev/video{cam_idx} (override with --camera INDEX)")

    print(f"\nStarting pose tracker on /dev/video{cam_idx}...")
    tracker = PoseTracker(cam_idx)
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
