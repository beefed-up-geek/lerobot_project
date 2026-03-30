#!/usr/bin/env python3
"""
Web-based camera viewer for monitoring robot cameras.

Auto-detects all connected cameras by scanning /dev/video* devices.
Streams all cameras via MJPEG in a Chrome-accessible web UI.
Runs independently from lerobot teleoperation/recording.

Usage:
  python3 camera_viewer.py
  Then open http://localhost:8080 in Chrome.
"""

import atexit
import glob
import os
import signal
import threading
import time
import webbrowser

import cv2
from flask import Flask, Response, render_template_string

PORT = 8080


def discover_cameras():
    """Scan /dev/video* devices and return indices of those that can capture frames."""
    candidates = sorted(glob.glob("/dev/video*"))
    working = []
    for dev in candidates:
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


class CameraStream:
    def __init__(self, label, video_index):
        self.label = label
        self.video_index = video_index
        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        self.cap = None

    def open(self):
        """Open the camera sequentially (called from main thread)."""
        self.cap = cv2.VideoCapture(self.video_index, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            print(f"  [ERROR] {self.label}: cannot open /dev/video{self.video_index}")
            return False

        # Warmup
        for _ in range(10):
            self.cap.read()

        print(f"  [OK] {self.label}: opened /dev/video{self.video_index}")
        return True

    def start(self):
        """Start the read loop in a background thread."""
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def _capture_loop(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1)
                continue

            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Camera Viewer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            background: #1a1a1a;
            color: #fff;
            font-family: monospace;
            padding: 16px;
        }
        h1 {
            text-align: center;
            margin-bottom: 16px;
            font-size: 20px;
            color: #aaa;
        }
        .grid {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            justify-content: center;
        }
        .cam-box {
            background: #222;
            border: 1px solid #333;
            border-radius: 8px;
            overflow: hidden;
        }
        .cam-box .label {
            padding: 6px 12px;
            font-size: 14px;
            background: #2a2a2a;
            border-bottom: 1px solid #333;
        }
        .cam-box img {
            display: block;
            width: 640px;
            height: 480px;
            object-fit: contain;
        }
        .status {
            text-align: center;
            margin-top: 12px;
            font-size: 12px;
            color: #666;
        }
    </style>
</head>
<body>
    <h1>LeRobot Camera Viewer</h1>
    <div class="grid">
        {% for cam in cameras %}
        <div class="cam-box">
            <div class="label">{{ cam.label }} (/dev/video{{ cam.index }})</div>
            <img src="/stream/{{ cam.key }}" alt="{{ cam.label }}">
        </div>
        {% endfor %}
    </div>
    <div class="status">http://localhost:{{ port }} | Press Ctrl+C to stop</div>
</body>
</html>
"""


app = Flask(__name__)
streams = {}
camera_list = []


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, cameras=camera_list, port=PORT)


@app.route("/stream/<key>")
def stream(key):
    def generate():
        while True:
            if key in streams:
                frame = streams[key].get_frame()
                if frame is not None:
                    _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
            time.sleep(0.033)  # ~30fps

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main():
    global camera_list

    print("Scanning for connected cameras...")
    indices = discover_cameras()

    if not indices:
        print("  [ERROR] No working cameras found. Make sure cameras are connected.")
        return

    print(f"Found {len(indices)} camera(s): {[f'/dev/video{i}' for i in indices]}")

    # Build camera list and open cameras sequentially to avoid USB bandwidth issues
    for num, idx in enumerate(indices, start=1):
        key = f"cam_{num}"
        label = f"Camera {num}"
        camera_list.append({"key": key, "label": label, "index": idx})

        print(f"  Opening {label} (/dev/video{idx})...")
        s = CameraStream(label, idx)
        s.open()
        time.sleep(0.5)
        streams[key] = s

    # Start read threads after all cameras are opened
    for s in streams.values():
        s.start()

    def cleanup():
        print("\nReleasing cameras...")
        for s in streams.values():
            s.stop()
        print("All cameras released.")

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))

    print(f"\nOpening http://localhost:{PORT} in Chrome...")
    print("Press Ctrl+C to stop\n")

    threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{PORT}")).start()

    app.run(host="0.0.0.0", port=PORT, threaded=True)


if __name__ == "__main__":
    main()
