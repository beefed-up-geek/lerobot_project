#!/usr/bin/env python3
"""
Script to detect robot arms and cameras by connecting them one by one.

Saves device info to _my_arms_cameras.json.

Usage:
  1. Disconnect all robot arms and cameras from USB
  2. Run this script: python3 detect_devices.py
  3. Follow the prompts to connect devices one at a time and press Enter
"""

import glob
import json
import os
import subprocess
import time

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_my_arms_cameras.json")

DEVICES = [
    {"type": "leader",   "alias": "leader_right",   "robot.type": "so101_leader"},
    {"type": "leader",   "alias": "leader_left",    "robot.type": "so101_leader"},
    {"type": "follower", "alias": "follower_right",  "robot.type": "so101_follower"},
    {"type": "follower", "alias": "follower_left",   "robot.type": "so101_follower"},
    {"type": "camera",   "alias": "camera_center"},
    {"type": "camera",   "alias": "camera_right"},
    {"type": "camera",   "alias": "camera_left"},
]


def get_serial_ports():
    return set(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))


def get_video_ports():
    return set(glob.glob("/dev/video*"))


def get_camera_name(video_dev):
    basename = os.path.basename(video_dev)
    try:
        with open(f"/sys/class/video4linux/{basename}/name") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "Unknown"


def get_camera_info(video_dev):
    info = {}
    try:
        import cv2
        idx = int(video_dev.replace("/dev/video", ""))
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            info["camera.width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            info["camera.height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            info["camera.fps"] = int(cap.get(cv2.CAP_PROP_FPS))
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            info["camera.codec"] = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
            cap.release()
    except ImportError:
        print("  [WARNING] opencv not found. Cannot retrieve resolution/fps info.")
    return info


def find_capture_device(new_videos):
    try:
        import cv2
        for dev in sorted(new_videos):
            idx = int(dev.replace("/dev/video", ""))
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap.isOpened():
                ret, _ = cap.read()
                cap.release()
                if ret:
                    return dev
    except ImportError:
        pass
    return sorted(new_videos)[0]


def main():
    results = []

    # Grant permissions upfront
    print("  Granting device permissions (sudo password may be required)...")
    subprocess.run(["sudo", "chmod", "666"] + glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/video*"),
                   stderr=subprocess.DEVNULL)

    print("=" * 60)
    print("  Robot Arm & Camera Auto-Detection Script")
    print("=" * 60)
    print()
    print("Please disconnect all robot arms and cameras from USB.")
    input("Press Enter when ready... ")
    print()

    before_serial = get_serial_ports()
    before_video = get_video_ports()

    for device in DEVICES:
        dtype = device["type"]
        alias = device["alias"]
        is_camera = dtype == "camera"

        print("-" * 60)
        if is_camera:
            print(f"[Camera] Please connect {alias} to USB.")
        else:
            print(f"[Robot Arm - {dtype}] Please connect {alias} to USB.")

        input("Press Enter after connecting... ")

        # Wait for the device to be registered
        print("  Waiting for device...")
        new_devs = set()
        for _ in range(10):
            time.sleep(1)
            if is_camera:
                after = get_video_ports()
                new_devs = after - before_video
            else:
                after = get_serial_ports()
                new_devs = after - before_serial
            if new_devs:
                break

        if not new_devs:
            print(f"  [WARNING] No new device detected!")
            input("  Please check and press Enter to retry... ")
            time.sleep(2)
            if is_camera:
                after = get_video_ports()
                new_devs = after - before_video
            else:
                after = get_serial_ports()
                new_devs = after - before_serial

        entry = dict(device)

        if is_camera:
            if new_devs:
                video_dev = find_capture_device(new_devs)
                cam_name = get_camera_name(video_dev)
                cam_info = get_camera_info(video_dev)

                entry["camera.port"] = video_dev
                entry.update(cam_info)
                entry["camera.device"] = cam_name

                print(f"  -> Detected: {video_dev} ({cam_name})")
                if cam_info:
                    print(f"     Resolution: {cam_info.get('camera.width')}x{cam_info.get('camera.height')}, "
                          f"FPS: {cam_info.get('camera.fps')}, Codec: {cam_info.get('camera.codec')}")
            else:
                print("  [ERROR] Cannot detect camera. Saving with alias only.")

            before_video = get_video_ports()
        else:
            if new_devs:
                port = sorted(new_devs)[0]
                entry["robot.port"] = port
                print(f"  -> Detected: {port}")
            else:
                print("  [ERROR] Cannot detect device. Please enter manually.")
                port = input("  Enter port (e.g. /dev/ttyACM0): ").strip()
                entry["robot.port"] = port

            before_serial = get_serial_ports()

        results.append(entry)
        print()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("=" * 60)
    print(f"Done! Results saved to: {OUTPUT_PATH}")
    print("=" * 60)
    print()
    print(json.dumps(results, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
