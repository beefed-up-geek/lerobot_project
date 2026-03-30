#!/usr/bin/env python3
"""
Re-detect cameras by covering them with your hand.

Scans all connected cameras, then for each camera alias asks you to
cover that camera with your hand. The camera with the biggest
brightness drop is assigned to that alias.

Updates _my_arms_cameras.json with the new camera port assignments.

Usage:
  1. Make sure all cameras are connected
  2. Run: python3 redetect_camera.py
  3. Cover each camera with your hand when prompted
"""

import glob
import json
import os
import subprocess
import time

import cv2

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_my_arms_cameras.json")

CAMERAS = ["camera_center", "camera_right", "camera_left"]
COVER_DURATION = 3


def load_existing():
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save(data):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def discover_cameras():
    """Find all working video capture devices."""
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


def get_camera_name(video_index):
    try:
        with open(f"/sys/class/video4linux/video{video_index}/name") as f:
            return f.read().strip()
    except FileNotFoundError:
        return "Unknown"


def get_camera_info(video_index):
    info = {}
    cap = cv2.VideoCapture(video_index, cv2.CAP_V4L2)
    if cap.isOpened():
        info["camera.width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        info["camera.height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        info["camera.fps"] = int(cap.get(cv2.CAP_PROP_FPS))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        info["camera.codec"] = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
        cap.release()
    return info


def measure_brightness(caps, duration):
    """Measure average brightness for each open capture over the duration."""
    brightness = {idx: [] for idx in caps}
    end_time = time.time() + duration

    while time.time() < end_time:
        for idx, cap in caps.items():
            ret, frame = cap.read()
            if ret:
                brightness[idx].append(frame.mean())
        time.sleep(0.05)

    return {idx: sum(vals) / len(vals) if vals else 999 for idx, vals in brightness.items()}


def main():
    # Grant permissions upfront
    print("  Granting device permissions (sudo password may be required)...")
    subprocess.run(["sudo", "chmod", "666"] + glob.glob("/dev/video*"),
                   stderr=subprocess.DEVNULL)

    devices = load_existing()
    non_cameras = [d for d in devices if d["type"] != "camera"]

    print("=" * 60)
    print("  Camera Re-Detection (by covering)")
    print("=" * 60)

    print("\n  Scanning for cameras...")
    indices = discover_cameras()

    if not indices:
        print("  [ERROR] No cameras found.")
        return

    print(f"  Found {len(indices)} camera(s):")
    for idx in indices:
        print(f"    /dev/video{idx}: {get_camera_name(idx)}")

    # Open all cameras
    print("\n  Opening all cameras...")
    caps = {}
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if cap.isOpened():
            for _ in range(10):
                cap.read()
            caps[idx] = cap
            print(f"    /dev/video{idx}: OK")
        else:
            print(f"    /dev/video{idx}: failed")
        time.sleep(0.3)

    if not caps:
        print("  [ERROR] Could not open any cameras.")
        return

    # Baseline brightness
    print("\n  Measuring baseline (do NOT cover any camera)...")
    time.sleep(1)
    baseline = measure_brightness(caps, 2)
    print("  Baseline brightness:")
    for idx, b in baseline.items():
        print(f"    /dev/video{idx}: {b:.1f}")

    # Detect each camera
    camera_entries = []
    assigned = set()

    for alias in CAMERAS:
        remaining = {idx: cap for idx, cap in caps.items() if idx not in assigned}

        if not remaining:
            print(f"\n  [ERROR] No remaining cameras for {alias}.")
            camera_entries.append({"type": "camera", "alias": alias})
            continue

        if len(remaining) == 1:
            idx = list(remaining.keys())[0]
            print(f"\n  [AUTO] {alias} -> /dev/video{idx} (last remaining)")
            assigned.add(idx)
            entry = {"type": "camera", "alias": alias, "camera.port": f"/dev/video{idx}"}
            entry.update(get_camera_info(idx))
            entry["camera.device"] = get_camera_name(idx)
            camera_entries.append(entry)
            continue

        print(f"\n" + "-" * 60)
        print(f"  >>> Cover the [{alias}] camera with your hand! <<<")
        print(f"  You have {COVER_DURATION} seconds after pressing Enter.")
        input(f"  Press Enter, then cover {alias}... ")

        print(f"  Measuring for {COVER_DURATION}s...")
        covered = measure_brightness(remaining, COVER_DURATION)

        drops = {}
        for idx in remaining:
            drops[idx] = baseline.get(idx, 0) - covered.get(idx, 0)

        ranked = sorted(drops.items(), key=lambda x: x[1], reverse=True)
        best_idx, best_drop = ranked[0]

        print(f"\n  Brightness drop:")
        for idx, drop in ranked:
            marker = " <--" if idx == best_idx else ""
            print(f"    /dev/video{idx}: -{drop:.1f}{marker}")

        if best_drop < 10:
            print(f"  [WARNING] Very little change. Did you cover {alias}?")

        assigned.add(best_idx)
        entry = {"type": "camera", "alias": alias, "camera.port": f"/dev/video{best_idx}"}
        entry.update(get_camera_info(best_idx))
        entry["camera.device"] = get_camera_name(best_idx)
        camera_entries.append(entry)
        print(f"  -> {alias} = /dev/video{best_idx}")

    # Release
    for cap in caps.values():
        cap.release()

    # Save
    result = non_cameras + camera_entries
    save(result)

    print("\n" + "=" * 60)
    print("  Final assignment:")
    print("=" * 60)
    for c in camera_entries:
        print(f"  {c['alias']}: {c.get('camera.port', 'N/A')} ({c.get('camera.device', '')})")
    print(f"\n  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
