#!/usr/bin/env python3
"""
Calibrate all leader and follower arms sequentially using lerobot-calibrate CLI.

After each calibration, copies the calibration file from lerobot's default
location (~/.cache/huggingface/lerobot/calibration/) to the project config directory.

Usage:
  1. Connect all arms to USB (ports must be configured in _my_arms_cameras.json)
  2. Run: conda activate lerobot && python3 calibrate_arms.py
  3. Follow the prompts for each arm
"""

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = SCRIPT_DIR / "_my_arms_cameras.json"
OUTPUT_PATH = SCRIPT_DIR / "_calibration.json"

# lerobot default calibration paths
LEROBOT_CALIBRATION = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
LEADER_CALIBRATION_DIR = LEROBOT_CALIBRATION / "teleoperators" / "so_leader"
FOLLOWER_CALIBRATION_DIR = LEROBOT_CALIBRATION / "robots" / "so_follower"


def load_arms_config():
    with open(CONFIG_PATH, "r") as f:
        devices = json.load(f)
    return [d for d in devices if d["type"] in ("leader", "follower")]


def read_calibration(arm_type, alias):
    if arm_type == "leader":
        src = LEADER_CALIBRATION_DIR / f"{alias}.json"
    else:
        src = FOLLOWER_CALIBRATION_DIR / f"{alias}.json"

    result = {"file_path": str(src), "data": None}
    if src.is_file():
        with open(src, "r") as f:
            result["data"] = json.load(f)
        print(f"  Calibration loaded from: {src}")
    else:
        print(f"  [WARNING] Calibration file not found: {src}")
    return result


def main():
    # Grant permissions to all serial ports
    subprocess.run(["sudo", "chmod", "666"] +
                   [f"/dev/ttyACM{i}" for i in range(10)],
                   stderr=subprocess.DEVNULL)

    arms = load_arms_config()
    total = len(arms)

    print("=" * 60)
    print("  Robot Arm Calibration Script")
    print("=" * 60)
    calibration_results = {}

    print(f"\n  Found {total} arms in config.\n")

    for i, arm in enumerate(arms, 1):
        alias = arm["alias"]
        port = arm.get("robot.port")
        robot_type = arm.get("robot.type", "")
        arm_type = arm["type"]

        print("-" * 60)
        print(f"[{i}/{total}] {alias} ({arm_type}) - port: {port}")

        if not port:
            print(f"  [ERROR] No port configured for {alias}. Skipping.")
            continue

        input(f"  Press Enter to start calibration... ")

        if arm_type == "leader":
            cmd = [
                "lerobot-calibrate",
                f"--teleop.type={robot_type}",
                f"--teleop.port={port}",
                f"--teleop.id={alias}",
            ]
        else:
            cmd = [
                "lerobot-calibrate",
                f"--robot.type={robot_type}",
                f"--robot.port={port}",
                f"--robot.id={alias}",
            ]

        print(f"  Running: {' '.join(cmd)}\n")
        result = subprocess.run(cmd)

        if result.returncode == 0:
            print(f"\n  [OK] {alias} calibration complete.")
            cal = read_calibration(arm_type, alias)
            calibration_results[alias] = {
                "type": arm_type,
                "robot.type": robot_type,
                "port": port,
                "file_path": cal["file_path"],
                "calibration": cal["data"],
            }
            print()
        else:
            print(f"\n  [ERROR] {alias} calibration failed (exit code {result.returncode})")
            skip = input("  Continue with next arm? (y/n): ").strip().lower()
            if skip != "y":
                print("Aborted.")
                sys.exit(1)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(calibration_results, f, indent=4, ensure_ascii=False)

    print("=" * 60)
    print("  All calibrations complete!")
    print(f"  Saved to: {OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
