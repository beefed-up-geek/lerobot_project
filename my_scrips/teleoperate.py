#!/usr/bin/env python3
"""
Run bimanual teleoperation using port config from _my_arms_cameras.json.

Usage:
  conda activate lerobot && python3 teleoperate.py
"""

import json
import os
import subprocess
import sys

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "_my_arms_cameras.json")


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def get_port(devices, alias):
    for d in devices:
        if d["alias"] == alias:
            return d.get("robot.port")
    return None


def main():
    devices = load_config()

    leader_right  = get_port(devices, "leader_right")
    leader_left   = get_port(devices, "leader_left")
    follower_right = get_port(devices, "follower_right")
    follower_left  = get_port(devices, "follower_left")

    missing = []
    if not leader_right:  missing.append("leader_right")
    if not leader_left:   missing.append("leader_left")
    if not follower_right: missing.append("follower_right")
    if not follower_left:  missing.append("follower_left")

    if missing:
        print(f"[ERROR] Missing ports for: {', '.join(missing)}")
        print(f"Run: python3 config/redetect_arms.py")
        sys.exit(1)

    print("=" * 60)
    print("  Bimanual Teleoperation")
    print("=" * 60)
    print(f"  leader_right:   {leader_right}")
    print(f"  leader_left:    {leader_left}")
    print(f"  follower_right: {follower_right}")
    print(f"  follower_left:  {follower_left}")
    print()

    # Grant permissions
    subprocess.run(["sudo", "chmod", "666",
                    leader_right, leader_left, follower_right, follower_left])

    cmd = [
        "lerobot-teleoperate",
        f"--robot.type=bi_so_follower",
        f"--robot.id=follower",
        f"--robot.left_arm_config.port={follower_left}",
        f"--robot.right_arm_config.port={follower_right}",
        f"--teleop.type=bi_so_leader",
        f"--teleop.id=leader",
        f"--teleop.left_arm_config.port={leader_left}",
        f"--teleop.right_arm_config.port={leader_right}",
    ]

    print(f"  Running: {' '.join(cmd)}\n")
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
