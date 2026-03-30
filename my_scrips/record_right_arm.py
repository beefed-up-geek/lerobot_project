#!/usr/bin/env python3
"""
Record a dataset using teleoperation with right arm only + right & center cameras.

Reads port config from config/_my_arms_cameras.json.

Usage:
  conda activate lerobot && python3 record_right_arm.py

Environment variables (or .env file):
  HF_REPO_ID   – Hugging Face dataset repo (e.g. "your_username/dataset_name")
  FPS           – recording FPS (default: 30)
  EPISODE_SECS  – seconds per episode (default: 60)
  RESET_SECS    – seconds for reset between episodes (default: 10)
  NUM_EPISODES  – number of episodes to record (default: 50)
  PUSH_TO_HUB   – "1" to push to Hugging Face Hub after recording (default: "0")
"""

import json
import os
import subprocess
import sys

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config", "_my_arms_cameras.json")

# Try loading .env from project root (one level up from my_scrips/)
_env_path = os.path.join(SCRIPT_DIR, "..", ".env")
if os.path.isfile(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())


def load_config():
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def get_device(devices, alias):
    for d in devices:
        if d["alias"] == alias:
            return d
    return None


def main():
    devices = load_config()

    # ---- Arms ----
    leader = get_device(devices, "leader_right")
    follower = get_device(devices, "follower_right")

    missing = []
    if not leader or not leader.get("robot.port"):
        missing.append("leader_right")
    if not follower or not follower.get("robot.port"):
        missing.append("follower_right")

    # ---- Cameras ----
    cam_right = get_device(devices, "camera_right")
    cam_center = get_device(devices, "camera_center")

    if not cam_right or not cam_right.get("camera.port"):
        missing.append("camera_right")
    if not cam_center or not cam_center.get("camera.port"):
        missing.append("camera_center")

    if missing:
        print(f"[ERROR] Missing devices: {', '.join(missing)}")
        print("Run:  python3 config/redetect_arms.py   and/or   python3 config/redetect_camera.py")
        sys.exit(1)

    leader_port = leader["robot.port"]
    follower_port = follower["robot.port"]
    cam_right_port = cam_right["camera.port"]
    cam_center_port = cam_center["camera.port"]

    # ---- Recording parameters (from env or defaults) ----
    repo_id = os.environ.get("HF_REPO_ID", "")
    fps = int(os.environ.get("FPS", "30"))
    episode_time_s = int(os.environ.get("EPISODE_SECS", "60"))
    reset_time_s = int(os.environ.get("RESET_SECS", "10"))
    num_episodes = int(os.environ.get("NUM_EPISODES", "50"))
    push_to_hub = os.environ.get("PUSH_TO_HUB", "0") == "1"

    if not repo_id:
        print("[ERROR] Set HF_REPO_ID environment variable or add it to .env")
        print('  Example: HF_REPO_ID="your_username/my_dataset"')
        sys.exit(1)

    print("=" * 60)
    print("  Right-Arm Dataset Recording (teleoperation)")
    print("=" * 60)
    print(f"  leader_right:   {leader_port}")
    print(f"  follower_right: {follower_port}")
    print(f"  camera_right:   {cam_right_port}")
    print(f"  camera_center:  {cam_center_port}")
    print(f"  repo_id:        {repo_id}")
    print(f"  fps:            {fps}")
    print(f"  episode_time_s: {episode_time_s}")
    print(f"  reset_time_s:   {reset_time_s}")
    print(f"  num_episodes:   {num_episodes}")
    print(f"  push_to_hub:    {push_to_hub}")
    print()

    # ---- Grant serial port permissions ----
    subprocess.run(["sudo", "chmod", "666", leader_port, follower_port])

    # ---- Build command ----
    cmd = [
        "lerobot-record",
        # --- Robot (single follower arm) ---
        "--robot.type=so101_follower",
        "--robot.id=follower_right",
        f"--robot.port={follower_port}",
        f"--robot.cameras={{camera_right: {{type: opencv, index_or_path: {cam_right_port}, fps: {fps}, width: 640, height: 480}}, camera_center: {{type: opencv, index_or_path: {cam_center_port}, fps: {fps}, width: 640, height: 480}}}}",
        # --- Teleop (single leader arm) ---
        "--teleop.type=so101_leader",
        "--teleop.id=leader_right",
        f"--teleop.port={leader_port}",
        # --- Dataset ---
        f"--dataset.repo_id={repo_id}",
        f"--dataset.fps={fps}",
        f"--dataset.episode_time_s={episode_time_s}",
        f"--dataset.reset_time_s={reset_time_s}",
        f"--dataset.num_episodes={num_episodes}",
        f"--dataset.video=true",
        f"--dataset.push_to_hub={'true' if push_to_hub else 'false'}",
        "--dataset.single_task=Pick up object and place it in target location",
    ]

    print(f"  Running:\n  {' '.join(cmd)}\n")
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
