#!/usr/bin/env python3
"""
Re-detect robot arms by wiggling the gripper on each port.

For each serial port, wiggles the gripper motor so you can see which
physical arm moved. You then tell it which arm that is (1-4).

Updates _my_arms_cameras.json with the new port assignments.

Usage:
  1. Make sure all arms are connected
  2. Run: conda activate lerobot && python3 redetect_arms.py
  3. Watch which arm moves and type the number
"""

import glob
import json
import os
import subprocess
import threading
import time

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_my_arms_cameras.json")

ARM_CHOICES = {
    "1": {"alias": "leader_right",   "type": "leader",   "robot.type": "so101_leader"},
    "2": {"alias": "leader_left",    "type": "leader",   "robot.type": "so101_leader"},
    "3": {"alias": "follower_right", "type": "follower", "robot.type": "so101_follower"},
    "4": {"alias": "follower_left",  "type": "follower", "robot.type": "so101_follower"},
}


def load_existing():
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save(data):
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def get_serial_ports():
    return sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))


def wiggle_shoulder(port, stop_event):
    """Connect to the arm on the given port and wiggle shoulder_pan until stop_event is set."""
    try:
        from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

        config = SO101LeaderConfig(port=port, id="_detect_tmp")
        arm = SO101Leader(config)
        arm.connect(calibrate=False)

        pos = arm.bus.sync_read("Present_Position", normalize=False)
        shoulder_pos = pos["shoulder_pan"]

        arm.bus.write("Torque_Enable", "shoulder_pan", 1, normalize=False)

        direction = 1
        while not stop_event.is_set():
            arm.bus.write("Goal_Position", "shoulder_pan", shoulder_pos + direction * 120, normalize=False)
            direction *= -1
            time.sleep(0.4)

        # Return to original position and release
        arm.bus.write("Goal_Position", "shoulder_pan", shoulder_pos, normalize=False)
        time.sleep(0.3)
        arm.bus.write("Torque_Enable", "shoulder_pan", 0, normalize=False)

        arm.disconnect()
        return True
    except Exception as e:
        print(f"    [ERROR] {port}: {e}")
        return False


def main():
    # Grant permissions
    print("  Granting serial port permissions...")
    all_ports = glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")
    if all_ports:
        subprocess.run(["sudo", "chmod", "666"] + all_ports)

    devices = load_existing()
    non_arms = [d for d in devices if d["type"] not in ("leader", "follower")]

    ports = get_serial_ports()
    if not ports:
        print("  [ERROR] No serial ports found. Are the arms connected?")
        return

    print("=" * 60)
    print("  Robot Arm Re-Detection (by wiggling shoulder)")
    print("=" * 60)
    print(f"\n  Serial ports: {ports}")
    print()
    print("  For each port, the shoulder will wiggle continuously.")
    print("  Watch which arm moves and type the number:")
    print("    1 = leader_right")
    print("    2 = leader_left")
    print("    3 = follower_right")
    print("    4 = follower_left")
    print("    s = skip this port")
    print()

    arm_entries = []
    used_choices = set()

    for port in ports:
        print("-" * 60)
        print(f"  Wiggling shoulder on {port}... (type a number to stop)")

        # Start wiggling in background thread
        stop_event = threading.Event()
        wiggle_thread = threading.Thread(
            target=wiggle_shoulder, args=(port, stop_event), daemon=True
        )
        wiggle_thread.start()

        # Wait a moment for the motor to start moving
        time.sleep(0.5)

        while True:
            remaining = [f"{k}={v['alias']}" for k, v in ARM_CHOICES.items() if k not in used_choices]
            print(f"  Available: {', '.join(remaining)}")
            choice = input(f"  Which arm is moving? (1/2/3/4/s): ").strip().lower()

            # Stop wiggling as soon as user inputs anything
            stop_event.set()
            wiggle_thread.join(timeout=3)

            if choice == "s":
                print(f"  Skipped {port}.")
                break
            elif choice in ARM_CHOICES and choice not in used_choices:
                arm = ARM_CHOICES[choice]
                used_choices.add(choice)
                arm_entries.append({
                    "type": arm["type"],
                    "alias": arm["alias"],
                    "robot.type": arm["robot.type"],
                    "robot.port": port,
                })
                print(f"  -> {arm['alias']} = {port}")
                break
            else:
                if choice in used_choices:
                    print(f"  Already assigned. Pick a different one.")
                else:
                    print(f"  Invalid choice. Enter 1, 2, 3, 4, or s.")
                # Restart wiggling so user can see again
                stop_event = threading.Event()
                wiggle_thread = threading.Thread(
                    target=wiggle_shoulder, args=(port, stop_event), daemon=True
                )
                wiggle_thread.start()

        print()

    # Add unassigned arms without port
    for key, arm in ARM_CHOICES.items():
        if key not in used_choices:
            print(f"  [WARNING] {arm['alias']} was not assigned to any port.")
            arm_entries.append({
                "type": arm["type"],
                "alias": arm["alias"],
                "robot.type": arm["robot.type"],
            })

    # Sort by standard order
    order = ["leader_right", "leader_left", "follower_right", "follower_left"]
    arm_entries.sort(key=lambda x: order.index(x["alias"]) if x["alias"] in order else 99)

    result = arm_entries + non_arms
    save(result)

    # Update _calibration.json port info if it exists
    calibration_path = os.path.join(os.path.dirname(OUTPUT_PATH), "_calibration.json")
    if os.path.exists(calibration_path):
        with open(calibration_path, "r") as f:
            cal = json.load(f)
        updated = False
        for entry in arm_entries:
            alias = entry["alias"]
            port = entry.get("robot.port")
            if alias in cal and port:
                cal[alias]["port"] = port
                updated = True
        if updated:
            with open(calibration_path, "w") as f:
                json.dump(cal, f, indent=4, ensure_ascii=False)
            print(f"\n  Also updated: {calibration_path}")

    print("=" * 60)
    print("  Final assignment:")
    print("=" * 60)
    for a in arm_entries:
        print(f"  {a['alias']}: {a.get('robot.port', 'N/A')}")
    print(f"\n  Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
