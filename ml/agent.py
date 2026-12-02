"""Run a trained behavior-cloning model as the game's UDP policy peer."""
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import joblib
import numpy as np

from dataset import FEATURE_COUNT

DARK_LATE_DELAY_TICKS = 40
DARK_LATE_GRAB_RELEASE_TICKS = 8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--listen", default="127.0.0.1:5005")
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--minimum-speed", type=float, default=5.175)
    args = parser.parse_args()
    host, port_text = args.listen.rsplit(":", 1)
    models = joblib.load(args.model)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, int(port_text)))
        sock.settimeout(0.5)
        print(f"listening={args.listen}")
        print(
            f"minimum_speed={args.minimum_speed:.3f} "
            f"dark_late_delay_ticks={DARK_LATE_DELAY_TICKS}",
            flush=True,
        )
        was_airborne = False
        trick_requested = False
        was_stopped = False
        trick_cooldown = 0
        darkcatch_tick: int | None = None
        dark_late_sent = False
        try:
            while True:
                if args.stop_file is not None and args.stop_file.exists():
                    print(f"stopping: {args.stop_file}")
                    break
                try:
                    payload, address = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                observation = json.loads(payload)
                if observation.get("schema") != 5 or len(observation.get("features", [])) != FEATURE_COUNT:
                    raise ValueError("Expected a schema 5 observation with 15 features; rebuild the game")
                airborne = float(observation["features"][4]) > 0.5
                speed = float(np.hypot(observation["features"][0], observation["features"][2]))
                stopped = not airborne and speed <= args.minimum_speed
                if stopped:
                    was_airborne = False
                    trick_requested = False
                    trick_cooldown = 0
                    darkcatch_tick = None
                    dark_late_sent = False
                    was_stopped = True
                    response = {
                        "schema": 5,
                        "tick": observation["tick"],
                        "left_stick_x": 0.0,
                        "left_stick_y": 0.0,
                        "x": 1.0,
                        "l2": 0.0,
                        "dpad_up": 0.0,
                        "l1": 0.0,
                        "right_stick_x": 0.0,
                        "right_stick_y": 0.0,
                        "execute_trick": "none",
                    }
                    sock.sendto((json.dumps(response) + "\n").encode(), address)
                    continue
                released_push = was_stopped
                was_stopped = False
                landed = was_airborne and not airborne
                if trick_cooldown > 0:
                    trick_cooldown -= 1
                request_trick = False
                trick = "none"
                if (
                    airborne
                    and darkcatch_tick is not None
                    and not dark_late_sent
                    and int(observation["tick"]) - darkcatch_tick >= DARK_LATE_DELAY_TICKS
                ):
                    trick = "dark_late_heelflip"
                    dark_late_sent = True
                    request_trick = True
                    print(f"trick={trick}", flush=True)
                if not released_push and not airborne and (
                    not trick_requested or landed or trick_cooldown == 0
                ):
                    trick_requested = True
                    trick_cooldown = 60
                    request_trick = True
                if landed:
                    darkcatch_tick = None
                    dark_late_sent = False
                if airborne and not request_trick:
                    trick_requested = False
                was_airborne = airborne
                continuous = np.asarray(models["continuous"].predict([observation["features"]])[0]).clip(-1.0, 1.0)
                continuous[2] = max(0.0, min(1.0, float(continuous[2])))
                continuous[3:6] = np.clip(continuous[3:6], 0.0, 1.0)
                if not airborne or observation["features"][8] != 200:
                    continuous[6:8] = 0.0
                if speed > args.minimum_speed:
                    continuous[2] = 0.0
                if request_trick:
                    if trick == "none":
                        trick_id = models["trick"].predict([observation["features"]])[0]
                        trick = str(models["trick_classes"][trick_id])
                        print(f"trick={trick}", flush=True)
                        if trick == "dark_late_heelflip":
                            trick = "none"
                            request_trick = False
                        elif trick.startswith("darkcatch:"):
                            darkcatch_tick = int(observation["tick"])
                            dark_late_sent = False
                if (
                    darkcatch_tick is not None
                    and (not dark_late_sent or trick == "dark_late_heelflip")
                    and int(observation["tick"]) - darkcatch_tick
                    >= DARK_LATE_DELAY_TICKS - DARK_LATE_GRAB_RELEASE_TICKS
                ):
                    continuous[3] = 0.0
                response = {
                    "schema": 5,
                    "tick": observation["tick"],
                    "left_stick_x": float(continuous[0]),
                    "left_stick_y": float(continuous[1]),
                    "x": float(continuous[2]),
                    "l2": float(continuous[3]),
                    "dpad_up": float(continuous[4] >= 0.5),
                    "l1": float(continuous[5] >= 0.5),
                    "right_stick_x": float(continuous[6]),
                    "right_stick_y": float(continuous[7]),
                    "execute_trick": trick,
                }
                sock.sendto((json.dumps(response) + "\n").encode(), address)
        except KeyboardInterrupt:
            print("stopping: keyboard interrupt")


if __name__ == "__main__":
    main()
