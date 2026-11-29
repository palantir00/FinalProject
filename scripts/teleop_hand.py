"""Live hand teleoperation (preview; nothing is recorded): your hand drives the robot.

Three views: the webcam (left), the robot from the front (middle) and from an angle (right).
The webcam image is mirrored, like the front view: move the hand to the right and the
gripper moves to the right on screen.

How to use:
    1. Hold your open hand, palm towards the camera, about 50 cm away, in the middle of the
       image. Press C: this hand position now corresponds to the current gripper position.
    2. Move the hand: left/right and up/down move the gripper the same way; bringing the hand
       closer to the camera moves the gripper towards you (see the angled view).
    3. Pinch (thumb tip to index tip) to close the gripper; open the fingers to release.

Keys (click the window first):
    C        calibrate / re-center: the robot stays, the hand's current place becomes the center
    N        next scene
    P        pause / resume
    ESC / Q  quit

Usage (repository root, .venv activated):
    python scripts/teleop_hand.py
    python scripts/teleop_hand.py --max-steps 0     # practice without a time limit
    python scripts/teleop_hand.py --camera 1        # another camera
"""

import argparse
import dataclasses
import time
from pathlib import Path

import cv2

from gesture_bc.sim.pick_place_env import PickPlaceConfig, PickPlaceEnv
from gesture_bc.teleop.display import AMBER, BLUE, GREEN, HudState, TeleopWindow
from gesture_bc.teleop.hand_teleop import HandTeleop, HandTeleopConfig
from gesture_bc.teleop.live_tracking import LiveHandTracking
from gesture_bc.ui.keys import collect_keys, window_closed
from gesture_bc.utils.config import load_config

WINDOW = "gesture_bc: hand teleoperation"
PAUSE_AFTER_EPISODE_S = 1.5
NO_LIMIT = 10**9  # "--max-steps 0": an episode limit that is never reached
KEYS = "C  calibrate / re-center     N  next scene     P  pause     ESC  quit"
CALIBRATE_HINT = "Hold your open hand, palm to the camera, in the middle of the image; press C."
DRIVE_HINT = "Pinch to close the gripper, open your fingers to release. Nothing is recorded."


def main() -> None:
    parser = argparse.ArgumentParser(description="Live hand teleoperation (no recording).")
    parser.add_argument("--config", type=Path, default=Path("configs/teleop/hand.yaml"))
    parser.add_argument("--camera", type=int, help="camera index (default: from the config)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first scene")
    parser.add_argument(
        "--max-steps", type=int, help="episode limit in steps (0 = no limit; default: config)"
    )
    args = parser.parse_args()

    env_config = load_config(Path("configs/env/pick_place.yaml"), PickPlaceConfig)
    if args.max_steps is not None:
        env_config = dataclasses.replace(env_config, max_episode_steps=args.max_steps or NO_LIMIT)
    cfg = load_config(args.config, HandTeleopConfig)
    env = PickPlaceEnv(env_config)
    teleop = HandTeleop(
        cfg, env_config.workspace_low, env_config.workspace_high, env_config.max_step_m
    )
    tracking = LiveHandTracking.from_config(cfg, args.camera)
    tracking.start()
    window = TeleopWindow(WINDOW, KEYS, cfg)

    seed = args.seed
    obs, info = env.reset(seed=seed)
    scenes, successes = 0, 0
    paused, keys, last_toggle = False, set(), 0.0
    period_s = 1.0 / env_config.control_hz
    loop_hz, previous_tick = float(env_config.control_hz), time.perf_counter()
    limit_s = None
    if env_config.max_episode_steps < NO_LIMIT:
        limit_s = env_config.max_episode_steps * period_s
    print(__doc__)
    try:
        while True:
            tick = time.perf_counter()
            loop_hz = 0.9 * loop_hz + 0.1 / max(tick - previous_tick, 1e-6)
            previous_tick = tick
            if "esc" in keys or "q" in keys:
                break

            # 1) The newest hand; too old counts as "not visible".
            sample = tracking.latest()
            features = tracking.visible_hand(sample, tick)
            hand_visible = features is not None

            # 2) Keys pressed during the previous control period.
            if "c" in keys and hand_visible:
                teleop.calibrate(features, obs["tcp_pos"])
            if "p" in keys and tick - last_toggle > 0.5:
                paused, last_toggle = not paused, tick
            if "n" in keys:
                seed += 1
                obs, info = env.reset(seed=seed)
                teleop.reset()

            # 3) One control step.
            if not paused:
                obs, _, terminated, truncated, info = env.step(teleop.act(obs, features))
                if terminated or truncated:
                    scenes += 1
                    successes += int(info["is_success"])

            # 4) Show the window.
            result = ""
            if info["is_success"]:
                result = "SUCCESS"
            elif info["step"] >= env_config.max_episode_steps:
                result = "TIME OUT"
            if result:
                color = GREEN if result == "SUCCESS" else AMBER
                status, instruction = result, "Next scene in a moment."
            elif paused:
                status, color, instruction = "PAUSED", AMBER, "Press P to continue."
            elif not teleop.calibrated:
                status, color, instruction = "PREVIEW", AMBER, CALIBRATE_HINT
            else:
                status, color, instruction = "PREVIEW", BLUE, DRIVE_HINT
            hud = HudState(
                status=status,
                status_color=color,
                instruction=instruction,
                scene_label=f"Scene {seed}  ·  solved {successes} / {scenes}",
                time_s=info["step"] * period_s,
                time_limit_s=limit_s,
                loop_hz=loop_hz,
            )
            window.show(env, obs, info, sample, hand_visible, teleop, hud)

            if result and not paused:  # show the result for a moment, then the next scene
                keys = collect_keys(PAUSE_AFTER_EPISODE_S)
                seed += 1
                obs, info = env.reset(seed=seed)
                teleop.reset()
            else:
                keys = collect_keys(period_s - (time.perf_counter() - tick))
            if window_closed(window.title):
                break
    finally:
        tracking.stop()
        cv2.destroyAllWindows()
        env.close()
    print(f"Solved {successes} of {scenes} scenes.")


if __name__ == "__main__":
    main()
