"""Record human demonstrations with the hand, on the same scenes as the expert's demonstrations.

Scenes are recorded in order (seed 0, 1, 2, ...). Every attempt is saved immediately; a
failed attempt is saved too (success = False) and the same scene comes again, so the first
N successful demonstrations cover exactly the scenes of the expert's first N. Recording can
be stopped at any time (ESC) and continued later: finished scenes are skipped.

One attempt:
    READY      the scene is shown and the robot waits. Put your open hand in a comfortable
               middle position and press SPACE: this hand position = the gripper's start.
    ARMED      recording starts by itself when you move the hand, so your reaction time is
               not recorded (and the simulation does not run before the first recorded step).
    RECORDING  pick up the cube and put it on the green target (30 s at most, the same limit
               as in the evaluation). C re-centers the hand; R aborts the attempt.
    result     success -> next scene; time limit or abort -> saved as failed, same scene again.

Keys (click the window first): SPACE start, C re-center, R abort, ESC / Q quit.

Usage (repository root, .venv activated):
    python scripts/record_demos.py --demos 10      # pilot: scenes 0-9
    python scripts/record_demos.py --demos 100     # continue up to scene 99
    python scripts/inspect_dataset.py data/human_demos.hdf5 --replay 10
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from gesture_bc.data.hdf5_io import DemoWriter, read_demo_attributes, read_metadata
from gesture_bc.rollout import EpisodeRecorder
from gesture_bc.sim.pick_place_env import PickPlaceConfig, PickPlaceEnv
from gesture_bc.teleop.display import AMBER, GREEN, RED, HudState, TeleopWindow
from gesture_bc.teleop.hand_teleop import HandTeleop, HandTeleopConfig
from gesture_bc.teleop.live_tracking import LiveHandTracking
from gesture_bc.teleop.recording import ABORTED, SUCCESS, TIME_LIMIT, RecordingProgress
from gesture_bc.ui.keys import collect_keys, window_closed
from gesture_bc.utils.config import config_to_dict, load_config
from gesture_bc.utils.provenance import git_commit

WINDOW = "gesture_bc: recording demonstrations"
DEFAULT_OUT = Path("data/human_demos.hdf5")
SOURCE = "hand_teleoperation"
# Recording starts when the hand moves the gripper goal this far from the start [m]: more
# than the jitter of a still hand, less than any deliberate movement.
START_MOVE_M = 0.01
SHOW_RESULT_S = 1.5
READY, ARMED, RECORDING, RESULT = "ready", "armed", "recording", "result"
# What the window says in each state: (big label, color, what to do now).
STATUS = {
    READY: (
        "READY",
        AMBER,
        "Put your open hand in a comfortable middle position, then press SPACE.",
    ),
    ARMED: (
        "ARMED",
        AMBER,
        "Recording starts when you move your hand. SPACE sets the start position again.",
    ),
    RECORDING: (
        "RECORDING",
        RED,
        "Pick up the cube, put it on the green target and open your fingers.",
    ),
}
RESULT_STATUS = {
    SUCCESS: ("SAVED", GREEN, "Success. The next scene comes in a moment."),
    TIME_LIMIT: ("TIME LIMIT", AMBER, "Saved as a failed attempt. The same scene comes again."),
    ABORTED: ("ABORTED", AMBER, "Saved as a failed attempt. The same scene comes again."),
}
KEYS = "SPACE  start     C  re-center     R  abort attempt     ESC  quit (continue later)"


def env_dict(env_config: PickPlaceConfig) -> dict:
    """The environment config as it is stored in a file (JSON turns tuples into lists)."""
    return json.loads(json.dumps(config_to_dict(env_config)))


def check_existing_file(out: Path, env_config: PickPlaceConfig) -> None:
    """Only continue a file recorded by hand in the same environment (never the expert's)."""
    stored = read_metadata(out)
    if stored.get("source") != SOURCE or stored.get("env_config") != env_dict(env_config):
        raise SystemExit(
            f"{out} holds other demonstrations (different source or environment). "
            "Choose another file with --out."
        )


def open_writer(out: Path, env_config: PickPlaceConfig, teleop_config: HandTeleopConfig):
    metadata = {
        "source": SOURCE,
        "git_commit": git_commit(),
        "env_config": env_dict(env_config),
        "teleop_config": config_to_dict(teleop_config),
        "noise_std": 0.0,
    }
    return DemoWriter(out, metadata, append=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record hand demonstrations.")
    parser.add_argument("--demos", type=int, default=10, help="number of scenes (seeds) to record")
    parser.add_argument("--seed-start", type=int, default=0, help="seed of the first scene")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=Path("configs/teleop/hand.yaml"))
    parser.add_argument("--camera", type=int, help="camera index (default: from the config)")
    args = parser.parse_args()

    env_config = load_config(Path("configs/env/pick_place.yaml"), PickPlaceConfig)
    cfg = load_config(args.config, HandTeleopConfig)
    seeds = range(args.seed_start, args.seed_start + args.demos)
    previous = []
    if args.out.is_file():
        check_existing_file(args.out, env_config)
        previous = read_demo_attributes(args.out)
    progress = RecordingProgress.from_attributes(seeds, previous)
    seed = progress.next_seed()
    if seed is None:
        print(f"All {len(seeds)} scenes are already recorded in {args.out}.")
        return

    writer = open_writer(args.out, env_config, cfg)
    env = PickPlaceEnv(env_config)
    teleop = HandTeleop(
        cfg, env_config.workspace_low, env_config.workspace_high, env_config.max_step_m
    )
    tracking = LiveHandTracking.from_config(cfg, args.camera)
    tracking.start()
    window = TeleopWindow(WINDOW, KEYS, cfg)
    commit = git_commit()

    obs, info = env.reset(seed=seed)
    teleop.reset()
    state, recorder, result_until, last_reason = READY, None, 0.0, SUCCESS
    keys, closed, session_attempts = set(), False, 0
    period_s = 1.0 / env_config.control_hz
    limit_s = env_config.max_episode_steps * period_s
    print(__doc__)
    print(f"Recording to {args.out}: {progress.num_done}/{len(seeds)} scenes done, next: {seed}")
    try:
        while True:
            tick = time.perf_counter()
            sample = tracking.latest()
            features = tracking.visible_hand(sample, tick)
            quit_requested = closed or "esc" in keys or "q" in keys

            # 1) The state machine of one attempt.
            end_reason = None
            if state == READY and " " in keys and features is not None:
                teleop.calibrate(features, obs["tcp_pos"])
                state = ARMED
            elif state == ARMED and features is not None:
                if " " in keys:
                    teleop.calibrate(features, obs["tcp_pos"])  # SPACE again: new start pose
                elif np.linalg.norm(teleop.goal_for(features) - obs["tcp_pos"]) > START_MOVE_M:
                    state, recorder = RECORDING, EpisodeRecorder(env, seed)
            if state == RECORDING:
                if "c" in keys and features is not None:
                    teleop.calibrate(features, obs["tcp_pos"])
                if "r" in keys or quit_requested:
                    end_reason = ABORTED
                else:
                    action = teleop.act(obs, features)
                    obs, terminated, truncated, info = recorder.step(obs, action)
                    if terminated:
                        end_reason = SUCCESS
                    elif truncated:
                        end_reason = TIME_LIMIT

            # 2) Save a finished attempt right away (also a failed one).
            if end_reason is not None:
                if recorder.num_steps > 0:
                    episode = recorder.episode()
                    attempt = progress.attempts[seed] + 1
                    writer.add(
                        episode,
                        {
                            "attempt": attempt,
                            "end_reason": end_reason,
                            "recorded_at": datetime.now().isoformat(timespec="seconds"),
                            "git_commit": commit,
                            "teleop_config": config_to_dict(cfg),
                        },
                    )
                    progress.add(seed, episode.success)
                    session_attempts += 1
                    print(
                        f"scene {seed} attempt {attempt}: {end_reason}, "
                        f"{episode.num_steps * period_s:.1f} s   "
                        f"done {progress.num_done}/{len(seeds)}"
                    )
                state, result_until, last_reason = RESULT, tick + SHOW_RESULT_S, end_reason
            if quit_requested:
                break
            if state == RESULT and tick >= result_until:
                seed = progress.next_seed()
                if seed is None:
                    print(f"All {len(seeds)} scenes recorded.")
                    break
                obs, info = env.reset(seed=seed)
                teleop.reset()
                state = READY

            # 3) Show the window.
            # The attempt being recorded; after the result: the attempt that just ended.
            attempt = progress.attempts[seed] + (0 if state == RESULT else 1)
            status, color, instruction = (
                RESULT_STATUS[last_reason] if state == RESULT else STATUS[state]
            )
            elapsed_s = recorder.num_steps * period_s if state in (RECORDING, RESULT) else 0.0
            hud = HudState(
                status=status,
                status_color=color,
                instruction=instruction,
                scene_label=f"Scene {seed}  ·  attempt {attempt}",
                progress=(progress.num_done, len(seeds)),
                time_s=elapsed_s,
                time_limit_s=limit_s,
            )
            window.show(env, obs, info, sample, features is not None, teleop, hud)
            keys = collect_keys(period_s - (time.perf_counter() - tick))
            closed = window_closed(window.title)
    finally:
        tracking.stop()
        writer.close()
        cv2.destroyAllWindows()
        env.close()
    print(
        f"This session: {session_attempts} attempts saved. "
        f"Done {progress.num_done}/{len(seeds)} scenes in {args.out}."
    )


if __name__ == "__main__":
    main()
