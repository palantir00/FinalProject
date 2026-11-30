"""The teleoperation window can be drawn without a camera (no window is opened)."""

import time

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_hand_teleop import open_hand

from gesture_bc.sim.pick_place_env import PickPlaceEnv
from gesture_bc.teleop.display import CANVAS_SIZE, RED, HudState, TeleopWindow, font, wrap
from gesture_bc.teleop.hand_features import extract_features
from gesture_bc.teleop.hand_teleop import HandTeleop, HandTeleopConfig
from gesture_bc.teleop.live_tracking import HandSample


@pytest.mark.render
@pytest.mark.parametrize("with_camera", [True, False])
def test_window_image_has_the_canvas_size(with_camera):
    env = PickPlaceEnv()
    obs, info = env.reset(seed=0)
    config = HandTeleopConfig()
    teleop = HandTeleop(config, env.config.workspace_low, env.config.workspace_high, 0.015)
    sample = None
    if with_camera:
        landmarks = open_hand()
        features = extract_features(landmarks, 640, 480)
        teleop.calibrate(features, obs["tcp_pos"])
        frame = np.zeros((480, 640, 3), np.uint8)
        sample = HandSample(time.perf_counter(), frame, landmarks, features, 20.0, 30.0)
    window = TeleopWindow("test", "ESC  quit", config)
    hud = HudState("RECORDING", RED, "Pick up the cube.", "Scene 0", progress=(1, 10), time_s=2.0)

    image = window.compose(env, obs, info, sample, with_camera, teleop, hud)
    assert image.shape == (CANVAS_SIZE[1], CANVAS_SIZE[0], 3) and image.dtype == np.uint8
    env.close()


def test_wrap_keeps_every_word_and_respects_the_width():
    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    text = "Pick up the cube, put it on the green target and open your fingers."
    lines = wrap(text, 18, 200)
    assert " ".join(lines) == text
    assert len(lines) > 1
    assert all(draw.textlength(line, font=font(18)) <= 200 for line in lines)
