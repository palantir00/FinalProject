"""The window of hand teleoperation, shared by the preview and the recording script.

Layout (1600 x 900 pixels; the window can be resized or maximized and the image scales):

    +---------------------------+---------------------------+
    | robot from the front      | robot from the side       |  800 x 600 each
    | (moves like your mirror)  | (shows depth)             |
    +------------+--------------+---------------------------+
    | webcam     | state + what to do | hand, pinch | robot  |  300 high
    | 400 x 300  |            keys at the bottom             |
    +------------+-------------------------------------------+

Images are drawn with OpenCV; text with Pillow, which renders real fonts (OpenCV only has
simple pixel fonts). Drawing text is the slow part (~0.3 ms per line), and the whole frame
must fit into the 50 ms control step together with the simulation. So everything that never
changes (cards, titles, key help, view labels) is drawn once at the start, and each frame
only draws the ~14 values that change.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gesture_bc.sim.pick_place_env import PickPlaceEnv
from gesture_bc.teleop.hand_features import HAND_CONNECTIONS
from gesture_bc.teleop.hand_teleop import HandTeleop, HandTeleopConfig
from gesture_bc.teleop.live_tracking import HandSample

CANVAS_SIZE = (1600, 900)  # width, height
VIEW_SIZE = (800, 600)  # each robot view
CAMERA_SIZE = (400, 300)
PANEL_SIZE = (CANVAS_SIZE[0] - CAMERA_SIZE[0], CANVAS_SIZE[1] - VIEW_SIZE[1])  # 1200 x 300
PAD = 14
PINCH_SCALE = 1.2  # the pinch meter shows values 0 .. 1.2
ROBOT_ROWS = ["gripper at", "cube → target", "holding cube"]

# Cards of the info panel: (left, top, width, height) inside the panel.
_CARD_HEIGHT = PANEL_SIZE[1] - PAD - 44  # 44 px below the cards for the key help
STATE_CARD = (PAD, PAD, 410, _CARD_HEIGHT)
HAND_CARD = (2 * PAD + 410, PAD, 290, _CARD_HEIGHT)
ROBOT_CARD = (3 * PAD + 700, PAD, PANEL_SIZE[0] - 4 * PAD - 700, _CARD_HEIGHT)

# Colors (RGB): a dark theme with one accent color per meaning.
BACKGROUND = (24, 26, 31)
CARD = (38, 41, 49)
TEXT = (236, 238, 243)
MUTED = (150, 156, 170)
TRACK = (70, 74, 86)  # empty part of a bar
BLUE = (42, 120, 214)  # the blue of the result plots
GREEN = (60, 200, 110)
AMBER = (245, 180, 60)
RED = (235, 80, 80)


@dataclass
class HudState:
    """What changes in the info panel; the script fills it in every frame."""

    status: str  # big label: "READY", "RECORDING", "SAVED", ...
    status_color: tuple[int, int, int]  # also the color of the frame around the robot views
    instruction: str  # what to do now, one or two sentences
    scene_label: str  # e.g. "Scene 3  ·  attempt 1"
    progress: tuple[int, int] | None = None  # (scenes done, scenes in total) when recording
    time_s: float = 0.0  # time of the current episode
    time_limit_s: float | None = None  # None = no limit
    loop_hz: float | None = None  # control loop rate, shown with the camera statistics


class TeleopWindow:
    def __init__(self, title: str, keys: str, teleop_config: HandTeleopConfig):
        """keys = the key help shown at the bottom (it does not change during a session)."""
        self.title = title
        self._panel_background = panel_background(keys, teleop_config)
        labels = [
            ((PAD, PAD), "FRONT  ·  moves like your hand in a mirror"),
            ((VIEW_SIZE[0] + PAD, PAD), "SIDE  ·  shows depth"),
            ((PAD, VIEW_SIZE[1] + PAD), "CAMERA"),
        ]
        self._labels = [(position, label_image(text)) for position, text in labels]
        self._window_open = False  # the OpenCV window is opened by the first show()

    def show(
        self,
        env: PickPlaceEnv,
        obs: dict[str, np.ndarray],
        info: dict,
        sample: HandSample | None,
        hand_visible: bool,
        teleop: HandTeleop,
        hud: HudState,
    ) -> None:
        if not self._window_open:
            # WINDOW_NORMAL: the window can be resized or maximized and the image scales.
            cv2.namedWindow(self.title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(self.title, *CANVAS_SIZE)
            self._window_open = True
        image = self.compose(env, obs, info, sample, hand_visible, teleop, hud)
        cv2.imshow(self.title, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))  # OpenCV expects BGR

    def compose(
        self,
        env: PickPlaceEnv,
        obs: dict[str, np.ndarray],
        info: dict,
        sample: HandSample | None,
        hand_visible: bool,
        teleop: HandTeleop,
        hud: HudState,
    ) -> np.ndarray:
        """The whole window as one RGB image of CANVAS_SIZE."""
        width, height = CANVAS_SIZE
        top = VIEW_SIZE[1]
        canvas = np.empty((height, width, 3), np.uint8)
        canvas[:top, : VIEW_SIZE[0]] = env.render_camera("front", *VIEW_SIZE)
        canvas[:top, VIEW_SIZE[0] :] = env.render_camera("angled", *VIEW_SIZE)
        canvas[top:, : CAMERA_SIZE[0]] = camera_image(sample, hand_visible, teleop)
        cv2.rectangle(canvas, (2, 2), (width - 3, top - 3), hud.status_color, 4)
        for (x, y), label in self._labels:
            blend(canvas, label, x, y)
        canvas[top:, CAMERA_SIZE[0] :] = self._panel(obs, info, sample, hand_visible, teleop, hud)
        return canvas

    def _panel(self, obs, info, sample, hand_visible, teleop, hud) -> np.ndarray:
        """The info panel: the pre-drawn background plus the values of this frame."""
        image = Image.fromarray(self._panel_background.copy())
        draw = ImageDraw.Draw(image)
        draw_state(draw, hud)
        draw_hand(draw, sample, hand_visible, teleop)
        draw_robot(draw, obs, info, sample, hud)
        return np.asarray(image)


# --- Drawn once ---------------------------------------------------------------------------------


def panel_background(keys: str, teleop_config: HandTeleopConfig) -> np.ndarray:
    """Everything in the info panel that never changes."""
    image = Image.new("RGB", PANEL_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    for left, top, width, height in (STATE_CARD, HAND_CARD, ROBOT_CARD):
        draw.rounded_rectangle((left, top, left + width, top + height), radius=12, fill=CARD)

    x, y, inner, _ = content_area(HAND_CARD)
    draw.text((x, y), "HAND", font=font(14, bold=True), fill=MUTED)
    meter_y = y + 90
    # The two thresholds are close together: "close" ends at its tick, "open" starts at its tick.
    thresholds = [
        (teleop_config.close_pinch, "close", -4, "ra"),
        (teleop_config.open_pinch, "open", 4, "la"),
    ]
    for threshold, name, shift, anchor in thresholds:
        tick_x = x + int(inner * threshold / PINCH_SCALE) + shift
        draw.text((tick_x, meter_y + 18), name, font=font(13), fill=MUTED, anchor=anchor)
    draw.text((x, meter_y + 50), "gripper", font=font(16), fill=MUTED)

    x, y, _, _ = content_area(ROBOT_CARD)
    draw.text((x, y), "ROBOT", font=font(14, bold=True), fill=MUTED)
    for i, name in enumerate(ROBOT_ROWS):
        draw.text((x, y + 26 + 27 * i), name, font=font(16), fill=MUTED)

    draw.text((PAD, PANEL_SIZE[1] - 34), keys, font=font(16), fill=MUTED)
    return np.asarray(image).copy()


def label_image(text: str) -> np.ndarray:
    """A small semi-transparent label for the corner of a view, as an RGBA image."""
    typeface = font(15, bold=True)
    width = int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(text, font=typeface)) + 20
    image = Image.new("RGBA", (width, 28), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, width - 1, 27), radius=8, fill=(0, 0, 0, 160))
    draw.text((10, 4), text, font=typeface, fill=(*TEXT, 255))
    return np.asarray(image)


# --- Drawn every frame --------------------------------------------------------------------------


def camera_image(sample: HandSample | None, hand_visible: bool, teleop: HandTeleop) -> np.ndarray:
    """Webcam image with the hand skeleton and the calibration center."""
    width, height = CAMERA_SIZE
    if sample is None:
        image = np.full((height, width, 3), CARD, np.uint8)
        cv2.putText(
            image, "starting the camera ...", (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED, 1, cv2.LINE_AA,
        )  # fmt: skip
        return image
    image = cv2.resize(sample.frame, CAMERA_SIZE, interpolation=cv2.INTER_AREA)
    if sample.landmarks is not None:
        color = GREEN if hand_visible else AMBER
        points = [(int(x * width), int(y * height)) for x, y, _ in sample.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, points[a], points[b], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)
    if teleop.calibrated and sample.features is not None:
        # Calibration center (circle) and the palm now (dot): their offset moves the robot.
        center = to_pixels(teleop.reference[0].position, image)
        palm = to_pixels(sample.features.position, image)
        cv2.circle(image, center, 12, AMBER, 2, cv2.LINE_AA)
        cv2.line(image, center, palm, AMBER, 2, cv2.LINE_AA)
        cv2.circle(image, palm, 6, AMBER, -1, cv2.LINE_AA)
    return image


def draw_state(draw: ImageDraw.ImageDraw, hud: HudState) -> None:
    """Big state label, what to do now, scene and progress."""
    x, y, inner, bottom = content_area(STATE_CARD)
    draw.text((x, y - 6), hud.status, font=font(34, bold=True), fill=hud.status_color)
    line_y = y + 46
    for line in wrap(hud.instruction, 18, inner)[:3]:
        draw.text((x, line_y), line, font=font(18), fill=TEXT)
        line_y += 25
    draw.text((x, bottom - 38), hud.scene_label, font=font(16), fill=MUTED)
    if hud.progress is not None:
        done, total = hud.progress
        text = f"{done} / {total} scenes"
        draw.text((x + inner, bottom - 38), text, font=font(16, bold=True), fill=TEXT, anchor="ra")
        bar(draw, x, bottom - 10, inner, done / total, BLUE)


def draw_hand(
    draw: ImageDraw.ImageDraw, sample: HandSample | None, hand_visible: bool, teleop: HandTeleop
) -> None:
    """Hand tracking and the gripper; the pinch meter shows both thresholds of the hysteresis."""
    x, y, inner, bottom = content_area(HAND_CARD)
    hand_text, hand_color = ("tracked", GREEN) if hand_visible else ("not visible", AMBER)
    draw.ellipse((x, y + 30, x + 12, y + 42), fill=hand_color)
    draw.text((x + 20, y + 23), hand_text, font=font(18), fill=TEXT)

    pinch = sample.features.pinch if hand_visible and sample.features is not None else None
    meter_y = y + 90
    pinch_text = f"pinch {pinch:.2f}" if pinch is not None else "pinch  -"
    draw.text((x, meter_y - 26), pinch_text, font=font(16), fill=TEXT)
    gripper_color = GREEN if teleop.gripper_closed else BLUE
    bar(draw, x, meter_y, inner, (pinch or 0.0) / PINCH_SCALE, gripper_color)
    for threshold in (teleop.config.close_pinch, teleop.config.open_pinch):
        tick_x = x + int(inner * threshold / PINCH_SCALE)
        draw.line((tick_x, meter_y - 4, tick_x, meter_y + 14), fill=TEXT, width=2)

    gripper = "CLOSED" if teleop.gripper_closed else "open"
    draw.text((x + 70, meter_y + 48), gripper, font=font(20, bold=True), fill=gripper_color)
    if not teleop.calibrated:
        draw.text((x, bottom - 18), "not calibrated yet", font=font(15), fill=AMBER)


def draw_robot(
    draw: ImageDraw.ImageDraw,
    obs: dict[str, np.ndarray],
    info: dict,
    sample: HandSample | None,
    hud: HudState,
) -> None:
    """Gripper position, cube, episode time and the camera statistics."""
    x, y, inner, bottom = content_area(ROBOT_CARD)
    tcp = obs["tcp_pos"]
    values = [
        f"x {tcp[0]:.2f}   y {tcp[1]:+.2f}   z {tcp[2]:.2f} m",
        f"{np.linalg.norm(obs['cube_to_target'][:2]) * 100:.1f} cm",
        "yes" if info["is_grasping"] else "no",
    ]
    for i, value in enumerate(values):  # next to the names in ROBOT_ROWS
        draw.text((x + 130, y + 26 + 27 * i), value, font=font(17), fill=TEXT)

    limit = f" / {hud.time_limit_s:.0f} s" if hud.time_limit_s else "   (no limit)"
    draw.text((x, bottom - 60), f"time  {hud.time_s:.1f} s{limit}", font=font(16), fill=TEXT)
    if hud.time_limit_s:
        bar(draw, x, bottom - 34, inner, hud.time_s / hud.time_limit_s, hud.status_color)
    if sample is not None:
        stats = f"camera {sample.fps:.0f} FPS  ·  hand found in {sample.detect_ms:.0f} ms"
        if hud.loop_hz is not None:
            stats += f"  ·  control {hud.loop_hz:.0f} Hz"
        draw.text((x, bottom - 14), stats, font=font(13), fill=MUTED)


# --- Small helpers ------------------------------------------------------------------------------


@cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Segoe UI on Windows; elsewhere DejaVu Sans, which comes with matplotlib."""
    windows_font = Path("C:/Windows/Fonts") / ("seguisb.ttf" if bold else "segoeui.ttf")
    if windows_font.is_file():
        return ImageFont.truetype(str(windows_font), size)
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def content_area(card: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """(x, y) where the card's content starts, the content width and the content bottom."""
    left, top, width, height = card
    return left + PAD, top + PAD, width - 2 * PAD, top + height - PAD


def to_pixels(position: np.ndarray, image: np.ndarray) -> tuple[int, int]:
    """Palm position in image widths (x and y) -> pixel coordinates of the image."""
    width = image.shape[1]
    return int(position[0] * width), int(position[1] * width)


def blend(canvas: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    """Draw a semi-transparent RGBA image onto the RGB canvas at (x, y), in place."""
    height, width = rgba.shape[:2]
    region = canvas[y : y + height, x : x + width]
    alpha = rgba[..., 3:4] / 255.0
    region[:] = (rgba[..., :3] * alpha + region * (1.0 - alpha)).astype(np.uint8)


def bar(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, fraction: float, color) -> None:
    """A thin horizontal bar filled to the given fraction."""
    height = 10
    draw.rounded_rectangle((x, y, x + width, y + height), radius=5, fill=TRACK)
    filled = int(width * min(max(fraction, 0.0), 1.0))
    if filled > 0:
        draw.rounded_rectangle((x, y, x + max(filled, height), y + height), radius=5, fill=color)


@cache  # the instruction changes rarely: wrap each text only once
def wrap(text: str, size: int, width: int) -> tuple[str, ...]:
    """Split text into lines that fit the width (in pixels) at this font size."""
    typeface = font(size)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if measure.textlength(candidate, font=typeface) <= width or not line:
            line = candidate
        else:
            lines.append(line)
            line = word
    return tuple([*lines, line] if line else lines)
