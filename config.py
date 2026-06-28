from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent
ASSETS_DIR: Path = ROOT_DIR / "assets"
TEXTURE_DIR: Path = ASSETS_DIR / "textures"
SOUND_DIR: Path = ASSETS_DIR / "sounds"

WINDOW_TITLE: str = "Magic AR"
CAM_WIDTH: int = 1280
CAM_HEIGHT: int = 720
CAM_INDEX: int = 0
TARGET_FPS: int = 60
DETECT_SCALE: float = 0.5

EMISSIVE_SCALE: float = 0.5
BLOOM_SCALE: float = 0.25
BLOOM_INTENSITY: float = 1.35
BLOOM_SIGMA: float = 9.0
GLOW_SIGMA: float = 2.0
VIGNETTE_STRENGTH: float = 0.45
EXPOSURE: float = 1.15
GAMMA: float = 1.0

OPENNESS_THRESHOLD: float = 0.55  # open palm starts charging
CLOSE_THRESHOLD: float = 0.35     # closing past this (fist) fires the beam
PALM_FACING_THRESHOLD: float = 0.30
MIN_CHARGE_TIME: float = 0.12     # ignore instant open/close flickers
GESTURE_HOLD_TIME: float = 0.12
COOLDOWN_TIME: float = 1.2

CHARGE_TIME: float = 1.0
BEAM_GROW_TIME: float = 0.18
BEAM_HOLD_TIME: float = 0.35
BEAM_FADE_TIME: float = 0.22
BEAM_MAX_LENGTH: float = 1.05
BEAM_WIDTH: float = 110.0

ORB_MAX_RADIUS: float = 60.0
ORB_VIBRATION: float = 4.0

EXPLOSION_TIME: float = 0.6
EXPLOSION_MAX_RADIUS: float = 520.0

MAX_PARTICLES: int = 4000
GRAVITY: float = 220.0

@dataclass(frozen=True)
class ColorTheme:

    name: str
    core: tuple[float, float, float]
    edge: tuple[float, float, float]
    particle: tuple[float, float, float]

THEMES: dict[int, ColorTheme] = {
    1: ColorTheme("blue", (0.55, 0.80, 1.00), (0.10, 0.35, 1.00), (0.60, 0.85, 1.00)),
    2: ColorTheme("purple", (0.85, 0.55, 1.00), (0.50, 0.12, 0.95), (0.80, 0.45, 1.00)),
    3: ColorTheme("gold", (1.00, 0.92, 0.55), (1.00, 0.62, 0.12), (1.00, 0.80, 0.35)),
    4: ColorTheme("green", (0.60, 1.00, 0.70), (0.10, 0.85, 0.35), (0.55, 1.00, 0.60)),
    5: ColorTheme("red", (1.00, 0.60, 0.45), (0.95, 0.12, 0.10), (1.00, 0.45, 0.35)),
}

DEFAULT_THEME_KEY: int = 1
