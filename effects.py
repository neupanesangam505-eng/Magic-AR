from __future__ import annotations

import numpy as np

from config import EXPLOSION_MAX_RADIUS, EXPLOSION_TIME, VIGNETTE_STRENGTH

class CameraEffects:

    def __init__(self) -> None:
        self._trauma = 0.0
        self._flash = 0.0
        self._brightness = 1.0
        self._motion = 0.0
        self.max_shake_px = 26.0

    def add_shake(self, amount: float) -> None:
        self._trauma = min(1.0, self._trauma + amount)

    def add_flash(self, amount: float) -> None:
        self._flash = min(1.0, self._flash + amount)

    def pulse_brightness(self, amount: float) -> None:
        self._brightness = max(self._brightness, 1.0 + amount)

    def set_motion_blur(self, amount: float) -> None:
        self._motion = max(self._motion, min(1.0, amount))

    def update(self, dt: float) -> None:
        self._trauma = max(0.0, self._trauma - dt * 1.4)
        self._flash = max(0.0, self._flash - dt * 3.0)
        self._brightness += (1.0 - self._brightness) * min(1.0, dt * 6.0)
        self._motion = max(0.0, self._motion - dt * 2.2)

    def shake_offset(self) -> tuple[float, float]:
        mag = (self._trauma ** 2) * self.max_shake_px
        ang = np.random.uniform(0, 2 * np.pi)
        return (float(np.cos(ang) * mag), float(np.sin(ang) * mag))

    @property
    def flash(self) -> float:
        return self._flash

    @property
    def brightness(self) -> float:
        return self._brightness

    @property
    def motion_blur(self) -> float:
        return self._motion

    @property
    def vignette(self) -> float:
        return VIGNETTE_STRENGTH

class Shockwave:

    def __init__(self, center: np.ndarray, color: tuple[float, float, float]) -> None:
        self.center = center.astype(np.float32).copy()
        self.color = color
        self.elapsed = 0.0

    @property
    def progress(self) -> float:
        return min(self.elapsed / EXPLOSION_TIME, 1.0)

    @property
    def alive(self) -> bool:
        return self.elapsed < EXPLOSION_TIME

    @property
    def radius(self) -> float:
        p = self.progress
        return EXPLOSION_MAX_RADIUS * (1.0 - (1.0 - p) ** 3)

    def update(self, dt: float) -> None:
        self.elapsed += dt
