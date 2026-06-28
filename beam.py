from __future__ import annotations

import math
from enum import Enum, auto
from typing import Optional

import numpy as np

from config import (
    BEAM_FADE_TIME,
    BEAM_GROW_TIME,
    BEAM_HOLD_TIME,
    BEAM_MAX_LENGTH,
    BEAM_WIDTH,
    CHARGE_TIME,
    ORB_MAX_RADIUS,
    ORB_VIBRATION,
)

class ChargeOrb:

    def __init__(self, center: np.ndarray) -> None:
        self.center = center.astype(np.float32).copy()
        self.elapsed = 0.0
        self.jitter = np.zeros(2, np.float32)

    @property
    def progress(self) -> float:
        return min(self.elapsed / CHARGE_TIME, 1.0)

    @property
    def done(self) -> bool:
        return self.elapsed >= CHARGE_TIME

    @property
    def radius(self) -> float:
        p = self.progress
        return ORB_MAX_RADIUS * (1.0 - (1.0 - p) ** 2)

    @property
    def render_center(self) -> np.ndarray:
        return self.center + self.jitter

    def update(self, dt: float, palm: Optional[np.ndarray]) -> None:
        self.elapsed += dt
        if palm is not None:
            self.center += (palm - self.center) * min(1.0, dt * 18.0)
        amp = ORB_VIBRATION * self.progress
        self.jitter = np.random.uniform(-amp, amp, 2).astype(np.float32)

class BeamPhase(Enum):
    GROW = auto()
    HOLD = auto()
    FADE = auto()
    DEAD = auto()

class Beam:

    def __init__(self, origin: np.ndarray, direction: np.ndarray,
                 diagonal: float) -> None:
        self.origin = origin.astype(np.float32).copy()
        d = direction.astype(np.float32)
        n = float(np.linalg.norm(d))
        self.direction = d / n if n > 1e-6 else np.array([0.0, -1.0], np.float32)
        self.max_length = BEAM_MAX_LENGTH * diagonal
        self.phase = BeamPhase.GROW
        self.elapsed = 0.0
        self.time = 0.0
        self.length = 0.0
        self.intensity = 0.0
        self._impact_fired = False

    @property
    def alive(self) -> bool:
        return self.phase != BeamPhase.DEAD

    @property
    def tip(self) -> np.ndarray:
        return self.origin + self.direction * self.length

    def consume_impact(self) -> bool:
        if self.length >= self.max_length - 1.0 and not self._impact_fired:
            self._impact_fired = True
            return True
        return False

    def update(self, dt: float, palm: Optional[np.ndarray]) -> None:
        self.time += dt
        self.elapsed += dt
        if palm is not None:
            self.origin += (palm - self.origin) * min(1.0, dt * 16.0)

        if self.phase == BeamPhase.GROW:
            t = min(self.elapsed / BEAM_GROW_TIME, 1.0)
            self.length = self.max_length * (t * t * (3 - 2 * t))
            self.intensity = t
            if t >= 1.0:
                self.phase = BeamPhase.HOLD
                self.elapsed = 0.0
        elif self.phase == BeamPhase.HOLD:
            self.length = self.max_length
            self.intensity = 1.0
            if self.elapsed >= BEAM_HOLD_TIME:
                self.phase = BeamPhase.FADE
                self.elapsed = 0.0
        elif self.phase == BeamPhase.FADE:
            t = min(self.elapsed / BEAM_FADE_TIME, 1.0)
            self.intensity = 1.0 - t
            if t >= 1.0:
                self.phase = BeamPhase.DEAD
                self.intensity = 0.0
