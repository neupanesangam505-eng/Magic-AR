from __future__ import annotations

from enum import Enum, auto
from typing import Optional

import numpy as np

import config
from beam import Beam, ChargeOrb
from tracking import HandData

class Phase(Enum):
    IDLE = auto()
    CHARGING = auto()
    FIRING = auto()

class Caster:
    """Per-hand spell state: open palm charges an orb, closing the fist fires."""

    def __init__(self, app, key: str) -> None:
        self.app = app
        self.key = key
        self.phase = Phase.IDLE
        self.orb: Optional[ChargeOrb] = None
        self.beam: Optional[Beam] = None
        self._hold_timer = 0.0
        self._lost_timer = 0.0

    def reset(self) -> None:
        self.phase = Phase.IDLE
        self.orb = None
        self.beam = None
        self._hold_timer = 0.0
        self._lost_timer = 0.0

    def _palm_pixels(self, hand: Optional[HandData]) -> Optional[np.ndarray]:
        if hand is None:
            return None
        return np.array(
            [hand.palm[0] * self.app.width, hand.palm[1] * self.app.height],
            np.float32,
        )

    def begin_charge(self, palm: Optional[np.ndarray]) -> None:
        if self.phase != Phase.IDLE:
            return
        center = palm if palm is not None else np.array(
            [self.app.width * 0.5, self.app.height * 0.6], np.float32
        )
        self.orb = ChargeOrb(center)
        self.phase = Phase.CHARGING
        self._lost_timer = 0.0
        self.app.effects.add_shake(0.18)
        self.app.particles.emit_dust(center, self.app.theme.particle, 36.0, n=18)

    def _fire_beam(self, palm: Optional[np.ndarray],
                   hand: Optional[HandData]) -> None:
        assert self.orb is not None
        origin = self.orb.center
        if hand is not None:
            # hand.direction points wrist -> fingers in normalized coords;
            # scale to pixel space so the beam shoots where the palm points.
            d = hand.direction.astype(np.float32)
            direction = np.array(
                [d[0] * self.app.width, d[1] * self.app.height], np.float32
            )
        else:
            direction = np.array([0.0, -1.0], np.float32)
        if np.linalg.norm(direction) < 1e-3:
            direction = np.array([0.0, -1.0], np.float32)
        self.beam = Beam(origin, direction, self.app.diagonal)
        self.orb = None
        self.phase = Phase.FIRING
        self.app.effects.add_shake(0.45)
        self.app.effects.add_flash(0.35)
        self.app.effects.set_motion_blur(0.55)
        self.app.particles.emit_sparks(
            origin, self.app.theme.particle, n=46, speed=680.0
        )

    def update(self, dt: float, hand: Optional[HandData]) -> None:
        palm = self._palm_pixels(hand)
        pose_ok = (
            hand is not None
            and hand.openness >= config.OPENNESS_THRESHOLD
            and hand.palm_facing >= config.PALM_FACING_THRESHOLD
        )
        closed = hand is not None and hand.openness <= config.CLOSE_THRESHOLD

        if self.phase == Phase.IDLE:
            if pose_ok:
                self._hold_timer += dt
                if self._hold_timer >= config.GESTURE_HOLD_TIME:
                    self.begin_charge(palm)
            else:
                self._hold_timer = 0.0

        elif self.phase == Phase.CHARGING and self.orb is not None:
            self.orb.update(dt, palm)
            self.app.effects.add_shake(0.012)
            if np.random.random() < 0.7:
                self.app.particles.emit_dust(
                    self.orb.center, self.app.theme.particle,
                    self.orb.radius * 1.3, n=3,
                )
            if hand is None:
                self._lost_timer += dt
                if self._lost_timer > 0.5:
                    self.reset()
            else:
                self._lost_timer = 0.0
                # Fire once the fist closes (after a brief minimum charge).
                if closed and self.orb.elapsed >= config.MIN_CHARGE_TIME:
                    self._fire_beam(palm, hand)

        elif self.phase == Phase.FIRING and self.beam is not None:
            self.beam.update(dt, palm)
            if self.beam.consume_impact():
                self.app._impact(self.beam.tip)
            if not self.beam.alive:
                self.beam = None
                self.phase = Phase.IDLE
