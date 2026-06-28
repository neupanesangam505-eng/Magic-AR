from __future__ import annotations

from enum import Enum, auto
from typing import Optional

from config import (
    COOLDOWN_TIME,
    GESTURE_HOLD_TIME,
    OPENNESS_THRESHOLD,
    PALM_FACING_THRESHOLD,
    PUSH_VELOCITY_THRESHOLD,
)
from tracking import HandData

class GesturePhase(Enum):

    IDLE = auto()
    ARMED = auto()
    COOLDOWN = auto()

class GestureRecognizer:

    def __init__(self) -> None:
        self._phase = GesturePhase.IDLE
        self._hold_timer = 0.0
        self._cooldown_timer = 0.0
        self._prev_scale: Optional[float] = None

    @property
    def phase(self) -> GesturePhase:
        return self._phase

    @property
    def is_armed(self) -> bool:
        return self._phase == GesturePhase.ARMED

    def reset(self) -> None:
        self._phase = GesturePhase.IDLE
        self._hold_timer = 0.0
        self._cooldown_timer = 0.0
        self._prev_scale = None

    def update(self, hand: Optional[HandData], dt: float) -> bool:
        if self._phase == GesturePhase.COOLDOWN:
            self._cooldown_timer -= dt
            if self._cooldown_timer <= 0.0:
                self._phase = GesturePhase.IDLE
            self._prev_scale = hand.scale if hand else None
            return False

        if hand is None:
            self._phase = GesturePhase.IDLE
            self._hold_timer = 0.0
            self._prev_scale = None
            return False

        pose_ok = (
            hand.openness >= OPENNESS_THRESHOLD
            and hand.palm_facing >= PALM_FACING_THRESHOLD
        )

        push_velocity = 0.0
        if self._prev_scale is not None and dt > 0.0:
            push_velocity = (hand.scale - self._prev_scale) / dt
        self._prev_scale = hand.scale

        fired = False
        if self._phase == GesturePhase.IDLE:
            if pose_ok:
                self._hold_timer += dt
                if self._hold_timer >= GESTURE_HOLD_TIME:
                    self._phase = GesturePhase.ARMED
            else:
                self._hold_timer = 0.0

        elif self._phase == GesturePhase.ARMED:
            if not pose_ok:
                self._phase = GesturePhase.IDLE
                self._hold_timer = 0.0
            elif push_velocity >= PUSH_VELOCITY_THRESHOLD:
                fired = True
                self.trigger_cooldown()

        return fired

    def trigger_cooldown(self) -> None:
        self._phase = GesturePhase.COOLDOWN
        self._cooldown_timer = COOLDOWN_TIME
        self._hold_timer = 0.0
