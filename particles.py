from __future__ import annotations

from typing import Optional

import numpy as np

from config import GRAVITY, MAX_PARTICLES

_INSTANCE_FLOATS = 8

class ParticleSystem:

    def __init__(self, capacity: int = MAX_PARTICLES) -> None:
        self.capacity = capacity
        self._count = 0
        self.pos = np.zeros((capacity, 2), np.float32)
        self.vel = np.zeros((capacity, 2), np.float32)
        self.life = np.zeros(capacity, np.float32)
        self.max_life = np.ones(capacity, np.float32)
        self.size = np.zeros(capacity, np.float32)
        self.size_vel = np.zeros(capacity, np.float32)
        self.rot = np.zeros(capacity, np.float32)
        self.rot_vel = np.zeros(capacity, np.float32)
        self.color = np.zeros((capacity, 3), np.float32)
        self.brightness = np.ones(capacity, np.float32)
        self.drag = np.zeros(capacity, np.float32)
        self.gravity_scale = np.zeros(capacity, np.float32)

    @property
    def count(self) -> int:
        return self._count

    def update(self, dt: float) -> None:
        n = self._count
        if n == 0:
            return
        s = slice(0, n)
        self.vel[s, 1] += GRAVITY * self.gravity_scale[s] * dt
        self.vel[s] *= np.exp(-self.drag[s] * dt)[:, None]
        self.pos[s] += self.vel[s] * dt
        self.size[s] += self.size_vel[s] * dt
        self.rot[s] += self.rot_vel[s] * dt
        self.life[s] -= dt
        self._compact()

    def _compact(self) -> None:
        n = self._count
        alive = (self.life[:n] > 0.0) & (self.size[:n] > 0.3)
        if alive.all():
            return
        idx = np.nonzero(alive)[0]
        m = idx.size
        for arr in self._arrays():
            arr[:m] = arr[idx]
        self._count = m

    def _arrays(self) -> tuple[np.ndarray, ...]:
        return (
            self.pos, self.vel, self.life, self.max_life, self.size,
            self.size_vel, self.rot, self.rot_vel, self.color,
            self.brightness, self.drag, self.gravity_scale,
        )

    def _alloc(self, n: int) -> Optional[np.ndarray]:
        free = self.capacity - self._count
        n = min(n, free)
        if n <= 0:
            return None
        start = self._count
        self._count += n
        return np.arange(start, start + n)

    def emit_sparks(self, center: np.ndarray, color: tuple[float, float, float],
                    n: int = 24, speed: float = 520.0) -> None:
        i = self._alloc(n)
        if i is None:
            return
        ang = np.random.uniform(0, 2 * np.pi, i.size)
        mag = np.random.uniform(0.3, 1.0, i.size) * speed
        self.pos[i] = center
        self.vel[i] = np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None]
        self.life[i] = self.max_life[i] = np.random.uniform(0.3, 0.7, i.size)
        self.size[i] = np.random.uniform(3, 7, i.size)
        self.size_vel[i] = -8.0
        self.rot[i] = ang
        self.rot_vel[i] = np.random.uniform(-6, 6, i.size)
        self.color[i] = color
        self.brightness[i] = np.random.uniform(1.2, 2.0, i.size)
        self.drag[i] = 2.2
        self.gravity_scale[i] = 0.6

    def emit_smoke(self, center: np.ndarray, n: int = 10) -> None:
        i = self._alloc(n)
        if i is None:
            return
        ang = np.random.uniform(0, 2 * np.pi, i.size)
        mag = np.random.uniform(20, 70, i.size)
        self.pos[i] = center + np.random.uniform(-12, 12, (i.size, 2))
        self.vel[i] = np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None]
        self.vel[i, 1] -= 60.0
        self.life[i] = self.max_life[i] = np.random.uniform(0.7, 1.4, i.size)
        self.size[i] = np.random.uniform(18, 34, i.size)
        self.size_vel[i] = np.random.uniform(20, 45, i.size)
        self.rot[i] = ang
        self.rot_vel[i] = np.random.uniform(-1.5, 1.5, i.size)
        self.color[i] = (0.32, 0.30, 0.40)
        self.brightness[i] = np.random.uniform(0.25, 0.5, i.size)
        self.drag[i] = 1.4
        self.gravity_scale[i] = -0.1

    def emit_dust(self, center: np.ndarray, color: tuple[float, float, float],
                  radius: float, n: int = 12) -> None:
        i = self._alloc(n)
        if i is None:
            return
        ang = np.random.uniform(0, 2 * np.pi, i.size)
        r = radius * np.random.uniform(0.7, 1.3, i.size)
        self.pos[i] = center + np.stack([np.cos(ang), np.sin(ang)], 1) * r[:, None]
        tangent = np.stack([-np.sin(ang), np.cos(ang)], 1)
        self.vel[i] = tangent * np.random.uniform(60, 140, i.size)[:, None]
        self.life[i] = self.max_life[i] = np.random.uniform(0.35, 0.8, i.size)
        self.size[i] = np.random.uniform(2, 5, i.size)
        self.size_vel[i] = -3.0
        self.rot[i] = ang
        self.rot_vel[i] = np.random.uniform(-4, 4, i.size)
        self.color[i] = color
        self.brightness[i] = np.random.uniform(1.0, 1.8, i.size)
        self.drag[i] = 0.8
        self.gravity_scale[i] = 0.0

    def emit_fragments(self, center: np.ndarray, direction: np.ndarray,
                       color: tuple[float, float, float], n: int = 18) -> None:
        i = self._alloc(n)
        if i is None:
            return
        base = np.arctan2(direction[1], direction[0])
        ang = base + np.random.uniform(-0.9, 0.9, i.size)
        mag = np.random.uniform(300, 760, i.size)
        self.pos[i] = center
        self.vel[i] = np.stack([np.cos(ang), np.sin(ang)], 1) * mag[:, None]
        self.life[i] = self.max_life[i] = np.random.uniform(0.4, 0.9, i.size)
        self.size[i] = np.random.uniform(4, 9, i.size)
        self.size_vel[i] = -6.0
        self.rot[i] = ang
        self.rot_vel[i] = np.random.uniform(-3, 3, i.size)
        self.color[i] = color
        self.brightness[i] = np.random.uniform(1.4, 2.4, i.size)
        self.drag[i] = 1.6
        self.gravity_scale[i] = 0.4

    def emit_explosion(self, center: np.ndarray,
                       color: tuple[float, float, float]) -> None:
        self.emit_sparks(center, color, n=80, speed=900.0)
        self.emit_fragments(center, np.array([1.0, 0.0], np.float32), color, n=40)
        self.emit_smoke(center, n=26)

    def instance_data(self) -> np.ndarray:
        n = self._count
        if n == 0:
            return np.empty((0, _INSTANCE_FLOATS), np.float32)
        data = np.empty((n, _INSTANCE_FLOATS), np.float32)
        data[:, 0:2] = self.pos[:n]
        data[:, 2] = self.size[:n]
        data[:, 3] = self.rot[:n]
        data[:, 4:7] = self.color[:n]
        fade = np.clip(self.life[:n] / np.maximum(self.max_life[:n], 1e-4), 0, 1)
        data[:, 7] = fade * self.brightness[:n]
        return data
