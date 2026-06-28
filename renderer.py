from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from config import (
    BEAM_WIDTH,
    BLOOM_INTENSITY,
    BLOOM_SCALE,
    BLOOM_SIGMA,
    EMISSIVE_SCALE,
    EXPOSURE,
    GAMMA,
    GLOW_SIGMA,
    VIGNETTE_STRENGTH,
)
from beam import Beam, ChargeOrb
from effects import CameraEffects, Shockwave
from particles import ParticleSystem

class Renderer:

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.scale = EMISSIVE_SCALE
        self.ew = max(1, int(round(width * EMISSIVE_SCALE)))
        self.eh = max(1, int(round(height * EMISSIVE_SCALE)))

        self._emissive = np.zeros((self.eh, self.ew, 3), np.float32)
        self._base: Optional[np.ndarray] = None
        self._hist: Optional[np.ndarray] = None
        self._kernels: dict[int, np.ndarray] = {}
        self._vignette = self._build_vignette()
        self._part_sigma_small = max(1.0, 2.0 * EMISSIVE_SCALE / 0.5)
        self._part_sigma_big = max(2.0, 6.0 * EMISSIVE_SCALE / 0.5)
        self._scatter_a = np.zeros((self.eh, self.ew, 3), np.float32)
        self._scatter_b = np.zeros((self.eh, self.ew, 3), np.float32)
        self._base_f = np.zeros((height, width, 3), np.float32)
        self._vig3 = np.ascontiguousarray(self._vignette[:, :, None])

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    def _build_vignette(self) -> np.ndarray:
        ys, xs = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
        cx, cy = self.width * 0.5, self.height * 0.5
        d = np.sqrt(((xs - cx) / cx) ** 2 + ((ys - cy) / cy) ** 2)
        edge = np.clip((d - 0.45) / 0.85, 0.0, 1.0) ** 2
        return (1.0 - VIGNETTE_STRENGTH * edge).astype(np.float32)

    def _kernel(self, diameter: int) -> np.ndarray:
        d = int(max(2, min(diameter, max(self.ew, self.eh))))
        if d % 2:
            d += 1
        k = self._kernels.get(d)
        if k is None:
            r = (d - 1) * 0.5
            ax = np.arange(d, dtype=np.float32) - r
            xx, yy = np.meshgrid(ax, ax)
            dist = np.sqrt(xx * xx + yy * yy) / (r + 1e-6)
            sigma = 0.42
            g = np.exp(-(dist * dist) / (2.0 * sigma * sigma))
            window = np.clip(1.0 - (dist - 0.65) / 0.35, 0.0, 1.0)
            k = (g * window).astype(np.float32)
            self._kernels[d] = k
        return k

    def begin_frame(self, rgb: Optional[np.ndarray]) -> None:
        if rgb is not None:
            if rgb.shape[0] != self.height or rgb.shape[1] != self.width:
                rgb = cv2.resize(rgb, (self.width, self.height))
            self._base = np.ascontiguousarray(rgb)
        self._emissive.fill(0.0)

    def _splat(self, cx: float, cy: float, diameter: float,
               color: np.ndarray, strength: float) -> None:
        d = int(max(2, round(diameter)))
        if d % 2:
            d += 1
        if strength <= 0.0:
            return
        k = self._kernel(d)
        half = d // 2
        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        x1, y1 = x0 + d, y0 + d

        bx0, by0 = max(0, x0), max(0, y0)
        bx1, by1 = min(self.ew, x1), min(self.eh, y1)
        if bx0 >= bx1 or by0 >= by1:
            return
        kx0, ky0 = bx0 - x0, by0 - y0
        sub = k[ky0:ky0 + (by1 - by0), kx0:kx0 + (bx1 - bx0)]
        tint = (color * strength).astype(np.float32)
        self._emissive[by0:by1, bx0:bx1] += sub[:, :, None] * tint

    def _ring(self, cx: float, cy: float, radius: float, thickness: float,
              color: np.ndarray, strength: float) -> None:
        if strength <= 0.0 or radius <= 0.0:
            return
        thickness = max(1.0, thickness)
        pad = radius + thickness * 3.0
        x0 = int(max(0, np.floor(cx - pad)))
        y0 = int(max(0, np.floor(cy - pad)))
        x1 = int(min(self.ew, np.ceil(cx + pad)))
        y1 = int(min(self.eh, np.ceil(cy + pad)))
        if x0 >= x1 or y0 >= y1:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
        ring = np.exp(-((dist - radius) ** 2) / (2.0 * thickness * thickness))
        tint = (color * strength).astype(np.float32)
        self._emissive[y0:y1, x0:x1] += ring[:, :, None] * tint

    def draw_particles(self, system: ParticleSystem) -> None:
        data = system.instance_data()
        n = data.shape[0]
        if n == 0:
            return
        s = self.scale
        ix = np.round(data[:, 0] * s).astype(np.int32)
        iy = np.round(data[:, 1] * s).astype(np.int32)
        inb = (ix >= 0) & (ix < self.ew) & (iy >= 0) & (iy < self.eh)
        if not inb.any():
            return
        ix, iy = ix[inb], iy[inb]
        size = data[inb, 2]
        energy = data[inb, 4:7] * (data[inb, 7] * (1.0 + size * 0.12))[:, None]

        big = size >= 14.0
        for sel, sigma, buf in (
            (~big, self._part_sigma_small, self._scatter_a),
            (big, self._part_sigma_big, self._scatter_b),
        ):
            if not sel.any():
                continue
            buf.fill(0.0)
            np.add.at(buf, (iy[sel], ix[sel]), energy[sel])
            self._emissive += cv2.GaussianBlur(buf, (0, 0), sigma)

    def draw_orb(self, orb: ChargeOrb, core: tuple, edge: tuple,
                 clock: float) -> None:
        s = self.scale
        c = orb.render_center
        cx, cy = float(c[0]) * s, float(c[1]) * s
        r = orb.radius * s
        p = orb.progress
        pulse = 0.9 + 0.1 * np.sin(clock * 8.0)
        core_c = np.asarray(core, np.float32)
        edge_c = np.asarray(edge, np.float32)
        self._splat(cx, cy, r * 3.6, edge_c, (0.35 + 0.45 * p) * pulse)
        self._splat(cx, cy, r * 2.0, edge_c, (0.55 + 0.55 * p) * pulse)
        self._splat(cx, cy, r * 1.0, core_c, (0.9 + 0.7 * p) * pulse)
        self._splat(cx, cy, r * 0.45, np.ones(3, np.float32), 0.8 * p * pulse)

    def draw_beam(self, beam: Beam, core: tuple, edge: tuple) -> None:
        if beam.intensity <= 0.0:
            return
        s = self.scale
        o = beam.origin.astype(np.float32)
        t = beam.tip.astype(np.float32)
        axis = t - o
        length = float(np.hypot(axis[0], axis[1]))
        if length < 1.0:
            return
        width = BEAM_WIDTH * (0.7 + 0.3 * beam.intensity)

        core_c = np.asarray(core, np.float32)
        edge_c = np.asarray(edge, np.float32)
        white = np.ones(3, np.float32)

        step = max(2.0, width * 0.35)
        samples = int(length / step) + 1
        for j in range(samples + 1):
            frac = j / max(1, samples)
            p = o + axis * frac
            cx, cy = float(p[0]) * s, float(p[1]) * s
            noise = 0.6 + 0.4 * np.sin(beam.time * 30.0 + frac * 40.0)
            tip_boost = 0.85 + 0.5 * frac
            inten = beam.intensity
            self._splat(cx, cy, width * 2.4 * s, edge_c, 0.5 * inten * tip_boost)
            self._splat(cx, cy, width * 1.0 * s, core_c, 1.1 * inten * noise * tip_boost)
            self._splat(cx, cy, width * 0.4 * s, white, 0.8 * inten * noise)
        mcx, mcy = float(o[0]) * s, float(o[1]) * s
        self._splat(mcx, mcy, width * 3.0 * s, edge_c, 0.7 * beam.intensity)
        self._splat(mcx, mcy, width * 1.2 * s, white, 1.0 * beam.intensity)

    def draw_shockwave(self, wave: Shockwave) -> None:
        s = self.scale
        cx, cy = float(wave.center[0]) * s, float(wave.center[1]) * s
        radius = wave.radius * s
        progress = wave.progress
        fade = (1.0 - progress) ** 1.5
        thickness = max(1.5, (6.0 + 26.0 * progress) * s)
        self._ring(cx, cy, radius, thickness, np.asarray(wave.color, np.float32),
                   1.5 * fade)
        self._ring(cx, cy, radius, thickness * 0.4, np.ones(3, np.float32),
                   0.8 * fade)

    def composite(self, fx: CameraEffects) -> np.ndarray:
        if self._base is None:
            base = self._base_f
            base.fill(0.0)
        else:
            base = self._base_f
            np.multiply(self._base, np.float32(1.0 / 255.0), out=base,
                        casting="unsafe")

        emissive = self._emissive
        if GLOW_SIGMA > 0.0:
            emissive = cv2.GaussianBlur(emissive, (0, 0), GLOW_SIGMA)

        bw = max(1, int(self.width * BLOOM_SCALE))
        bh = max(1, int(self.height * BLOOM_SCALE))
        small = cv2.resize(emissive, (bw, bh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), BLOOM_SIGMA)
        bloom = cv2.resize(small, (self.ew, self.eh), interpolation=cv2.INTER_LINEAR)

        add = (emissive + bloom * BLOOM_INTENSITY) * EXPOSURE
        g = add / (1.0 + add)
        g = cv2.resize(g, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        out = 1.0 - base
        out *= g
        out += base

        if fx.brightness != 1.0:
            out *= fx.brightness
        out *= self._vig3
        if fx.flash > 0.0:
            out += fx.flash * (1.0 - out)
        np.clip(out, 0.0, 1.0, out=out)

        if GAMMA != 1.0:
            out = out ** (1.0 / GAMMA)

        m = fx.motion_blur
        if m > 0.0 and self._hist is not None:
            out = out * (1.0 - m) + self._hist * m
        self._hist = out.copy()

        img = (out * 255.0).astype(np.uint8)

        sx, sy = fx.shake_offset()
        dx, dy = int(round(sx)), int(round(sy))
        if dx or dy:
            img = np.roll(img, (dy, dx), axis=(0, 1))
        return img

    def release(self) -> None:
        self._emissive = None
        self._hist = None
        self._kernels.clear()
