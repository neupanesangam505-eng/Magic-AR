from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pygame

import config
from camera import Camera
from caster import Caster
from effects import CameraEffects, Shockwave
from particles import ParticleSystem
from renderer import Renderer
from tracking import HandData, Tracker

class App:

    def __init__(self) -> None:
        self.width = config.CAM_WIDTH
        self.height = config.CAM_HEIGHT
        self.diagonal = math.hypot(self.width, self.height)

        self._init_window()

        self.camera = Camera().start()
        self.tracker = Tracker()
        self.particles = ParticleSystem()
        self.effects = CameraEffects()
        self.renderer = Renderer(self.width, self.height)

        # One independent caster per hand so both arms can fire at once.
        self.casters = {key: Caster(self, key) for key in ("Left", "Right")}
        self.shockwaves: list[Shockwave] = []
        self.theme_key = config.DEFAULT_THEME_KEY
        self._clock_time = 0.0

        self.clock = pygame.time.Clock()
        self.running = True

    def _init_window(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption(config.WINDOW_TITLE)

    @property
    def theme(self) -> config.ColorTheme:
        return config.THEMES[self.theme_key]

    def _palm_pixels(self, hand: Optional[HandData]) -> Optional[np.ndarray]:
        if hand is None:
            return None
        return np.array(
            [hand.palm[0] * self.width, hand.palm[1] * self.height], np.float32
        )

    @staticmethod
    def _hand_for(hands: list[HandData], key: str) -> Optional[HandData]:
        for hand in hands:
            if hand.handedness == key:
                return hand
        return None

    def _handle_events(self, hands: list[HandData]) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_r:
                    self._reset()
                elif event.key == pygame.K_SPACE:
                    self._debug_charge(hands)
                elif pygame.K_1 <= event.key <= pygame.K_5:
                    self.theme_key = event.key - pygame.K_0

    def _debug_charge(self, hands: list[HandData]) -> None:
        for key, caster in self.casters.items():
            hand = self._hand_for(hands, key)
            if hand is not None:
                caster.begin_charge(self._palm_pixels(hand))
                return
        self.casters["Right"].begin_charge(None)

    def _reset(self) -> None:
        for caster in self.casters.values():
            caster.reset()
        self.shockwaves.clear()
        self.particles = ParticleSystem()

    def _impact(self, point: np.ndarray) -> None:
        self.shockwaves.append(Shockwave(point.copy(), self.theme.edge))
        self.particles.emit_explosion(point, self.theme.particle)
        self.effects.add_shake(0.9)
        self.effects.add_flash(0.7)
        self.effects.pulse_brightness(0.5)
        self.effects.set_motion_blur(0.6)

    def update(self, dt: float, hands: list[HandData]) -> None:
        self._clock_time += dt

        for key, caster in self.casters.items():
            caster.update(dt, self._hand_for(hands, key))

        for wave in self.shockwaves:
            wave.update(dt)
        self.shockwaves = [w for w in self.shockwaves if w.alive]
        self.particles.update(dt)
        self.effects.update(dt)

    def render(self, frame: Optional[np.ndarray]) -> None:
        self.renderer.begin_frame(frame)

        core, edge = self.theme.core, self.theme.edge
        for caster in self.casters.values():
            if caster.beam is not None:
                self.renderer.draw_beam(caster.beam, core, edge)
        for caster in self.casters.values():
            if caster.orb is not None:
                self.renderer.draw_orb(caster.orb, core, edge, self._clock_time)
        for wave in self.shockwaves:
            self.renderer.draw_shockwave(wave)
        self.renderer.draw_particles(self.particles)

        img = self.renderer.composite(self.effects)
        surface = pygame.image.frombuffer(
            img.tobytes(), (self.width, self.height), "RGB"
        )
        self.screen.blit(surface, (0, 0))
        pygame.display.flip()

    def run(self) -> None:
        try:
            while self.running:
                dt = min(self.clock.tick(config.TARGET_FPS) / 1000.0, 0.05)
                frame = self.camera.read_rgb()

                hands: list[HandData] = []
                if frame is not None:
                    hands = self.tracker.process(frame).hands

                self._handle_events(hands)
                self.update(dt, hands)
                self.render(frame)

                pygame.display.set_caption(
                    f"{config.WINDOW_TITLE} - {self.theme.name} "
                    f"- {self.clock.get_fps():.0f} FPS"
                )
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.camera.release()
        self.tracker.close()
        self.renderer.release()
        pygame.quit()

def main() -> None:
    App().run()

if __name__ == "__main__":
    main()
