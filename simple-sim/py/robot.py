from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pygame


@dataclass
class Pose:
    x: float
    y: float
    heading_rad: float


def draw_car(
    surface: pygame.Surface,
    pose: Pose,
    body_length: float,
    body_width: float,
    color_body: Tuple[int, int, int] = (40, 90, 200),
    color_outline: Tuple[int, int, int] = (15, 30, 80),
    color_window: Tuple[int, int, int] = (180, 210, 255),
) -> None:
    cx, cy = pose.x, pose.y
    L, W = body_length, body_width

    def to_world(px: float, py: float) -> Tuple[float, float]:
        return px + cx, py + cy

    hw, hl = W / 2, L / 2
    chassis = [
        to_world(-hw, -hl),
        to_world(hw, -hl),
        to_world(hw, hl),
        to_world(-hw, hl),
    ]
    pygame.draw.polygon(surface, color_body, [pygame.Vector2(p) for p in chassis])
    pygame.draw.polygon(surface, color_outline, [pygame.Vector2(p) for p in chassis], 2)

    cab = [
        to_world(-W * 0.35, -L * 0.15),
        to_world(W * 0.35, -L * 0.15),
        to_world(W * 0.25, L * 0.35),
        to_world(-W * 0.25, L * 0.35),
    ]
    pygame.draw.polygon(surface, color_window, [pygame.Vector2(p) for p in cab])
    pygame.draw.polygon(surface, color_outline, [pygame.Vector2(p) for p in cab], 1)

    bumper = [
        to_world(-hw * 0.9, hl * 0.85),
        to_world(hw * 0.9, hl * 0.85),
        to_world(hw * 0.7, hl * 1.05),
        to_world(-hw * 0.7, hl * 1.05),
    ]
    pygame.draw.polygon(surface, color_outline, [pygame.Vector2(p) for p in bumper], 2)
