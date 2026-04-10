from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class GPSReading:
    x_m: float
    y_m: float
    sigma_horizontal_m: float


class GPSSimulator:
    def __init__(self, position_noise_sigma_m: float = 2.5) -> None:
        self._sigma = position_noise_sigma_m

    def update(self, pose_x_px: float, pose_y_px: float, meters_per_pixel: float) -> GPSReading:
        true_x = pose_x_px * meters_per_pixel
        true_y = pose_y_px * meters_per_pixel
        x = true_x + random.gauss(0.0, self._sigma)
        y = true_y + random.gauss(0.0, self._sigma)
        return GPSReading(
            x_m=x,
            y_m=y,
            sigma_horizontal_m=self._sigma,
        )


def gps_to_hud_lines(r: GPSReading) -> List[str]:
    return [
        "GPS (simulated)",
        f"  est. position  x {r.x_m:+8.2f} m  y {r.y_m:+8.2f} m  (map frame)",
        f"  model σ_h ≈ {r.sigma_horizontal_m:.1f} m  (Gaussian noise)",
    ]
