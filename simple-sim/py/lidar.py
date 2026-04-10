from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from maze import Maze


@dataclass(frozen=True)
class LidarScan:
    angles_rad: Tuple[float, ...]
    ranges: Tuple[float, ...]
    max_range: float


def ray_angle_to_compass_deg(ang_rad: float) -> float:
    return (math.degrees(ang_rad) + 90.0) % 360.0


def simulate_lidar(
    maze: Maze,
    world_x: float,
    world_y: float,
    heading_rad: float,
    cell_size: float,
    num_rays: int = 72,
    fov_deg: float = 360.0,
    max_range_cells: float = 12.0,
    ray_step_px: float = 1.0,
) -> LidarScan:
    max_r = max_range_cells * cell_size
    span_rad = math.radians(fov_deg)
    if num_rays <= 1:
        deltas = [0.0]
    elif span_rad >= 2.0 * math.pi - 1e-9:
        deltas = [2.0 * math.pi * i / num_rays for i in range(num_rays)]
    else:
        half = span_rad / 2.0
        deltas = [-half + (i / (num_rays - 1)) * span_rad for i in range(num_rays)]

    ranges: List[float] = []
    angles: List[float] = []
    w_px = maze.width * cell_size
    h_px = maze.height * cell_size

    for d in deltas:
        ang = heading_rad + d
        angles.append(ang)
        dx = math.cos(ang)
        dy = math.sin(ang)
        dist = 0.0
        while dist < max_r:
            dist += ray_step_px
            px = world_x + dx * dist
            py = world_y + dy * dist
            if px < 0 or py < 0 or px >= w_px or py >= h_px:
                ranges.append(dist)
                break
            gx = int(px // cell_size)
            gy = int(py // cell_size)
            if maze.is_wall(gx, gy):
                ranges.append(dist)
                break
        else:
            ranges.append(max_r)

    return LidarScan(
        angles_rad=tuple(angles),
        ranges=tuple(ranges),
        max_range=max_r,
    )


def scan_to_strings(
    scan: LidarScan, max_lines: int = 12, meters_per_pixel: float = 1.0
) -> List[str]:
    n = len(scan.ranges)
    if n == 0:
        return ["(empty scan)"]
    lines: List[str] = []
    step = max(1, n // max_lines)
    for i in range(0, n, step):
        cdeg = ray_angle_to_compass_deg(scan.angles_rad[i])
        r_px = float(scan.ranges[i])
        r_m = r_px * meters_per_pixel
        rs = f"{r_px:6.2f} px ({r_m:6.2f} m)"
        lines.append(f"  ray {i:3d}  bearing {cdeg:7.1f}°  range {rs}")
    max_px = float(scan.max_range)
    max_m = max_px * meters_per_pixel
    lines.insert(
        0,
        f"LiDAR: {n} rays, 0°=N cw, max_range {max_px:.1f} px ({max_m:.2f} m)",
    )
    return lines
