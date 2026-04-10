from __future__ import annotations

import math
import random
from typing import List

from lidar import LidarScan, ray_angle_to_compass_deg
from maze import Maze


def _beam_deltas(num_rays: int, fov_deg: float) -> List[float]:
    span_rad = math.radians(fov_deg)
    if num_rays <= 1:
        return [0.0]
    if span_rad >= 2.0 * math.pi - 1e-9:
        return [2.0 * math.pi * i / num_rays for i in range(num_rays)]
    half = span_rad / 2.0
    return [-half + (i / (num_rays - 1)) * span_rad for i in range(num_rays)]


def _dda_hit_distance_px(
    maze: Maze,
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cell_size: float,
    max_t_px: float,
) -> float:
    w = maze.width
    h = maze.height
    eps = 1e-12

    map_x = int(math.floor(ox / cell_size))
    map_y = int(math.floor(oy / cell_size))
    if map_x < 0 or map_y < 0 or map_x >= w or map_y >= h:
        return max_t_px
    if maze.is_wall(map_x, map_y):
        return 0.0

    if dx > eps:
        t_max_x = ((map_x + 1) * cell_size - ox) / dx
        t_delta_x = cell_size / abs(dx)
        step_x = 1
    elif dx < -eps:
        t_max_x = (map_x * cell_size - ox) / dx
        t_delta_x = cell_size / abs(dx)
        step_x = -1
    else:
        t_max_x = float("inf")
        t_delta_x = float("inf")
        step_x = 0

    if dy > eps:
        t_max_y = ((map_y + 1) * cell_size - oy) / dy
        t_delta_y = cell_size / abs(dy)
        step_y = 1
    elif dy < -eps:
        t_max_y = (map_y * cell_size - oy) / dy
        t_delta_y = cell_size / abs(dy)
        step_y = -1
    else:
        t_max_y = float("inf")
        t_delta_y = float("inf")
        step_y = 0

    if t_max_x == float("inf") and t_max_y == float("inf"):
        return max_t_px

    while True:
        if t_max_x < t_max_y - eps:
            t = t_max_x
            t_max_x += t_delta_x
            map_x += step_x
        elif t_max_y < t_max_x - eps:
            t = t_max_y
            t_max_y += t_delta_y
            map_y += step_y
        else:
            t = t_max_x
            t_max_x += t_delta_x
            t_max_y += t_delta_y
            map_x += step_x
            map_y += step_y

        if t > max_t_px:
            return max_t_px
        if map_x < 0 or map_y < 0 or map_x >= w or map_y >= h:
            return t
        if maze.is_wall(map_x, map_y):
            return t


def simulate_real_lidar(
    maze: Maze,
    world_x: float,
    world_y: float,
    heading_rad: float,
    cell_size: float,
    meters_per_pixel: float,
    num_rays: int = 72,
    fov_deg: float = 360.0,
    max_range_cells: float = 12.0,
    noise_sigma_frac: float = 0.01,
    angle_noise_rad: float = math.radians(0.2),
    min_range_cells: float = 0.3,
) -> LidarScan:
    max_r_px = max_range_cells * cell_size
    max_r_m = max_r_px * meters_per_pixel
    min_r_px = min_range_cells * cell_size
    deltas = _beam_deltas(num_rays, fov_deg)
    ranges_out: List[float] = []
    angles_out: List[float] = []

    for d in deltas:
        ang_nom = heading_rad + d
        ang = ang_nom + random.gauss(0.0, angle_noise_rad)
        angles_out.append(ang)
        dx = math.cos(ang)
        dy = math.sin(ang)
        hit_px = _dda_hit_distance_px(maze, world_x, world_y, dx, dy, cell_size, max_r_px)

        if hit_px < min_r_px:
            ranges_out.append(float("nan"))
            continue

        dist_m = hit_px * meters_per_pixel
        sigma = noise_sigma_frac * dist_m
        noisy = dist_m + random.gauss(0.0, sigma)
        if noisy < 0.0:
            noisy = 0.0
        elif noisy > max_r_m:
            noisy = max_r_m
        ranges_out.append(noisy)

    return LidarScan(
        angles_rad=tuple(angles_out),
        ranges=tuple(ranges_out),
        max_range=max_r_m,
    )


def scan_to_strings_real(
    scan: LidarScan, max_lines: int = 12, meters_per_pixel: float = 1.0
) -> List[str]:
    n = len(scan.ranges)
    if n == 0:
        return ["(empty scan)"]
    lines: List[str] = []
    step = max(1, n // max_lines)
    for i in range(0, n, step):
        cdeg = ray_angle_to_compass_deg(scan.angles_rad[i])
        r = scan.ranges[i]
        if isinstance(r, float) and math.isnan(r):
            rs = "   nan px (   nan m)"
        else:
            r_m = float(r)
            r_px = r_m / meters_per_pixel
            rs = f"{r_px:6.2f} px ({r_m:6.2f} m)"
        lines.append(f"  ray {i:3d}  bearing {cdeg:7.1f}°  range {rs}")
    max_m = float(scan.max_range)
    max_px = max_m / meters_per_pixel
    lines.insert(
        0,
        f"LiDAR (real): {n} rays, 0°=N cw, max_range {max_px:.1f} px ({max_m:.2f} m)",
    )
    return lines
