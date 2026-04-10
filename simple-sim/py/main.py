#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Optional, Tuple

Cell = Tuple[int, int]

import pygame

from lidar import LidarScan, scan_to_strings, simulate_lidar
from maze import Maze, generate_maze
from gps_sim import GPSSimulator, gps_to_hud_lines
from real_lidar import scan_to_strings_real, simulate_real_lidar
from robot import Pose, draw_car

CELL = 28
CELL_METERS = 0.5
METERS_PER_PIXEL = CELL_METERS / CELL
MARGIN = 8
HUD_WIDTH = 360
THEME = (204, 255, 0)
THEME_DIM = (130, 180, 40)
BG = (10, 12, 8)
HUD_BG = (16, 20, 12)
WALL = (48, 56, 50)
GOAL = (90, 160, 70)
START = (200, 140, 60)
FLOOR_HALL = (22, 28, 20)
TEXT_MAIN = (200, 230, 160)
RAY_MIN = 8
RAY_MAX = 360
RAY_STEP = 8

_PY_DIR = Path(__file__).resolve().parent
_ROOT_ASSETS = _PY_DIR.parent.parent / "assets"
_ASSETS_SEARCH_DIRS = (_PY_DIR / "assets", _ROOT_ASSETS)

LOGO_NAMES = ("Aurora (2).png", "aurora (2).png")
BANNER_NAMES = ("Banner.png", "banner.png", "Aurora (2).png", "aurora (2).png")
BANNER_PAD = 8
BANNER_MAX_H = 96


def _find_asset(names: tuple[str, ...]) -> Optional[Path]:
    for d in _ASSETS_SEARCH_DIRS:
        for name in names:
            p = d / name
            if p.is_file():
                return p
    return None


def _load_surface(path: Path) -> Optional[pygame.Surface]:
    if not path.is_file():
        return None
    surf = pygame.image.load(str(path))
    try:
        return surf.convert_alpha()
    except pygame.error:
        return surf


def _scale_to_fit(surf: pygame.Surface, max_w: int, max_h: int) -> pygame.Surface:
    w, h = surf.get_size()
    if w <= 0 or h <= 0:
        return surf
    scale = min(max_w / w, max_h / h, 1.0)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return pygame.transform.smoothscale(surf, (nw, nh))


def _make_icon_surface(path: Optional[Path]) -> Optional[pygame.Surface]:
    if path is None:
        return None
    s = _load_surface(path)
    if s is None:
        return None
    if s.get_width() > 32 or s.get_height() > 32:
        s = pygame.transform.smoothscale(s, (32, 32))
    return s


def load_banner_surface() -> tuple[Optional[pygame.Surface], int]:
    max_w = HUD_WIDTH - 16
    p = _find_asset(BANNER_NAMES)
    if p is None:
        return None, 0
    s = _load_surface(p)
    if s is None:
        return None, 0
    scaled = _scale_to_fit(s, max_w, BANNER_MAX_H)
    return scaled, scaled.get_height()


def floor_color(maze: Maze, x: int, y: int) -> Tuple[int, int, int]:
    if maze.is_wall(x, y):
        return WALL
    rid = maze.room_id[y][x]
    if rid < 0:
        return FLOOR_HALL
    a = (rid * 17 + 7) % 18
    b = (rid * 11 + 3) % 14
    c = (rid * 19 + 5) % 16
    return (24 + a, 32 + b, 26 + c)


def cell_center(col: int, row: int) -> Tuple[float, float]:
    return (col * CELL + CELL / 2, row * CELL + CELL / 2)


def draw_maze_static(surface: pygame.Surface, maze: Maze) -> None:
    for y in range(maze.height):
        for x in range(maze.width):
            rect = pygame.Rect(x * CELL, y * CELL, CELL, CELL)
            pygame.draw.rect(surface, floor_color(maze, x, y), rect)


def draw_maze_highlights(surface: pygame.Surface, maze: Maze, nav_goal: Optional[Cell]) -> None:
    sc, sr = maze.start
    pygame.draw.rect(surface, START, pygame.Rect(sc * CELL, sr * CELL, CELL, CELL))
    if nav_goal is not None:
        gc, gr = nav_goal
        pygame.draw.rect(surface, GOAL, pygame.Rect(gc * CELL, gr * CELL, CELL, CELL))


def draw_lidar_rays(
    surface: pygame.Surface,
    scan: LidarScan,
    origin: Tuple[float, float],
    color: Tuple[int, int, int],
    range_is_metres: bool,
    meters_per_pixel: float,
) -> None:
    ox, oy = origin
    for ang, r in zip(scan.angles_rad, scan.ranges):
        if isinstance(r, float) and math.isnan(r):
            continue
        r_px = r / meters_per_pixel if range_is_metres else r
        ex = ox + math.cos(ang) * r_px
        ey = oy + math.sin(ang) * r_px
        pygame.draw.line(surface, color, (ox, oy), (ex, ey), 1)


def robot_cell(pose: Pose) -> Cell:
    return (int(pose.x // CELL), int(pose.y // CELL))


def replan_snap_pose(pose: Pose, path: List[Cell]) -> None:
    if not path:
        return
    cx, cy = cell_center(path[0][0], path[0][1])
    pose.x, pose.y = cx, cy


def to_logical(
    mx: float,
    my: float,
    window_w: int,
    window_h: int,
    logical_w: int,
    logical_h: int,
) -> Tuple[float, float]:
    if window_w <= 0 or window_h <= 0:
        return mx, my
    return mx * logical_w / window_w, my * logical_h / window_h


def wrap_text(font: pygame.font.Font, text: str, max_width: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        if font.size(test)[0] <= max_width:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def clamp_rays(n: int) -> int:
    return max(RAY_MIN, min(RAY_MAX, n))


def ray_control_rects(hud_x: int, y: int) -> Tuple[pygame.Rect, pygame.Rect]:
    bw, bh = 40, 26
    inner_w = HUD_WIDTH - 16
    minus_r = pygame.Rect(hud_x, y, bw, bh)
    plus_r = pygame.Rect(hud_x + inner_w - bw, y, bw, bh)
    return minus_r, plus_r


def draw_ray_controls(
    screen: pygame.Surface,
    font: pygame.font.Font,
    font_small: pygame.font.Font,
    hud_x: int,
    y: int,
    num_rays: int,
    minus_r: pygame.Rect,
    plus_r: pygame.Rect,
) -> None:
    pygame.draw.rect(screen, THEME, minus_r, 2)
    pygame.draw.rect(screen, THEME, plus_r, 2)
    m = font_small.render("-", True, THEME)
    p = font_small.render("+", True, THEME)
    screen.blit(m, (minus_r.centerx - m.get_width() // 2, minus_r.centery - m.get_height() // 2))
    screen.blit(p, (plus_r.centerx - p.get_width() // 2, plus_r.centery - p.get_height() // 2))
    lab = font.render(f"Rays: {num_rays}", True, THEME)
    lx = hud_x + (HUD_WIDTH - 16 - lab.get_width()) // 2
    screen.blit(lab, (lx, y + 4))


def mode_toggle_rects(hud_x: int, y: int) -> Tuple[pygame.Rect, pygame.Rect]:
    return pygame.Rect(hud_x, y, 76, 24), pygame.Rect(hud_x + 84, y, 76, 24)


def draw_mode_toggle(
    screen: pygame.Surface,
    font_small: pygame.font.Font,
    hud_x: int,
    y: int,
    use_real: bool,
    simple_r: pygame.Rect,
    real_r: pygame.Rect,
) -> None:
    pygame.draw.rect(screen, THEME if not use_real else HUD_BG, simple_r, 2)
    pygame.draw.rect(screen, THEME if use_real else HUD_BG, real_r, 2)
    s = font_small.render("Simple", True, THEME if not use_real else THEME_DIM)
    r = font_small.render("Real", True, THEME if use_real else THEME_DIM)
    screen.blit(s, (simple_r.x + 8, simple_r.y + 5))
    screen.blit(r, (real_r.x + 18, real_r.y + 5))


def run(seed: int | None, cols: int, rows: int) -> None:
    rng = random.Random(seed)
    maze_seed = rng.randint(0, 2**31 - 1)
    maze = generate_maze(cols, rows, seed=maze_seed)
    nav_goal: Optional[Cell] = None
    path: List[Cell] = [maze.start]
    path_index = 0
    num_rays = 72
    use_real_lidar = False

    pygame.init()
    mw, mh = maze.width * CELL, maze.height * CELL
    logical_w = MARGIN * 3 + mw + HUD_WIDTH
    logical_h = MARGIN * 2 + mh
    window_w = logical_w
    window_h = logical_h
    screen = pygame.display.set_mode((window_w, window_h), pygame.RESIZABLE)
    canvas = pygame.Surface((logical_w, logical_h))
    logo_path = _find_asset(LOGO_NAMES)
    icon_surf = _make_icon_surface(logo_path)
    if icon_surf is not None:
        pygame.display.set_icon(icon_surf)
    banner_surf, banner_h = load_banner_surface()
    pygame.display.set_caption("AMR overview — rooms & corridors — click to navigate (LiDAR, no ROS)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14)
    font_small = pygame.font.SysFont("consolas", 12)

    maze_surf = pygame.Surface((mw, mh))
    draw_maze_static(maze_surf, maze)

    sx, sy = maze.start
    wx, wy = cell_center(sx, sy)
    pose = Pose(wx, wy, 0.0)
    speed = 95.0
    gps = GPSSimulator()

    hud_x = MARGIN * 2 + mw

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        ray_y = MARGIN + 22
        minus_rect, plus_rect = ray_control_rects(hud_x, ray_y)
        mode_y = ray_y + 50
        simple_mode_rect, real_mode_rect = mode_toggle_rects(hud_x, mode_y)
        hud_panel = pygame.Rect(hud_x - 6, 0, logical_w - (hud_x - 6), logical_h)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE:
                if hasattr(event, "size"):
                    nw, nh = event.size
                else:
                    nw, nh = event.w, event.h
                nw = max(nw, logical_w)
                nh = max(nh, logical_h)
                screen = pygame.display.set_mode((nw, nh), pygame.RESIZABLE)
                window_w, window_h = nw, nh
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_LEFT, pygame.K_MINUS, pygame.K_KP_MINUS):
                    num_rays = clamp_rays(num_rays - RAY_STEP)
                elif event.key in (pygame.K_RIGHT, pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    num_rays = clamp_rays(num_rays + RAY_STEP)
            elif event.type == pygame.MOUSEWHEEL:
                mx, my = pygame.mouse.get_pos()
                mx, my = to_logical(mx, my, window_w, window_h, logical_w, logical_h)
                if hud_panel.collidepoint(mx, my):
                    if event.y > 0:
                        num_rays = clamp_rays(num_rays + RAY_STEP)
                    elif event.y < 0:
                        num_rays = clamp_rays(num_rays - RAY_STEP)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                mx, my = to_logical(mx, my, window_w, window_h, logical_w, logical_h)
                if minus_rect.collidepoint(mx, my):
                    num_rays = clamp_rays(num_rays - RAY_STEP)
                elif plus_rect.collidepoint(mx, my):
                    num_rays = clamp_rays(num_rays + RAY_STEP)
                elif simple_mode_rect.collidepoint(mx, my):
                    use_real_lidar = False
                elif real_mode_rect.collidepoint(mx, my):
                    use_real_lidar = True
                elif MARGIN <= mx < MARGIN + mw and MARGIN <= my < MARGIN + mh:
                    gx = int((mx - MARGIN) // CELL)
                    gy = int((my - MARGIN) // CELL)
                    if not maze.is_wall(gx, gy):
                        nav_goal = (gx, gy)
                        new_path = maze.bfs_path(robot_cell(pose), nav_goal)
                        if new_path:
                            path = new_path
                            path_index = 0
                            replan_snap_pose(pose, path)

        if path_index + 1 < len(path):
            tx, ty = cell_center(path[path_index + 1][0], path[path_index + 1][1])
            dx, dy = tx - pose.x, ty - pose.y
            dist = math.hypot(dx, dy)
            if dist > 3.0:
                step = min(speed * dt, dist)
                if dist > 1e-6:
                    pose.x += (dx / dist) * step
                    pose.y += (dy / dist) * step
            else:
                pose.x, pose.y = tx, ty
                path_index += 1

        gps_reading = gps.update(pose.x, pose.y, METERS_PER_PIXEL)

        if use_real_lidar:
            scan = simulate_real_lidar(
                maze,
                pose.x,
                pose.y,
                pose.heading_rad,
                float(CELL),
                METERS_PER_PIXEL,
                num_rays=num_rays,
            )
        else:
            scan = simulate_lidar(
                maze,
                pose.x,
                pose.y,
                pose.heading_rad,
                float(CELL),
                num_rays=num_rays,
            )

        canvas.fill(BG)
        pygame.draw.rect(canvas, HUD_BG, hud_panel)
        pygame.draw.rect(canvas, THEME, hud_panel, 2)

        canvas.blit(maze_surf, (MARGIN, MARGIN))
        play = canvas.subsurface(pygame.Rect(MARGIN, MARGIN, mw, mh))
        draw_maze_highlights(play, maze, nav_goal)

        draw_lidar_rays(
            play,
            scan,
            (pose.x, pose.y),
            THEME,
            use_real_lidar,
            METERS_PER_PIXEL,
        )
        draw_car(play, pose, body_length=CELL * 0.72, body_width=CELL * 0.42)

        title = font.render("Simulated LiDAR", True, THEME)
        canvas.blit(title, (hud_x, MARGIN))

        draw_ray_controls(canvas, font, font_small, hud_x, ray_y, num_rays, minus_rect, plus_rect)

        hint = font_small.render("[-] [+]  Left/Right  +/- keys  wheel on panel", True, THEME_DIM)
        canvas.blit(hint, (hud_x, ray_y + 30))

        draw_mode_toggle(canvas, font_small, hud_x, mode_y, use_real_lidar, simple_mode_rect, real_mode_rect)

        if use_real_lidar:
            hud_lines = scan_to_strings_real(scan, max_lines=10, meters_per_pixel=METERS_PER_PIXEL)
        else:
            hud_lines = scan_to_strings(scan, max_lines=10, meters_per_pixel=METERS_PER_PIXEL)
        hud_lines.append("")
        hud_lines.extend(gps_to_hud_lines(gps_reading))
        hud_lines.append("")
        hud_lines.append(f"Maze seed: {maze_seed}")
        hud_lines.append(f"Map: {maze.width}×{maze.height} cells  (rooms + corridors)")
        if nav_goal is None:
            hud_lines.append("Goal: —  (click a free cell)")
            hud_lines.append("Status: idle at start")
        else:
            hud_lines.append(f"Goal cell: ({nav_goal[0]}, {nav_goal[1]})")
            hud_lines.append(f"Path len: {len(path)}  step: {path_index + 1}/{len(path)}")
        hud_lines.append("Click: destination  |  Esc: quit")

        y = mode_y + 32
        max_w = HUD_WIDTH - 20
        for line in hud_lines:
            for sub in wrap_text(font_small, line, max_w) if len(line) > 60 else [line]:
                surf = font_small.render(sub, True, TEXT_MAIN)
                canvas.blit(surf, (hud_x, y))
                y += 16
            bottom_reserve = banner_h + BANNER_PAD + 12 if banner_h > 0 else 24
            if y > logical_h - bottom_reserve:
                break

        if banner_surf is not None:
            bw = banner_surf.get_width()
            bh = banner_surf.get_height()
            bx = logical_w - bw - BANNER_PAD
            by = logical_h - bh - BANNER_PAD
            br = pygame.Rect(bx - 2, by - 2, bw + 4, bh + 4)
            pygame.draw.rect(canvas, HUD_BG, br)
            pygame.draw.rect(canvas, THEME, br, 1)
            canvas.blit(banner_surf, (bx, by))

        scaled = pygame.transform.smoothscale(canvas, (window_w, window_h))
        screen.blit(scaled, (0, 0))
        pygame.display.flip()

    pygame.quit()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cols", type=int, default=10)
    ap.add_argument("--rows", type=int, default=8)
    args = ap.parse_args()
    run(seed=args.seed, cols=args.cols, rows=args.rows)


if __name__ == "__main__":
    main()
