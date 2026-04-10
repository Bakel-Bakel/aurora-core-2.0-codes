from __future__ import annotations

import random
from collections import deque
from typing import List, Tuple


Cell = Tuple[int, int]
Rect = Tuple[int, int, int, int]


class Maze:
    def __init__(
        self,
        width: int,
        height: int,
        rng: random.Random | None = None,
        max_attempts: int = 80,
    ) -> None:
        if width % 2 == 0 or height % 2 == 0:
            raise ValueError("width and height must be odd (outer wall ring).")
        self.width = width
        self.height = height
        self._rng = rng or random.Random()
        self.grid: List[List[bool]]
        self.room_id: List[List[int]]
        self._rooms: List[Rect]
        self._start: Cell
        self._goal: Cell
        self.grid, self.room_id, self._rooms, self._start, self._goal = self._generate_with_retry(
            max_attempts
        )

    def _generate_with_retry(self, max_attempts: int) -> tuple:
        for _ in range(max_attempts):
            built = self._build()
            if built is None:
                continue
            g, rid, rooms, s, gl = built
            if g[s[1]][s[0]] or g[gl[1]][gl[0]]:
                continue
            if not self._bfs_reachable(g, s, gl):
                continue
            return g, rid, rooms, s, gl
        raise RuntimeError("Could not build a connected room map; try a larger size or different seed.")

    def _bfs_reachable(self, grid: List[List[bool]], start: Cell, goal: Cell) -> bool:
        w, h = self.width, self.height

        def neigh(cx: int, cy: int) -> List[Cell]:
            o: List[Cell] = []
            for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and not grid[ny][nx]:
                    o.append((nx, ny))
            return o

        seen = {start}
        q: deque[Cell] = deque([start])
        while q:
            c = q.popleft()
            if c == goal:
                return True
            for nb in neigh(c[0], c[1]):
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return False

    def _build(self) -> tuple | None:
        rng = self._rng
        w, h = self.width, self.height
        grid: List[List[bool]] = [[True] * w for _ in range(h)]
        rid: List[List[int]] = [[-1] * w for _ in range(h)]

        for x in range(w):
            grid[0][x] = True
            grid[h - 1][x] = True
        for y in range(h):
            grid[y][0] = True
            grid[y][w - 1] = True

        rooms = self._place_rooms(grid, rid, rng)
        if len(rooms) < 2:
            return None

        centers = [self._rect_center(r) for r in rooms]
        edges = self._mst_edges(centers, rng)
        extra = self._random_extra_edges(len(centers), edges, rng, count=max(1, len(centers) // 4))
        for i, j in edges + extra:
            self._carve_corridor(grid, centers[i][0], centers[i][1], centers[j][0], centers[j][1], rng)

        self._add_pillars(grid, rid, rooms, rng)

        s = centers[0]
        gl = centers[-1]
        if rng.random() < 0.5:
            gl = max(centers, key=lambda c: abs(c[0] - s[0]) + abs(c[1] - s[1]))

        s = self._nearest_floor(grid, s)
        gl = self._nearest_floor(grid, gl)

        return grid, rid, rooms, s, gl

    def _rect_center(self, r: Rect) -> Cell:
        x1, y1, x2, y2 = r
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def _nearest_floor(self, grid: List[List[bool]], c: Cell) -> Cell:
        w, h = self.width, self.height
        if not grid[c[1]][c[0]]:
            return c
        for rad in range(1, max(w, h)):
            for dx in range(-rad, rad + 1):
                for dy in (-rad, rad):
                    nx, ny = c[0] + dx, c[1] + dy
                    if 0 <= nx < w and 0 <= ny < h and not grid[ny][nx]:
                        return (nx, ny)
            for dy in range(-rad + 1, rad):
                for dx in (-rad, rad):
                    nx, ny = c[0] + dx, c[1] + dy
                    if 0 <= nx < w and 0 <= ny < h and not grid[ny][nx]:
                        return (nx, ny)
        return c

    def _place_rooms(
        self,
        grid: List[List[bool]],
        rid: List[List[int]],
        rng: random.Random,
    ) -> List[Rect]:
        w, h = self.width, self.height
        area = (w - 2) * (h - 2)
        target = max(5, min(18, area // 400 + rng.randint(2, 5)))
        rooms: List[Rect] = []
        attempts = 0
        max_attempts = 2500

        def separated(a: Rect, b: Rect, gap: int) -> bool:
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            return ax2 + gap < bx1 or bx2 + gap < ax1 or ay2 + gap < by1 or by2 + gap < ay1

        while len(rooms) < target and attempts < max_attempts:
            attempts += 1
            rw = rng.randint(6, 14)
            rh = rng.randint(5, 11)
            if rw >= w - 4 or rh >= h - 4:
                continue
            x1 = rng.randint(2, w - 2 - rw)
            y1 = rng.randint(2, h - 2 - rh)
            x2, y2 = x1 + rw - 1, y1 + rh - 1
            cand = (x1, y1, x2, y2)
            if any(not separated(cand, r, 2) for r in rooms):
                continue
            idx = len(rooms)
            rooms.append(cand)
            for yy in range(y1, y2 + 1):
                for xx in range(x1, x2 + 1):
                    grid[yy][xx] = False
                    rid[yy][xx] = idx

        return rooms

    def _mst_edges(self, centers: List[Cell], rng: random.Random) -> List[Tuple[int, int]]:
        n = len(centers)
        if n < 2:
            return []
        in_tree = {0}
        edges: List[Tuple[int, int]] = []
        while len(in_tree) < n:
            best_d = None
            pick: Tuple[int, int] | None = None
            for i in in_tree:
                for j in range(n):
                    if j in in_tree:
                        continue
                    d = abs(centers[i][0] - centers[j][0]) + abs(centers[i][1] - centers[j][1])
                    if best_d is None or d < best_d:
                        best_d = d
                        pick = (i, j)
            if pick is None:
                break
            in_tree.add(pick[1])
            edges.append(pick)
        rng.shuffle(edges)
        return edges

    def _random_extra_edges(
        self,
        n: int,
        existing: List[Tuple[int, int]],
        rng: random.Random,
        count: int,
    ) -> List[Tuple[int, int]]:
        seen = {(min(a, b), max(a, b)) for a, b in existing}
        cand: List[Tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                e = (i, j)
                if (min(i, j), max(i, j)) not in seen:
                    cand.append((i, j))
        rng.shuffle(cand)
        return cand[:count]

    def _carve_corridor(
        self,
        grid: List[List[bool]],
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        rng: random.Random,
    ) -> None:
        w, h = self.width, self.height
        horizontal_first = rng.random() < 0.5
        path: List[Cell] = []
        x, y = x1, y1
        path.append((x, y))

        def step_x() -> None:
            nonlocal x
            while x != x2:
                x += 1 if x2 > x else -1
                path.append((x, y))

        def step_y() -> None:
            nonlocal y
            while y != y2:
                y += 1 if y2 > y else -1
                path.append((x, y))

        if horizontal_first:
            step_x()
            step_y()
        else:
            step_y()
            step_x()

        for px, py in path:
            if 1 <= px < w - 1 and 1 <= py < h - 1:
                grid[py][px] = False

    def _add_pillars(
        self,
        grid: List[List[bool]],
        rid: List[List[int]],
        rooms: List[Rect],
        rng: random.Random,
    ) -> None:
        w, h = self.width, self.height
        for (x1, y1, x2, y2) in rooms:
            rw, rh = x2 - x1 + 1, y2 - y1 + 1
            if rw < 7 or rh < 6:
                continue
            if rng.random() > 0.42:
                continue
            margin = 2
            inner_w = rw - 2 * margin
            inner_h = rh - 2 * margin
            if inner_w < 3 or inner_h < 3:
                continue
            px = x1 + margin + rng.randint(0, inner_w - 3)
            py = y1 + margin + rng.randint(0, inner_h - 3)
            size = 2 if rng.random() < 0.55 else 1
            for dy in range(size):
                for dx in range(size):
                    cx, cy = px + dx, py + dy
                    if x1 + margin <= cx <= x2 - margin and y1 + margin <= cy <= y2 - margin:
                        grid[cy][cx] = True
                        rid[cy][cx] = -1

    def is_wall(self, x: int, y: int) -> bool:
        if x < 0 or y < 0 or x >= self.width or y >= self.height:
            return True
        return self.grid[y][x]

    def free_neighbors(self, cx: int, cy: int) -> List[Cell]:
        out: List[Cell] = []
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = cx + dx, cy + dy
            if not self.is_wall(nx, ny):
                out.append((nx, ny))
        return out

    @property
    def start(self) -> Cell:
        return self._start

    @property
    def goal(self) -> Cell:
        return self._goal

    def bfs_path(self, start: Cell | None = None, goal: Cell | None = None) -> List[Cell]:
        s = start or self.start
        g = goal or self.goal
        if self.is_wall(s[0], s[1]) or self.is_wall(g[0], g[1]):
            return []
        prev: dict[Cell, Cell | None] = {s: None}
        q: deque[Cell] = deque([s])
        while q:
            c = q.popleft()
            if c == g:
                break
            for nb in self.free_neighbors(c[0], c[1]):
                if nb not in prev:
                    prev[nb] = c
                    q.append(nb)
        if g not in prev:
            return []
        path: List[Cell] = []
        cur: Cell | None = g
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        path.reverse()
        return path


def generate_maze(cols: int, rows: int, seed: int | None = None) -> Maze:
    rng = random.Random(seed)
    width = max(41, cols * 4 + 1)
    height = max(33, rows * 4 + 1)
    if width % 2 == 0:
        width += 1
    if height % 2 == 0:
        height += 1
    return Maze(width, height, rng=rng)
