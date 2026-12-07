"""Grid planner on the static map with an exact footprint safety test."""

import heapq
import math

import numpy as np

FOOTPRINT = [
    (-0.095, -0.070), (0.080, -0.070), (0.080, 0.070), (-0.095, 0.070),
]


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            if x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


class FootprintMask:
    def __init__(self, reach=0.12, step=0.01):
        self.reach = reach
        self.step = step
        angles = [0.0]
        k = 1
        while True:
            a = k * math.radians(10.0)
            angles.extend([a, -a])
            k += 1
            if a >= math.pi - 1e-9:
                break
        self.yaws = sorted(angles)
        span = int(math.ceil(2.0 * reach / step)) + 1
        self.span = span
        self.masks = []
        for yaw in self.yaws:
            c, s = math.cos(yaw), math.sin(yaw)
            pts = [(c * px - s * py, s * px + c * py) for px, py in FOOTPRINT]
            area = sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
                       for i in range(4))
            if area < 0:
                pts = list(reversed(pts))
            lo_x = min(p[0] for p in pts)
            hi_x = max(p[0] for p in pts)
            lo_y = min(p[1] for p in pts)
            hi_y = max(p[1] for p in pts)
            cells = []
            for i in range(span):
                for j in range(span):
                    x = i * step - reach
                    y = j * step - reach
                    if lo_x - step <= x <= hi_x + step and lo_y - step <= y <= hi_y + step:
                        if _point_in_poly(x, y, pts):
                            cells.append((i, j))
            arr = np.array(cells, dtype=np.float64)
            arr[:, 0] = np.rint((arr[:, 0] * step - reach) / 0.05)
            arr[:, 1] = np.rint((arr[:, 1] * step - reach) / 0.05)
            self.masks.append(arr.astype(np.int32))


class GridPlanner:
    def __init__(self, resolution=0.05):
        self.resolution = float(resolution)
        self._origin = (0.0, 0.0)
        self._width = 0
        self._height = 0
        self._hard = None
        self._unknown = None
        self._mask = FootprintMask()
        self._cache = {}

    @property
    def ready(self):
        return self._hard is not None

    def update_map(self, message):
        width = int(message.info.width)
        height = int(message.info.height)
        res = float(message.info.resolution)
        if width <= 0 or height <= 0 or res <= 0.0:
            return
        data = np.asarray(message.data, dtype=np.int16).reshape(height, width)
        factor = max(1, int(round(res / self.resolution)))
        rows = height * factor
        cols = width * factor
        up = np.repeat(np.repeat(data, factor, axis=1), factor, axis=0)
        origin_x = float(message.info.origin.position.x)
        origin_y = float(message.info.origin.position.y)
        self._origin = (origin_x, origin_y)
        self._width = cols
        self._height = rows
        self._hard = (up >= 65).astype(np.uint8)
        self._unknown = (up < 0).astype(np.uint8)
        self._cache = {}

    def _cell(self, x, y):
        return (int(math.floor((x - self._origin[0]) / self.resolution)),
                int(math.floor((y - self._origin[1]) / self.resolution)))

    def _world(self, col, row):
        return (self._origin[0] + (col + 0.5) * self.resolution,
                self._origin[1] + (row + 0.5) * self.resolution)

    def _blocked(self, col, row, mi):
        if col < 0 or row < 0 or col >= self._width or row >= self._height:
            return True
        key = (mi, col, row)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        mask = self._mask.masks[mi]
        ii = row - mask[:, 1]
        jj = col - mask[:, 0]
        if ((ii < 0) | (ii >= self._height) | (jj < 0) | (jj >= self._width)).any():
            result = True
        else:
            result = bool(self._hard[ii, jj].any() or self._unknown[ii, jj].any())
        if len(self._cache) > 600000:
            self._cache.clear()
        self._cache[key] = result
        return result

    def _leg_blocked(self, a, b, mi):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        n = max(1, int(math.ceil(math.hypot(dx, dy) / (self.resolution * 0.5))))
        for i in range(n + 1):
            r = i / n
            col, row = self._cell(a[0] + dx * r, a[1] + dy * r)
            if self._blocked(col, row, mi):
                return True
        return False

    def _nearest_free(self, col, row, mi):
        if not self._blocked(col, row, mi):
            return col, row
        for radius in range(1, 10):
            best = None
            best_d = 1e9
            for dx in range(-radius, radius + 1):
                for dy in (-radius, radius):
                    for cand in ((col + dx, row + dy), (col + dy, row + dx)):
                        if self._blocked(cand[0], cand[1], mi):
                            continue
                        d = math.hypot(cand[0] - col, cand[1] - row)
                        if d < best_d:
                            best_d = d
                            best = cand
            if best is not None:
                return best
        return None

    def _astar(self, start_cell, goal_cell, mi):
        heap = [(0.0, 0.0, start_cell)]
        came = {}
        cost = {start_cell: 0.0}
        closed = set()
        neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                     (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142))
        while heap:
            _, _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == goal_cell:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                path.reverse()
                return path
            closed.add(cur)
            for dx, dy, step in neighbors:
                nxt = (cur[0] + dx, cur[1] + dy)
                if nxt in closed or self._blocked(nxt[0], nxt[1], mi):
                    continue
                if dx and dy and (self._blocked(cur[0] + dx, cur[1], mi)
                                  or self._blocked(cur[0], cur[1] + dy, mi)):
                    continue
                g = cost[cur] + step
                if g + 1e-12 >= cost.get(nxt, 1e18):
                    continue
                cost[nxt] = g
                heapq.heappush(heap, (g + math.hypot(goal_cell[0] - nxt[0],
                                                     goal_cell[1] - nxt[1]),
                                      math.hypot(goal_cell[0] - nxt[0],
                                                 goal_cell[1] - nxt[1]), nxt))
                came[nxt] = cur
            if len(closed) > 200000:
                return None
        return None

    def _simplify(self, points, mi):
        if len(points) <= 2:
            return points
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and self._leg_blocked(points[i], points[j], mi):
                j -= 1
            out.append(points[j])
            i = j
        return out

    def _resample(self, points, spacing=0.08):
        result = [points[0]]
        for i in range(1, len(points)):
            ax, ay = points[i - 1]
            bx, by = points[i]
            length = math.hypot(bx - ax, by - ay)
            if length < 1e-9:
                continue
            n = max(1, int(math.ceil(length / spacing)))
            for k in range(1, n + 1):
                r = k / n
                p = (ax + (bx - ax) * r, ay + (by - ay) * r)
                if math.hypot(p[0] - result[-1][0], p[1] - result[-1][1]) > 1e-6:
                    result.append(p)
        if len(result) < 2:
            result.append((points[-1][0], points[-1][1]))
        return result

    def plan(self, start, goal, goal_yaw=0.0):
        if self._hard is None:
            return None
        start = (float(start[0]), float(start[1]))
        goal = (float(goal[0]), float(goal[1]))
        start_cell = self._cell(*start)
        goal_cell = self._cell(*goal)
        count = len(self._mask.masks)
        for mi in range(count):
            if self._blocked(start_cell[0], start_cell[1], mi):
                continue
            goal_free = self._nearest_free(goal_cell[0], goal_cell[1], mi)
            if goal_free is None:
                continue
            if not self._leg_blocked(start, goal, mi):
                return self._resample([start, goal])
            free_start = self._nearest_free(start_cell[0], start_cell[1], mi)
            if free_start is None:
                continue
            cells = self._astar(free_start, goal_free, mi)
            if not cells:
                continue
            pts = [start] + [self._world(*c) for c in cells] + [goal]
            return self._resample(self._simplify(pts, mi))
        return self._plan_relaxed(start, goal)

    def _plan_relaxed(self, start, goal):
        for mi in range(len(self._mask.masks)):
            goal_free = self._nearest_free(*self._cell(*goal), mi)
            if goal_free is None:
                continue
            free_start = self._nearest_free(*self._cell(*start), mi)
            if free_start is None:
                continue
            cells = self._astar(free_start, goal_free, mi)
            if not cells:
                continue
            pts = [start] + [self._world(*c) for c in cells] + [goal]
            return self._resample(self._simplify(pts, mi))
        return None
