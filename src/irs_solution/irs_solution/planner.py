"""Планирование безопасного пути по карте стоимости."""

import heapq
import math

import numpy as np


class GridPlanner:
    """Строит путь по costmap, раздутой под габариты ровера.

    Costmap уже учитывает радиус робота и защитный отступ. Для планирования
    используется порог стоимости, при котором центр робота остаётся на
    безопасном расстоянии от стен.
    """

    def __init__(self, blocked_cost: int = 30, coarse_resolution: float = 0.05):
        self.blocked_cost = int(blocked_cost)
        self.coarse_resolution = float(coarse_resolution)
        self._costmap = None
        self._origin = (0.0, 0.0)
        self._resolution = 0.0
        self._width = 0
        self._height = 0
        self._coarse = None
        self._coarse_width = 0
        self._coarse_height = 0

    @property
    def ready(self) -> bool:
        return self._costmap is not None

    def update_costmap(self, message) -> None:
        width = int(message.info.width)
        height = int(message.info.height)
        resolution = float(message.info.resolution)
        if width <= 0 or height <= 0 or resolution <= 0.0:
            return
        data = np.asarray(message.data, dtype=np.int16).reshape(height, width)
        self._costmap = data
        self._origin = (float(message.info.origin.position.x),
                        float(message.info.origin.position.y))
        self._resolution = resolution
        self._width = width
        self._height = height
        self._build_coarse()

    def _build_coarse(self) -> None:
        """Понижает разрешение, сохраняя максимум стоимости в каждой ячейке."""
        factor = max(1, int(round(self.coarse_resolution / self._resolution)))
        self.coarse_factor = factor
        rows = int(math.ceil(self._height / factor))
        cols = int(math.ceil(self._width / factor))
        padded = np.full((rows * factor, cols * factor), -1, dtype=np.int16)
        padded[:self._height, :self._width] = self._costmap
        blocks = padded.reshape(rows, factor, cols, factor)
        # Неизвестное пространство считаем запрещённым.
        coarse = blocks.max(axis=(1, 3))
        coarse[blocks.min(axis=(1, 3)) < 0] = 100
        self._coarse = coarse
        self._coarse_width = cols
        self._coarse_height = rows

    def _world_to_cell(self, x: float, y: float):
        col = int(math.floor((x - self._origin[0]) / self.coarse_resolution))
        row = int(math.floor((y - self._origin[1]) / self.coarse_resolution))
        return col, row

    def _cell_to_world(self, col: int, row: int):
        return (self._origin[0] + (col + 0.5) * self.coarse_resolution,
                self._origin[1] + (row + 0.5) * self.coarse_resolution)

    def _cell_blocked(self, col: int, row: int) -> bool:
        if col < 0 or row < 0 or col >= self._coarse_width or row >= self._coarse_height:
            return True
        return int(self._coarse[row, col]) >= self.blocked_cost

    def _nearest_free(self, col: int, row: int):
        if not self._cell_blocked(col, row):
            return col, row
        for radius in range(1, 21):
            best = None
            best_distance = math.inf
            for dx in range(-radius, radius + 1):
                for dy in (-radius, radius):
                    for candidate in ((col + dx, row + dy), (col + dy, row + dx)):
                        if self._cell_blocked(*candidate):
                            continue
                        distance = math.hypot(candidate[0] - col, candidate[1] - row)
                        if distance < best_distance:
                            best_distance = distance
                            best = candidate
            if best is not None:
                return best
        return None

    def cost_at(self, x: float, y: float) -> int:
        if self._costmap is None:
            return 100
        col = int(math.floor((x - self._origin[0]) / self._resolution))
        row = int(math.floor((y - self._origin[1]) / self._resolution))
        if col < 0 or row < 0 or col >= self._width or row >= self._height:
            return 100
        value = int(self._costmap[row, col])
        return 100 if value < 0 else value

    # ------------------------------------------------------------------
    def segment_clear(self, start, end, margin_cost: int = None) -> bool:
        """Проверяет прямую по costmap с шагом 2 см."""
        if self._costmap is None:
            return False
        threshold = self.blocked_cost if margin_cost is None else int(margin_cost)
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        length = math.hypot(dx, dy)
        steps = max(1, int(math.ceil(length / 0.02)))
        for index in range(steps + 1):
            ratio = index / steps
            x = start[0] + dx * ratio
            y = start[1] + dy * ratio
            if self.cost_at(x, y) >= threshold:
                return False
        return True

    def _astar(self, start, goal):
        start_cell = self._nearest_free(*start)
        goal_cell = self._nearest_free(*goal)
        if start_cell is None or goal_cell is None:
            return None
        open_heap = []
        start_key = (start_cell[0], start_cell[1])
        heapq.heappush(open_heap, (0.0, start_key))
        came_from = {}
        cost_so_far = {start_key: 0.0}
        closed = set()
        neighbors = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        )
        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_cell:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path
            closed.add(current)
            for dx, dy, step in neighbors:
                nxt = (current[0] + dx, current[1] + dy)
                if nxt in closed or self._cell_blocked(*nxt):
                    continue
                # Не срезаем углы у стен.
                if dx and dy:
                    if (self._cell_blocked(current[0] + dx, current[1])
                            or self._cell_blocked(current[0], current[1] + dy)):
                        continue
                new_cost = cost_so_far[current] + step
                if new_cost + 1e-12 >= cost_so_far.get(nxt, math.inf):
                    continue
                cost_so_far[nxt] = new_cost
                heuristic = math.hypot(goal_cell[0] - nxt[0], goal_cell[1] - nxt[1])
                heapq.heappush(open_heap, (new_cost + heuristic, nxt))
                came_from[nxt] = current
            if len(closed) > 120_000:
                return None
        return None

    def plan(self, start, goal):
        """Возвращает список (x, y) от старта до цели или None."""
        start = (float(start[0]), float(start[1]))
        goal = (float(goal[0]), float(goal[1]))
        if self._costmap is None:
            return None
        if self.segment_clear(start, goal):
            return self._resample([start, goal])
        coarse_path = self._astar(self._world_to_cell(*start),
                                  self._world_to_cell(*goal))
        if not coarse_path:
            return None
        points = [start]
        points.extend(self._cell_to_world(*cell) for cell in coarse_path)
        points.append(goal)
        # Убираем петли и склеиваем участки, видимые напрямую.
        simplified = [points[0]]
        index = 0
        while index < len(points) - 1:
            farthest = index + 1
            for probe in range(len(points) - 1, index, -1):
                if self.segment_clear(points[index], points[probe]):
                    farthest = probe
                    break
            simplified.append(points[farthest])
            index = farthest
        if simplified[-1] != goal:
            simplified.append(goal)
        return self._resample(simplified)

    def _resample(self, points, spacing: float = 0.10):
        if not points:
            return None
        result = [points[0]]
        for index in range(1, len(points)):
            ax, ay = points[index - 1]
            bx, by = points[index]
            length = math.hypot(bx - ax, by - ay)
            if length < 1e-9:
                continue
            count = max(1, int(math.ceil(length / spacing)))
            for step in range(1, count + 1):
                ratio = step / count
                point = (ax + (bx - ax) * ratio, ay + (by - ay) * ratio)
                if math.hypot(point[0] - result[-1][0], point[1] - result[-1][1]) > 1e-6:
                    result.append(point)
        if len(result) < 2:
            return None
        return result
