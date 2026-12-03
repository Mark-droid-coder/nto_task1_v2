"""Управление движением по полилинии методом pure pursuit."""

import math

from .geometry import wrap_angle


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PathFollower:
    """Ведёт робота по пути и выравнивает конечный курс.

    Путь задаётся списком (x, y, yaw). Контроллер не перепланирует путь:
    он только выбирает точку впереди и считает команды скорости.
    """

    def __init__(self, max_linear: float = 0.35, max_angular: float = 1.0,
                 lookahead: float = 0.30, goal_position_tolerance: float = 0.045,
                 goal_yaw_tolerance: float = 0.045, hold_time: float = 2.4):
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.lookahead = float(lookahead)
        self.goal_position_tolerance = float(goal_position_tolerance)
        self.goal_yaw_tolerance = float(goal_yaw_tolerance)
        self.hold_time = float(hold_time)
        self.reset(None, None)

    def reset(self, path, goal_yaw):
        self.path = list(path) if path else []
        self.goal = self.path[-1] if self.path else None
        self.goal_yaw = float(goal_yaw) if goal_yaw is not None else (
            self.goal[2] if self.goal else 0.0)
        self.phase = 'follow' if self.path else 'idle'
        self._start_aligned = False
        self.hold_elapsed = 0.0
        self.last_command = (0.0, 0.0)
        self._goal_distance = math.inf

    def remaining_distance(self, pose):
        if not self.path:
            return math.inf
        return _distance(pose, self.goal)

    def _lookahead_point(self, pose):
        nearest_index = 0
        nearest_distance = math.inf
        for index, point in enumerate(self.path):
            distance = _distance(pose, point)
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index
        target = nearest_index
        while target < len(self.path) - 1:
            if _distance(pose, self.path[target]) >= self.lookahead:
                break
            target += 1
        # Если робот сильно отклонился, целимся в ближайшую точку пути,
        # а не в далёкую точку впереди.
        if nearest_distance > 0.6:
            target = nearest_index
        return self.path[min(target, len(self.path) - 1)]

    def update(self, pose, dt: float):
        """Возвращает (linear.x, angular.z) и обновляет фазу."""
        if not self.path or self.goal is None:
            return 0.0, 0.0

        distance_to_goal = _distance(pose, self.goal)
        self._goal_distance = distance_to_goal
        yaw_error_goal = wrap_angle(self.goal_yaw - pose[2])

        if self.phase == 'follow':
            if distance_to_goal <= self.goal_position_tolerance:
                self.phase = 'align'
            else:
                target = self._lookahead_point(pose)
                dx = target[0] - pose[0]
                dy = target[1] - pose[1]
                distance = math.hypot(dx, dy)
                alpha = wrap_angle(math.atan2(dy, dx) - pose[2])

                # Перед началом движения доворачиваемся на месте: иначе
                # робот срезает угол и уходит с прямой в первые секунды.
                if not self._start_aligned:
                    if abs(alpha) <= 0.20:
                        self._start_aligned = True
                    else:
                        angular = max(-0.8, min(0.8, 1.6 * alpha))
                        self.last_command = (0.0, angular)
                        return self.last_command

                # Плавно замедляемся у цели.
                speed_limit = self.max_linear
                if distance_to_goal < 0.55:
                    speed_limit = max(0.07, self.max_linear * distance_to_goal / 0.55)

                if abs(alpha) > 1.15:
                    linear = 0.0
                    angular = math.copysign(self.max_angular * 0.7, alpha)
                else:
                    linear = speed_limit * max(0.0, math.cos(alpha))
                    if distance > 1e-6:
                        curvature = 2.0 * math.sin(alpha) / max(distance, 0.05)
                        angular = linear * curvature
                    else:
                        angular = 0.0
                    angular = max(-self.max_angular, min(self.max_angular, angular))
                    # Небольшой доворот по курсу пути помогает на прямой.
                    if abs(alpha) < 0.5 and distance_to_goal > 0.35:
                        angular += 0.8 * alpha
                        angular = max(-self.max_angular, min(self.max_angular, angular))
                    if abs(alpha) > 0.65:
                        linear = min(linear, 0.10)

                self.last_command = (linear, angular)
                return self.last_command

        if self.phase == 'align':
            if distance_to_goal > self.goal_position_tolerance * 2.5:
                self.phase = 'follow'
                return self.update(pose, dt)
            if abs(yaw_error_goal) <= self.goal_yaw_tolerance:
                self.phase = 'hold'
                self.hold_elapsed = 0.0
            else:
                angular = max(-0.8, min(0.8, 1.8 * yaw_error_goal))
                self.last_command = (0.0, angular)
                return self.last_command

        if self.phase == 'hold':
            position_ok = distance_to_goal <= self.goal_position_tolerance * 2.0
            heading_ok = abs(yaw_error_goal) <= self.goal_yaw_tolerance * 2.0
            if position_ok and heading_ok:
                self.hold_elapsed += max(0.0, float(dt))
            else:
                self.hold_elapsed = 0.0
            self.last_command = (0.0, 0.0)
            return self.last_command

        return 0.0, 0.0

    @property
    def finished(self) -> bool:
        return self.phase == 'hold' and self.hold_elapsed >= self.hold_time
