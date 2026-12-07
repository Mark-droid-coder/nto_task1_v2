"""Path following for a differential drive with a straight-first rule."""

import math

from .geometry import wrap_angle


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PathFollower:
    def __init__(self, max_linear=0.30, max_angular=1.1, lookahead=0.26,
                 position_tolerance=0.025, yaw_tolerance=0.04, hold_time=2.6):
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.lookahead = float(lookahead)
        self.position_tolerance = float(position_tolerance)
        self.yaw_tolerance = float(yaw_tolerance)
        self.hold_time = float(hold_time)
        self.settle_time = 2.5
        self.reset(None, 0.0)

    def reset(self, path, goal_yaw):
        self.path = list(path) if path else []
        self.goal_yaw = float(goal_yaw)
        self.phase = 'idle'
        self.hold_elapsed = 0.0
        self.progress_index = 0
        self.settled = False
        if self.path:
            self.phase = 'align'

    def remaining(self, pose):
        if not self.path:
            return math.inf
        return _dist(pose, self.path[-1])

    def _nearest_index(self, pose):
        best = self.progress_index
        best_d = _dist(pose, self.path[best])
        for i in range(self.progress_index, len(self.path)):
            d = _dist(pose, self.path[i])
            if d <= best_d:
                best = i
                best_d = d
        return best, best_d

    def update(self, pose, dt):
        if not self.path:
            return 0.0, 0.0
        goal = self.path[-1]
        distance_to_goal = _dist(pose, goal)
        nearest, offset = self._nearest_index(pose)
        self.progress_index = nearest

        if self.phase == 'align':
            if self.settled or nearest >= 2 or offset > 0.12:
                self.phase = 'track'
            else:
                heading = math.atan2(goal[1] - pose[1], goal[0] - pose[0])
                err = wrap_angle(heading - pose[2])
                if abs(err) <= 0.03:
                    self.phase = 'track'
                else:
                    return 0.0, max(-0.8, min(0.8, 2.0 * err))

        if self.phase == 'track':
            if distance_to_goal <= self.position_tolerance:
                self.phase = 'final'
            else:
                target_index = nearest
                while (target_index < len(self.path) - 1
                       and _dist(pose, self.path[target_index]) < self.lookahead):
                    target_index += 1
                target = self.path[target_index]
                dx = target[0] - pose[0]
                dy = target[1] - pose[1]
                alpha = wrap_angle(math.atan2(dy, dx) - pose[2])
                dist = math.hypot(dx, dy)
                if abs(alpha) > 0.9:
                    linear = 0.04
                else:
                    linear = self.max_linear * max(0.0, math.cos(alpha))
                if distance_to_goal < 0.45:
                    linear = min(linear, max(0.035, 0.8 * distance_to_goal))
                if abs(alpha) > 0.5:
                    linear = min(linear, 0.08)
                if dist > 1e-6:
                    curvature = 2.0 * math.sin(alpha) / max(dist, 0.05)
                    angular = linear * curvature + 1.3 * alpha
                else:
                    angular = 0.0
                angular = max(-self.max_angular, min(self.max_angular, angular))
                self.settled = True
                return linear, angular

        if self.phase == 'final':
            err = wrap_angle(self.goal_yaw - pose[2])
            if distance_to_goal > 0.12:
                self.phase = 'track'
                return self.update(pose, dt)
            if abs(err) > self.yaw_tolerance:
                self.hold_elapsed = 0.0
                return 0.0, max(-0.25, min(0.25, 1.0 * err))
            self.hold_elapsed += max(0.0, float(dt))
            if self.hold_elapsed < self.settle_time:
                return 0.0, 0.0
            self.phase = 'hold'
            self.hold_elapsed = 0.0

        if self.phase == 'hold':
            err = wrap_angle(self.goal_yaw - pose[2])
            ok = (distance_to_goal <= self.position_tolerance * 2.0
                  and abs(err) <= self.yaw_tolerance * 2.5)
            if not ok:
                self.hold_elapsed = 0.0
                if distance_to_goal > self.position_tolerance * 2.5:
                    self.phase = 'track'
                    return self.update(pose, dt)
                return 0.0, 0.0
            self.hold_elapsed += max(0.0, float(dt))
            return 0.0, 0.0

        return 0.0, 0.0

    @property
    def finished(self):
        return self.phase == 'hold' and self.hold_elapsed >= self.hold_time
