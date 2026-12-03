"""Колёсная одометрия дифференциального робота."""

import math

from .geometry import wrap_angle


class WheelOdometry:
    """Накапливает позу в odom по углам ведущих колёс.

    Углы приходят в /joint_states как накопленные значения в радианах.
    Знаки left_sign/right_sign подбираются под оси шарниров модели.
    """

    def __init__(self, wheel_radius: float, wheel_separation: float,
                 left_sign: float = 1.0, right_sign: float = 1.0):
        self.wheel_radius = float(wheel_radius)
        self.wheel_separation = float(wheel_separation)
        self.left_sign = float(left_sign)
        self.right_sign = float(right_sign)
        self.reset()

    def reset(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self._last_left = None
        self._last_right = None
        self._last_stamp_ns = None

    def update(self, left_position: float, right_position: float,
               stamp_ns: int = 0) -> bool:
        """Обновляет позу. Возвращает True, если шаг принят."""
        if self._last_left is None:
            self._last_left = float(left_position)
            self._last_right = float(right_position)
            self._last_stamp_ns = int(stamp_ns)
            return False

        delta_left = wrap_angle(float(left_position) - self._last_left) * self.left_sign
        delta_right = wrap_angle(float(right_position) - self._last_right) * self.right_sign

        self._last_left = float(left_position)
        self._last_right = float(right_position)

        # Защита от сброса эпизода и от телепортации в joint_states.
        if stamp_ns and self._last_stamp_ns:
            dt = (int(stamp_ns) - self._last_stamp_ns) / 1e9
            if dt <= 0.0:
                return False
            distance = 0.5 * self.wheel_radius * (delta_left + delta_right)
            if abs(distance) > max(0.15, 2.0 * dt):
                self._last_stamp_ns = int(stamp_ns)
                return False
            self._last_stamp_ns = int(stamp_ns)

        distance = 0.5 * self.wheel_radius * (delta_left + delta_right)
        delta_yaw = self.wheel_radius * (delta_right - delta_left) / self.wheel_separation

        mid_yaw = self.yaw + 0.5 * delta_yaw
        self.x += distance * math.cos(mid_yaw)
        self.y += distance * math.sin(mid_yaw)
        self.yaw = wrap_angle(self.yaw + delta_yaw)
        return True

    def pose(self):
        return self.x, self.y, self.yaw
