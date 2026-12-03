"""Основной узел решения: локализация, планирование и движение к цели."""

import math
import threading
import time

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster

from .controller import PathFollower
from .geometry import (
    compose_pose2d,
    inverse_pose2d,
    quaternion_from_yaw,
    wrap_angle,
    yaw_from_quaternion,
)
from .localization import MarkerLocalizer
from .odometry import WheelOdometry
from .planner import GridPlanner


class NavigatorNode(Node):
    """Принимает NavigateToPose, строит путь и ведёт ровер по нему."""

    def __init__(self):
        super().__init__('participant_navigator')

        # Геометрия ровера из условия задачи.
        self.declare_parameter('wheel_radius', 0.022124)
        self.declare_parameter('wheel_separation', 0.11535586)
        self.declare_parameter('marker_size', 0.15625)
        self.declare_parameter('camera_offset_x', 0.085)
        self.declare_parameter('camera_offset_y', 0.0)
        self.declare_parameter('camera_offset_z', 0.078)
        self.declare_parameter('max_linear', 0.35)
        self.declare_parameter('max_angular', 1.0)
        self.declare_parameter('search_angular', 0.5)
        self.declare_parameter('search_timeout', 25.0)
        self.declare_parameter('goal_hold_time', 2.4)
        self.declare_parameter('action_time_limit', 55.0)
        self.declare_parameter('min_init_marker_area', 1400.0)
        self.declare_parameter('min_update_marker_area', 1200.0)
        self.declare_parameter('max_fix_jump', 0.35)
        self.declare_parameter('required_fixes', 2)

        self.wheel_radius = float(self.get_parameter('wheel_radius').value)
        self.wheel_separation = float(self.get_parameter('wheel_separation').value)
        self.marker_size = float(self.get_parameter('marker_size').value)
        self.max_linear = float(self.get_parameter('max_linear').value)
        self.max_angular = float(self.get_parameter('max_angular').value)
        self.search_angular = float(self.get_parameter('search_angular').value)
        self.search_timeout = float(self.get_parameter('search_timeout').value)
        self.goal_hold_time = float(self.get_parameter('goal_hold_time').value)
        self.action_time_limit = float(self.get_parameter('action_time_limit').value)
        self.min_init_marker_area = float(self.get_parameter('min_init_marker_area').value)
        self.min_update_marker_area = float(self.get_parameter('min_update_marker_area').value)
        self.max_fix_jump = float(self.get_parameter('max_fix_jump').value)
        self.required_fixes = max(1, int(self.get_parameter('required_fixes').value))

        self._lock = threading.RLock()
        self._odom = WheelOdometry(self.wheel_radius, self.wheel_separation)
        self._localizer = MarkerLocalizer(
            self.marker_size,
            (
                float(self.get_parameter('camera_offset_x').value),
                float(self.get_parameter('camera_offset_y').value),
                float(self.get_parameter('camera_offset_z').value),
            ),
        )
        self._planner = GridPlanner()
        self._controller = PathFollower(
            max_linear=self.max_linear,
            max_angular=self.max_angular,
            goal_position_tolerance=0.045,
            goal_yaw_tolerance=0.045,
            hold_time=self.goal_hold_time,
        )

        # Состояние локализации.
        self._map_to_odom = (0.0, 0.0, 0.0)
        self._localized = False
        self._localized_since_ns = 0
        self._fix_count = 0
        self._pending_fix = None
        self._camera_matrix = None
        self._distortion = np.zeros(5, dtype=float)
        self._marker_transforms = {}

        # Состояние эпизода и действия.
        self._ready = False
        self._resetting = True
        self._epoch_ns = 0
        self._state = 'idle'
        self._goal_active = False
        self._target = None
        self._goal_start_ns = 0
        self._goal_outcome = None
        self._goal_message = ''
        self._path = None
        self._path_published = False
        self._state_deadline_ns = 0
        self._search_started_ns = 0
        self._search_direction = 1.0
        self._motion_ready_ns = 0
        self._last_timer_ns = 0
        self._last_feedback_ns = 0
        self._last_odom_stamp_ns = 0

        # Группы callback'ов: обработка камеры не должна задерживать одометрию.
        self._sensor_group = MutuallyExclusiveCallbackGroup()
        self._image_group = MutuallyExclusiveCallbackGroup()
        self._timer_group = MutuallyExclusiveCallbackGroup()
        self._action_group = ReentrantCallbackGroup()

        latched = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            Image, '/camera/image_raw', self._on_image,
            qos_profile_sensor_data, callback_group=self._image_group)
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self._on_camera_info,
            qos_profile_sensor_data, callback_group=self._image_group)
        self.create_subscription(
            JointState, '/joint_states', self._on_joint_states,
            qos_profile_sensor_data, callback_group=self._sensor_group)
        self.create_subscription(
            OccupancyGrid, '/map', self._on_map, latched,
            callback_group=self._image_group)
        self.create_subscription(
            OccupancyGrid, '/global_costmap/costmap', self._on_costmap, latched,
            callback_group=self._image_group)
        self.create_subscription(
            TFMessage, '/tf_static', self._on_tf_static, latched,
            callback_group=self._image_group)
        self.create_subscription(
            Bool, '/simulation/ready', self._on_ready, latched,
            callback_group=self._sensor_group)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._odom_pub = self.create_publisher(Odometry, '/odom', 20)
        self._path_pub = self.create_publisher(Path, '/planned_path', 5)
        self._tf_broadcaster = TransformBroadcaster(self)

        self._move_server = ActionServer(
            self,
            NavigateToPose,
            '/move_to_pose',
            execute_callback=self._execute_goal,
            goal_callback=self._on_goal_request,
            cancel_callback=self._on_cancel,
            callback_group=self._action_group,
        )

        self.create_timer(0.05, self._on_timer, callback_group=self._timer_group)
        self.get_logger().info('Navigator started: waiting for /simulation/ready')

    # ------------------------------------------------------------------
    # Входные данные
    # ------------------------------------------------------------------
    def _on_ready(self, message):
        with self._lock:
            was_ready = self._ready
            if message.data:
                if not was_ready or self._resetting:
                    self._reset_episode_locked()
                    self._epoch_ns = self.get_clock().now().nanoseconds
                    self.get_logger().info('Simulation ready: episode state reset')
                self._ready = True
                self._resetting = False
            else:
                if was_ready:
                    self.get_logger().info('Simulation reset requested')
                self._ready = False
                self._resetting = True
                self._epoch_ns = self.get_clock().now().nanoseconds
                self._reset_episode_locked()

    def _on_camera_info(self, message):
        matrix = np.asarray(message.k, dtype=float).reshape(3, 3)
        distortion = np.asarray(message.d, dtype=float)
        if distortion.size == 0:
            distortion = np.zeros(5, dtype=float)
        with self._lock:
            self._camera_matrix = matrix
            self._distortion = distortion

    def _on_tf_static(self, message):
        with self._lock:
            for transform in message.transforms:
                child = transform.child_frame_id
                if not child.startswith('aruco_map_'):
                    continue
                try:
                    marker_id = int(child.rsplit('_', 1)[1])
                except (IndexError, ValueError):
                    continue
                if transform.header.frame_id != 'map':
                    continue
                self._marker_transforms[marker_id] = self._transform_to_matrix(transform)

    @staticmethod
    def _transform_to_matrix(transform):
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        matrix = np.eye(4)
        matrix[:3, :3] = MarkerLocalizer.marker_rotation(
            (rotation.x, rotation.y, rotation.z, rotation.w))
        matrix[:3, 3] = (translation.x, translation.y, translation.z)
        return matrix

    def _on_joint_states(self, message):
        if not message.name or not message.position:
            return
        left_index = right_index = None
        for index, name in enumerate(message.name):
            if name == 'left_wheel_joint':
                left_index = index
            elif name == 'right_wheel_joint':
                right_index = index
        if left_index is None or right_index is None:
            return
        if left_index >= len(message.position) or right_index >= len(message.position):
            return

        stamp = message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        if stamp_ns <= 0:
            stamp_ns = self.get_clock().now().nanoseconds

        with self._lock:
            if self._resetting or not self._ready:
                self._odom.reset()
                self._last_odom_stamp_ns = 0
                return
            if stamp_ns <= self._last_odom_stamp_ns:
                return
            self._last_odom_stamp_ns = stamp_ns
            left = float(message.position[left_index])
            right = float(message.position[right_index])
            self._odom.update(left, right, stamp_ns)
            v = 0.0
            omega = 0.0
            if len(message.velocity) > max(left_index, right_index):
                left_velocity = float(message.velocity[left_index])
                right_velocity = float(message.velocity[right_index])
                v = 0.5 * self.wheel_radius * (left_velocity + right_velocity)
                omega = (self.wheel_radius * (right_velocity - left_velocity)
                         / self.wheel_separation)
            self._publish_odometry_locked(stamp_ns, v, omega)

    def _on_map(self, message):
        with self._lock:
            # Карта используется как резерв, если costmap ещё не пришла.
            if not self._planner.ready:
                pass

    def _on_costmap(self, message):
        with self._lock:
            self._planner.update_costmap(message)

    @staticmethod
    def _image_to_bgr(message):
        channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}
        count = channels.get(message.encoding)
        if count is None or message.height <= 0 or message.width <= 0:
            return None
        row_step = int(message.step)
        if row_step <= 0:
            row_step = int(message.width) * count
        buffer = np.frombuffer(message.data, np.uint8)
        if row_step * int(message.height) > buffer.size:
            return None
        rows = buffer[:row_step * int(message.height)].reshape(
            int(message.height), row_step)
        pixels = rows[:, :int(message.width) * count].reshape(
            int(message.height), int(message.width), count)
        if count == 1:
            return cv2.cvtColor(pixels[:, :, 0], cv2.COLOR_GRAY2BGR)
        if count == 4:
            code = cv2.COLOR_RGBA2BGR if message.encoding == 'rgba8' else cv2.COLOR_BGRA2BGR
            return cv2.cvtColor(pixels, code)
        if message.encoding == 'rgb8':
            return np.ascontiguousarray(pixels[:, :, ::-1])
        return np.ascontiguousarray(pixels)

    def _on_image(self, message):
        stamp = message.header.stamp
        stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
        with self._lock:
            if self._resetting or not self._ready or stamp_ns < self._epoch_ns:
                return
            matrix = self._camera_matrix
            distortion = self._distortion
            markers = dict(self._marker_transforms)
            if matrix is None or not markers:
                return
            odom_pose = self._odom.pose()
        try:
            image = self._image_to_bgr(message)
        except (ValueError, cv2.error):
            return
        if image is None:
            return
        measurements = self._localizer.detect(image, matrix, distortion, markers)
        if not measurements:
            return
        measurement = measurements[0]
        x = float(measurement['x'])
        y = float(measurement['y'])
        yaw = float(measurement['yaw'])
        area = float(measurement['area'])
        with self._lock:
            if not self._localized:
                if area < self.min_init_marker_area:
                    return
                # Требуем два последовательных согласованных кадра: PnP по
                # маленькому маркеру может дать грубый выброс.
                pending = self._pending_fix
                if pending is None:
                    self._pending_fix = measurement
                    return
                if (math.hypot(x - pending['x'], y - pending['y']) > 0.20
                        or abs(wrap_angle(yaw - pending['yaw'])) > 0.15):
                    self._pending_fix = measurement
                    return
                self._pending_fix = None
                self._map_to_odom = compose_pose2d(
                    (x, y, yaw), inverse_pose2d(odom_pose))
                self._localized = True
                self._fix_count = 2
                self._localized_since_ns = stamp_ns
                self.get_logger().info(
                    f'Localization initialized: marker={measurement["marker_id"]} '
                    f'area={area:.0f}px reproj={measurement["reprojection"]:.2f}px '
                    f'map pose ({x:.3f}, {y:.3f}, {yaw:.3f})')
                return

            if area < self.min_update_marker_area:
                return
            predicted = compose_pose2d(self._map_to_odom, odom_pose)
            dx = x - predicted[0]
            dy = y - predicted[1]
            dyaw = wrap_angle(yaw - predicted[2])
            error = math.hypot(dx, dy)
            if error > self.max_fix_jump or abs(dyaw) > self.max_fix_jump:
                # Не даём одному дальнему маркеру увести фильтр в сторону.
                return
            self._fix_count += 1
            if error < 0.012 and abs(dyaw) < 0.008:
                return
            gain = 0.55 if self._fix_count < 6 else 0.30
            corrected = (
                predicted[0] + gain * dx,
                predicted[1] + gain * dy,
                wrap_angle(predicted[2] + gain * dyaw),
            )
            self._map_to_odom = compose_pose2d(corrected, inverse_pose2d(odom_pose))

    # ------------------------------------------------------------------
    # Выходные данные
    # ------------------------------------------------------------------
    def _publish_odometry_locked(self, stamp_ns, linear_velocity, angular_velocity):
        odom_pose = self._odom.pose()
        map_pose = compose_pose2d(self._map_to_odom, odom_pose)
        stamp = self.get_clock().now().to_msg()
        if stamp_ns:
            stamp.sec = int(stamp_ns // 1_000_000_000)
            stamp.nanosec = int(stamp_ns % 1_000_000_000)

        odometry = Odometry()
        odometry.header.stamp = stamp
        odometry.header.frame_id = 'odom'
        odometry.child_frame_id = 'base_footprint'
        odometry.pose.pose.position.x = odom_pose[0]
        odometry.pose.pose.position.y = odom_pose[1]
        odometry.pose.pose.position.z = 0.0
        qx, qy, qz, qw = quaternion_from_yaw(odom_pose[2])
        odometry.pose.pose.orientation.x = qx
        odometry.pose.pose.orientation.y = qy
        odometry.pose.pose.orientation.z = qz
        odometry.pose.pose.orientation.w = qw
        odometry.twist.twist.linear.x = float(linear_velocity)
        odometry.twist.twist.angular.z = float(angular_velocity)
        self._odom_pub.publish(odometry)

        map_to_odom = TransformStamped()
        map_to_odom.header.stamp = stamp
        map_to_odom.header.frame_id = 'map'
        map_to_odom.child_frame_id = 'odom'
        map_to_odom.transform.translation.x = self._map_to_odom[0]
        map_to_odom.transform.translation.y = self._map_to_odom[1]
        qx, qy, qz, qw = quaternion_from_yaw(self._map_to_odom[2])
        map_to_odom.transform.rotation.x = qx
        map_to_odom.transform.rotation.y = qy
        map_to_odom.transform.rotation.z = qz
        map_to_odom.transform.rotation.w = qw

        odom_to_base = TransformStamped()
        odom_to_base.header.stamp = stamp
        odom_to_base.header.frame_id = 'odom'
        odom_to_base.child_frame_id = 'base_footprint'
        odom_to_base.transform.translation.x = odom_pose[0]
        odom_to_base.transform.translation.y = odom_pose[1]
        qx, qy, qz, qw = quaternion_from_yaw(odom_pose[2])
        odom_to_base.transform.rotation.x = qx
        odom_to_base.transform.rotation.y = qy
        odom_to_base.transform.rotation.z = qz
        odom_to_base.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform([map_to_odom, odom_to_base])

    def _publish_command(self, linear, angular):
        command = Twist()
        command.linear.x = float(linear)
        command.angular.z = float(angular)
        self._cmd_pub.publish(command)

    def _current_pose_locked(self):
        return compose_pose2d(self._map_to_odom, self._odom.pose())

    # ------------------------------------------------------------------
    # Сброс эпизода
    # ------------------------------------------------------------------
    def _reset_episode_locked(self):
        self._odom.reset()
        self._map_to_odom = (0.0, 0.0, 0.0)
        self._localized = False
        self._localized_since_ns = 0
        self._fix_count = 0
        self._pending_fix = None
        self._state = 'prelocalize'
        now = self.get_clock().now().nanoseconds
        self._search_started_ns = now
        self._search_direction = 1.0
        # Координатор эпизода пропускает команды только после нулевой
        # команды (так устроен его safety-gate). Если узел запускают уже
        # после reset, первый ненулевой поворот был бы проигнорирован.
        self._motion_ready_ns = now + 500_000_000
        self._path = None
        self._path_published = False
        self._controller.reset(None, None)
        self._last_timer_ns = 0
        self._last_odom_stamp_ns = 0
        if self._goal_active:
            self._goal_outcome = 'failed'
            self._goal_message = 'simulation reset'
            self._goal_active = False

    # ------------------------------------------------------------------
    # Action
    # ------------------------------------------------------------------
    @staticmethod
    def _on_goal_request(_request):
        return GoalResponse.ACCEPT

    @staticmethod
    def _on_cancel(_goal_handle):
        return CancelResponse.ACCEPT

    def _execute_goal(self, goal_handle):
        request = goal_handle.request
        pose = request.pose.pose
        frame_id = request.pose.header.frame_id
        result = NavigateToPose.Result()
        if frame_id not in ('', 'map'):
            result.error_code = 1
            result.error_msg = f'unsupported goal frame: {frame_id}'
            goal_handle.abort()
            return result

        target = (
            float(pose.position.x),
            float(pose.position.y),
            yaw_from_quaternion(
                pose.orientation.x, pose.orientation.y,
                pose.orientation.z, pose.orientation.w),
        )
        now = self.get_clock().now().nanoseconds
        with self._lock:
            if self._goal_active:
                result.error_code = 1
                result.error_msg = 'another goal is already active'
                goal_handle.abort()
                return result
            self._goal_active = True
            self._target = target
            self._goal_start_ns = now
            self._goal_outcome = None
            self._goal_message = ''
            self._path = None
            self._path_published = False
            self._controller.reset(None, None)
            if self._localized and self._fix_count >= self.required_fixes:
                self._state = 'settle'
                self._state_deadline_ns = now + 250_000_000
            else:
                if not self._localized:
                    self._map_to_odom = (0.0, 0.0, 0.0)
                    self._fix_count = 0
                    self._pending_fix = None
                self._state = 'search'
                self._search_started_ns = now
                self._search_direction = 1.0
            self.get_logger().info(
                f'Goal received: ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})')

        last_feedback_ns = 0
        while rclpy.ok():
            with self._lock:
                outcome = self._goal_outcome
                message = self._goal_message
                current = self._current_pose_locked()
                goal_start = self._goal_start_ns
                target_copy = self._target
                distance = (math.hypot(current[0] - target_copy[0],
                                       current[1] - target_copy[1])
                            if target_copy else math.inf)
                finished_path = self._controller.remaining_distance(current)

            if outcome is not None:
                break
            if goal_handle.is_cancel_requested:
                with self._lock:
                    self._goal_active = False
                    self._state = 'idle'
                goal_handle.canceled()
                result.error_code = 1
                result.error_msg = 'canceled'
                return result

            now = self.get_clock().now().nanoseconds
            elapsed = (now - goal_start) / 1e9
            if elapsed > self.action_time_limit:
                with self._lock:
                    self._goal_outcome = 'failed'
                    self._goal_message = 'action time limit exceeded'
                    self._state = 'failed'
                continue

            if now - last_feedback_ns >= 500_000_000:
                last_feedback_ns = now
                feedback = NavigateToPose.Feedback()
                feedback.current_pose = PoseStamped()
                feedback.current_pose.header.stamp = self.get_clock().now().to_msg()
                feedback.current_pose.header.frame_id = 'map'
                feedback.current_pose.pose.position.x = current[0]
                feedback.current_pose.pose.position.y = current[1]
                qx, qy, qz, qw = quaternion_from_yaw(current[2])
                feedback.current_pose.pose.orientation.x = qx
                feedback.current_pose.pose.orientation.y = qy
                feedback.current_pose.pose.orientation.z = qz
                feedback.current_pose.pose.orientation.w = qw
                feedback.navigation_time.sec = int(elapsed)
                feedback.navigation_time.nanosec = int((elapsed % 1.0) * 1e9)
                feedback.distance_remaining = float(min(distance, finished_path)
                                                    if math.isfinite(finished_path)
                                                    else distance)
                feedback.estimated_time_remaining = Duration(
                    sec=int(max(0.0, distance / max(0.05, self.max_linear))),
                    nanosec=0)
                feedback.number_of_recoveries = 0
                goal_handle.publish_feedback(feedback)

            time.sleep(0.05)

        with self._lock:
            outcome = self._goal_outcome
            message = self._goal_message
            self._goal_active = False
            self._state = 'idle'
            self._target = None
            self._goal_outcome = None

        if outcome == 'succeeded':
            goal_handle.succeed()
            result.error_code = 0
            result.error_msg = ''
            self.get_logger().info('Goal succeeded; robot stopped in tolerance')
        else:
            goal_handle.abort()
            result.error_code = 1
            result.error_msg = message or 'navigation failed'
            self.get_logger().warning(f'Goal aborted: {result.error_msg}')
        return result

    # ------------------------------------------------------------------
    # Основной цикл управления
    # ------------------------------------------------------------------
    def _on_timer(self):
        with self._lock:
            now = self.get_clock().now().nanoseconds
            if self._last_timer_ns == 0:
                dt = 0.05
            else:
                dt = max(0.0, min(0.5, (now - self._last_timer_ns) / 1e9))
            self._last_timer_ns = now

            if not self._ready:
                self._publish_command(0.0, 0.0)
                return

            state = self._state
            target = self._target
            current = self._current_pose_locked()

            if not self._goal_active:
                # До получения цели не ждём неподвижно: ищем ближний маркер,
                # чтобы к моменту планирования уже иметь глобальную позу.
                if state == 'prelocalize':
                    if (self._localized
                            and self._fix_count >= self.required_fixes):
                        self._state = 'idle'
                        self._publish_command(0.0, 0.0)
                    elif (now - self._search_started_ns
                          > self.search_timeout * 1e9):
                        self._state = 'idle'
                        self._publish_command(0.0, 0.0)
                        self.get_logger().warning(
                            'Prelocalization timeout; waiting for goal')
                    elif now < self._motion_ready_ns:
                        self._publish_command(0.0, 0.0)
                    else:
                        self._publish_command(
                            0.0, self._search_direction * self.search_angular)
                else:
                    self._publish_command(0.0, 0.0)
                return

            if state == 'prelocalize':
                self._state = 'search'
                self._search_started_ns = now

            if state == 'search':
                if now < self._motion_ready_ns:
                    self._publish_command(0.0, 0.0)
                    return
                self._publish_command(0.0, self._search_direction * self.search_angular)
                if (self._localized
                        and self._fix_count >= self.required_fixes):
                    self._state = 'settle'
                    self._state_deadline_ns = now + 250_000_000
                    self._publish_command(0.0, 0.0)
                elif (now - self._search_started_ns
                      > self.search_timeout * 1e9):
                    self._fail_locked('localization marker not found')
                return

            if state == 'settle':
                self._publish_command(0.0, 0.0)
                if now < self._state_deadline_ns:
                    return
                if not self._localized:
                    self._state = 'search'
                    self._search_started_ns = now
                    return
                if not self._planner.ready:
                    if now - self._goal_start_ns > 5_000_000_000:
                        self._fail_locked('costmap is not ready')
                    else:
                        self._state_deadline_ns = now + 250_000_000
                    return
                if target is None:
                    self._fail_locked('goal disappeared')
                    return
                current = self._current_pose_locked()
                path = self._planner.plan(
                    (current[0], current[1]), (target[0], target[1]))
                if not path:
                    self._fail_locked('planner could not find a safe path')
                    return
                self._publish_path_locked(path, target, now)
                self._path = path
                self._state = 'wait_path'
                self._state_deadline_ns = now + 250_000_000
                return

            if state == 'wait_path':
                self._publish_command(0.0, 0.0)
                if now >= self._state_deadline_ns and self._path:
                    self._controller.reset(self._path, target[2] if target else 0.0)
                    self._state = 'follow'
                return

            if state == 'follow':
                command = self._controller.update(current, dt)
                self._publish_command(*command)
                if self._controller.finished:
                    self._publish_command(0.0, 0.0)
                    self._state = 'complete'
                    self._goal_outcome = 'succeeded'
                elif now - self._goal_start_ns > self.action_time_limit * 1e9:
                    self._fail_locked('action time limit exceeded')
                return

            # complete / failed / idle
            self._publish_command(0.0, 0.0)

    def _fail_locked(self, reason):
        self._goal_outcome = 'failed'
        self._goal_message = reason
        self._state = 'failed'
        self._publish_command(0.0, 0.0)

    def _publish_path_locked(self, points, target, now):
        if self._path_published:
            return
        self._path_published = True
        message = Path()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = 'map'
        pose_count = len(points)
        for index, (x, y) in enumerate(points):
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            if index < pose_count - 1:
                next_x, next_y = points[index + 1]
                yaw = math.atan2(next_y - y, next_x - x)
            else:
                yaw = target[2]
            qx, qy, qz, qw = quaternion_from_yaw(yaw)
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            message.poses.append(pose)
        self._path_pub.publish(message)
        self.get_logger().info(
            f'Published planned path: {len(message.poses)} poses, '
            f'start ({points[0][0]:.3f}, {points[0][1]:.3f}), '
            f'goal ({points[-1][0]:.3f}, {points[-1][1]:.3f})')


def main(args=None):
    rclpy.init(args=args)
    node = NavigatorNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._publish_command(0.0, 0.0)
        except Exception:
            pass
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
