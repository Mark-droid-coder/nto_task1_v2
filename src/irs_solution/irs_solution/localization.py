"""Локализация по ArUco-маркерам и колёсной одометрии."""

import math

import cv2
import numpy as np

from .geometry import (
    invert_transform,
    pose2d_to_transform,
    quaternion_from_rotation_matrix,
    rotation_matrix_from_quaternion,
    transform_to_pose2d,
    wrap_angle,
)


class MarkerLocalizer:
    """Оценивает позу base_footprint в map по одному кадру камеры."""

    def __init__(self, marker_size: float, camera_offset=(0.085, 0.0, 0.078)):
        self.marker_size = float(marker_size)
        # REP-103: optical x right, y down, z forward; base x forward, y left, z up.
        rotation = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=float,
        )
        self.base_to_camera = np.eye(4)
        self.base_to_camera[:3, :3] = rotation
        self.base_to_camera[:3, 3] = np.asarray(camera_offset, dtype=float)
        self.camera_to_base = invert_transform(self.base_to_camera)

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            parameters = cv2.aruco.DetectorParameters()
            self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)
            self._detect = self._detect_new_api
        else:  # OpenCV < 4.7
            self._dictionary = dictionary
            self._parameters = cv2.aruco.DetectorParameters_create()
            self._detect = self._detect_old_api

        if hasattr(self, '_detector'):
            self._detector.setDetectorParameters(self._parameters_with_refinement())
        else:  # OpenCV < 4.7
            if hasattr(cv2.aruco, 'CORNER_REFINE_SUBPIX'):
                self._parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self._parameters.minMarkerPerimeterRate = 0.005
            self._parameters.adaptiveThreshWinSizeMin = 5
            self._parameters.adaptiveThreshWinSizeMax = 31
            self._parameters.adaptiveThreshWinSizeStep = 4

    def _parameters_with_refinement(self):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.minMarkerPerimeterRate = 0.005
        params.adaptiveThreshWinSizeMin = 5
        params.adaptiveThreshWinSizeMax = 31
        params.adaptiveThreshWinSizeStep = 4
        return params

    def _detect_new_api(self, gray):
        return self._detector.detectMarkers(gray)

    def _detect_old_api(self, gray):
        return cv2.aruco.detectMarkers(
            gray, self._dictionary, parameters=self._parameters)

    def detect(self, image_bgr, camera_matrix, distortion, marker_transforms):
        """Возвращает одну согласованную оценку base_footprint в map.

        Малые маркеры (дальше ~2.5 м) дают плохо обусловленную PnP-оценку:
        перспектива квадрата в несколько десятков пикселей сравнима с шумом
        углов. Поэтому за опорный берётся самый крупный маркер, а остальные
        используются только если их поза с ним согласуется.
        """
        if image_bgr is None or camera_matrix is None or not marker_transforms:
            return []
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None or len(ids) == 0:
            # Маленькие маркеры на дальнем плане лучше находятся после
            # двукратного увеличения; координаты затем возвращаем в пиксели
            # исходного кадра.
            enlarged = cv2.resize(gray, None, fx=2.0, fy=2.0,
                                  interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = self._detect(enlarged)
            if ids is not None and len(ids) > 0:
                corners = [corner * 0.5 for corner in corners]
        if ids is None or len(ids) == 0:
            return []

        half = 0.5 * self.marker_size
        object_points = np.array(
            [
                [-half, half, 0.0],
                [half, half, 0.0],
                [half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )
        candidates = []
        for index, marker_id in enumerate(ids.flatten()):
            marker_id = int(marker_id)
            transform_map_marker = marker_transforms.get(marker_id)
            if transform_map_marker is None:
                continue
            image_points = corners[index][0].astype(np.float64)
            try:
                success, rvec, tvec = cv2.solvePnP(
                    object_points,
                    image_points,
                    camera_matrix,
                    distortion,
                    flags=cv2.SOLVEPNP_IPPE_SQUARE,
                )
            except cv2.error:
                continue
            if not success:
                continue
            distance = float(np.linalg.norm(tvec))
            if not 0.15 <= distance <= 6.0:
                continue
            projected, _ = cv2.projectPoints(
                object_points, rvec, tvec, camera_matrix, distortion)
            reprojection = float(
                np.mean(np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)))
            if reprojection > 3.0:
                continue

            rotation_cam_marker, _ = cv2.Rodrigues(rvec)
            transform_cam_marker = np.eye(4)
            transform_cam_marker[:3, :3] = rotation_cam_marker
            transform_cam_marker[:3, 3] = tvec.reshape(3)
            transform_map_base = (
                transform_map_marker
                @ invert_transform(transform_cam_marker)
                @ self.camera_to_base
            )
            x, y, yaw = transform_to_pose2d(transform_map_base)
            if not -0.35 <= float(transform_map_base[2, 3]) <= 0.35:
                continue
            area = float(cv2.contourArea(image_points.astype(np.float32)))
            if area <= 40.0:
                continue
            candidates.append({
                'x': x,
                'y': y,
                'yaw': yaw,
                'area': area,
                'reprojection': reprojection,
                'marker_id': marker_id,
                'distance': distance,
            })
        if not candidates:
            return []

        candidates.sort(key=lambda item: item['area'], reverse=True)
        anchor = candidates[0]
        accepted = []
        for candidate in candidates:
            if candidate['area'] < 0.20 * anchor['area']:
                continue
            if math.hypot(candidate['x'] - anchor['x'],
                          candidate['y'] - anchor['y']) > 0.60:
                continue
            if abs(wrap_angle(candidate['yaw'] - anchor['yaw'])) > 0.60:
                continue
            accepted.append(candidate)

        # Крупные маркеры дают заметно более устойчивую оценку, поэтому
        # вес растёт квадратично площади.
        total_weight = sum(item['area'] * item['area'] for item in accepted)
        x = sum(item['x'] * item['area'] * item['area'] for item in accepted) / total_weight
        y = sum(item['y'] * item['area'] * item['area'] for item in accepted) / total_weight
        sin_yaw = sum(math.sin(item['yaw']) * item['area'] * item['area']
                      for item in accepted) / total_weight
        cos_yaw = sum(math.cos(item['yaw']) * item['area'] * item['area']
                      for item in accepted) / total_weight
        yaw = math.atan2(sin_yaw, cos_yaw)
        return [{
            'x': x,
            'y': y,
            'yaw': yaw,
            'area': anchor['area'],
            'reprojection': anchor['reprojection'],
            'marker_id': anchor['marker_id'],
            'distance': anchor['distance'],
            'markers': len(accepted),
            'weight': total_weight,
        }]

    @staticmethod
    def quaternion_from_yaw(yaw: float):
        return quaternion_from_rotation_matrix(pose2d_to_transform(0.0, 0.0, yaw)[:3, :3])

    @staticmethod
    def marker_rotation(entry):
        """Служебная функция для тестов: кватернион из записи world.json."""
        qx, qy, qz, qw = entry
        return rotation_matrix_from_quaternion(qx, qy, qz, qw)

    @staticmethod
    def wrap(angle: float) -> float:
        return wrap_angle(angle)
