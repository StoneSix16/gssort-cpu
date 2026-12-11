"""Convert trajectory poses and camera intrinsics into gsplat inputs.

The trajectory format accepted here is a JSON list of objects containing a
``position`` mapping and an ``x/y/z/w`` quaternion in camera-to-world space.
Source poses use +X right, +Y up, and -Z forward. Before inversion, the
camera basis is converted to gsplat's +X right, +Y down, and +Z forward.
Standard 3DGS cameras.json arrays are also accepted, including pinhole intrinsics.
Their camera-to-world matrices are aligned with the model loader's Rx(pi).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    """A single camera-to-world pose."""

    position: np.ndarray
    quaternion_xyzw: np.ndarray | None
    rotation_matrix: np.ndarray | None = None
    intrinsic_matrix: np.ndarray | None = None
    image_size: tuple[int, int] | None = None

    def camera_to_world(self) -> np.ndarray:
        """Return a homogeneous camera-to-world matrix."""

        if self.rotation_matrix is not None:
            matrix = np.eye(4, dtype=np.float32)
            matrix[:3, :3] = self.rotation_matrix
            matrix[:3, 3] = self.position
            return matrix

        x, y, z, w = self.quaternion_xyzw.astype(np.float64)
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm < 1e-12:
            raise ValueError("Camera quaternion must have a non-zero norm")
        x, y, z, w = x / norm, y / norm, z / norm, w / norm

        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float32,
        )
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, :3] = rotation
        matrix[:3, 3] = self.position.astype(np.float32)
        return matrix

    def world_to_camera(self) -> np.ndarray:
        """Return the world-to-camera matrix expected by gsplat."""

        # Right multiplication changes local camera axes without moving its center.
        basis = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        camera_to_world = self.camera_to_world() @ basis
        return np.linalg.inv(camera_to_world).astype(np.float32)

    @property
    def fov_y_deg(self) -> float:
        """Return the stored vertical field of view or the legacy default."""

        if self.intrinsic_matrix is None or self.image_size is None:
            return 50.0
        return math.degrees(2 * math.atan(self.image_size[1] / (2 * self.intrinsic_matrix[1, 1])))

    def make_intrinsics(
        self, width: int, height: int, fov_y_deg: float | None = None,
    ) -> np.ndarray:
        """Scale source intrinsics to the output size, with an optional FOV override."""

        if width <= 0 or height <= 0:
            raise ValueError("Image width and height must be positive")
        if fov_y_deg is not None and not 1.0 < fov_y_deg < 179.0:
            raise ValueError("fov_y_deg must be between 1 and 179 degrees")
        if self.intrinsic_matrix is None or self.image_size is None:
            return make_intrinsics(width, height, self.fov_y_deg if fov_y_deg is None else fov_y_deg)
        matrix = self.intrinsic_matrix.copy()
        matrix[0] *= width / self.image_size[0]
        matrix[1] *= height / self.image_size[1]
        if fov_y_deg is not None:
            zoom = math.tan(math.radians(self.fov_y_deg) / 2) / math.tan(math.radians(fov_y_deg) / 2)
            matrix[0, 0] *= zoom
            matrix[1, 1] *= zoom
        return matrix.astype(np.float32)


def _vector(mapping: Any, keys: tuple[str, ...], label: str) -> np.ndarray:
    if not isinstance(mapping, dict):
        raise ValueError(f"{label} must be an object")
    try:
        return np.asarray([float(mapping[key]) for key in keys], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain numeric keys {keys}") from exc


def _pose_from_item(item: Any, index: int) -> CameraPose:
    if not isinstance(item, dict):
        raise ValueError(f"Trajectory item {index} must be an object")
    if isinstance(item.get("position"), list):
        return _pose_from_3dgs_camera(item, index)
    return CameraPose(
        position=_vector(item.get("position"), ("x", "y", "z"), f"position[{index}]"),
        quaternion_xyzw=_vector(
            item.get("rotation"), ("x", "y", "z", "w"), f"rotation[{index}]"
        ),
    )


def _pose_from_3dgs_camera(item: dict, index: int) -> CameraPose:
    """Align a standard 3DGS camera with the rotated model and legacy pose basis."""

    try:
        position = np.asarray(item["position"], dtype=np.float64)
        rotation = np.asarray(item["rotation"], dtype=np.float64)
        width, height = float(item["width"]), float(item["height"])
        fx, fy = float(item["fx"]), float(item["fy"])
        cx, cy = float(item.get("cx", width / 2)), float(item.get("cy", height / 2))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Camera {index} requires position, rotation, width, height, fx and fy") from exc
    if position.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError(f"Camera {index} requires a 3-vector position and 3x3 rotation")
    if not (np.isfinite(position).all() and np.isfinite(rotation).all()
            and np.isfinite([width, height, fx, fy, cx, cy]).all()):
        raise ValueError(f"Camera {index} contains non-finite values")
    if min(width, height, fx, fy) <= 0 or not width.is_integer() or not height.is_integer():
        raise ValueError(f"Camera {index} requires positive integer dimensions and positive focal lengths")
    if not (np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)):
        raise ValueError(f"Camera {index} rotation must be a proper orthonormal matrix")

    basis = np.diag([1.0, -1.0, -1.0])
    # Left multiplication aligns world coordinates; right multiplication cancels
    # the legacy local camera basis correction in world_to_camera().
    return CameraPose(
        position=(basis @ position).astype(np.float32),
        quaternion_xyzw=None,
        rotation_matrix=(basis @ rotation @ basis).astype(np.float32),
        intrinsic_matrix=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64),
        image_size=(int(width), int(height)),
    )


def load_trajectory(path: Path) -> list[CameraPose]:
    """Load a list of camera poses from a JSON trajectory file."""

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        payload = payload.get("frames", payload.get("poses"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Trajectory JSON must contain a non-empty list of poses")
    return [_pose_from_item(item, index) for index, item in enumerate(payload)]


def make_intrinsics(width: int, height: int, fov_y_deg: float) -> np.ndarray:
    """Build a square-pixel pinhole intrinsic matrix from vertical field of view."""

    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive")
    if not 1.0 < fov_y_deg < 179.0:
        raise ValueError("fov_y_deg must be between 1 and 179 degrees")
    focal = 0.5 * height / math.tan(math.radians(fov_y_deg) * 0.5)
    return np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
