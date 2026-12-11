from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @classmethod
    def fromFov(cls, width: int, height: int, horizontalFovDeg: float) -> Intrinsics:
        focal = 0.5 * width / np.tan(np.deg2rad(horizontalFovDeg) / 2)
        return cls(focal, focal, width / 2, height / 2, width, height)

    def scaled(self, factor: float) -> Intrinsics:
        return Intrinsics(self.fx * factor, self.fy * factor, self.cx * factor, self.cy * factor, round(self.width * factor), round(self.height * factor))


# World-to-camera extrinsics: x_cam = R x_world + t
@dataclass
class CameraPose:
    rotation: np.ndarray
    translation: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return -self.rotation.T @ self.translation

    @property
    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.translation
        return m

    def inverse(self) -> CameraPose:
        return CameraPose(self.rotation.T, -self.rotation.T @ self.translation)

    @classmethod
    def lookAt(cls, eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> CameraPose:
        forward = target - eye
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-9:
            right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        return cls(rotation, -rotation @ eye)


def projectPoints(intrinsics: Intrinsics, pose: CameraPose, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cameraPoints = points @ pose.rotation.T + pose.translation
    depth = cameraPoints[:, 2]
    safeDepth = np.where(np.abs(depth) < 1e-12, 1e-12, depth)
    pixels = np.stack([intrinsics.fx * cameraPoints[:, 0] / safeDepth + intrinsics.cx, intrinsics.fy * cameraPoints[:, 1] / safeDepth + intrinsics.cy], axis=1)
    return pixels, depth


def backprojectDepth(intrinsics: Intrinsics, depth: np.ndarray, pose: CameraPose | None = None, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    height, width = depth.shape
    v, u = np.mgrid[0:height, 0:width]
    valid = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask
    z = depth[valid]
    x = (u[valid] - intrinsics.cx) * z / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z / intrinsics.fy
    points = np.stack([x, y, z], axis=1)
    if pose is not None:
        points = (points - pose.translation) @ pose.rotation
    return points, valid


def rotationToQuaternion(rotation: np.ndarray) -> np.ndarray:
    m = rotation
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quaternionToRotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        return result / np.linalg.norm(result)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


# Interpolates camera centers linearly and orientations by SLERP; result is INTERPOLATED provenance
def interpolatePose(poseA: CameraPose, poseB: CameraPose, t: float) -> CameraPose:
    rotation = quaternionToRotation(slerp(rotationToQuaternion(poseA.rotation), rotationToQuaternion(poseB.rotation), t))
    center = (1 - t) * poseA.center + t * poseB.center
    return CameraPose(rotation, -rotation @ center)


def angularDistanceDeg(rotationA: np.ndarray, rotationB: np.ndarray) -> float:
    relative = rotationA @ rotationB.T
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1.0, 1.0))))


# Umeyama least-squares similarity: target ≈ s R source + t
def umeyamaAlignment(source: np.ndarray, target: np.ndarray, withScale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("need at least 3 corresponding points")
    meanSource = source.mean(axis=0)
    meanTarget = target.mean(axis=0)
    centeredSource = source - meanSource
    centeredTarget = target - meanTarget
    covariance = centeredTarget.T @ centeredSource / source.shape[0]
    u, singular, vt = np.linalg.svd(covariance)
    signFix = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        signFix[2, 2] = -1
    rotation = u @ signFix @ vt
    varianceSource = (centeredSource**2).sum() / source.shape[0]
    scale = float(np.trace(np.diag(singular) @ signFix) / varianceSource) if withScale else 1.0
    translation = meanTarget - scale * rotation @ meanSource
    return scale, rotation, translation


# RANSAC wrapper around Umeyama for correspondences with outliers
def robustSimilarity(source: np.ndarray, target: np.ndarray, threshold: float, iterations: int = 500, seed: int = 0) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bestInliers = np.zeros(len(source), dtype=bool)
    for _ in range(iterations):
        sample = rng.choice(len(source), 3, replace=False)
        try:
            s, r, t = umeyamaAlignment(source[sample], target[sample])
        except np.linalg.LinAlgError:
            continue
        residuals = np.linalg.norm(s * source @ r.T + t - target, axis=1)
        inliers = residuals < threshold
        if inliers.sum() > bestInliers.sum():
            bestInliers = inliers
    if bestInliers.sum() < 3:
        raise ValueError("RANSAC found fewer than 3 inliers")
    s, r, t = umeyamaAlignment(source[bestInliers], target[bestInliers])
    return s, r, t, bestInliers
