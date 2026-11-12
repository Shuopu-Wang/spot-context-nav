"""Pixel-to-3D projection helpers (no ROS dependency).

Depth is expected as float meters (ZED 32FC1) aligned to the RGB image.
Back-projection uses the pinhole model in the optical frame (x right, y down, z forward).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import math

import numpy as np


@dataclass
class ProjectedPoint:
    u: int
    v: int
    status: str  # ok|invalid_depth|out_of_range|not_floor|oob|gap
    camera_xyz: Optional[Tuple[float, float, float]] = None  # optical frame meters
    path_xyz: Optional[Tuple[float, float, float]] = None    # path/odom frame meters
    depth_m: Optional[float] = None


@dataclass
class ProjectionResult:
    points: List[ProjectedPoint] = field(default_factory=list)
    accepted_xyz: List[Tuple[float, float, float]] = field(default_factory=list)
    success: bool = False
    message: str = ''

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_xyz)

    @property
    def rejected_count(self) -> int:
        return sum(1 for p in self.points if p.status != 'ok')


def display_to_image_pixel(
    click_x: float,
    click_y: float,
    display_w: float,
    display_h: float,
    image_w: int,
    image_h: int,
    letterbox: bool = True,
) -> Optional[Tuple[int, int]]:
    """Map a click in a possibly letterboxed/resized display into original image pixels.

    Assumes the image is scaled uniformly to fit inside the display element
    and centered (CSS object-fit: contain). Returns None if the click lands
    in the letterbox margin.
    """
    if display_w <= 0 or display_h <= 0 or image_w <= 0 or image_h <= 0:
        return None

    if not letterbox:
        u = int(round(click_x * image_w / display_w))
        v = int(round(click_y * image_h / display_h))
    else:
        scale = min(display_w / image_w, display_h / image_h)
        drawn_w = image_w * scale
        drawn_h = image_h * scale
        offset_x = (display_w - drawn_w) * 0.5
        offset_y = (display_h - drawn_h) * 0.5
        if click_x < offset_x or click_x > offset_x + drawn_w:
            return None
        if click_y < offset_y or click_y > offset_y + drawn_h:
            return None
        u = int(round((click_x - offset_x) / scale))
        v = int(round((click_y - offset_y) / scale))

    if u < 0 or v < 0 or u >= image_w or v >= image_h:
        return None
    return u, v


def sample_depth_m(depth: np.ndarray, u: int, v: int, window: int = 0) -> Optional[float]:
    """Return depth in meters at (u,v).

    window=0 returns the raw center pixel (None if invalid).
    window>0 returns the median of valid samples in the (2*window+1)^2 patch,
    which suppresses single-pixel stereo noise. Requires at least half the
    patch to be valid so we never invent depth from a few stray pixels.
    """
    h, w = depth.shape[:2]
    if u < 0 or v < 0 or u >= w or v >= h:
        return None
    if window <= 0:
        center = float(depth[v, u])
        return center if (math.isfinite(center) and center > 0.0) else None
    u0 = max(0, u - window)
    u1 = min(w, u + window + 1)
    v0 = max(0, v - window)
    v1 = min(h, v + window + 1)
    patch = depth[v0:v1, u0:u1].astype(np.float64).reshape(-1)
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0 or valid.size * 2 < patch.size:
        return None
    return float(np.median(valid))


def backproject_optical(
    u: int,
    v: int,
    depth_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[float, float, float]:
    """Pinhole back-project into camera optical frame (x right, y down, z forward)."""
    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    z = depth_m
    return x, y, z


def transform_points(
    points_xyz: Sequence[Tuple[float, float, float]],
    rotation_3x3: np.ndarray,
    translation_3: np.ndarray,
) -> List[Tuple[float, float, float]]:
    """Apply T: p_out = R * p_in + t."""
    out = []
    for x, y, z in points_xyz:
        p = rotation_3x3.dot(np.array([x, y, z], dtype=np.float64)) + translation_3
        out.append((float(p[0]), float(p[1]), float(p[2])))
    return out


def quaternion_to_rotation_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def project_pixel_path(
    us: Sequence[int],
    vs: Sequence[int],
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    min_depth_m: float = 0.3,
    max_depth_m: float = 8.0,
    floor_z_center_m: Optional[float] = None,
    floor_z_tolerance_m: float = 0.25,
    max_gap_m: float = 1.5,
    depth_window: int = 0,
    require_all_valid: bool = False,
) -> ProjectionResult:
    """Project ordered image pixels to a path in the target frame.

    Floor check (flat-ground prototype): after transforming to path_frame, the
    point's Z must lie near floor_z_center_m (default: median Z of accepted
    candidates). Points that fail depth/floor checks are rejected with an
    explicit status — never silently snapped to the floor.
    """
    result = ProjectionResult()
    if len(us) != len(vs):
        result.message = 'u/v length mismatch'
        return result
    if len(us) == 0:
        result.message = 'empty pixel path'
        return result

    h, w = depth.shape[:2]
    cam_pts: List[ProjectedPoint] = []

    for u, v in zip(us, vs):
        pt = ProjectedPoint(u=int(u), v=int(v), status='ok')
        if u < 0 or v < 0 or u >= w or v >= h:
            pt.status = 'oob'
            cam_pts.append(pt)
            continue
        d = sample_depth_m(depth, int(u), int(v), window=depth_window)
        if d is None or not math.isfinite(d):
            pt.status = 'invalid_depth'
            cam_pts.append(pt)
            continue
        if d < min_depth_m or d > max_depth_m:
            pt.status = 'out_of_range'
            pt.depth_m = d
            cam_pts.append(pt)
            continue
        xyz = backproject_optical(int(u), int(v), d, fx, fy, cx, cy)
        pt.depth_m = d
        pt.camera_xyz = xyz
        cam_pts.append(pt)

    # Transform valid camera points
    valid_idx = [i for i, p in enumerate(cam_pts) if p.camera_xyz is not None]
    if not valid_idx:
        result.points = cam_pts
        result.message = 'no valid depth samples'
        return result

    cam_xyz = [cam_pts[i].camera_xyz for i in valid_idx]  # type: ignore
    path_xyz = transform_points(cam_xyz, rotation_cam_to_path, translation_cam_to_path)
    for i, xyz in zip(valid_idx, path_xyz):
        cam_pts[i].path_xyz = xyz

    zs = [cam_pts[i].path_xyz[2] for i in valid_idx]  # type: ignore
    z_ref = floor_z_center_m if floor_z_center_m is not None else float(np.median(zs))

    accepted: List[Tuple[float, float, float]] = []
    last_accepted: Optional[Tuple[float, float, float]] = None
    for p in cam_pts:
        if p.path_xyz is None:
            continue
        if abs(p.path_xyz[2] - z_ref) > floor_z_tolerance_m:
            p.status = 'not_floor'
            p.path_xyz = None
            continue
        if last_accepted is not None:
            gap = math.dist(last_accepted[:2], p.path_xyz[:2])
            if gap > max_gap_m:
                p.status = 'gap'
                p.path_xyz = None
                continue
        # Flatten Z to reference for driving on assumed-flat floor (keep check above).
        flat = (p.path_xyz[0], p.path_xyz[1], z_ref)
        p.path_xyz = flat
        p.status = 'ok'
        accepted.append(flat)
        last_accepted = flat

    result.points = cam_pts
    result.accepted_xyz = accepted

    if require_all_valid and any(p.status != 'ok' for p in cam_pts):
        result.success = False
        result.message = 'one or more points rejected; require_all_valid=true'
        result.accepted_xyz = []
        return result

    if len(accepted) == 0:
        result.success = False
        result.message = 'all points rejected (depth/floor/gap)'
        return result

    if len(accepted) < len(cam_pts):
        result.success = True
        result.message = (
            f'projected {len(accepted)}/{len(cam_pts)} points; '
            f'rejected={sum(1 for p in cam_pts if p.status != "ok")}'
        )
    else:
        result.success = True
        result.message = f'projected {len(accepted)} points'
    return result


def resample_polyline(
    points_xy: Sequence[Tuple[float, float]],
    spacing_m: float,
) -> List[Tuple[float, float]]:
    """Resample an ordered polyline at approximately spacing_m without cutting corners."""
    if len(points_xy) == 0:
        return []
    if len(points_xy) == 1 or spacing_m <= 0:
        return [(float(p[0]), float(p[1])) for p in points_xy]

    out: List[Tuple[float, float]] = [(float(points_xy[0][0]), float(points_xy[0][1]))]
    carry = 0.0
    for i in range(1, len(points_xy)):
        x0, y0 = out[-1] if carry == 0.0 and i == 1 else (points_xy[i - 1][0], points_xy[i - 1][1])
        x0, y0 = points_xy[i - 1]
        x1, y1 = points_xy[i]
        seg_dx = x1 - x0
        seg_dy = y1 - y0
        seg_len = math.hypot(seg_dx, seg_dy)
        if seg_len < 1e-9:
            continue
        dist = spacing_m - carry
        while dist <= seg_len:
            t = dist / seg_len
            out.append((float(x0 + t * seg_dx), float(y0 + t * seg_dy)))
            dist += spacing_m
        carry = seg_len - (dist - spacing_m)
    # Always keep the true endpoint so the robot stops on the last click.
    ex, ey = float(points_xy[-1][0]), float(points_xy[-1][1])
    if math.hypot(out[-1][0] - ex, out[-1][1] - ey) > 1e-3:
        out.append((ex, ey))
    return out


def path_length_m(points_xy: Sequence[Tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(points_xy)):
        total += math.hypot(points_xy[i][0] - points_xy[i - 1][0],
                            points_xy[i][1] - points_xy[i - 1][1])
    return total


def invert_rigid(
    rotation_3x3: np.ndarray,
    translation_3: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Invert p_out = R p_in + t  →  p_in = R^T (p_out - t)."""
    R_inv = rotation_3x3.T
    t_inv = -R_inv.dot(np.asarray(translation_3, dtype=np.float64).reshape(3))
    return R_inv, t_inv


def project_path_point_to_image(
    x: float,
    y: float,
    z: float,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_cam_z_m: float = 0.05,
) -> Optional[Tuple[float, float]]:
    """Project a path/odom point onto the image using capture-time extrinsics + intrinsics."""
    R_inv, _ = invert_rigid(rotation_cam_to_path, translation_cam_to_path)
    p_path = np.array([x, y, z], dtype=np.float64)
    t = np.asarray(translation_cam_to_path, dtype=np.float64).reshape(3)
    p_cam = R_inv.dot(p_path - t)
    if p_cam[2] <= min_cam_z_m:
        return None
    u = fx * (p_cam[0] / p_cam[2]) + cx
    v = fy * (p_cam[1] / p_cam[2]) + cy
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return float(u), float(v)


@dataclass
class FloorPlane:
    """Floor plane in the camera optical frame: n . p + height_m = 0.

    `normal` is unit length and points from the floor toward the camera (up),
    so `height_m` is the optical origin's height above the floor.
    """
    normal: np.ndarray
    height_m: float
    inlier_fraction: float
    inlier_count: int


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rotation_aligning(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation R with R a = b (both unit vectors)."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    b = np.asarray(b, dtype=np.float64) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 180 deg: rotate about any axis orthogonal to a
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx.dot(vx) * ((1.0 - c) / (s * s))


def fit_floor_plane_optical(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    up_hint_optical: Optional[Sequence[float]] = None,
    min_depth_m: float = 0.3,
    max_depth_m: float = 6.0,
    row_start_frac: float = 0.45,
    stride: int = 3,
    iterations: int = 200,
    inlier_threshold_m: float = 0.03,
    max_tilt_deg: float = 25.0,
    min_height_m: float = 0.05,
    max_height_m: float = 3.0,
    min_inlier_fraction: float = 0.2,
    seed: int = 0,
) -> Optional[FloorPlane]:
    """RANSAC floor-plane fit on the lower part of a depth image (optical frame).

    `up_hint_optical` is the expected world-up direction expressed in the optical
    frame (from the static URDF mount). Candidate planes tilted more than
    `max_tilt_deg` from it (e.g. walls) are rejected. Returns None if no
    plausible floor is found.
    """
    h, w = depth_m.shape[:2]
    if h < 8 or w < 8:
        return None
    v0 = int(h * row_start_frac)
    vv, uu = np.mgrid[v0:h:stride, 0:w:stride]
    d = depth_m[v0:h:stride, 0:w:stride].astype(np.float64)
    m = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    if int(m.sum()) < 50:
        return None
    z = d[m]
    x = (uu[m] - cx) * z / fx
    y = (vv[m] - cy) * z / fy
    pts = np.stack([x, y, z], axis=1)

    up = np.array([0.0, -1.0, 0.0]) if up_hint_optical is None else np.asarray(up_hint_optical, float)
    up = up / np.linalg.norm(up)
    cos_tilt = math.cos(math.radians(max_tilt_deg))

    rng = np.random.default_rng(seed)
    best_mask = None
    best_count = 0
    n_pts = len(pts)
    for _ in range(iterations):
        s = pts[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        if np.dot(n, up) < 0:
            n = -n
        if np.dot(n, up) < cos_tilt:
            continue
        dist = pts.dot(n) - n.dot(s[0])
        mask = np.abs(dist) < inlier_threshold_m
        cnt = int(mask.sum())
        if cnt > best_count:
            best_count, best_mask = cnt, mask
    if best_mask is None or best_count < 30:
        return None

    # Least-squares refine on inliers.
    inl = pts[best_mask]
    centroid = inl.mean(axis=0)
    _, _, vt = np.linalg.svd(inl - centroid, full_matrices=False)
    n = vt[2]
    if np.dot(n, up) < 0:
        n = -n
    # n.p + height = 0 on the floor  ->  height = -n.centroid
    height = float(-np.dot(n, centroid))
    frac = best_count / float(n_pts)
    if not (min_height_m <= height <= max_height_m):
        return None
    if np.dot(n, up) < cos_tilt or frac < min_inlier_fraction:
        return None
    return FloorPlane(normal=n, height_m=height, inlier_fraction=frac, inlier_count=best_count)


def camera_to_planar_path(
    base_x: float,
    base_y: float,
    base_yaw: float,
    rotation_base_cam: np.ndarray,
    translation_base_cam: np.ndarray,
    floor: Optional[FloorPlane] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Camera(optical) -> planar path frame using odometry (x, y, yaw) + mount.

    The path frame is the 2D odometry frame the follower drives in, with the
    floor at z=0. If `floor` is given, the mount's roll/pitch and height are
    corrected from the measured floor plane (yaw and x/y offset are kept from
    the static mount), so a wrong URDF height/tilt cannot skew the projection.
    """
    R_bc = np.asarray(rotation_base_cam, dtype=np.float64)
    t_bc = np.asarray(translation_base_cam, dtype=np.float64).reshape(3).copy()
    if floor is not None:
        n_base = R_bc.dot(floor.normal)
        R_corr = rotation_aligning(n_base, np.array([0.0, 0.0, 1.0]))
        R_bc = R_corr.dot(R_bc)
        t_bc[2] = floor.height_m
    Rz = rot_z(base_yaw)
    R = Rz.dot(R_bc)
    t = np.array([base_x, base_y, 0.0]) + Rz.dot(t_bc)
    return R, t


def estimate_floor_z_m(
    depth_m: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    min_depth_m: float = 0.3,
    max_depth_m: float = 8.0,
    sample_rows: int = 8,
) -> Optional[float]:
    """Estimate flat-floor Z in path frame from depth near the bottom of the image."""
    h, w = depth_m.shape[:2]
    if h < 4 or w < 4:
        return None
    zs = []
    row0 = int(h * 0.55)
    for vi in np.linspace(row0, h - 2, num=sample_rows):
        v = int(vi)
        for ui in np.linspace(int(w * 0.2), int(w * 0.8), num=9):
            u = int(ui)
            d = float(depth_m[v, u])
            if not math.isfinite(d) or d < min_depth_m or d > max_depth_m:
                continue
            cam = backproject_optical(u, v, d, fx, fy, cx, cy)
            path_pt = transform_points([cam], rotation_cam_to_path, translation_cam_to_path)[0]
            zs.append(path_pt[2])
    if len(zs) < 5:
        return None
    return float(np.median(zs))


def camera_height_above_floor_m(
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    floor_z_m: float,
) -> float:
    """Optical-frame origin height above the floor plane (path Z = floor_z_m)."""
    # Camera origin in path frame is the translation of cam→path.
    t = np.asarray(translation_cam_to_path, dtype=np.float64).reshape(3)
    return float(t[2] - floor_z_m)


def project_world_polyline(
    pts_xy: Sequence[Tuple[float, float]],
    z: float,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    image_w: int,
    image_h: int,
    step_m: float = 0.05,
    margin_px: float = 50.0,
) -> List[List[Tuple[int, int]]]:
    """Project a world polyline at height z into image pixel polylines.

    Segments are densified (step_m) so perspective is continuous, and split
    wherever points fall behind the camera or far outside the image.
    """
    if len(pts_xy) < 2:
        return []
    # Densify every segment (vectorized), keeping vertices exactly.
    samples = []
    for i in range(1, len(pts_xy)):
        xa, ya = float(pts_xy[i - 1][0]), float(pts_xy[i - 1][1])
        xb, yb = float(pts_xy[i][0]), float(pts_xy[i][1])
        n = max(2, int(math.hypot(xb - xa, yb - ya) / step_m) + 1)
        tt = np.linspace(0.0, 1.0, n)
        if i > 1:
            tt = tt[1:]
        samples.append(np.stack([xa + tt * (xb - xa), ya + tt * (yb - ya)], axis=1))
    xy = np.concatenate(samples, axis=0)
    P = np.column_stack([xy, np.full(len(xy), float(z))])
    R_inv = np.asarray(rotation_cam_to_path, dtype=np.float64).T
    t = np.asarray(translation_cam_to_path, dtype=np.float64).reshape(3)
    C = (P - t).dot(R_inv.T)  # rows: R^T (p - t)
    zc = C[:, 2]
    ok = zc > 0.05
    with np.errstate(divide='ignore', invalid='ignore'):
        u = fx * C[:, 0] / zc + cx
        v = fy * C[:, 1] / zc + cy
    ok &= np.isfinite(u) & np.isfinite(v)
    ok &= (u >= -margin_px) & (u <= image_w + margin_px)
    ok &= (v >= -margin_px) & (v <= image_h + margin_px)

    runs: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    ui = np.rint(np.where(ok, u, 0)).astype(np.int64)
    vi = np.rint(np.where(ok, v, 0)).astype(np.int64)
    for k in range(len(ok)):
        if ok[k]:
            cur.append((int(ui[k]), int(vi[k])))
        else:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def draw_world_polyline(
    out: np.ndarray,
    pts_xy: Sequence[Tuple[float, float]],
    z: float,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    color,
    thickness: int = 2,
) -> int:
    """Draw a world-frame polyline (at height z) onto `out` in place. Returns runs drawn."""
    import cv2

    h, w = out.shape[:2]
    runs = project_world_polyline(
        pts_xy, z, rotation_cam_to_path, translation_cam_to_path,
        fx, fy, cx, cy, w, h,
    )
    for run in runs:
        cv2.polylines(out, [np.array(run, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)
    return len(runs)


def planar_transform(
    src_x: float, src_y: float, src_yaw: float,
    dst_x: float, dst_y: float, dst_yaw: float,
):
    """Return f(x, y) mapping points from frame A to frame B, given the same
    robot pose expressed in A (src_*) and in B (dst_*)."""
    dth = dst_yaw - src_yaw
    c, s = math.cos(dth), math.sin(dth)

    def f(x: float, y: float) -> Tuple[float, float]:
        dx, dy = x - src_x, y - src_y
        return dst_x + c * dx - s * dy, dst_y + s * dx + c * dy

    return f


def draw_floor_grid_on_image(
    bgr: np.ndarray,
    rotation_cam_to_path: np.ndarray,
    translation_cam_to_path: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    floor_z_m: float,
    center_xy: Tuple[float, float],
    half_extent_m: float = 5.0,
    spacing_m: float = 0.5,
    major_every_m: float = 1.0,
    info_text: str = '',
) -> np.ndarray:
    """Overlay a metric ground-plane grid onto an image (professor-style calibration view).

    Uses capture-time camera→path TF + intrinsics to project floor points into pixels.
    """
    import cv2  # local import keeps module importable without cv2 in pure unit tests of math

    out = bgr.copy()
    h, w = out.shape[:2]
    cx_w, cy_w = float(center_xy[0]), float(center_xy[1])
    x0 = math.floor((cx_w - half_extent_m) / spacing_m) * spacing_m
    x1 = cx_w + half_extent_m
    y0 = math.floor((cy_w - half_extent_m) / spacing_m) * spacing_m
    y1 = cy_w + half_extent_m

    def _draw_world_segment(xa, ya, xb, yb, color, thickness):
        draw_world_polyline(
            out, [(xa, ya), (xb, yb)], floor_z_m,
            rotation_cam_to_path, translation_cam_to_path, fx, fy, cx, cy,
            color, thickness,
        )

    x = x0
    while x <= x1 + 1e-9:
        major = abs((x - round(x / major_every_m) * major_every_m)) < 1e-6
        color = (40, 200, 255) if major else (30, 120, 160)  # BGR amber-ish / teal
        thickness = 2 if major else 1
        _draw_world_segment(x, y0, x, y1, color, thickness)
        x += spacing_m

    y = y0
    while y <= y1 + 1e-9:
        major = abs((y - round(y / major_every_m) * major_every_m)) < 1e-6
        color = (40, 200, 255) if major else (30, 120, 160)
        thickness = 2 if major else 1
        _draw_world_segment(x0, y, x1, y, color, thickness)
        y += spacing_m

    # Origin cross at center (usually capture pose)
    _draw_world_segment(cx_w - 0.25, cy_w, cx_w + 0.25, cy_w, (80, 255, 80), 2)
    _draw_world_segment(cx_w, cy_w - 0.25, cx_w, cy_w + 0.25, (80, 255, 80), 2)

    height_m = camera_height_above_floor_m(
        rotation_cam_to_path, translation_cam_to_path, floor_z_m
    )
    # cv2 Hershey fonts are ASCII-only (no '≈', '°').
    lines = [
        f'floor grid {spacing_m:g} m  (majors {major_every_m:g} m)',
        f'cam height ~{height_m:.2f} m  floor_z={floor_z_m:.2f}',
    ]
    if info_text:
        lines.append(info_text)
    box_h = 12 + 18 * len(lines)
    box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for t in lines) + 14
    cv2.rectangle(out, (8, 8), (8 + box_w, 8 + box_h), (20, 20, 20), -1)
    for i, text in enumerate(lines):
        color = (220, 230, 240) if i == 0 else (180, 220, 180)
        cv2.putText(
            out, text, (14, 28 + 18 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
    return out
