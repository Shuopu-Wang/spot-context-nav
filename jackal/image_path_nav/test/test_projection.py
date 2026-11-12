#!/usr/bin/env python3
"""Unit tests for projection + display mapping + follower (no ROS master required)."""

from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')
sys.path.insert(0, ROOT)

from image_path_nav.projection import (
    backproject_optical,
    camera_height_above_floor_m,
    display_to_image_pixel,
    path_length_m,
    project_path_point_to_image,
    project_pixel_path,
    resample_polyline,
    transform_points,
)
from image_path_nav.follower import FollowerConfig, PurePursuitFollower


class TestDisplayMapping(unittest.TestCase):
    def test_letterbox_center(self):
        # Image 400x200 in display 400x400 -> letterbox top/bottom 100px each
        mapped = display_to_image_pixel(200, 200, 400, 400, 400, 200, letterbox=True)
        self.assertEqual(mapped, (200, 100))

    def test_letterbox_margin_rejected(self):
        self.assertIsNone(display_to_image_pixel(10, 10, 400, 400, 400, 200, letterbox=True))

    def test_stretch_mode(self):
        mapped = display_to_image_pixel(100, 50, 200, 100, 400, 200, letterbox=False)
        self.assertEqual(mapped, (200, 100))


class TestBackproject(unittest.TestCase):
    def test_optical_units_meters(self):
        # Principal point, depth 2m -> (0,0,2)
        x, y, z = backproject_optical(320, 240, 2.0, fx=500, fy=500, cx=320, cy=240)
        self.assertAlmostEqual(x, 0.0, places=6)
        self.assertAlmostEqual(y, 0.0, places=6)
        self.assertAlmostEqual(z, 2.0, places=6)

    def test_offset_pixel(self):
        x, y, z = backproject_optical(820, 240, 2.0, fx=500, fy=500, cx=320, cy=240)
        self.assertAlmostEqual(x, 2.0, places=6)  # (500px * 2 / 500)
        self.assertAlmostEqual(z, 2.0, places=6)


class TestProjectPath(unittest.TestCase):
    def _flat_depth(self, h, w, depth):
        d = np.full((h, w), depth, dtype=np.float32)
        return d

    def test_identity_transform_floor(self):
        # Optical frame aligned with path frame for simplicity: points with z=depth
        # Use a transform that maps optical (x right,y down,z fwd) -> a frame where
        # floor Z is constant. Here identity: "floor" check uses median Z.
        depth = self._flat_depth(100, 100, 3.0)
        # Punch invalid hole
        depth[50, 50] = np.nan
        R = np.eye(3)
        t = np.zeros(3)
        res = project_pixel_path(
            us=[40, 50, 60],
            vs=[50, 50, 50],
            depth=depth,
            fx=100, fy=100, cx=50, cy=50,
            rotation_cam_to_path=R,
            translation_cam_to_path=t,
            min_depth_m=0.3,
            max_depth_m=8.0,
            floor_z_tolerance_m=0.5,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.points[1].status, 'invalid_depth')
        self.assertEqual(res.accepted_count, 2)

    def test_out_of_range_rejected(self):
        depth = self._flat_depth(50, 50, 12.0)
        res = project_pixel_path(
            us=[25], vs=[25], depth=depth,
            fx=50, fy=50, cx=25, cy=25,
            rotation_cam_to_path=np.eye(3),
            translation_cam_to_path=np.zeros(3),
            max_depth_m=8.0,
        )
        self.assertFalse(res.success)
        self.assertEqual(res.points[0].status, 'out_of_range')

    def test_not_floor_rejected(self):
        depth = self._flat_depth(50, 50, 2.0)
        # Second point much closer -> different path Z under identity (Z=depth)
        depth[10, 25] = 0.5
        res = project_pixel_path(
            us=[25, 25], vs=[40, 10], depth=depth,
            fx=50, fy=50, cx=25, cy=25,
            rotation_cam_to_path=np.eye(3),
            translation_cam_to_path=np.zeros(3),
            floor_z_tolerance_m=0.2,
            # Force reference to first point's Z by providing floor_z_center
            floor_z_center_m=2.0,
        )
        self.assertEqual(res.points[0].status, 'ok')
        self.assertEqual(res.points[1].status, 'not_floor')

    def test_require_all_valid(self):
        depth = self._flat_depth(50, 50, 2.0)
        depth[25, 25] = np.nan
        res = project_pixel_path(
            us=[10, 25], vs=[25, 25], depth=depth,
            fx=50, fy=50, cx=25, cy=25,
            rotation_cam_to_path=np.eye(3),
            translation_cam_to_path=np.zeros(3),
            require_all_valid=True,
        )
        self.assertFalse(res.success)
        self.assertEqual(res.accepted_count, 0)


class TestFloorGridProjection(unittest.TestCase):
    def test_roundtrip_identity_optical(self):
        # Identity cam→path: a floor point at (x,y,z)=(1,0,2) projects back to the
        # same pixel that back-projects to that optical point at depth 2.
        fx = fy = 500.0
        cx = cy = 320.0
        R = np.eye(3)
        t = np.zeros(3)
        u0, v0 = 420.0, 320.0  # offset from principal point
        depth = 2.0
        cam = backproject_optical(u0, v0, depth, fx, fy, cx, cy)
        path_pt = transform_points([cam], R, t)[0]
        uv = project_path_point_to_image(
            path_pt[0], path_pt[1], path_pt[2], R, t, fx, fy, cx, cy,
        )
        self.assertIsNotNone(uv)
        self.assertAlmostEqual(uv[0], u0, places=4)
        self.assertAlmostEqual(uv[1], v0, places=4)

    def test_camera_height(self):
        R = np.eye(3)
        t = np.array([0.0, 0.0, 0.45])
        self.assertAlmostEqual(camera_height_above_floor_m(R, t, 0.0), 0.45, places=6)
        self.assertAlmostEqual(camera_height_above_floor_m(R, t, -0.05), 0.50, places=6)

    def test_behind_camera_rejected(self):
        R = np.eye(3)
        t = np.zeros(3)
        # Point behind the camera (negative optical Z under identity)
        self.assertIsNone(
            project_path_point_to_image(0.0, 0.0, -1.0, R, t, 500, 500, 320, 240)
        )


class TestResample(unittest.TestCase):
    def test_preserves_endpoint(self):
        pts = [(0.0, 0.0), (1.0, 0.0)]
        out = resample_polyline(pts, 0.3)
        self.assertAlmostEqual(out[0][0], 0.0)
        self.assertAlmostEqual(out[-1][0], 1.0)
        self.assertGreater(len(out), 2)

    def test_no_corner_cut(self):
        pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
        out = resample_polyline(pts, 0.25)
        # Must pass near the corner (1,0)
        near_corner = any(math.hypot(x - 1.0, y - 0.0) < 1e-6 for x, y in out) or any(
            abs(x - 1.0) < 0.01 and abs(y) < 0.26 for x, y in out
        )
        self.assertTrue(near_corner)
        self.assertAlmostEqual(out[-1][0], 1.0)
        self.assertAlmostEqual(out[-1][1], 1.0)
        self.assertAlmostEqual(path_length_m(out), path_length_m(pts), places=2)


class TestFollower(unittest.TestCase):
    def test_stop_at_goal(self):
        f = PurePursuitFollower(FollowerConfig(goal_tolerance_m=0.1, linear_speed_mps=0.1))
        f.set_path([(0.0, 0.0)])
        cmd = f.step(x=0.0, y=0.0, yaw=0.0, odom_age_s=0.0)
        self.assertEqual(cmd.linear_x, 0.0)
        self.assertTrue(f.state.completed)

    def test_turns_left_for_left_target(self):
        f = PurePursuitFollower(FollowerConfig(
            goal_tolerance_m=0.05, lookahead_m=0.5, heading_align_rad=0.2,
            linear_speed_mps=0.1, max_angular_speed_rps=0.5,
        ))
        f.set_path([(0.0, 1.0)])  # left of robot facing +x
        cmd = f.step(x=0.0, y=0.0, yaw=0.0, odom_age_s=0.0)
        self.assertGreater(cmd.angular_z, 0.0)

    def test_cancel(self):
        f = PurePursuitFollower()
        f.set_path([(1.0, 0.0), (2.0, 0.0)])
        f.cancel()
        cmd = f.step(0.0, 0.0, 0.0, 0.0)
        self.assertEqual(cmd.linear_x, 0.0)
        self.assertTrue(f.state.cancelled)

    def test_stale_odom(self):
        f = PurePursuitFollower(FollowerConfig(stale_odom_timeout_s=0.2))
        f.set_path([(1.0, 0.0)])
        cmd = f.step(0.0, 0.0, 0.0, odom_age_s=1.0)
        self.assertEqual(cmd.linear_x, 0.0)
        self.assertTrue(f.state.failed)

    def test_path_replacement_no_mix(self):
        f = PurePursuitFollower()
        f.set_path([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])
        f.state.waypoint_index = 2
        f.set_path([(0.0, 1.0)])
        self.assertEqual(f.state.waypoint_index, 0)
        self.assertEqual(len(f.waypoints), 1)
        self.assertAlmostEqual(f.waypoints[0][1], 1.0)

    def test_follows_multivway_not_just_endpoint(self):
        f = PurePursuitFollower(FollowerConfig(
            goal_tolerance_m=0.15, lookahead_m=0.3, heading_align_rad=1.0,
            linear_speed_mps=0.1,
        ))
        # Path goes up then right; robot at origin facing +x should initially
        # pursue toward first segment (not jump to final (1,1) only).
        f.set_path([(0.0, 1.0), (1.0, 1.0)])
        cmd = f.step(0.0, 0.0, yaw=math.pi / 2, odom_age_s=0.0)
        self.assertGreater(cmd.linear_x, 0.0)
        self.assertEqual(f.state.waypoint_index, 0)


class TestAccuracyFixes(unittest.TestCase):
    def test_depth_median_rejects_outlier(self):
        from image_path_nav.projection import sample_depth_m
        d = np.full((20, 20), 2.0, dtype=np.float32)
        d[10, 10] = 5.0  # noisy center pixel
        self.assertAlmostEqual(sample_depth_m(d, 10, 10, window=0), 5.0)
        self.assertAlmostEqual(sample_depth_m(d, 10, 10, window=3), 2.0)

    def test_depth_median_requires_mostly_valid_patch(self):
        from image_path_nav.projection import sample_depth_m
        d = np.full((20, 20), np.nan, dtype=np.float32)
        d[10, 10] = 2.0
        d[10, 11] = 2.0
        self.assertIsNone(sample_depth_m(d, 10, 10, window=3))

    def test_curvature_uses_actual_distance_near_goal(self):
        # Goal 0.2 m away (inside 0.35 m lookahead), offset to the left.
        cfg = FollowerConfig(goal_tolerance_m=0.05, lookahead_m=0.35,
                             heading_align_rad=1.0, linear_speed_mps=0.2,
                             slowdown_distance_m=0.0, max_angular_speed_rps=10.0)
        f = PurePursuitFollower(cfg)
        gx, gy = 0.2 * math.cos(0.4), 0.2 * math.sin(0.4)
        f.set_path([(gx, gy)])
        cmd = f.step(0.0, 0.0, 0.0, odom_age_s=0.0)
        expected_k = 2.0 * gy / (gx * gx + gy * gy)
        self.assertAlmostEqual(cmd.angular_z / cmd.linear_x, expected_k, places=6)

    def test_reaches_close_offset_goal(self):
        cfg = FollowerConfig(goal_tolerance_m=0.1, lookahead_m=0.35,
                             heading_align_rad=0.6, linear_speed_mps=0.3,
                             max_angular_speed_rps=0.8)
        f = PurePursuitFollower(cfg)
        f.set_path([(0.3, 0.2)])
        x = y = yaw = 0.0
        dt, t = 0.05, 0.0
        for _ in range(400):
            cmd = f.step(x, y, yaw, odom_age_s=0.0, now=t)
            if f.state.completed:
                break
            yaw += cmd.angular_z * dt
            x += cmd.linear_x * math.cos(yaw) * dt
            y += cmd.linear_x * math.sin(yaw) * dt
            t += dt
        self.assertTrue(f.state.completed)
        self.assertLess(math.hypot(x - 0.3, y - 0.2), 0.1)


def _synthetic_floor_depth(h, w, fx, fy, cx, cy, cam_height, pitch_down_rad):
    """Depth image of an infinite floor seen by a camera `cam_height` above it,
    pitched down by `pitch_down_rad` (optical frame: x right, y down, z fwd)."""
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
    # World-up expressed in optical frame for a camera pitched down.
    # Pitched down: optical z points forward-down, so up.z = -sin(pitch).
    up = np.array([0.0, -math.cos(pitch_down_rad), -math.sin(pitch_down_rad)])
    denom = -(rays @ up)  # ray . (-up)
    with np.errstate(divide='ignore', invalid='ignore'):
        depth = np.where(denom > 1e-6, cam_height / denom, np.nan)  # z-depth since ray z=1
    return depth.astype(np.float32), up


class TestFloorPlaneAndPlanarPose(unittest.TestCase):
    fx = fy = 280.0
    cx, cy = 240.0, 135.0
    w, h = 480, 270
    # URDF-style base_link <- optical rotation for a level, forward-facing camera.
    R_bc_level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

    def test_fit_recovers_height_and_tilt(self):
        from image_path_nav.projection import fit_floor_plane_optical
        depth, up = _synthetic_floor_depth(self.h, self.w, self.fx, self.fy, self.cx, self.cy,
                                           0.695, math.radians(8.0))
        plane = fit_floor_plane_optical(depth, self.fx, self.fy, self.cx, self.cy,
                                        up_hint_optical=[0, -1, 0])
        self.assertIsNotNone(plane)
        self.assertAlmostEqual(plane.height_m, 0.695, places=3)
        self.assertGreater(float(np.dot(plane.normal, up)), math.cos(math.radians(0.2)))

    def test_wall_rejected(self):
        from image_path_nav.projection import fit_floor_plane_optical
        depth = np.full((self.h, self.w), 1.5, dtype=np.float32)  # fronto-parallel wall
        plane = fit_floor_plane_optical(depth, self.fx, self.fy, self.cx, self.cy,
                                        up_hint_optical=[0, -1, 0])
        self.assertIsNone(plane)

    def test_planar_pose_corrects_wrong_urdf_height_and_pitch(self):
        """URDF says level camera 0.015 m above base; real camera is 0.695 m up and
        pitched 8 deg down. Clicked floor pixels must land on z=0 at the true XY."""
        from image_path_nav.projection import (
            camera_to_planar_path, fit_floor_plane_optical, project_pixel_path,
        )
        pitch = math.radians(8.0)
        depth, _ = _synthetic_floor_depth(self.h, self.w, self.fx, self.fy, self.cx, self.cy,
                                          0.695, pitch)
        plane = fit_floor_plane_optical(depth, self.fx, self.fy, self.cx, self.cy,
                                        up_hint_optical=[0, -1, 0])
        rx, ry, ryaw = 2.0, -1.0, math.radians(30.0)
        t_bc = np.array([0.1, 0.0, 0.015])
        R, t = camera_to_planar_path(rx, ry, ryaw, self.R_bc_level, t_bc, plane)
        self.assertAlmostEqual(t[2], 0.695, places=3)
        u, v = 300, 220
        res = project_pixel_path([u], [v], depth, self.fx, self.fy, self.cx, self.cy, R, t,
                                 floor_z_center_m=0.0, floor_z_tolerance_m=0.05)
        self.assertTrue(res.success, res.message)
        px, py, pz = res.accepted_xyz[0]
        # Ground truth: in the robot frame, the pixel ray hits the floor at
        # forward f, left l (camera at x=0.1 in base, level yaw).
        d = float(depth[v, u])
        xo, yo, zo = (u - self.cx) * d / self.fx, (v - self.cy) * d / self.fy, d
        fwd = zo * math.cos(pitch) - yo * math.sin(pitch) + 0.1
        left = -xo
        gx = rx + fwd * math.cos(ryaw) - left * math.sin(ryaw)
        gy = ry + fwd * math.sin(ryaw) + left * math.cos(ryaw)
        self.assertAlmostEqual(px, gx, places=2)
        self.assertAlmostEqual(py, gy, places=2)
        self.assertAlmostEqual(pz, 0.0, places=6)
        # And the floor grid reprojects floor points to the same pixel.
        uv = project_path_point_to_image(px, py, 0.0, R, t, self.fx, self.fy, self.cx, self.cy)
        self.assertAlmostEqual(uv[0], u, delta=0.5)
        self.assertAlmostEqual(uv[1], v, delta=0.5)


class TestFollowerPassThrough(unittest.TestCase):
    def test_passing_waypoint_with_offset_does_not_turn_back(self):
        f = PurePursuitFollower(FollowerConfig(goal_tolerance_m=0.15, lookahead_m=0.35))
        f.set_path([(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)])
        # Robot 0.25 m left of the path, just past the first waypoint, heading +x.
        cmd = f.step(1.05, 0.25, 0.0, odom_age_s=0.0)
        self.assertEqual(f.state.waypoint_index, 1)
        self.assertGreater(cmd.linear_x, 0.0)  # keeps driving forward, no rotate-in-place

    def test_offset_path_sim_completes(self):
        cfg = FollowerConfig(goal_tolerance_m=0.15, lookahead_m=0.35, linear_speed_mps=0.4,
                             max_angular_speed_rps=0.8)
        f = PurePursuitFollower(cfg)
        pts = [(0.15 * i, 0.0) for i in range(1, 21)]  # 3 m straight, 0.15 m spacing
        f.set_path(pts)
        x, y, yaw, t, dt = 0.0, 0.3, 0.0, 0.0, 0.05  # starts 0.3 m off the line
        min_x_after_start = 0.0
        for _ in range(2000):
            cmd = f.step(x, y, yaw, odom_age_s=0.0, now=t)
            if f.state.completed or f.state.failed:
                break
            yaw += cmd.angular_z * dt
            x += cmd.linear_x * math.cos(yaw) * dt
            y += cmd.linear_x * math.sin(yaw) * dt
            t += dt
            min_x_after_start = max(min_x_after_start, x)
        self.assertTrue(f.state.completed, f.state.message)
        self.assertLess(math.hypot(x - 3.0, y), 0.15)
        self.assertLess(t, 15.0)


class TestPlannerOverlay(unittest.TestCase):
    def test_planar_transform_maps_robot_relative_points(self):
        from image_path_nav.projection import planar_transform
        # Robot at (10, 5, 90deg) in ENML map, at (1, 2, 0deg) in odom.
        f = planar_transform(10.0, 5.0, math.pi / 2, 1.0, 2.0, 0.0)
        # A point 2 m ahead of the robot in map (+y) must be 2 m ahead in odom (+x).
        x, y = f(10.0, 7.0)
        self.assertAlmostEqual(x, 3.0, places=6)
        self.assertAlmostEqual(y, 2.0, places=6)
        # 1 m to the robot's left in map (-x) -> odom +y.
        x, y = f(9.0, 5.0)
        self.assertAlmostEqual(x, 1.0, places=6)
        self.assertAlmostEqual(y, 3.0, places=6)

    def test_polyline_ahead_projects_into_image_center_column(self):
        from image_path_nav.projection import camera_to_planar_path, project_world_polyline
        R_bc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        R, t = camera_to_planar_path(0.0, 0.0, 0.0, R_bc, np.array([0.0, 0.0, 0.7]))
        runs = project_world_polyline([(1.0, 0.0), (5.0, 0.0)], 0.0, R, t,
                                      280.0, 280.0, 240.0, 135.0, 480, 270)
        self.assertEqual(len(runs), 1)
        us = [u for u, _ in runs[0]]
        vs = [v for _, v in runs[0]]
        self.assertTrue(all(abs(u - 240) <= 1 for u in us))
        self.assertGreater(vs[0], vs[-1])  # near end lower in the image than far end

    def test_polyline_behind_camera_is_dropped(self):
        from image_path_nav.projection import camera_to_planar_path, project_world_polyline
        R_bc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        R, t = camera_to_planar_path(0.0, 0.0, 0.0, R_bc, np.array([0.0, 0.0, 0.7]))
        runs = project_world_polyline([(-1.0, 0.0), (-5.0, 0.0)], 0.0, R, t,
                                      280.0, 280.0, 240.0, 135.0, 480, 270)
        self.assertEqual(runs, [])


if __name__ == '__main__':
    unittest.main()
