#!/usr/bin/env python3
"""Capture / project / web UI node for image-space path navigation.

Keeps RGB, depth, camera_info, and capture-time TF together. Projection never
reinterprets frozen pixels against a live moving image.
"""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import rospy
import tf2_ros
import yaml
from cv_bridge import CvBridge
from flask import Flask, Response, jsonify, request, send_from_directory
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import CameraInfo, Image, CompressedImage
from std_msgs.msg import Bool, Empty
from visualization_msgs.msg import Marker, MarkerArray
import message_filters

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from image_path_nav.projection import (
    camera_to_planar_path,
    display_to_image_pixel,
    draw_floor_grid_on_image,
    draw_world_polyline,
    planar_transform,
    estimate_floor_z_m,
    fit_floor_plane_optical,
    path_length_m,
    project_path_point_to_image,
    project_pixel_path,
    quaternion_to_rotation_matrix,
    resample_polyline,
)
from image_path_nav.follower import yaw_from_quaternion
from image_path_nav.msg import ExecutionStatus, PixelPath
from image_path_nav.srv import (
    CaptureFrame,
    CaptureFrameResponse,
    ProjectPixelPath,
    ProjectPixelPathResponse,
    FollowPath,
    SetArmed,
)


@dataclass
class CaptureBundle:
    capture_id: str
    stamp: rospy.Time
    optical_frame: str
    path_frame: str
    rgb_bgr: np.ndarray          # HxWx3 uint8 BGR
    depth_m: np.ndarray          # HxW float32 meters
    fx: float
    fy: float
    cx: float
    cy: float
    # transform optical -> path_frame at capture time
    rotation: np.ndarray
    translation: np.ndarray
    transform_ok: bool
    transform_error: str = ''
    floor_z_m: float = 0.0
    floor_info: str = ''


class ImagePathNavNode:
    def __init__(self):
        self.bridge = CvBridge()
        self.lock = threading.RLock()

        self.rgb_topic = rospy.get_param(
            '~rgb_topic', '/zed2i/zed_node/rgb/image_rect_color'
        )
        self.depth_topic = rospy.get_param(
            '~depth_topic', '/zed2i/zed_node/depth/depth_registered'
        )
        self.camera_info_topic = rospy.get_param(
            '~camera_info_topic', '/zed2i/zed_node/rgb/camera_info'
        )
        self.path_frame = rospy.get_param('~path_frame', 'odom')
        self.optical_frame_override = rospy.get_param('~optical_frame', '')
        self.min_depth_m = float(rospy.get_param('~min_depth_m', 0.3))
        self.max_depth_m = float(rospy.get_param('~max_depth_m', 8.0))
        self.floor_z_tolerance_m = float(rospy.get_param('~floor_z_tolerance_m', 0.35))
        self.max_gap_m = float(rospy.get_param('~max_gap_m', 1.5))
        self.resample_spacing_m = float(rospy.get_param('~resample_spacing_m', 0.15))
        self.depth_window_px = int(rospy.get_param('~depth_window_px', 3))
        self.require_all_valid = bool(rospy.get_param('~require_all_valid', False))
        self.web_host = rospy.get_param('~web_host', '127.0.0.1')
        self.web_port = int(rospy.get_param('~web_port', 8080))
        self.jpeg_quality = int(rospy.get_param('~jpeg_quality', 80))
        self.odom_topic = rospy.get_param('~odom_topic', '/odometry/filtered')
        self.base_frame = rospy.get_param('~base_frame', 'base_link')
        self.goal_tolerance_m = float(rospy.get_param('~goal_tolerance_m', 0.15))
        self.trail_maxlen = int(rospy.get_param('~odom_trail_maxlen', 800))
        self.floor_grid_half_extent_m = float(rospy.get_param('~floor_grid_half_extent_m', 5.0))
        self.floor_grid_spacing_m = float(rospy.get_param('~floor_grid_spacing_m', 0.5))
        self.floor_grid_major_every_m = float(rospy.get_param('~floor_grid_major_every_m', 1.0))
        # Camera pose source at capture time:
        #   odom (default): odometry topic (same source the follower drives on) +
        #                   static base_frame->optical mount TF. Immune to other
        #                   nodes (e.g. ZED VO) fighting over odom->base_link TF.
        #   tf:             full TF lookup path_frame<-optical (legacy).
        self.camera_pose_source = rospy.get_param('~camera_pose_source', 'odom')
        self.use_floor_plane_fit = bool(rospy.get_param('~use_floor_plane_fit', True))
        self.floor_fit_max_tilt_deg = float(rospy.get_param('~floor_fit_max_tilt_deg', 25.0))
        self.max_capture_pose_gap_s = float(rospy.get_param('~max_capture_pose_gap_s', 0.3))
        # Cancel odom yaw drift (IMU gyro bias) accumulated while parked between
        # Capture and Execute. Applied only if wheel odometry shows no motion.
        self.reanchor_on_execute = bool(rospy.get_param('~reanchor_on_execute', True))
        self.reanchor_max_yaw_deg = float(rospy.get_param('~reanchor_max_yaw_deg', 20.0))
        self.stationary_odom_topic = rospy.get_param(
            '~stationary_odom_topic', '/jackal_velocity_controller/odom'
        )
        self.moved_since_capture = False
        # External planner overlay (graph_navigation). Its paths are in the
        # ENML localization frame ("map"), which is NOT the TF 'map' frame;
        # relate them to odom via /localization + odometry at the same stamp.
        self.planner_path_topic = rospy.get_param('~planner_path_topic', '/trajectory')
        self.planner_carrot_topic = rospy.get_param('~planner_carrot_topic', '/carrot')
        self.planner_localization_topic = rospy.get_param(
            '~planner_localization_topic', '/localization'
        )
        self.planner_path_timeout_s = float(rospy.get_param('~planner_path_timeout_s', 2.0))
        self.planner_path = None      # (recv_time, frame_id, [(x, y), ...])
        self.planner_carrot = None    # (recv_time, frame_id, (x, y))
        self.planner_loc = None       # (stamp_sec, x, y, theta, recv_time)
        self.planner_version = 0

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.latest_rgb: Optional[Image] = None
        self.latest_depth: Optional[Image] = None
        self.latest_info: Optional[CameraInfo] = None
        self.capture: Optional[CaptureBundle] = None
        self.last_path = Path()
        self.last_projection_meta = {}
        self.follower_status = ExecutionStatus()
        self.camera_ready = False
        self.tf_ready = False
        self.robot_pose = None  # {x,y,yaw,stamp}
        self.capture_pose = None  # robot pose at capture time (for projection debug)
        self.odom_trail = deque(maxlen=max(10, self.trail_maxlen))
        # (stamp_sec, x, y, yaw) history for capture-time pose interpolation.
        self.odom_history = deque(maxlen=1000)
        self.odom_publisher = ''
        self.odom_child_frame = ''
        self.tf_conflict_msg = ''
        self.tf_conflict_time = 0.0

        self.pub_path = rospy.Publisher('/image_path_nav/path', Path, queue_size=1, latch=True)
        self.pub_markers = rospy.Publisher(
            '/image_path_nav/projection_markers', MarkerArray, queue_size=1, latch=True
        )
        self.pub_status = rospy.Publisher(
            '/image_path_nav/status', ExecutionStatus, queue_size=1, latch=True
        )
        self.pub_live_jpeg = rospy.Publisher(
            '/image_path_nav/live/compressed', CompressedImage, queue_size=1
        )
        self.pub_capture_jpeg = rospy.Publisher(
            '/image_path_nav/capture/compressed', CompressedImage, queue_size=1, latch=True
        )
        self.pub_heartbeat = rospy.Publisher(
            '/image_path_follower/ui_heartbeat', Bool, queue_size=1
        )
        self.pub_cancel = rospy.Publisher('/image_path_follower/cancel', Empty, queue_size=1)
        self.pub_ui_execute = rospy.Publisher(
            '/image_path_follower/ui_execute', Path, queue_size=1
        )

        # Approximate sync of rgb+depth; camera_info cached separately.
        self.rgb_sub = message_filters.Subscriber(self.rgb_topic, Image)
        self.depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=10, slop=0.05
        )
        self.sync.registerCallback(self._sync_cb)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self._info_cb, queue_size=1)
        rospy.Subscriber(
            '/image_path_follower/status', ExecutionStatus, self._follower_status_cb, queue_size=1
        )
        rospy.Subscriber(self.odom_topic, Odometry, self._odom_cb, queue_size=1)
        if self.stationary_odom_topic:
            rospy.Subscriber(
                self.stationary_odom_topic, Odometry, self._wheel_odom_cb, queue_size=5
            )
        if self.planner_path_topic:
            rospy.Subscriber(self.planner_path_topic, Path, self._planner_path_cb, queue_size=1)
        if self.planner_carrot_topic:
            rospy.Subscriber(self.planner_carrot_topic, Path, self._planner_carrot_cb, queue_size=1)
        if self.planner_localization_topic:
            # amrl_msgs has no Python bindings here; decode Localization2DMsg by hand.
            rospy.Subscriber(
                self.planner_localization_topic, rospy.AnyMsg, self._planner_loc_cb, queue_size=1
            )

        rospy.Service('/image_path_nav/capture', CaptureFrame, self._capture_srv)
        rospy.Service('/image_path_nav/project', ProjectPixelPath, self._project_srv)

        self._start_web()
        rospy.Timer(rospy.Duration(0.2), self._status_tick)
        rospy.Timer(rospy.Duration(0.5), self._tf_check_tick)
        rospy.loginfo(
            'image_path_nav UI on http://%s:%d (SSH: -L %d:127.0.0.1:%d)',
            self.web_host, self.web_port, self.web_port, self.web_port,
        )

    def _info_cb(self, msg: CameraInfo):
        self.latest_info = msg

    def _follower_status_cb(self, msg: ExecutionStatus):
        self.follower_status = msg

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        pose = {
            'x': float(p.x),
            'y': float(p.y),
            'yaw': float(yaw),
            'stamp': float(msg.header.stamp.to_sec()) if msg.header.stamp else time.time(),
            'frame_id': msg.header.frame_id or self.path_frame,
        }
        callerid = ''
        try:
            callerid = msg._connection_header.get('callerid', '')  # type: ignore[attr-defined]
        except Exception:
            pass
        with self.lock:
            self.robot_pose = pose
            self.odom_history.append((pose['stamp'], pose['x'], pose['y'], pose['yaw']))
            if callerid:
                self.odom_publisher = callerid
            self.odom_child_frame = msg.child_frame_id or ''
            # Throttle trail samples (~5 cm or heading change) to keep the deque useful.
            if not self.odom_trail:
                self.odom_trail.append(pose)
            else:
                last = self.odom_trail[-1]
                dist = ((pose['x'] - last['x']) ** 2 + (pose['y'] - last['y']) ** 2) ** 0.5
                dyaw = abs(pose['yaw'] - last['yaw'])
                if dist >= 0.05 or dyaw >= 0.15:
                    self.odom_trail.append(pose)

    def _planner_path_cb(self, msg: Path):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        with self.lock:
            self.planner_path = (time.time(), msg.header.frame_id, pts)
            self.planner_version += 1

    def _planner_carrot_cb(self, msg: Path):
        if not msg.poses:
            return
        p = msg.poses[0].pose.position
        with self.lock:
            self.planner_carrot = (time.time(), msg.header.frame_id, (p.x, p.y))

    def _planner_loc_cb(self, msg):
        """Decode amrl_msgs/Localization2DMsg: Header, Pose2Df(x,y,theta float32), string map."""
        try:
            buf = msg._buff
            _seq, secs, nsecs, flen = struct.unpack_from('<IIII', buf, 0)
            x, y, theta = struct.unpack_from('<fff', buf, 16 + flen)
        except Exception as exc:
            rospy.logwarn_throttle(10.0, 'cannot decode %s: %s', self.planner_localization_topic, exc)
            return
        with self.lock:
            self.planner_loc = (secs + nsecs * 1e-9, float(x), float(y), float(theta), time.time())

    def _planner_path_in_path_frame(self):
        """Latest planner path + carrot converted to path_frame: (pts, carrot, note)."""
        now = time.time()
        with self.lock:
            plan = self.planner_path
            carrot = self.planner_carrot
            loc = self.planner_loc
        if plan is None or now - plan[0] > self.planner_path_timeout_s or len(plan[2]) < 2:
            return None, None, 'no active plan'
        frame = plan[1]
        if not frame or frame == self.path_frame:
            def to_path(x, y):
                return x, y
        else:
            if loc is None or now - loc[4] > 2.0:
                return None, None, f'no recent {self.planner_localization_topic}'
            loc_stamp = rospy.Time.from_sec(loc[0]) if loc[0] > 0 else rospy.Time(0)
            odom_pose, _ = self._odom_pose_at(loc_stamp)
            if odom_pose is None:
                return None, None, 'no odometry'
            to_path = planar_transform(
                loc[1], loc[2], loc[3], odom_pose['x'], odom_pose['y'], odom_pose['yaw'],
            )
        pts = [to_path(x, y) for x, y in plan[2]]
        carrot_pt = None
        if carrot is not None and now - carrot[0] <= self.planner_path_timeout_s:
            carrot_pt = to_path(*carrot[2])
        return pts, carrot_pt, ''

    def _planner_status(self):
        with self.lock:
            plan = self.planner_path
            version = self.planner_version
        active = plan is not None and time.time() - plan[0] <= self.planner_path_timeout_s
        return {
            'active': bool(active),
            'version': int(version),
            'points': len(plan[2]) if plan else 0,
            'frame_id': plan[1] if plan else '',
        }

    def _wheel_odom_cb(self, msg: Odometry):
        tw = msg.twist.twist
        if abs(tw.linear.x) > 0.02 or abs(tw.linear.y) > 0.02 or abs(tw.angular.z) > 0.02:
            self.moved_since_capture = True

    def _reanchor_for_execute(self):
        """Re-anchor capture + path to the current odom pose if the robot is parked.

        The EKF integrates IMU gyro bias into yaw even while stationary, so odom
        rotates between Capture and Execute. If wheel odometry reports no motion
        since capture, the robot did not physically move: map the capture-time
        pose onto the current pose so the path stays where it was clicked.
        Returns a log note ('' if nothing applied).
        """
        if not self.reanchor_on_execute:
            return ''
        with self.lock:
            cap = self.capture
            cap_pose = dict(self.capture_pose) if self.capture_pose else None
            robot = dict(self.robot_pose) if self.robot_pose else None
            path = self.last_path
            moved = self.moved_since_capture
        if cap is None or cap_pose is None or robot is None or path is None:
            return ''
        dxy = math.hypot(robot['x'] - cap_pose['x'], robot['y'] - cap_pose['y'])
        dyaw = math.atan2(
            math.sin(robot['yaw'] - cap_pose['yaw']), math.cos(robot['yaw'] - cap_pose['yaw'])
        )
        if abs(dyaw) < math.radians(0.2) and dxy < 0.01:
            return ''
        if moved or dxy > 0.05:
            return 'robot moved since capture; path NOT re-anchored (re-capture for accuracy)'
        if abs(dyaw) > math.radians(self.reanchor_max_yaw_deg):
            return (f'odom yaw changed {math.degrees(dyaw):.1f} deg since capture; '
                    'too large to be drift, path NOT re-anchored')
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        Rd = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        cxy = np.array([cap_pose['x'], cap_pose['y'], 0.0])
        rxy = np.array([robot['x'], robot['y'], 0.0])

        def _map(px, py, pz):
            q = Rd.dot(np.array([px, py, pz]) - cxy) + rxy
            return float(q[0]), float(q[1]), float(q[2])

        new_path = Path()
        new_path.header = path.header
        for ps in path.poses:
            x, y, z = _map(ps.pose.position.x, ps.pose.position.y, ps.pose.position.z)
            nps = PoseStamped()
            nps.header = ps.header
            nps.pose.position.x, nps.pose.position.y, nps.pose.position.z = x, y, z
            nps.pose.orientation.w = 1.0
            new_path.poses.append(nps)
        new_R = Rd.dot(cap.rotation)
        new_T = Rd.dot(np.asarray(cap.translation, dtype=np.float64) - cxy) + rxy
        new_pose = dict(cap_pose)
        new_pose.update({'x': robot['x'], 'y': robot['y'], 'yaw': robot['yaw']})
        with self.lock:
            if self.capture is cap:
                cap.rotation = new_R
                cap.translation = new_T
                self.capture_pose = new_pose
                self.last_path = new_path
        self.pub_path.publish(new_path)
        return (f'odom yaw drifted {math.degrees(dyaw):+.1f} deg while parked since capture; '
                'path re-anchored to current pose')

    def _odom_pose_at(self, stamp: rospy.Time):
        """Robot pose (x, y, yaw) from the odometry topic, interpolated at stamp.

        Uses the same odometry the follower drives on, so projected paths and
        the follower share one frame. Returns (pose_dict, note) or (None, error).
        """
        with self.lock:
            hist = list(self.odom_history)
        if not hist:
            return None, f'no odometry received on {self.odom_topic}'
        t = stamp.to_sec() if stamp else 0.0
        newest, oldest = hist[-1], hist[0]
        note = ''
        if t <= 0.0:
            sample = newest
            note = 'image has no stamp; used latest odometry'
        elif t >= newest[0]:
            sample = newest
            gap = t - newest[0]
            if gap > self.max_capture_pose_gap_s:
                note = f'odometry is {gap:.2f}s older than image; used latest'
        elif t <= oldest[0]:
            sample = oldest if (oldest[0] - t) <= self.max_capture_pose_gap_s else newest
            if sample is newest:
                note = 'image stamp outside odometry history (clock skew?); used latest odometry'
        else:
            sample = newest
            for a, b in zip(hist[:-1], hist[1:]):
                if a[0] <= t <= b[0]:
                    span = b[0] - a[0]
                    k = 0.0 if span <= 1e-9 else (t - a[0]) / span
                    dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
                    sample = (
                        t,
                        a[1] + k * (b[1] - a[1]),
                        a[2] + k * (b[2] - a[2]),
                        a[3] + k * dyaw,
                    )
                    break
        pose = {
            'x': float(sample[1]),
            'y': float(sample[2]),
            'yaw': float(math.atan2(math.sin(sample[3]), math.cos(sample[3]))),
            'stamp': float(t),
            'frame_id': self.path_frame,
        }
        return pose, note

    def _lookup_base_pose(self, stamp: rospy.Time):
        """Robot base pose in path_frame at stamp (for capture overlay)."""
        pose, _ = self._odom_pose_at(stamp)
        if pose is not None:
            return pose
        with self.lock:
            return dict(self.robot_pose) if self.robot_pose else None

    def _odom_view_payload(self):
        """Top-down debug snapshot: robot, path, goal, trail, goal error."""
        fs = self.follower_status
        with self.lock:
            robot = dict(self.robot_pose) if self.robot_pose else None
            capture_pose = dict(self.capture_pose) if self.capture_pose else None
            trail = [
                {'x': p['x'], 'y': p['y'], 'yaw': p['yaw']}
                for p in self.odom_trail
            ]
            path_msg = self.last_path
            path_pts = []
            path_frame = self.path_frame
            if path_msg is not None:
                path_pts = [
                    {
                        'x': float(ps.pose.position.x),
                        'y': float(ps.pose.position.y),
                        'z': float(ps.pose.position.z),
                    }
                    for ps in path_msg.poses
                ]
                if path_msg.header.frame_id:
                    path_frame = path_msg.header.frame_id

        goal = path_pts[-1] if path_pts else None
        active_wp = None
        wp_idx = int(fs.waypoint_index) if fs else 0
        if path_pts and 0 <= wp_idx < len(path_pts):
            active_wp = path_pts[wp_idx]

        error = None
        if robot and goal:
            dx = goal['x'] - robot['x']
            dy = goal['y'] - robot['y']
            dist = float((dx * dx + dy * dy) ** 0.5)
            bearing = float(np.arctan2(dy, dx))
            heading_err = float(
                np.arctan2(np.sin(bearing - robot['yaw']), np.cos(bearing - robot['yaw']))
            )
            # Robot-frame error: +x forward, +y left
            c, s = float(np.cos(robot['yaw'])), float(np.sin(robot['yaw']))
            forward = c * dx + s * dy
            left = -s * dx + c * dy
            error = {
                'dx_m': float(dx),
                'dy_m': float(dy),
                'dist_m': dist,
                'forward_m': float(forward),
                'left_m': float(left),
                'bearing_rad': bearing,
                'heading_err_rad': heading_err,
                'inside_tolerance': dist <= self.goal_tolerance_m,
            }

        start_offset = None
        if capture_pose and path_pts:
            sx = path_pts[0]['x'] - capture_pose['x']
            sy = path_pts[0]['y'] - capture_pose['y']
            start_offset = {
                'dx_m': float(sx),
                'dy_m': float(sy),
                'dist_m': float((sx * sx + sy * sy) ** 0.5),
            }

        return {
            'frame_id': path_frame,
            'robot': robot,
            'capture_pose': capture_pose,
            'path': path_pts,
            'goal': goal,
            'active_waypoint': active_wp,
            'waypoint_index': wp_idx,
            'waypoint_count': int(fs.waypoint_count) if fs else len(path_pts),
            'trail': trail,
            'goal_tolerance_m': self.goal_tolerance_m,
            'error': error,
            'start_offset': start_offset,
            'state': (fs.state if fs else '') or 'idle',
            'projection': self.last_projection_meta,
        }

    def _sync_cb(self, rgb: Image, depth: Image):
        with self.lock:
            self.latest_rgb = rgb
            self.latest_depth = depth
            self.camera_ready = True
        # Publish a downsized live JPEG for the UI (~5 Hz capped by timer below would be better)
        # Keep light: only encode if someone is listening OR periodically via status.
        try:
            if self.pub_live_jpeg.get_num_connections() > 0:
                bgr = self._ros_to_bgr(rgb)
                self._publish_jpeg(self.pub_live_jpeg, bgr, rgb.header.stamp)
        except Exception as exc:
            rospy.logwarn_throttle(5.0, 'live jpeg encode failed: %s', exc)

    def _ros_to_bgr(self, msg: Image) -> np.ndarray:
        if msg.encoding in ('bgra8', 'rgba8'):
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding=msg.encoding)
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR if msg.encoding == 'bgra8'
                                else cv2.COLOR_RGBA2BGR)
        if msg.encoding in ('bgr8', 'rgb8'):
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding=msg.encoding)
            return img if msg.encoding == 'bgr8' else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        # Fallback
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        return img

    def _ros_to_depth_m(self, msg: Image) -> np.ndarray:
        if msg.encoding == '32FC1':
            return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width).copy()
        if msg.encoding == '16UC1':
            raw = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
            return raw.astype(np.float32) * 0.001
        raise ValueError(f'unsupported depth encoding {msg.encoding}')

    def _publish_jpeg(self, pub, bgr: np.ndarray, stamp: rospy.Time):
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        msg = CompressedImage()
        msg.header.stamp = stamp
        msg.header.frame_id = 'capture'
        msg.format = 'jpeg'
        msg.data = buf.tobytes()
        pub.publish(msg)

    def _depth_validity_overlay(self, bgr: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        """Tint valid depth green and invalid magenta on top of RGB (same thresholds as projection)."""
        if bgr.shape[:2] != depth_m.shape[:2]:
            raise ValueError('rgb/depth size mismatch for overlay')
        valid = (
            np.isfinite(depth_m)
            & (depth_m >= self.min_depth_m)
            & (depth_m <= self.max_depth_m)
        )
        out = bgr.copy()
        # Dim base image slightly, then colorize masks.
        out = (out.astype(np.float32) * 0.45).astype(np.uint8)
        green = np.zeros_like(out)
        green[:, :, 1] = 220
        magenta = np.zeros_like(out)
        magenta[:, :, 0] = 200
        magenta[:, :, 2] = 200
        out[valid] = cv2.addWeighted(out, 0.35, green, 0.65, 0)[valid]
        out[~valid] = cv2.addWeighted(out, 0.45, magenta, 0.55, 0)[~valid]
        # Legend bar
        cv2.rectangle(out, (8, 8), (210, 48), (20, 20, 20), -1)
        cv2.putText(
            out, 'green=valid depth', (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1, cv2.LINE_AA,
        )
        cv2.putText(
            out, 'magenta=invalid', (14, 44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 160, 255), 1, cv2.LINE_AA,
        )
        pct = 100.0 * float(valid.mean())
        cv2.putText(
            out, f'{pct:.0f}% valid  [{self.min_depth_m:.1f},{self.max_depth_m:.1f}]m',
            (8, out.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA,
        )
        return out

    def _encode_jpeg(self, bgr: np.ndarray) -> Optional[bytes]:
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buf.tobytes() if ok else None

    def _render_floor_grid(
        self, cap: CaptureBundle, draw_path: bool = True, center_pose=None,
    ) -> np.ndarray:
        """Metric ground-plane grid (+ planned paths) projected onto an RGB frame."""
        with self.lock:
            capture_pose = dict(self.capture_pose) if self.capture_pose else None
            robot = dict(self.robot_pose) if self.robot_pose else None
            path_msg = self.last_path
        if center_pose is not None:
            capture_pose = center_pose

        if capture_pose:
            center_xy = (capture_pose['x'], capture_pose['y'])
        elif robot:
            center_xy = (robot['x'], robot['y'])
        else:
            # Fall back to camera XY in path frame (optical origin).
            t = np.asarray(cap.translation, dtype=np.float64).reshape(3)
            center_xy = (float(t[0]), float(t[1]))

        out = draw_floor_grid_on_image(
            cap.rgb_bgr,
            cap.rotation,
            cap.translation,
            cap.fx, cap.fy, cap.cx, cap.cy,
            floor_z_m=float(cap.floor_z_m),
            center_xy=center_xy,
            half_extent_m=self.floor_grid_half_extent_m,
            spacing_m=self.floor_grid_spacing_m,
            major_every_m=self.floor_grid_major_every_m,
            info_text=cap.floor_info,
        )

        # Optional: reproject the planned path onto the image for calibration checks.
        if draw_path and path_msg is not None and len(path_msg.poses) >= 2:
            pts = []
            for ps in path_msg.poses:
                uv = project_path_point_to_image(
                    float(ps.pose.position.x),
                    float(ps.pose.position.y),
                    float(getattr(cap, 'floor_z_m', 0.0)),
                    cap.rotation, cap.translation,
                    cap.fx, cap.fy, cap.cx, cap.cy,
                )
                if uv is None:
                    continue
                pts.append((int(round(uv[0])), int(round(uv[1]))))
            if len(pts) >= 2:
                cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, (240, 160, 40), 2, cv2.LINE_AA)
                for i, (u, v) in enumerate(pts):
                    cv2.circle(out, (u, v), 4, (40, 180, 255), -1, cv2.LINE_AA)
                    if i == 0 or i == len(pts) - 1:
                        cv2.putText(
                            out, 'S' if i == 0 else 'G', (u + 6, v - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
                        )
        self._draw_planner_overlay(out, cap)
        return out

    def _draw_planner_overlay(self, out: np.ndarray, cap: CaptureBundle) -> None:
        """Draw graph_navigation's /trajectory (magenta) and /carrot onto the floor."""
        pts, carrot, note = self._planner_path_in_path_frame()
        h, w = out.shape[:2]
        z = float(cap.floor_z_m)
        color = (255, 60, 230)  # BGR magenta
        label = 'planner: ' + (note or f'{len(pts)} pts')
        if pts:
            runs = draw_world_polyline(
                out, pts, z, cap.rotation, cap.translation,
                cap.fx, cap.fy, cap.cx, cap.cy, color, 3,
            )
            if runs == 0:
                label += ' (out of view)'
            uv_goal = project_path_point_to_image(
                pts[-1][0], pts[-1][1], z, cap.rotation, cap.translation,
                cap.fx, cap.fy, cap.cx, cap.cy,
            )
            if uv_goal and 0 <= uv_goal[0] < w and 0 <= uv_goal[1] < h:
                g = (int(round(uv_goal[0])), int(round(uv_goal[1])))
                cv2.drawMarker(out, g, color, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
        if carrot:
            uv = project_path_point_to_image(
                carrot[0], carrot[1], z, cap.rotation, cap.translation,
                cap.fx, cap.fy, cap.cx, cap.cy,
            )
            if uv and 0 <= uv[0] < w and 0 <= uv[1] < h:
                c = (int(round(uv[0])), int(round(uv[1])))
                cv2.circle(out, c, 7, (0, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(out, c, 7, (255, 255, 255), 1, cv2.LINE_AA)
        (tw, _th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(out, (8, h - 26), (16 + tw, h - 8), (20, 20, 20), -1)
        cv2.putText(out, label, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color if pts else (200, 200, 200), 1, cv2.LINE_AA)

    def _lookup_optical_to_path(self, optical_frame: str, stamp: rospy.Time):
        try:
            # Prefer exact stamp; fall back to latest within 0.2s
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.path_frame, optical_frame, stamp, rospy.Duration(0.2)
                )
            except Exception:
                tf = self.tf_buffer.lookup_transform(
                    self.path_frame, optical_frame, rospy.Time(0), rospy.Duration(0.5)
                )
            t = tf.transform.translation
            q = tf.transform.rotation
            R = quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
            T = np.array([t.x, t.y, t.z], dtype=np.float64)
            return R, T, True, ''
        except Exception as exc:
            return np.eye(3), np.zeros(3), False, str(exc)

    def _render_live_grid_jpeg(self) -> Optional[bytes]:
        with self.lock:
            rgb = self.latest_rgb
            depth = self.latest_depth
            info = self.latest_info
        if rgb is None or depth is None or info is None:
            return None
        bgr = self._ros_to_bgr(rgb)
        depth_m = self._ros_to_depth_m(depth)
        K = info.K
        fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
        optical = self.optical_frame_override or rgb.header.frame_id
        try:
            R, T, floor_z, info_text, pose, _note = self._camera_pose_for_frame(
                optical, rgb.header.stamp, depth_m, fx, fy, cx, cy, log=False,
            )
        except RuntimeError as exc:
            rospy.logwarn_throttle(5.0, 'live grid: %s', exc)
            return self._encode_jpeg(bgr)
        live = CaptureBundle(
            capture_id='live', stamp=rgb.header.stamp, optical_frame=optical,
            path_frame=self.path_frame, rgb_bgr=bgr, depth_m=depth_m,
            fx=fx, fy=fy, cx=cx, cy=cy, rotation=R, translation=T,
            transform_ok=True, floor_z_m=floor_z, floor_info='LIVE  ' + info_text,
        )
        center = pose if pose is not None else self._lookup_base_pose(rgb.header.stamp)
        # Projected path and planner path are both in path_frame, so they render
        # correctly against this live frame's pose too.
        out = self._render_floor_grid(live, draw_path=True, center_pose=center)
        return self._encode_jpeg(out)

    def _lookup_static_mount(self, optical_frame: str):
        """base_frame <- optical (URDF mount). Static, so odom TF fights cannot corrupt it."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, optical_frame, rospy.Time(0), rospy.Duration(0.5)
            )
            t = tf.transform.translation
            q = tf.transform.rotation
            R = quaternion_to_rotation_matrix(q.x, q.y, q.z, q.w)
            T = np.array([t.x, t.y, t.z], dtype=np.float64)
            return R, T, True, ''
        except Exception as exc:
            return np.eye(3), np.zeros(3), False, str(exc)

    def _camera_pose_for_frame(self, optical, stamp, depth_m, fx, fy, cx, cy, log=True):
        """Camera(optical)->path_frame pose for one RGB-D frame.

        Returns (R, T, floor_z, info_text, capture_pose, pose_note). Raises
        RuntimeError with a user-facing message on failure.
        """
        rgb_stamp = stamp
        pose_note = ''
        plane = None
        info_text = ''
        if self.camera_pose_source == 'tf':
            R, T, ok, err = self._lookup_optical_to_path(optical, rgb_stamp)
            if not ok:
                raise RuntimeError(f'capture-time TF {self.path_frame} <- {optical} unavailable: {err}')
            capture_pose = None
        else:
            R_bc, t_bc, ok, err = self._lookup_static_mount(optical)
            if not ok:
                raise RuntimeError(f'mount TF {self.base_frame} <- {optical} unavailable: {err}')
            capture_pose, pose_note = self._odom_pose_at(rgb_stamp)
            if capture_pose is None:
                raise RuntimeError(pose_note)
            if self.use_floor_plane_fit:
                up_hint = R_bc.T.dot(np.array([0.0, 0.0, 1.0]))
                plane = fit_floor_plane_optical(
                    depth_m, fx, fy, cx, cy,
                    up_hint_optical=up_hint,
                    min_depth_m=self.min_depth_m,
                    max_depth_m=min(self.max_depth_m, 6.0),
                    max_tilt_deg=self.floor_fit_max_tilt_deg,
                )
            R, T = camera_to_planar_path(
                capture_pose['x'], capture_pose['y'], capture_pose['yaw'], R_bc, t_bc, plane,
            )
            if plane is not None:
                n_base = R_bc.dot(plane.normal)
                tilt_err = math.degrees(math.acos(max(-1.0, min(1.0, float(n_base[2])))))
                info_text = (
                    f'floor fit: cam {plane.height_m:.2f} m above floor, '
                    f'URDF tilt err {tilt_err:.1f} deg'
                )
                (rospy.loginfo if log else rospy.logdebug)(
                    'Floor plane fit: camera %.3f m above floor (URDF mount z=%.3f m above %s), '
                    'URDF tilt error %.1f deg, inliers %.0f%%',
                    plane.height_m, float(t_bc[2]), self.base_frame, tilt_err,
                    100.0 * plane.inlier_fraction,
                )
            else:
                info_text = 'floor fit FAILED: using URDF mount as-is'
                (rospy.logwarn if log else rospy.logdebug)(
                    'Floor plane fit failed (no dominant floor in lower image); '
                    'using URDF mount %s<-%s unchanged', self.base_frame, optical,
                )

        if plane is not None:
            floor_z = 0.0  # planar path frame is built with the floor at z=0
        else:
            floor_z = estimate_floor_z_m(
                depth_m, fx, fy, cx, cy, R, T,
                min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m,
            )
            if floor_z is None:
                floor_z = 0.0
        if pose_note and log:
            rospy.logwarn('Capture pose: %s', pose_note)
        return R, T, float(floor_z), info_text, capture_pose, pose_note

    def capture_frame(self) -> CaptureFrameResponse:
        with self.lock:
            rgb = self.latest_rgb
            depth = self.latest_depth
            info = self.latest_info
        if rgb is None or depth is None:
            return CaptureFrameResponse(
                success=False, message='no synchronized rgb/depth yet',
                capture_id='', image_width=0, image_height=0,
                capture_stamp=rospy.Time(0), optical_frame='', path_frame=self.path_frame,
            )
        if info is None:
            return CaptureFrameResponse(
                success=False, message='missing camera_info — cannot project safely',
                capture_id='', image_width=0, image_height=0,
                capture_stamp=rospy.Time(0), optical_frame='', path_frame=self.path_frame,
            )
        if rgb.width != depth.width or rgb.height != depth.height:
            return CaptureFrameResponse(
                success=False,
                message=f'rgb/depth size mismatch {rgb.width}x{rgb.height} vs {depth.width}x{depth.height}',
                capture_id='', image_width=0, image_height=0,
                capture_stamp=rospy.Time(0), optical_frame='', path_frame=self.path_frame,
            )

        optical = self.optical_frame_override or rgb.header.frame_id
        try:
            bgr = self._ros_to_bgr(rgb)
            depth_m = self._ros_to_depth_m(depth)
        except Exception as exc:
            return CaptureFrameResponse(
                success=False, message=f'image convert failed: {exc}',
                capture_id='', image_width=0, image_height=0,
                capture_stamp=rgb.header.stamp, optical_frame=optical, path_frame=self.path_frame,
            )

        K = info.K
        fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])

        def _fail(message):
            return CaptureFrameResponse(
                success=False, message=message,
                capture_id='', image_width=0, image_height=0,
                capture_stamp=rgb.header.stamp, optical_frame=optical, path_frame=self.path_frame,
            )

        try:
            R, T, floor_z, info_text, capture_pose, pose_note = self._camera_pose_for_frame(
                optical, rgb.header.stamp, depth_m, fx, fy, cx, cy,
            )
        except RuntimeError as exc:
            return _fail(str(exc))
        bundle = CaptureBundle(
            capture_id=str(uuid.uuid4())[:8],
            stamp=rgb.header.stamp,
            optical_frame=optical,
            path_frame=self.path_frame,
            rgb_bgr=bgr,
            depth_m=depth_m,
            fx=fx, fy=fy, cx=cx, cy=cy,
            rotation=R, translation=T,
            transform_ok=True,
            floor_z_m=float(floor_z),
            floor_info=info_text,
        )
        if capture_pose is None:
            capture_pose = self._lookup_base_pose(rgb.header.stamp)
        with self.lock:
            self.capture = bundle
            self.capture_pose = capture_pose
            self.moved_since_capture = False
            # Old projection belongs to the previous frame; never execute it.
            self.last_path = None
            self.last_projection_meta = {}
            self.odom_trail.clear()
            if capture_pose:
                self.odom_trail.append(capture_pose)
        self._publish_jpeg(self.pub_capture_jpeg, bgr, rgb.header.stamp)
        rospy.loginfo(
            'Captured %s %dx%d stamp=%.3f frame=%s',
            bundle.capture_id, bgr.shape[1], bgr.shape[0],
            bundle.stamp.to_sec(), optical,
        )
        msg_parts = [f'captured {bundle.capture_id}']
        if info_text:
            msg_parts.append(info_text)
        if pose_note:
            msg_parts.append(f'WARNING: {pose_note}')
        return CaptureFrameResponse(
            success=True,
            message='; '.join(msg_parts),
            capture_id=bundle.capture_id,
            image_width=bgr.shape[1],
            image_height=bgr.shape[0],
            capture_stamp=bundle.stamp,
            optical_frame=optical,
            path_frame=self.path_frame,
        )

    def _capture_srv(self, _req):
        return self.capture_frame()

    def project_pixels(self, pixel_path: PixelPath, publish_result: bool = True) -> ProjectPixelPathResponse:
        with self.lock:
            cap = self.capture
        if cap is None:
            return ProjectPixelPathResponse(
                success=False, message='no capture — call capture first',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )
        if pixel_path.capture_id and pixel_path.capture_id != cap.capture_id:
            return ProjectPixelPathResponse(
                success=False,
                message=f'capture_id mismatch: request={pixel_path.capture_id} current={cap.capture_id}',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )
        if pixel_path.image_width and pixel_path.image_width != cap.rgb_bgr.shape[1]:
            return ProjectPixelPathResponse(
                success=False,
                message=f'image_width mismatch {pixel_path.image_width} != {cap.rgb_bgr.shape[1]}',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )
        if pixel_path.image_height and pixel_path.image_height != cap.rgb_bgr.shape[0]:
            return ProjectPixelPathResponse(
                success=False,
                message=f'image_height mismatch {pixel_path.image_height} != {cap.rgb_bgr.shape[0]}',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )
        if not cap.transform_ok:
            return ProjectPixelPathResponse(
                success=False, message=f'missing capture TF: {cap.transform_error}',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )
        if cap.fx == 0 or cap.fy == 0:
            return ProjectPixelPathResponse(
                success=False, message='invalid camera intrinsics (fx/fy=0)',
                path=Path(), point_statuses=[], accepted_count=0, rejected_count=0,
            )

        result = project_pixel_path(
            us=list(pixel_path.u),
            vs=list(pixel_path.v),
            depth=cap.depth_m,
            fx=cap.fx, fy=cap.fy, cx=cap.cx, cy=cap.cy,
            rotation_cam_to_path=cap.rotation,
            translation_cam_to_path=cap.translation,
            min_depth_m=self.min_depth_m,
            max_depth_m=self.max_depth_m,
            floor_z_center_m=float(cap.floor_z_m),
            floor_z_tolerance_m=self.floor_z_tolerance_m,
            max_gap_m=self.max_gap_m,
            depth_window=self.depth_window_px,
            require_all_valid=self.require_all_valid,
        )

        path = Path()
        path.header.stamp = cap.stamp
        path.header.frame_id = cap.path_frame
        statuses = [p.status for p in result.points]

        if result.success and result.accepted_xyz:
            xy = [(p[0], p[1]) for p in result.accepted_xyz]
            resampled = resample_polyline(xy, self.resample_spacing_m)
            z_ref = result.accepted_xyz[0][2]
            for x, y in resampled:
                ps = PoseStamped()
                ps.header = path.header
                ps.pose.position.x = x
                ps.pose.position.y = y
                ps.pose.position.z = z_ref
                ps.pose.orientation.w = 1.0
                path.poses.append(ps)

        if publish_result:
            self.pub_path.publish(path)
            self._publish_projection_markers(path, result, cap)
            self.last_path = path
            self.last_projection_meta = {
                'message': result.message,
                'statuses': statuses,
                'accepted': result.accepted_count,
                'rejected': result.rejected_count,
                'capture_id': cap.capture_id,
                'length_m': path_length_m([(p.pose.position.x, p.pose.position.y) for p in path.poses]),
            }

        return ProjectPixelPathResponse(
            success=result.success,
            message=result.message,
            path=path,
            point_statuses=statuses,
            accepted_count=result.accepted_count,
            rejected_count=result.rejected_count,
        )

    def _project_srv(self, req):
        return self.project_pixels(req.pixel_path, publish_result=req.publish_result)

    def _publish_projection_markers(self, path: Path, result, cap: CaptureBundle):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        if path.poses:
            line = Marker()
            line.header = path.header
            line.ns = 'projected_path'
            line.id = 1
            line.type = Marker.LINE_STRIP
            line.action = Marker.ADD
            line.scale.x = 0.05
            line.color.r = 0.2
            line.color.g = 0.6
            line.color.b = 1.0
            line.color.a = 1.0
            line.pose.orientation.w = 1.0
            from geometry_msgs.msg import Point
            for ps in path.poses:
                line.points.append(Point(
                    x=ps.pose.position.x, y=ps.pose.position.y, z=ps.pose.position.z + 0.05
                ))
            ma.markers.append(line)
        self.pub_markers.publish(ma)

    def _tf_check_tick(self, _evt):
        optical = self.optical_frame_override
        with self.lock:
            if self.latest_rgb is not None:
                optical = optical or self.latest_rgb.header.frame_id
        if not optical:
            self.tf_ready = False
            return
        target = self.path_frame if self.camera_pose_source == 'tf' else self.base_frame
        try:
            self.tf_buffer.lookup_transform(
                target, optical, rospy.Time(0), rospy.Duration(0.1)
            )
            self.tf_ready = True
        except Exception:
            self.tf_ready = False
        self._check_odom_tf_conflict()

    def _check_odom_tf_conflict(self):
        """Warn when odom->base TF is broadcast by a node other than the odometry source.

        e.g. ZED positional tracking publishing odom->base_link alongside the
        Jackal EKF: TF then jumps between two unrelated odom frames.
        """
        try:
            frames = yaml.safe_load(self.tf_buffer.all_frames_as_yaml()) or {}
        except Exception:
            return
        entry = frames.get(self.base_frame) or {}
        with self.lock:
            odom_pub = self.odom_publisher
        broadcaster = entry.get('broadcaster', '')
        if (
            entry.get('parent') == self.path_frame
            and odom_pub and broadcaster and broadcaster != odom_pub
        ):
            self.tf_conflict_msg = (
                f'TF {self.path_frame}->{self.base_frame} is broadcast by {broadcaster}, '
                f'but {self.odom_topic} comes from {odom_pub}. Disable odom TF on '
                f'{broadcaster} (ZED: pos_tracking/publish_tf:=false publish_map_tf:=false).'
            )
            if time.time() - self.tf_conflict_time > 30.0:
                rospy.logwarn(self.tf_conflict_msg)
            self.tf_conflict_time = time.time()

    def _warnings(self):
        out = []
        if self.tf_conflict_msg and time.time() - self.tf_conflict_time < 15.0:
            out.append(self.tf_conflict_msg)
        return out

    def _status_tick(self, _evt):
        msg = ExecutionStatus()
        fs = self.follower_status
        msg.state = fs.state or 'idle'
        msg.armed = fs.armed
        msg.allow_cmd_vel = fs.allow_cmd_vel
        msg.deadman_required = fs.deadman_required
        msg.deadman_held = fs.deadman_held
        msg.deadman_hint = fs.deadman_hint or ''
        msg.camera_ready = self.camera_ready
        msg.odom_ready = fs.odom_ready
        msg.tf_ready = self.tf_ready
        with self.lock:
            msg.capture_ready = self.capture is not None
            msg.capture_id = self.capture.capture_id if self.capture else ''
        msg.message = fs.message or ''
        msg.path_length_m = fs.path_length_m
        msg.waypoint_index = fs.waypoint_index
        msg.waypoint_count = fs.waypoint_count
        msg.dist_to_waypoint_m = fs.dist_to_waypoint_m
        msg.ui_heartbeat_age_s = fs.ui_heartbeat_age_s
        self.pub_status.publish(msg)

    # ---------------- Web UI ----------------
    def _start_web(self):
        web_dir = os.path.join(PKG_ROOT, 'web')
        app = Flask(__name__, static_folder=web_dir, static_url_path='')
        node = self

        @app.route('/')
        def index():
            return send_from_directory(web_dir, 'index.html')

        @app.route('/api/status')
        def api_status():
            node.pub_heartbeat.publish(Bool(data=True))
            fs = node.follower_status
            with node.lock:
                cap = node.capture
                live = node.latest_rgb is not None
            return jsonify({
                'camera_ready': node.camera_ready,
                'odom_ready': bool(fs.odom_ready),
                'tf_ready': node.tf_ready,
                'capture_ready': cap is not None,
                'capture_id': cap.capture_id if cap else '',
                'image_width': int(cap.rgb_bgr.shape[1]) if cap is not None else 0,
                'image_height': int(cap.rgb_bgr.shape[0]) if cap is not None else 0,
                'live': live,
                'armed': bool(fs.armed),
                'allow_cmd_vel': bool(fs.allow_cmd_vel),
                'deadman_required': bool(getattr(fs, 'deadman_required', True)),
                'deadman_held': bool(getattr(fs, 'deadman_held', False)),
                'deadman_hint': getattr(fs, 'deadman_hint', '') or 'Spektrum D-switch in AUTONOMOUS',
                'state': fs.state or 'idle',
                'message': fs.message or '',
                'waypoint_index': int(fs.waypoint_index),
                'waypoint_count': int(fs.waypoint_count),
                'path_length_m': float(fs.path_length_m),
                'projection': node.last_projection_meta,
                'warnings': node._warnings(),
                'planner': node._planner_status(),
                'prototype_label': 'UNOBSTRUCTED-FLOOR PROTOTYPE — no obstacle avoidance',
            })

        @app.route('/api/live.jpg')
        def api_live():
            with node.lock:
                rgb = node.latest_rgb
            if rgb is None:
                return Response(status=503)
            bgr = node._ros_to_bgr(rgb)
            ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), node.jpeg_quality])
            if not ok:
                return Response(status=500)
            return Response(buf.tobytes(), mimetype='image/jpeg')

        @app.route('/api/live_grid.jpg')
        def api_live_grid():
            """Live RGB with metric floor grid + planner trajectory (pose from this frame)."""
            try:
                data = node._render_live_grid_jpeg()
            except Exception as exc:
                rospy.logwarn_throttle(5.0, 'live grid overlay failed: %s', exc)
                data = None
            if data is None:
                return Response(status=503)
            return Response(data, mimetype='image/jpeg')

        @app.route('/api/capture.jpg')
        def api_capture_jpg():
            with node.lock:
                cap = node.capture
            if cap is None:
                return Response(status=404)
            ok, buf = cv2.imencode(
                '.jpg', cap.rgb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), node.jpeg_quality]
            )
            if not ok:
                return Response(status=500)
            return Response(buf.tobytes(), mimetype='image/jpeg')

        @app.route('/api/floor_grid.jpg')
        def api_floor_grid_jpg():
            """Frozen capture with metric floor grid projected via intrinsics + capture TF."""
            try:
                with node.lock:
                    cap = node.capture
                if cap is None:
                    return Response(status=404)
                overlay = node._render_floor_grid(cap, draw_path=True)
                data = node._encode_jpeg(overlay)
                if data is None:
                    return Response(status=500)
                return Response(data, mimetype='image/jpeg')
            except Exception as exc:
                rospy.logwarn('floor_grid overlay failed: %s', exc)
                return Response(status=500)

        @app.route('/api/depth_valid.jpg')
        def api_depth_valid_jpg():
            """Valid-depth overlay. Prefer frozen capture; fall back to live pair."""
            source = request.args.get('source', 'auto')  # auto|capture|live
            try:
                with node.lock:
                    cap = node.capture
                    rgb_msg = node.latest_rgb
                    depth_msg = node.latest_depth
                if source in ('auto', 'capture') and cap is not None:
                    overlay = node._depth_validity_overlay(cap.rgb_bgr, cap.depth_m)
                elif source in ('auto', 'live') and rgb_msg is not None and depth_msg is not None:
                    bgr = node._ros_to_bgr(rgb_msg)
                    depth_m = node._ros_to_depth_m(depth_msg)
                    overlay = node._depth_validity_overlay(bgr, depth_m)
                else:
                    return Response(status=404)
                data = node._encode_jpeg(overlay)
                if data is None:
                    return Response(status=500)
                return Response(data, mimetype='image/jpeg')
            except Exception as exc:
                rospy.logwarn('depth_valid overlay failed: %s', exc)
                return Response(status=500)

        @app.route('/api/capture', methods=['POST'])
        def api_capture():
            resp = node.capture_frame()
            floor_z = 0.0
            with node.lock:
                if node.capture is not None:
                    floor_z = float(node.capture.floor_z_m)
            return jsonify({
                'success': resp.success,
                'message': resp.message,
                'capture_id': resp.capture_id,
                'image_width': resp.image_width,
                'image_height': resp.image_height,
                'optical_frame': resp.optical_frame,
                'path_frame': resp.path_frame,
                'capture_stamp': resp.capture_stamp.to_sec() if resp.success else 0.0,
                'floor_z_m': floor_z,
            })

        @app.route('/api/project', methods=['POST'])
        def api_project():
            data = request.get_json(force=True, silent=True) or {}
            # Support display-space clicks with letterbox correction.
            display = data.get('display')
            pixels = data.get('pixels')  # [{u,v}, ...] in image space
            us, vs = [], []
            with node.lock:
                cap = node.capture
            if cap is None:
                return jsonify({'success': False, 'message': 'no capture'}), 400

            if pixels:
                for p in pixels:
                    us.append(int(p['u']))
                    vs.append(int(p['v']))
            elif display:
                dw = float(display.get('width', 0))
                dh = float(display.get('height', 0))
                for p in display.get('points', []):
                    mapped = display_to_image_pixel(
                        float(p['x']), float(p['y']), dw, dh,
                        cap.rgb_bgr.shape[1], cap.rgb_bgr.shape[0], letterbox=True,
                    )
                    if mapped is None:
                        return jsonify({
                            'success': False,
                            'message': 'click landed in letterbox margin or out of bounds',
                        }), 400
                    us.append(mapped[0])
                    vs.append(mapped[1])
            else:
                return jsonify({'success': False, 'message': 'provide pixels or display points'}), 400

            pp = PixelPath()
            pp.capture_id = data.get('capture_id', cap.capture_id)
            pp.image_width = cap.rgb_bgr.shape[1]
            pp.image_height = cap.rgb_bgr.shape[0]
            pp.u = us
            pp.v = vs
            pp.capture_stamp = cap.stamp
            resp = node.project_pixels(pp, publish_result=True)
            path_pts = [
                {'x': p.pose.position.x, 'y': p.pose.position.y, 'z': p.pose.position.z}
                for p in resp.path.poses
            ]
            return jsonify({
                'success': resp.success,
                'message': resp.message,
                'accepted_count': resp.accepted_count,
                'rejected_count': resp.rejected_count,
                'point_statuses': list(resp.point_statuses),
                'image_pixels': [{'u': u, 'v': v} for u, v in zip(us, vs)],
                'path': path_pts,
                'path_frame': node.path_frame,
                'length_m': path_length_m([(p['x'], p['y']) for p in path_pts]),
            })

        @app.route('/api/arm', methods=['POST'])
        def api_arm():
            data = request.get_json(force=True, silent=True) or {}
            armed = bool(data.get('armed', False))
            try:
                rospy.wait_for_service('/image_path_nav/set_armed', timeout=2.0)
                proxy = rospy.ServiceProxy('/image_path_nav/set_armed', SetArmed)
                resp = proxy(armed)
                return jsonify({
                    'success': resp.success,
                    'message': resp.message,
                    'armed': resp.armed,
                    'allow_cmd_vel': resp.allow_cmd_vel,
                })
            except Exception as exc:
                return jsonify({'success': False, 'message': str(exc)}), 500

        @app.route('/api/execute', methods=['POST'])
        def api_execute():
            """Start following the last projected path under UI heartbeat supervision."""
            node.pub_heartbeat.publish(Bool(data=True))
            if node.last_path is None or len(node.last_path.poses) == 0:
                return jsonify({'success': False, 'message': 'no projected path'}), 400
            reanchor_note = node._reanchor_for_execute()
            if reanchor_note:
                rospy.logwarn('Execute: %s', reanchor_note)
            # Ask the follower directly (status topic can lag the arm service).
            try:
                rospy.wait_for_service('/image_path_nav/follow_path', timeout=2.0)
                follow = rospy.ServiceProxy('/image_path_nav/follow_path', FollowPath)
                resp = follow(node.last_path, True)
                if not resp.success:
                    return jsonify({
                        'success': False,
                        'message': resp.message,
                        'state': resp.state,
                    }), 400
                # Fresh trail for this run so the top-down view shows executed motion.
                with node.lock:
                    node.odom_trail.clear()
                    if node.robot_pose:
                        node.odom_trail.append(dict(node.robot_pose))
                # Also mark UI-supervised so heartbeat loss stops motion.
                node.pub_ui_execute.publish(node.last_path)
                mode = 'LIVE' if node.follower_status.allow_cmd_vel else 'DRY-RUN'
                return jsonify({
                    'success': True,
                    'message': f'{resp.message} (UI-supervised, {mode})'
                               + (f' — {reanchor_note}' if reanchor_note else ''),
                    'state': resp.state,
                    'waypoint_count': resp.waypoint_count,
                    'path_length_m': resp.path_length_m,
                    'allow_cmd_vel': bool(node.follower_status.allow_cmd_vel),
                })
            except Exception as exc:
                return jsonify({'success': False, 'message': str(exc)}), 500

        @app.route('/api/stop', methods=['POST'])
        def api_stop():
            node.pub_cancel.publish(Empty())
            try:
                rospy.wait_for_service('/image_path_nav/set_armed', timeout=2.0)
                proxy = rospy.ServiceProxy('/image_path_nav/set_armed', SetArmed)
                resp = proxy(False)
                return jsonify({
                    'success': True,
                    'message': resp.message or 'stop requested; disarmed',
                    'armed': resp.armed,
                })
            except Exception as exc:
                return jsonify({
                    'success': True,
                    'message': f'cancel published; disarm service error: {exc}',
                })

        @app.route('/api/heartbeat', methods=['POST'])
        def api_heartbeat():
            node.pub_heartbeat.publish(Bool(data=True))
            return jsonify({'ok': True})

        @app.route('/api/odom_view')
        def api_odom_view():
            """Top-down odom snapshot for goal/path debugging."""
            return jsonify(node._odom_view_payload())

        @app.route('/api/odom_trail/clear', methods=['POST'])
        def api_odom_trail_clear():
            with node.lock:
                node.odom_trail.clear()
                if node.robot_pose:
                    node.odom_trail.append(dict(node.robot_pose))
            return jsonify({'ok': True})

        t = threading.Thread(
            target=lambda: app.run(
                host=node.web_host, port=node.web_port,
                threaded=True, use_reloader=False,
            ),
            daemon=True,
        )
        t.start()


def main():
    rospy.init_node('image_path_nav')
    ImagePathNavNode()
    rospy.spin()


if __name__ == '__main__':
    main()
