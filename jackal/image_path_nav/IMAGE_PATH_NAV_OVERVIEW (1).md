# Image Path Navigation: Design Overview

This ROS 1 Noetic prototype lets an operator select a destination or draw a route on a ZED-2i image, converts those pixels into physical waypoints, and commands the Jackal to follow them. It targets short routes on flat, unobstructed floors without a prebuilt map or LiDAR.

**Status:** The pipeline is implemented, but physical point-reaching accuracy is still being investigated. This overview describes the code reviewed at commit `9c6f346`; it does not establish validated driving performance.

## How it works

1. **Capture the scene.** A lightweight Flask browser interface freezes synchronized color and registered-depth images. The capture stores camera intrinsics and a camera-to-`odom` transform.
2. **Specify the route.** Clicks or a drawn line become ordered pixel coordinates tied to that capture.
3. **Project into physical space.** For each pixel, the projector reads depth and uses the pinhole camera model to recover a 3D camera-relative point. It transforms the point into `odom`, a local fixed coordinate frame, so the target remains fixed as the robot moves.
4. **Prepare waypoints.** The code rejects some invalid samples, applies a height-consistency check, and resamples accepted points at approximately 15 cm spacing. It publishes a standard `nav_msgs/Path`.
5. **Follow the route.** A pure-pursuit controller uses filtered odometry at 20 Hz to steer toward a point approximately 35 cm ahead along the remaining route. It turns in place for large heading errors and slows near the endpoint.
6. **Send motion commands.** Live commands use `/navigation/cmd_vel`, with the existing Spektrum autonomy gate and Jackal base-control pipeline expected to handle forwarding and motor control.

The default launch is dry-run. The loaded configuration sets nominal speed to 0.4 m/s and endpoint tolerance to 15 cm; the Python controller's fallback speed is lower.

## Design decisions

| Component | Implementation and rationale |
| --- | --- |
| Camera and base | Reuses the existing ZED ROS driver, filtered odometry, and Jackal base control. |
| Pixel-to-3D conversion | Custom Python geometry avoids installing/configuring JSK PointcloudScreenpoint and bundles the transform with the captured image. |
| Path following | Custom implementation of the established pure-pursuit algorithm avoids configuring Move Base Flex and controller plugins. |
| Interface | Flask plus static HTML/JavaScript works through SSH forwarding with little frontend infrastructure. |
| Planner integration | Projection and following are exposed through ROS services/topics, allowing a future trajectory planner to replace manual drawing. |

### Why custom components instead of existing libraries?

The README gives a practical reason: avoiding the installation and configuration of JSK PointcloudScreenpoint and Move Base Flex. The implementation prompt allowed small custom components when integrating a larger package would add substantial overhead. There is no documented benchmark or failed integration showing that these libraries could not meet the requirements.

**Projection:** The ZED driver already supplies registered depth and camera calibration. The remaining calculation is standard geometry: use a pixel and its depth to recover a camera-relative 3D point, then transform it into the robot's odometry frame. Cursor implemented those operations directly in Python and stored the needed data with each frozen capture. This keeps the prototype focused on its existing RGB/depth inputs and avoids adding JSK's point-cloud-based interface. Using JSK would still require correct calibration, image/cloud correspondence, and coordinate transforms; it would not remove those integration responsibilities.

**Motion:** The immediate task is to follow an externally supplied route. Cursor implemented pure pursuit, an established tracking algorithm, and wrapped it with path replacement, cancellation, execution gating, and ROS velocity publishing. Move Base Flex was the alternative framework considered, but would still require choosing and configuring a controller plugin and connecting the robot's inputs and outputs. The custom approach keeps that interface small and makes the tracking behavior directly inspectable. It does not replace the Jackal's existing motor control: it sends forward and turning velocity requests to that system.

**Tradeoff:** These were choices intended to reduce initial setup, not evidence that custom code is more accurate or reliable. Reusing an established implementation could reduce the amount of tracking behavior this project must validate. With the custom implementation, that testing and tuning remain our responsibility. Neither approach eliminates the need to verify camera mounting calibration and odometry. Existing libraries remain an option if testing reveals that maintaining the custom components costs more than integrating them.

## What needs testing

**First separate projection error from tracking error:**

- **Stationary projection:** Click measured floor markers and compare projected positions in the robot frame with tape measurements. Check repeated captures, camera mounting position/orientation, depth quality, and timestamp alignment.
- **Controller-only driving:** Bypass the camera with a known physical goal, initially 1 m ahead at low speed. Compare requested position, odometry-reported position, and the measured stopping position.
- **Turning and full paths:** After straight movement works, test left/right goals and curves, then reconnect image input.

## Code entry points

Paths below are relative to `jackal/image_path_nav/`:

- `scripts/image_path_nav_node.py`: camera capture, projection services, browser API.
- `src/image_path_nav/projection.py`: pixel geometry and waypoint preparation.
- `src/image_path_nav/follower.py`: pure-pursuit calculations.
- `scripts/path_follower_node.py`: ROS execution state and command publishing.
- `config/default.yaml`: topics, limits, and execution settings.

See `README.md` for installation, launch commands, and API usage.

