# agricultural_robot

Autonomous visual inspection of ArUco markers with a **UR5e** arm and a **ZED 2i** stereo camera, in simulation
(**ROS 2 Humble** + **Gazebo Fortress**).

The robot scans its surroundings, builds an obstacle map from the depth point cloud, finds the markers, and then
visits each one in turn: it moves the camera to a fixed distance (0.30 m) in front of the marker, looking along its
normal, checks the pose, and takes a photo. Every motion is checked against the arm's joint limits, singularities and
collisions before it is executed, and again while it runs.

The end-effector is driven by a **second-order Closed-Loop Inverse Kinematics (CLIK)** controller written in C++.

> **Status.** Everything here has been developed and validated in simulation only. Running on the real robot
> would need changes (see [Moving to the real robot](#moving-to-the-real-robot)).

---

## Contents

1. [Requirements](#requirements)
2. [Build](#build)
3. [Run](#run)
4. [Outputs](#outputs)
5. [Repository layout](#repository-layout)
6. [How it works](#how-it-works)
7. [Configuration](#configuration)
8. [Tests](#tests)
9. [Moving to the real robot](#moving-to-the-real-robot)
10. [License and third-party material](#license-and-third-party-material)

---

## Requirements

- Ubuntu 22.04, **ROS 2 Humble**, **Gazebo Fortress** (via `ros_gz`)
- Python 3 with NumPy, SciPy, OpenCV (`cv_bridge`); Eigen and KDL for the C++ node
- ROS packages: `ros2_control`, `ros2_controllers`, `gz_ros2_control` / `ign_ros2_control`, `ros_gz_sim`,
  `ros_gz_bridge`, `xacro`, `robot_state_publisher`, `rviz2`, `message_filters`
- `aruco_ros` (packages `aruco`, `aruco_msgs`, `aruco_ros`, MIT, PAL Robotics): included in this repository as the
  `aruco_ros/` folder and built together with the main package. The inspection uses its `aruco_msgs/MarkerArray`
  message; the detector itself is `agricultural_robot/scripts/aruco_detector.py`.

The easiest way to get all of them is the provided [`Dockerfile`](Dockerfile) (base image `osrf/ros:humble-desktop`):

```bash
docker build --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t agricultural_robot .
```

Example of how to run it with a GUI (adapt the mounted folder to your setup; the mounted folder must be the `src`
folder of the workspace, i.e. it contains `agricultural_robot/` and `aruco_ros/`):

```bash
xhost +local:
docker run -it --rm --net=host -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v ~/tesi_ws:/home/user/ros2_ws/src \
  agricultural_robot
```

## Build

The repository is a small ROS 2 workspace `src` folder with two packages side by side:

```
Tesi_Project/
├── agricultural_robot/    the main package (CLIK node, inspection, simulation)
├── aruco_ros/             aruco, aruco_msgs, aruco_ros (third party)
├── Dockerfile, README.md, LICENSE
```

Clone it into the `src` folder of a workspace and build everything:

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Maiello22/Tesi_Project.git
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -y     # optional, if rosdep is set up
colcon build --symlink-install
source install/setup.bash
```

`colcon` finds the packages by the name in their `package.xml` files, whatever the folders are called, and builds
`aruco_msgs` before `agricultural_robot`, which depends on it. To rebuild only the main package after the first full
build, use `colcon build --packages-select agricultural_robot --symlink-install`.
Do not keep two copies of the same package under `src`: `colcon` stops with a duplicate-package error (this also
applies to a system-wide `ros-humble-aruco-ros` if you also keep a copy in `src`: the workspace one takes precedence
once sourced).

What gets built: the C++ node `clik_node` (from `agricultural_robot/src/clik_node.cpp` and
`agricultural_robot/include/agricultural_robot/clik_core.hpp`) and the `aruco_ros` packages. The Python nodes in
`agricultural_robot/scripts/` are installed as executables and need no compilation.

## Run

Start three things, in this order, each in its own terminal (all with the workspace sourced).

**1. Simulation** (Gazebo world with the robot, the camera bridge, the ArUco detector and the obstacle map):

```bash
ros2 launch agricultural_robot ur_sim_control.launch.py
# on a weak machine, or over SSH, without GUIs:
ros2 launch agricultural_robot ur_sim_control.launch.py gazebo_gui:=false launch_rviz:=false
```

**2. CLIK controller:**

```bash
ros2 launch agricultural_robot clik.launch.py
```

**3. Inspection:**

```bash
ros2 launch agricultural_robot inspection.launch.py
```

The robot goes to its scan poses, maps the markers, visits them one by one and returns to its initial pose.
Progress is printed by `inspection_node` (`[stato] SCAN_MOVE`, `STAGE_MOVE`, ... and a final `RAPPORTO` line); the
current state is also published on `/inspection/state`. The log messages are in Italian.

Useful `ur_sim_control.launch.py` arguments: `gazebo_gui`, `launch_rviz`, `world_file` (default
`worlds/multi_marker.sdf`), `description_file` (default `ur5e_zed2.urdf.xacro`).

> Simulation speed depends heavily on the machine. The camera and depth sensors are rendered by Gazebo, so on a
> laptop with an integrated GPU close RViz and the Gazebo GUI, and consider lowering the depth `update_rate` in
> `urdf/ur5e_zed2.urdf.xacro`.

## Outputs

Each inspection run creates a time-stamped folder under `photo_dir` (default
`~/ros2_ws/src/inspection_results/<date_time>/`, set in `config/inspection.yaml`):

| File | Content |
|---|---|
| `marker_<id>.png` | The photo of each marker |
| `rapporto.csv` | One row per marker: outcome, estimated pose and normal, final errors and, in simulation, errors against the Gazebo ground truth (`gt_*` columns) |
| `diagnosi_normale.csv` | Per-measurement diagnostics of the marker normal estimate |

The `inspection_results/` folder is git-ignored.

## Repository layout

```
.
├── Dockerfile, LICENSE, README.md
├── aruco_ros/                           Third-party ArUco packages (aruco, aruco_msgs, aruco_ros)
└── agricultural_robot/                  Main ROS 2 package
    ├── package.xml, CMakeLists.txt
    ├── src/clik_node.cpp                ROS 2 node of the CLIK controller
    ├── include/agricultural_robot/
    │   └── clik_core.hpp                CLIK core (no ROS dependency): quintic+SLERP reference, control law
    ├── scripts/                         Python nodes and libraries (installed as executables)
    │   ├── inspection_node.py           State machine of the whole inspection
    │   ├── ur5e_select.py               IK solutions, branch / manipulability / reach checks, path planning
    │   ├── ur5e_collision.py            Collision model: arm capsules, ZED convex hull, ground, obstacles
    │   ├── ur5e_zed_points.npy          Precomputed ZED hull points used by the collision model
    │   ├── aruco_detector.py            ArUco detection, mono (PnP) and stereo pose estimation
    │   ├── stereo_pose.py               Stereo pose refinement (triangulation + least squares)
    │   ├── obstacle_map_node.py         Point cloud -> persistent voxel obstacle map
    │   ├── plot_w.py                    Offline plot of the manipulability from a rosbag
    │   ├── marker_tracker.py, marker_mover.py   Experimental: continuous tracking of a moving marker
    │   ├── aruco_tf_broadcaster.py      TF per marker from aruco_ros/marker_publisher (not used by the launch files)
    │   ├── prova_arresto.py             Measures the stopping distance of the CLIK + controller chain in simulation
    │   ├── verifica_copertura.py        Compares the obstacle map with the known obstacles of the world
    │   ├── simharness.py                Kinematic test bench without ROS/Gazebo (written for an older inspection node)
    │   └── inspection_node_copy.py      Older copy of the inspection node, kept for reference
    ├── launch/
    │   ├── ur_sim_control.launch.py     Gazebo, robot, controllers, bridge, detector, obstacle map
    │   ├── clik.launch.py               CLIK node
    │   ├── inspection.launch.py         Inspection node
    │   └── tracking.launch.py           Experimental tracking
    ├── config/                          YAML parameters (one file per node) + ur5e/ kinematics and limits
    │                                    (inspection_copy.yaml: older copy of inspection.yaml)
    ├── urdf/                            Xacro: UR5e + ZED 2i support and camera, ros2_control
    ├── meshes/                          UR5e visual (.dae) and collision (.stl) meshes, ZED 2i mesh
    ├── models/                          Gazebo models of the four ArUco signs (ids 201-204)
    ├── worlds/                          Gazebo worlds (multi_marker.sdf: markers + obstacles; default.sdf: one marker)
    ├── rviz/                            RViz configuration
    └── test/                            Offline tests (no ROS / Gazebo needed for the logic test)
```

Paths such as `config/`, `scripts/` or `worlds/` in the rest of this document are relative to `agricultural_robot/`.

## How it works

```
 Gazebo                                                                       
   ├─ /zed/left|right/image ──► aruco_detector ──► /aruco/markers ──────┐   
   └─ /zed/depth/points ─────► obstacle_map_node ─► /obstacles/points ──┤   
                                                                         ▼   
   /joint_states, TF ───────────────────────────────────────────► inspection_node
                                                                         │ /clik/target_pose
                                                                         ▼
                                                                    clik_node ──► joint controller ──► robot
```

**Perception**
- `aruco_detector` finds the markers (OpenCV, `DICT_ARUCO_ORIGINAL`). It first estimates each pose from the left image
  (PnP, `IPPE_SQUARE`). When the marker is also seen in the right image it triangulates the corners and refines the
  pose by minimising the reprojection error in both images; the stereo pose replaces the mono one only if it passes
  consistency checks (reprojection error, side lengths, depth sign). With a frontal view the mono normal is
  ambiguous by several degrees; the stereo normal is accurate to a fraction of a degree.
- `obstacle_map_node` turns the ZED point cloud into `base_link` voxels, removes points belonging to the robot
  itself, and keeps a persistent map that `inspection_node` uses as obstacles.

**Control**
- `clik_node` implements a second-order CLIK with a damped pseudo-inverse. Its point-to-point reference is a quintic
  profile with SLERP for the orientation, so velocity and acceleration are zero at both ends.

**Inspection (`inspection_node`)**
1. *Mapping*: the camera is moved through a set of scan poses around the base to find the markers and build the
   obstacle map.
2. *Classification*: a marker is kept if it was seen enough times and its photo pose is reachable.
3. *Visit*: markers are visited nearest first, approaching in stages (0.55 → 0.40 → 0.30 m). Stages that are not
   feasible are skipped.
4. *Verification*: oblique views refine the marker normal; the camera pose is checked and corrected if needed, then
   the photo is taken.
5. *Report*: CSV + photos, then return to the initial pose.

**Safety logic (applied to every motion)**
- For each target the node chooses an IK solution that stays on the current joint-space branch, keeps manipulability
  above a threshold, respects joint limits and is collision-free, preferring the closest solution.
- If the straight joint-space path is blocked it tries intermediate poses; as a last resort an RRT planner.
- The path is split into waypoints of at most 15° per joint (`sel_path_step_deg`), so the CLIK stays close to the
  verified path and on the chosen branch.
- While moving, the remaining path is re-checked whenever the obstacle map changes. A separate monitor compares
  commanded and measured joints, checks the real minimum distance to obstacles and stops the arm on a violation.

## Configuration

All parameters live in `config/`, one file per node, with comments next to each value:

| File | Node |
|---|---|
| `inspection.yaml` | `inspection_node` (scan poses, approach distances, tolerances, safety margins, planner budgets, ground-truth markers) |
| `clik.yaml` | `clik_node` (gains, damping, limits, durations) |
| `aruco_detector.yaml` | `aruco_detector` (topics, marker size 0.12 m, stereo checks) |
| `obstacle_map.yaml` | `obstacle_map_node` (range limits, voxel size, confirmation hits, publish rate) |
| `ur_controllers.yaml`, `initial_positions.yaml`, `ur5e/` | `ros2_control`, initial joint state, UR5e kinematics and limits |
| `tracking.yaml` | experimental tracking nodes |

The simulated world and the ground-truth marker poses used for the error columns in the report are defined in
`worlds/multi_marker.sdf` and `gt_markers` in `inspection.yaml`: keep them in sync if you move a marker.

## Tests

- `test/test_inspection_logic.py` runs the inspection logic offline (no Gazebo): a synthetic world with four markers,
  a pinhole camera model with noise, and a simulated arm.
  ```bash
  python3 agricultural_robot/test/test_inspection_logic.py
  ```
- `test/test_clik_core.cpp` is a standalone check of `clik_core.hpp` on a UR5e chain built from DH parameters. It is
  not registered in `CMakeLists.txt`: compile it by hand with Eigen and KDL available.

## Moving to the real robot

Not done yet. Things that change:
- set `use_sim_time: false` in the YAML files;
- the camera topics and frames come from the ZED SDK wrapper instead of the Gazebo bridge
  (the point cloud is on `/zed/zed_node/point_cloud/cloud_registered`, see `obstacle_map_node.py`);
- the timeouts and update rates in `inspection.yaml` were chosen for the simulation and should be tightened;
- the UR protective stop remains the first line of defence: the camera-based collision checks are a second layer.

## License and third-party material

The code is released under the Apache License 2.0 (see [`LICENSE`](LICENSE)). The repository also contains or derives from:
- the UR5e description (xacro, meshes, kinematics) from the Universal Robots ROS 2 description packages
  (BSD-3-Clause);
- `agricultural_robot/launch/ur_sim_control.launch.py`, derived from a Stogl Robotics launch file (BSD-3-Clause, copyright notice kept in
  the file header);
- the ZED 2i mesh (`agricultural_robot/meshes/zed2i.stl`), Stereolabs' model: check their terms before redistributing it;
- `aruco_ros/` (PAL Robotics, MIT license, see `aruco_ros/LICENSE`), included in source form.
