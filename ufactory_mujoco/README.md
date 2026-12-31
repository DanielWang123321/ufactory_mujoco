[English](README.md) | [中文](README_zh.md) · [README](../README.md)

# `ufactory_mujoco` Package

Core Python package for MuJoCo simulation, kinematics, dynamics, motion planning, scripted manipulation tasks, and safety-checked xArm hardware execution.

## Package Layout

| Path | Contents |
| :--- | :--- |
| [models/](models/README.md) | Atomic MJCF parts (`robots/`, `end_effectors/`, `cameras/`, `mounts/`, `accessories/`), runtime `MjSpec.attach` composition, and component limitations |
| [dynamics/](dynamics/README.md) | Runtime joint dynamics injection (`joint_dynamics.yaml`), `dynamics-*` verification CLIs, and hardware torque validation records |
| `tasks/` | Scripted `pick-place`, `box-pack`, and `dynamics` task runners (`_common.py`, shared with `examples/simulation/{pick_place,box_pack,dynamics}.py`) |
| `configs/` | Task presets (`default.yaml`), validation poses (`dynamics_validation_pose.yaml`), and arm joint dynamics (`joint_dynamics.yaml`) |
| Core modules | `SimRobot` (`sim_robot.py`), `XArmRobot` (`xarm_robot.py`), `RobotInterface` (`robot_interface.py`), `compose.py`, `calibration.py`, `kinematics.py`, `planning.py`, `trajectory.py`, `trajectory_check.py`, `grippers.py`, `gripper_protocol.py`, `joint_dynamics.py`, `safety.py`, `ft_sensor.py`, `ft_control.py`, `linear_motor.py`, `torque_monitor.py`, `collision_detection.py`, `collision_monitor.py`, `servo_lag.py` |

## Command-Line Interface

`ufactory-mujoco <command>` (equivalent to `python -m ufactory_mujoco <command>`) provides the unified CLI; run `COMMAND --help` for full options. `ufactory-mujoco dynamics` runs self-contained MuJoCo dynamics checks and single-trajectory `real-read-only` / `sdk-sim` / `real` validation, whereas the standalone `dynamics-*` suite (`dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, `dynamics-report-compare`) runs 20-pose static-torque, controller-sim self-collision, and port-30000 motor-current checks; see [dynamics/README.md](dynamics/README.md).

```bash
ufactory-mujoco pick-place --robot xarm6
ufactory-mujoco box-pack --robot lite6 --cycles 3
ufactory-mujoco dynamics --robot all --headless --report reports/dynamics.json
ufactory-mujoco export-model xarm6_with_ft_sensor_and_gripper --out-dir exported/xarm6_ft_g2
ufactory-mujoco export-calibration <ROBOT_IP>
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP>
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP> --calibration calibrations/xarm6_kinematics_<SN>.yaml
ufactory-mujoco ft-sensor status --robot xarm6 --ip <ROBOT_IP>
```

- **Tasks (`pick-place`, `box-pack`, `dynamics`)**: run the same code as `examples/simulation/` scripts `pick_place.py`, `dynamics.py`, and `box_pack.py`. They open the 3D viewer by default (`--headless` disables it). `--report <file>` writes a JSON report relative to the current directory (creating parent directories). `--dry-run` runs only trajectory checks without stepping physics on `pick-place` (`pick_place.py`) and `box-pack` (`box_pack.py`); `dynamics` (`dynamics.py`) has no `--dry-run` option and enforces `torque_overload_steps == 0` in simulation checks.
- **Joint dynamics selection**: `--joint-friction {compensated,coulomb}`, `--dynamics-calibration <YAML|auto>`, and `--dynamics-calibration-dir <dir>` select arm joint dynamics for `pick-place` / `box-pack` (`sim` and `dry-run`), `dynamics` (`sim`), and `export-model` (`auto` requires a known serial number via `--calibration <kinematics.yaml>` on tasks or on `dynamics-{sim,hardware}-check`; `export-model` accepts an explicit path or bare filename only; never auto-loaded implicitly, falls back to `XARM_DYNAMICS_CALIBRATION` / `XARM_DYNAMICS_CALIBRATION_DIR`, and is rejected in hardware modes `sdk-sim`, `real`, and `real-read-only`; see [Runtime Monitoring and Servo Lag](#runtime-monitoring-and-servo-lag) and [dynamics/README.md](dynamics/README.md#runtime-joint-dynamics)).
- **C31 collision detection (simulation)**: `pick-place`, `box-pack`, and `dynamics` accept `--collision-sensitivity {0..5}` (default `0` in `--mode sim`, disabled) and `--collision-rebound` only in `--mode sim`; explicitly passing either flag (including `--collision-sensitivity 0`) in non-`sim` modes (`dry-run`, `sdk-sim`, `real`, `real-read-only`) exits with code `2` (see [Runtime Monitoring and Servo Lag](#runtime-monitoring-and-servo-lag)). Triggered C31 halts preserve full JSON reports with `error_code: 31` and `collision_event`.
- **`export-model`**: exports a standalone MJCF and `scene.xml` for named models or custom composition flags (`--arm`, `--linear-motor`, `--base-plate`, `--ft-sensor`, `--gripper`, `--camera`, `--camera-stand`). `--list` prints every model name. By default, exported XML omits `<compiler meshdir>` and references meshes by absolute local file paths; add `--copy-meshes` for self-contained portable exports.
- **`export-calibration` & `kinematics-check`**: `export-calibration` identifies per-unit joint origins from the controller's own forward kinematics (`--source fk`, read-only, ~140 FK queries; the arm does not move; removes both `world_offset` and `tcp_offset`), validates against 100 held-out poses (1 mm / 0.5°), and writes/syncs `calibrations/<arm>_kinematics_<SN>.yaml` using the full serial number (project `calibrations/` directory only; gitignored and excluded from source/wheel distributions; online port-502 `register8` export was removed in 0.3.0 because it is wrong on xArm 5, UF850, and Lite 6). Hardware commands automatically run this read-only FK sync when `--calibration` is omitted, comparing joint origins against any existing `<arm>_kinematics_<SN>.yaml` and atomically overwriting only when changed or invalid. Hardware connections strictly admit `xarm5`/`xarm6`/`xarm7` with `SN[2:6] >= 1305`, `lite6` with `SN[2:6] >= 1006`, and all valid `uf850` SNs.
- **`ft-sensor`**: reads and controls a real AI1500: `status` is read-only; `enable`, `disable`, and `zero` write controller state without `--confirm-real`; `identify-load`, `admittance-test`, and `force-test` move the arm and require `--confirm-real` (they do not require per-unit kinematics calibration or `sdk-sim` replay). The control loops run in the controller; `disable`, `admittance-test`, and `force-test` return the sensor to mode 0 on exit (`enable`, `zero`, and `identify-load` leave the sensor mode active). `force-test --fz` is the force the arm applies along tool Z: the default −2 N backs the tool off toward the flange in free air, while a positive value presses against a surface ahead of the tool.

## Task Grippers

On `xarm5`, `xarm6`, `xarm7`, and `uf850`, tasks mount `gripper_g2` by default (`lite6` uses `lite6_gripper`). `--gripper` selects another task gripper:

| Gripper | Supported tasks & modes | Notes |
| :--- | :--- | :--- |
| `robotiq_2f_85`, `robotiq_2f_140` | `pick-place` and `box-pack`, all modes | Full gripper actuation and grasp simulation |
| `bio_gripper_g2`, `vacuum_gripper` | `pick-place` `--mode dry-run` / `sdk-sim` / `real` only | Empty task grasps (Bio G2 closes to 71 mm > 30 mm cube; its calibrated lead-screw servo runs in `SimRobot` / `gripper_control.py`); vacuum uses `--vacuum-hardware-version 1\|2` |

Real controllers accept every task gripper the arm carries; each run is checked against the unit's calibration, controller TCP check, trajectory check and program checks, and `sdk-sim` replay. See [Real-Robot Task Runs](#real-robot-task-runs) for verified combinations.

## Base Plate Mode

`--base-plate` (config `base_plate: true`) mounts the `pick-place` / `box-pack` arm on its UFACTORY base plate (`xarm5`/`xarm6`/`xarm7`: 8 mm, `uf850`: 10 mm, `lite6`: 5 mm). The arm base remains at the origin (the controller base frame), while the floor, props, and table-relative task heights (`flange_grasp_z_m`, `lift_z_m`, `box_rim_z_m`, and the release height) shift down by the plate thickness. Enable it only when the plate is physically fitted; otherwise the model table lies below the real table. `sdk-sim` and `real` print this setting and table height at startup and record `base_plate` and `table_z_mm` in reports; `sim` and `dry-run` reports record them when enabled.

## Real-Robot Modes and Safety Checks

| Entry point | Model check (`device_type`) | Calibration resolution | Controller TCP offset check | Motion confirmation |
| :--- | :--- | :--- | :--- | :--- |
| `pick-place`, `box-pack` (`--mode sdk-sim` / `real`) | Yes | Auto read-only controller FK sync into `calibrations/<arm>_kinematics_<SN>.yaml` (or explicit `--calibration` override) | Selected tool (10 mm / 2°): `real` refuses mismatch, `sdk-sim` warns | `--confirm-real` for `real` |
| `ufactory-mujoco dynamics` (`--mode real-read-only` / `sdk-sim` / `real`) | Yes | Auto read-only controller FK sync into `calibrations/<arm>_kinematics_<SN>.yaml` (or explicit `--calibration` override) | With `--gripper` (10 mm / 2°): `real` refuses mismatch, `sdk-sim` warns; without `--gripper`: `sdk-sim` / `real` refuses if controller reports tool or enabled F/T sensor | `--confirm-real` for `real` |
| `kinematics-check` | Yes | Auto read-only controller FK sync (or explicit `--calibration` override) | None (compensates both `world_offset` and `tcp_offset`) | None (read-only) |
| `ft-sensor` | Yes | None | None | `--confirm-real` for moving subcommands |
| `dynamics-*-check` | Yes | Auto read-only controller FK sync when `--ip` is set (or explicit `--calibration` / `--kinematics-yaml` override) | Read-only bare-arm config check in `dynamics-hardware-check` (`tcp_offset=0`, `world_offset=0`, `tcp_load=0`, `gravity_direction=[0, 0, -1]`, F/T off, physical mode; never modifies controller settings) | `--confirm-real` (`hardware-check`) / `--confirm-controller-sim` (`sim-collision-check`) |

- Hardware modes (`--mode sdk-sim` / `real`, and `real-read-only` for `dynamics`) require `--ip` (or `XARM_IP`). `sdk-sim` and `real` run one cycle only.
- In `sdk-sim` and `real`, `pick-place` and `box-pack` move the TCP in straight lines (`dynamics` runs its preset joint trajectory): `sdk-sim` replays the 50 Hz `set_servo_angle_j` stream (after a point-to-point deploy move for tasks) and returns early with `executor: servo_j`, `hardware_program`, and `sdk_sim`; `real` requires that replay to pass first, streams the same verified sequence to the physical arm, and also records `hardware_execution`, `gripper_status`, and `object_detected` / `object_held_until_release` (`dynamics --mode real` records `sdk_sim` and `real_motion.stream`).

## Real-Robot Task Runs

- Combinations run on real arms so far: Gripper G2 `pick-place` and `box-pack` (firmware v2.8.0) and Robotiq 2F-85 `pick-place` (v2.8.2) on xArm 6, Bio Gripper G2 `pick-place` and Gripper G2 `box-pack` (v2.8.2) on xArm 7, and vacuum `pick-place` on xArm 5 (v2.8.2, vacuum hardware version 1; four single-cycle empty-grasp runs, suction switching confirmed on site).
- **Report reproducibility**: task reports are byte-identical on MuJoCo 4.0.0 and 4.0.1; other MuJoCo versions can change results numerically (for example, between 4.1.0 and 4.2.0, rigid-body mass matrices, free-air RNEA, and box-pad gripper tasks remain bit-identical, while mesh-pad `gripper_g2` task reports shift by sub-millimetre amounts due to MuJoCo 4.2.0 convex-hull contact fixes; because trajectory collision checks use zero safety margin (`dist < 0`), sub-millimetre contact-distance changes can flip borderline poses between collision and collision-free across 4.1.0 and 4.2.0).

## Backend Semantics (`RobotInterface`)

- `SimRobot.move_tcp` interpolates a straight Cartesian line with SLERP, whereas `XArmRobot.move_tcp` solves endpoint IK and moves in joint space (`XArmRobot.move_joints` is capped by `max_joint_speed_rad_s`, and `wait=False` on `SimRobot` motion methods such as `robot.move_tcp(..., wait=False)` skips only the trailing `settle`). Use `plan_cartesian_trajectory` + `execute_trajectory` when identical straight-line Cartesian paths are required across simulation and hardware.
- In simulation (`SimRobot`), `speed_percent=0` on Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 pauses jaw motion while holding contact preload, and subsequent calls omitting `speed_percent` automatically resume at the last positive speed; `XArmRobot` (hardware) and uncalibrated simulation grippers (`lite6_gripper`, `vacuum_gripper`) reject `speed_percent=0`.
- `SimRobot` rejects AL0700 linear-motor models (`ValueError`); use `RailSimulation` / `RailController` (`linear_motor.py`).

## Runtime Monitoring and Servo Lag

- **Torque overload monitoring**: `SimRobot` and `RailSimulation` monitor combined arm feedforward (explicit bias-force `tau_ff`, injected temporarily into `data.qfrc_applied` during stepping and restored afterward) plus actuator feedback (`data.actuator_force`) against MJCF `forcerange` limits via `ArmTorqueMonitor` (`overload_mode="warn"` by default, emitting `TorqueOverloadWarning` once per contiguous overload episode; also supports `"raise"` / `"ignore"` and `torque_overload_summary()`), while `tasks/dynamics.py` requires `torque_overload_steps == 0`.
- **C31 current-dynamics collision detection**: `collision_detection.py` (`CurrentCollisionDetector`, vectorized `BatchedCurrentCollisionDetector`) and `collision_monitor.py` (`ArmCollisionMonitor`, `ArmCollisionMonitorConfig`) mirror the UFACTORY controller C31 algorithm (`error_code=31`, sensitivity `0..5`, large/small joint scaling, `0.01 rad/s` feedback speed gate, and optional single-shot joint rebound). `SimRobot` and `RailSimulation` default to `collision_sensitivity=0` (zero overhead); when enabled (`1..5`), an isolated contact/limit/equality-free `mj_inverse` clone checks `tau_drive = tau_ff + tau_fb` against pre-step inverse dynamics.
- **Servo lag layer**: `servo_lag.py` provides an opt-in pure-NumPy command-to-encoder lag model (`off`, `delay_lpf` ring-buffer pure delay + first-order LPF + optional PD velocity-lead compensation, and `mujoco_delay` using native MuJoCo `actuator.delay`/`nsample`/`interp`) with real-hardware identified presets for all five arms (`SERVO_LAG_PRESETS`). Disabled by default (`servo_lag=None`) in `SimRobot` with zero runtime overhead; when combined with C31 collision monitoring, hold/rebound resets the lag state so clearing the latch never replays pre-collision commands.

## Environment Variables and Exit Codes

| Environment variable | Effect |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | Use another model tree instead of the bundled or repository models |
| `XARM_IP` | Default controller IP for hardware modes |
| `XARM_DYNAMICS_CALIBRATION` | Default `--dynamics-calibration` path or filename (`auto` only on commands with a known SN; never implicit when unset) |
| `XARM_DYNAMICS_CALIBRATION_DIR` | Default search directory for `--dynamics-calibration auto` or bare filenames (before `./calibrations`) |
| `MUJOCO_GL` | Linux OpenGL backend (`egl`, `osmesa`); not needed for `--headless` |

Exit codes: `0` success; `1` runtime, trajectory check, safety-check, missing model resource (`UFACTORY_MUJOCO_MODELS`), or report failure; `2` invalid arguments or configuration (including task/scene mismatch).
