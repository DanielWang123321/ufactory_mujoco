# Changelog

## [Unreleased]

### Changed

- Simplified kinematics calibration acquisition, hardware SN admission, and model loading:
  - Enforced strict hardware SN admission (`xarm5`/`xarm6`/`xarm7`: `SN[2:6] >= 1305`, `lite6`: `SN[2:6] >= 1006`, `uf850`: all valid SNs) on hardware connection (`SafetyError`) and calibration YAML loading (`CalibrationError`, removing the `"NOMINAL"` exception).
  - Switched all hardware entry points (`XArmRobot`, `kinematics-check`, `pick-place`/`box-pack` `sdk-sim`/`real`, `dynamics`, `dynamics-hardware-check`, `dynamics-sim-check --ip`) to auto-run read-only controller FK PoE identification (`sync_controller_calibration`), compare-and-atomically-overwrite project `calibrations/<robot>_kinematics_<SN>.yaml` (full SN, removing `world_offset` and `tcp_offset` via verified `T_sdk = T_world @ T_flange @ T_tcp`, `verification_samples=20` for auto-sync and `100` for `export-calibration`), while offline simulation defaults to nominal MJCF models.
  - Added optional `calibration` parameter to `compose_model()`, `load_model()`, and `SimRobot.__init__`, and added model-arm / `joint1..N` hinge / no-`joint{N+1}` pre-validation inside `apply_calibration_to_model()`.
  - Added hidden maintainer flag `kinematics-check --compare-nominal` (side-by-side calibrated vs nominal FK/IK evaluation and `"nominal_comparison"` JSON output) and compensated `world_offset` in `kinematics-check`.
  - Removed `--no-calibration`, `--nominal-model`, `--force-kinematics`, `--kinematics-suffix`, `--kinematics-yaml-dir`, `XARM_KINEMATICS_SUFFIX`, `has_per_unit_kinematics_calibration()`, `kinematics_suffix_from_sn()`, and `export-calibration`'s `--suffix` and `--force`.
- Migrated algorithmic demos (`03_cartesian_ik.py`, `06_trajectory_planning.py`, `07_kinematics.py`, `09_obstacle_avoidance.py`) to `ufactory_mujoco_examples/examples/basics/` (with bare-arm joint-space RRT-Connect named `joint_obstacle_avoidance.py`) and removed local `dev/rl/` after migrating it to `ufactory_mujoco_examples/examples/rl/` (benchmarks archived locally outside the public tree).
- Removed numeric prefixes from the remaining `examples/simulation/` scripts: `load_and_view.py`, `joint_control.py`, `gripper_control.py`, `pick_place.py`, `dynamics.py`, `box_pack.py`, `force_torque_sensor.py`, and `linear_motor.py`.
- Decoupled `tests/test_planning_and_collision.py` from `examples/simulation/` by testing `ufactory_mujoco.planning` and `plan_joint_waypoints` directly against `scene_obstacles.xml`.

## [0.3.0] - 2026-12-30

Added firmware-aligned C31 current-dynamics collision detection, an opt-in servo lag layer, converged gripper registry and `SimGripperProtocol` backends integrating calibrated Bio Gripper G2 servo control, Jacobian path-clearance optimization, explicit dynamics calibration references, and upgraded quality checks with PyPI OIDC publishing; standardized robotics terminology and safety/report contracts across the package, aligned MuJoCo 4.2.0 compatibility, required `xarm-python-sdk>=1.18.20`, and removed `scipy`, the optional Pinocchio backend, `schema_version` metadata, and in-process trajectory hashing.

### Added

- Firmware-aligned C31 current-dynamics collision detection (`collision_detection`, `collision_monitor`: `ERROR_COLLISION`, `CurrentCollisionDetector`, `BatchedCurrentCollisionDetector`, `ArmCollisionMonitor`, `ArmCollisionMonitorConfig`, `CollisionMonitorError`, `CollisionWarning`).
- Opt-in servo lag layer (`servo_lag`: `SERVO_LAG_PRESETS`, `ServoLagConfig`, `ServoLagFilter`) integrated with `SimRobot`.
- Converged gripper capability registry and `SimGripperProtocol` simulation backends (`grippers`, `gripper_protocol`: `GRIPPER_SPECS`, `GripperActuationKind`, `get_gripper_spec`, `list_grippers`, `SimGripperProtocol`, `create_sim_gripper`), integrating calibrated Bio Gripper G2 lead-screw servo control (`BioG2SimGripper`) into `SimRobot`.
- Jacobian-based joint-path clearance optimizer (`planning.optimize_path_clearance`).
- Upgraded quality checks (Ruff `E/F/W/B/I`, core mypy, AST layering check, Markdown link and live CLI/doc checks, pytest-xdist, `scripts/quality_check.py` including `--mode release`) and PyPI OIDC Trusted Publishing workflow.

### Changed

- Renamed top-level and `ufactory_mujoco.safety` APIs to standard robotics terms: `SafetyGateError` -> `SafetyError`, `MotionApproval` -> `VerifiedMotion`, `ControllerSimApproval` -> `VerifiedControllerSim`, `SdkSimEvidence` -> `SdkSimResult` (`sdk_evidence` / `require_sdk_evidence` -> `sim_result` / `require_sim_result`), `shadow_joint_stream_rad` / `shadow` -> `planned_trajectory_rad`, `XArmRobot(..., approval=...)` -> `XArmRobot(..., verified_motion=...)`, `authorize_real_motion` -> `verify_real_motion`, `authorize_dynamics_hardware_check` -> `verify_dynamics_hardware_check`, `authorize_controller_sim` -> `verify_controller_sim`, and `SimRobot.step_hook` -> `SimRobot.step_callback`.
- Renamed `ufactory_mujoco.preflight` to `ufactory_mujoco.trajectory_check` (`PreflightReport` -> `TrajectoryCheckReport`, `preflight_pick_place` -> `check_pick_place_trajectory`, `preflight_box_pack` -> `check_box_pack_trajectory`, `tasks.dynamics.preflight_motion` -> `check_motion_trajectory`), `safety` parameter `preflight_ok` to `trajectory_ok`, and `--report` JSON keys `"preflight"` / `"preflight_ok"` to `"trajectory_check"` / `"trajectory_ok"`.
- Renamed dynamics and gripper submodule interfaces: `ufactory_mujoco.dynamics.{session,profiles}` -> `ufactory_mujoco.dynamics.{connection,specs}` (`RealRobotSession` -> `XArmConnection`, `read_session_q_for_path` -> `read_connection_q_for_path`, `bound_session` -> `bound_connection`, `RobotRuntimeProfile` -> `RobotDynamicsSpec`, `get_robot_runtime_profile` -> `get_robot_dynamics_spec`, `robot_runtime_cli_choices` -> `supported_robot_choices`, `PdHoldGateDecision` -> `PdHoldCheckResult`, `evaluate_pd_hold_gate` -> `check_pd_hold_saturation`), `bio_g2.{Adapter,MuJoCoBioG2Adapter}` -> `{BioG2Backend,MuJoCoBioG2Backend}`, and `robotiq.{ROBOTIQ_ADAPTERS,RobotiqSpec.adapter}` -> `{ROBOTIQ_GRIPPER_KEYS,RobotiqSpec.gripper_key}`.
- Flattened `ufactory_mujoco/configs/joint_dynamics.yaml` per arm (`kt_output_nm_per_a`, `armature`, `damping`, `frictionloss`, removing nested `profiles:`), replaced `--dynamics-profile {compensated,raw}` with `--joint-friction {compensated,coulomb}`, and renamed `PROFILE_COMPENSATED` / `PROFILE_RAW` / `PROFILES` -> `FRICTION_COMPENSATED` / `FRICTION_COULOMB` / `JOINT_FRICTION_MODES`, `profile_values()` -> `joint_dynamics_values()`, `JointDynamicsSelection.profile` -> `joint_friction` (`record()` key `"joint_friction"`), and `DynamicsRunConfig.dynamics_profile` -> `joint_friction`.
- `dynamics-hardware-check` no longer modifies or restores controller tool/dynamics settings; it validates floor-mounted bare-arm preconditions read-only (`is_simulation_robot=False`, F/T sensor disabled, zero `tcp_load` mass and CoM, zero `tcp_offset` and `world_offset`, `gravity_direction=[0, 0, -1]`, and `report_tau_or_i=0` under `--torque-source estimated` or readable `arm.currents` under `--torque-source current`) and verifies settings remain unchanged at exit.
- Dynamics calibration references use explicit opt-in path, filename, or `auto` lookup with strict robot and serial-number validation.
- Optional `real` dependency now requires `xarm-python-sdk>=1.18.20` (legacy `tcp_offset` compatibility patch removed); locked and validated runtime compatibility against MuJoCo 4.2.0 and removed the `scipy` dependency in favor of pure-NumPy and MuJoCo implementations.

### Fixed

- Hardened collision checking, motion planning, and manipulation trajectory checks: disabled `mjDSBL_MULTICCD` on `CollisionChecker`'s private model with per-pair `mj_geomDistance` verification, split pairwise `geom_margin` evenly and refreshed `body_margin` via `mj_setConst` on an isolated `MjData`, replaced fixed-step edge checks with conservative kinematic-bound recursive bisection (`_path_free` / `_edge_free`), pushed ignored pairs and bodies into native MuJoCo `<exclude>` / collision masks, added per-call edge caching and `min_clearance` guarding to `shortcut_path`, separated narrow-window early-exit `in_collision` from full distance queries, and attached the actively held cube to the flange during lift/transport/place/release in `trajectory_check` and `compile_hardware_program`.
- Bound real-robot `VerifiedMotion` to the issuing controller connection (`XArmRobot` / `XArmConnection`), `calibration_sha256`, read-only trajectory/program arrays (compared directly with `np.array_equal` instead of in-process SHA-256 digests), and single-use verification (`is_verified_motion_used` / `mark_verified_motion_used`): `sdk-sim`-verified connections reject unverified primitive calls or modified programs and automatically relock after single-run execution.
- Aligned `pick-place` and `box-pack` joint-space detour trajectory checks with execution: RRT detour search uses `_CHECK_RES = 0.02 rad` consistently, `trajectory_check` time-parameterizes and verifies every sample of detour trajectories against joint limits and collisions (`spline` with automatic `stop` fallback, fail-closed otherwise), `Mover.segment` executes the verified trajectory directly (defaulting manual `SegmentPlan`s to `stop`), and `compile_hardware_program` falls back from `spline` to `stop` before failing closed on detour safety checks.
- `ufactory-mujoco dynamics --mode real --gripper ...` now refuses controller `tcp_offset` mismatches (> 10 mm / 2°) instead of warning only, matching `pick-place` and `box-pack` (removed `enforce` from `safety.check_controller_tcp_offset`).
- Hardware L3b now uses gravity at the measured joint angles (`q_real` in JSONL); in current mode, L3b applies the static friction band around this gravity torque while L1 keeps its PD hold center. Documented shared MJCF parameters in L2b and L3a consistency checks and added regression tests checking mass, center of mass, and full inertia tensors for all 30 moving links against a pinned `xarm_ros2` snapshot.

### Removed

- Optional Pinocchio reference backend (`dynamics.backends.PinocchioReference`, `default_urdf_for_robot`, `genesis_urdf_root`), `--reference-backend pinocchio`, and `--urdf-path` on `dynamics-sim-check` / `dynamics-hardware-check` (`--reference-backend none --require-reference` now exits with code `2`; tests cross-check the same MJCF with NumPy RNEA and a Jacobian-based mass matrix).
- `REPORT_SCHEMA_VERSION`, `TaskConfig.schema_version`, `KinematicsCalibration.schema_version`, `SdkSimResult.schema_version` (formerly `SdkSimEvidence.schema_version`), `DynamicsRunConfig.version`, and `schema_version` fields/columns from packaged configs, validation JSON/CSV/JSONL reports, and newly exported calibration YAMLs (report comparison and calibration loaders remain compatible with existing files).
- In-process trajectory/program/config SHA-256 helpers, parameters, and report fields: `safety.stream_sha256`, `tasks.hardware.program_sha256`, `HardwareProgram.sha256`, `{config,program,shadow_stream,firmware_stream}_sha256` on `SdkSimResult` / `VerifiedMotion`, `config_sha256` / `program_sha256` parameters on safety verification helpers, and `"program_sha256"` in task hardware / dynamics real-motion JSON reports (file provenance `calibration_sha256` and `TaskConfig.sha256` are retained).
- `--nominal-urdf` CLI alias (use `--no-calibration` or `--nominal-model`) and online `--source register8` calibration export (use `--source fk`).
- Retired `--clear-tcp-offset` and `--clear-tcp-load` on `dynamics-hardware-check` and `--clear-tcp-offset` on `dynamics-sim-collision-check` (rejected with exit code `2`; scheduled for flag removal in `0.5.0`).
- Legacy compatibility aliases superseded in 0.3.0: `FTSensorReader` (use `AI1500Reader`) and `create_rail_viewer` (use `RailViewer`).
- Unused test-only public APIs and parameters:
  - `CollisionChecker.set_non_arm_qpos`.
  - `XArmRobot.get_collision_sensitivity`, `XArmRobot.get_collision_rebound`, and `RICH_REPORT_COLLISION_REBOUND_MIN_BYTES`.
  - `ArmCollisionMonitor.set_tcp_load`, `ArmCollisionMonitor(..., tcp_load=...)`, `ArmCollisionMonitorConfig.qdd_source`, and `ArmCollisionMonitorConfig.qdd_lpf_tau_s` (inverse dynamics always uses `qacc`).
  - `CurrentCollisionDetector` / `BatchedCurrentCollisionDetector` `credit_goal`, `theory_torque_ratio`, and `set_min_speed`.
  - `plan_cartesian_line(..., arm_only=...)` and private helper `trajectory._arm_qpos_columns`.
  - `default_configs_named_tuple` (formerly in `dynamics.profiles`, now `dynamics.specs`) and `ArmControlParams.default_qpos`.
  - `XArmConnection` (formerly `RealRobotSession` in `dynamics.session`, now `dynamics.connection`): `is_radian` / `motion_mode` constructor parameters, `move_to(..., wait=...)` (always radians, position mode, blocking `wait=True`), `configure_for_dynamics`, `restore_controller_config`, `mark_preflight`, and `controller_tool_z_issues`.
  - `safety.verify_controller_robot(..., strict=False)` (always strict), `safety.evaluate_sdk_sim_replay(..., extra_failures=...)`, and public `safety.is_controller_in_simulation_mode` (privatized).
  - `DynamicsCalibration.temperatures_c_ref` field (still accepted as ignored legacy YAML metadata in per-unit calibration YAMLs).
  - `controller_fk.matrix_rpy` and `controller_fk.pose_mm_rad_to_matrix` (use `_rotations.matrix_to_rpy` / `pose_to_se3`).

## [0.2.3] - 2026-12-18

### Added

- Runtime arm joint torque overload monitor (`ArmTorqueMonitor`, modes `"warn"`, `"raise"`, `"ignore"`) integrated into `SimRobot`, `RailSimulation`, and `ufactory-mujoco dynamics`.
- `--no-calibration` support for read-only/dynamics checks; stopped tracking local `calibrations/`.
- `RailSimulation.reset_ft_sensor()` and `RailSimulation.zero_ft_sensor()`.
- PEP 561 `py.typed`, `MANIFEST.in`, and graceful exclusion of unlicensed camera meshes (`gemini_305`, `zed_x_nano`) from wheels/sdists.

### Changed

- Hardened real-robot safety gates: fault-free state readiness via `get_state()`, fail-closed error/state checks, mid-session STOP separation, post-servo-ready encoder re-checks, and read-only config preservation in `dynamics-sim-collision-check`.
- Synced 13 convex collision hull groups with `ufactory_genesis`.
- Switched top-level exports in `ufactory_mujoco/__init__.py` to PEP 562 lazy loading.
- Consolidated `docs/` into root and subdirectory READMEs and relocated GIFs to `.github/media/`.

### Fixed

- Added per-step bias-force feedforward (`qfrc_applied = qfrc_bias`) to arm joints in `RailSimulation`.
- Fixed hardware F/T overload checks to evaluate raw strain-gauge wrench and hardened `sim-collision-check` C22 reporting and cleanup error handling.

## [0.2.2] - 2026-12-04

### Added

- Categorized model path registry (`MODEL_CATEGORIES`, `PART_CATEGORY`, `model_dir`) resolving parts under `MODELS_ROOT/<category>/<part>`.
- AL0700 force-saturation and tracking-error limits in `RailConfig` / `move_to_rail_position()`.
- Automated Draft GitHub Releases on `v*` tags with `SHA256SUMS.txt` and extracted changelog notes.

### Changed

- Organized `ufactory_mujoco/models/` into `robots/`, `end_effectors/`, `cameras/`, `mounts/`, and `accessories/`; callers joining `MODELS_ROOT / "<part>"` directly should migrate to `model_dir("<part>")`.
- Compacted `camera_stand` collision hulls (`175 -> 45` prisms) and switched all 187 visual meshes losslessly to MuJoCo binary `.msh` (shrinking `.whl` from `102.9 MiB` to `58.1 MiB`).
- `dynamics --mode real` requires bound `SdkSimEvidence`; `RealRobotSession` defaults to `read_only=True`; `dynamics-sim-collision-check` replaces `--confirm-real` with `--confirm-controller-sim`.
- Locked CI to MuJoCo 4.1.0, optimized composition/collision/gripper-controller hot paths, and introduced stratified CI jobs.

### Fixed

- Fixed portable `export_model(..., copy_meshes=True)` paths for shared meshes and explicit `"unsupported_gripper"` / `"grasp_gap"` preflight classifications.

## [0.2.1] - 2026-12-03

### Added

- Controller-FK per-unit calibration (`ufactory_mujoco.controller_fk`, default in `export-calibration`; `--source register8` kept temporarily).
- AI1500 F/T control module and CLI (`ufactory-mujoco ft-sensor`, `ft_control`), plus real-calibrated `+42.75 mm` sensing origin and F/T stacking support.
- Task grippers (`robotiq_2f_85`, `robotiq_2f_140`, `bio_gripper_g2`, `vacuum_gripper`), `--base-plate` task scenes (arm base kept at origin), and runtime arm joint dynamics profiles (`compensated` / `raw`, `configs/joint_dynamics.yaml`).
- Motor-current torque check (`dynamics-hardware-check --torque-source current`) and read-only TCP port-30000 motion-segment diagnostics (`rt30000`, `motion`; see [ufactory_mujoco/dynamics/README.md](ufactory_mujoco/dynamics/README.md)).

### Changed

- Hardware `pick-place` / `box-pack` (`sdk-sim` and `real`) compile post-deploy motions into 50 Hz TCP straight lines streamed via `set_servo_angle_j`, with `sdk-sim` replay required before `real`.
- Preflight checks TCP straight-line segments (falling back to joint-space detours when blocked); `sdk-sim` refuses to start while moving.
- Runtime joint dynamics are injected on model load/compose/export (`joint_dynamics=None` retains legacy XML values); base-plate collisions migrated from `solmix` to `priority="1"` for MuJoCo 4.1 compatibility.

### Fixed

- Task scenes follow custom `--config` prop positions; calibrated 5-DOF `xarm5` IK falls back to position-priority solves; non-finite `sdk-sim` evidence serializes as `null`.

## [0.2.0] - 2026-11-27

### Added

- AL0700 700 mm linear motor (`al0700`, `ufactory_mujoco.linear_motor`, `--linear-motor` stacking, example `12_linear_motor.py`).
- Robotiq 2F-85, 2F-140, and 11 mm `robotiq_mounting` adapter with pure-NumPy `RobotiqController`.
- Lite 6 camera-stand and depth-camera compositions (`lite6_with_d435`, `lite6_with_gripper_and_d435`).

### Changed

- Synced explicit inertials across xArm 5/6/7, UF850, cameras, camera stand, and base plates, and unified frosted anodized aluminum materials.
- Replaced Lite 6 `link6` collision geometry with 3 convex hulls and aligned `link_base` visual bottom to `z = 0`.

## [0.1.9] - 2026-11-24

### Changed

- Upgraded xArm 5/6/7 link inertials to official `UJ_BR_2403` parameters and unified `xarm5`/`xarm7` shared meshes on `xarm6` (removing ~129 MB of duplicate meshes).
- Aligned standalone gripper display poses flange-up and refined Bio Gripper G2 and Gripper G2 materials and silicone finger pads.

### Fixed

- Switched to the production version A xArm base, centered `xarm5` flange, fixed Bio Gripper G2 flange mount and 11-hull collisions, and updated Gripper G2 flange/pin visual meshes.

## [0.1.8] - 2026-11-20

### Added

- Runtime model assembly (`ufactory_mujoco.compose`) using MuJoCo `MjSpec.attach` from atomic parts and `robots.py` recipes; unified `load_model()` input handling.
- CLI subcommands `export-model`, `export-calibration`, and `kinematics-check`, plus YAML task `presets:` (`load_task_config(..., preset=...)`, `get_task_preset()`, `list_task_presets()`).

### Changed

- Moved `models/` and `configs/` into `ufactory_mujoco/`; removed `setup.py` and `MANIFEST.in` (later restored in `0.2.3`).
- Standardized `home` (all-zero) and `init`/`ready` start poses and unified pick-place layout across all five arms.

### Fixed

- Rigid fingertip contacts and noslip pass prevent Gripper G2 slip; pick-place descends smoothly without pausing above the cube.

### Breaking (Internal Submodule Paths)

Top-level imports (`from ufactory_mujoco import ...`) are unchanged. Direct internal submodule callers should migrate:

| Removed internal path (0.1.7) | Replacement |
| :--- | :--- |
| `ufactory_mujoco.model_paths` | `ufactory_mujoco.compose`, `ufactory_mujoco.config`, `ufactory_mujoco.robots` |
| `ufactory_mujoco.ik` | `ufactory_mujoco.kinematics` |
| `ufactory_mujoco.collision`, `ufactory_mujoco.path_planning` | `ufactory_mujoco.planning` |
| `ufactory_mujoco.task_geometry` | `ufactory_mujoco.preflight` |
| `ufactory_mujoco.g2_model`, `ufactory_mujoco.g2_controller` | `ufactory_mujoco.g2` |
| `ufactory_mujoco.bio_g2_model`, `ufactory_mujoco.bio_g2_controller` | `ufactory_mujoco.bio_g2` |
| `ufactory_mujoco.tasks.{_reporting,_motion,_command}` | `ufactory_mujoco.tasks._common` |
| `ufactory_mujoco.dynamics.{poses,runtime}` | `ufactory_mujoco.dynamics.profiles` |
| `ufactory_mujoco.dynamics.{reference,probe}` | `ufactory_mujoco.dynamics.backends` |
| `ufactory_mujoco.dynamics.plot` | `ufactory_mujoco.dynamics.report` |
| `ufactory_mujoco.data/` resources | `ufactory_mujoco/models/`, `ufactory_mujoco/configs/` |

### Removed

- Static combination XML directories, `setup.py`, `scripts/gen_kinematics_params.py`, `dynamics-hardware-check --include-stress`, and unused internal aliases/constants.

## [0.1.7] - 2026-11-19

### Added

- AI1500 6-axis F/T sensor (`ft_sensor`, `AI1500Reader`, example `11_force_torque_sensor.py`) and three official mounting base plates (`*_base_plate`).
- `ControllerConfigSnapshot` / `restore_controller_config()`, `--no-return-home`, `--gripper` hardware preflight, and real-gripper telemetry fields in task reports.

### Changed

- Hardened hardware safety gates, preflight floor checks, `plan_cartesian_line` body-frame SLERP, and trajectory/input validation; added `dynamics-report-compare` DOF mismatch checks.

## [0.1.6] - 2026-11-17

### Added

- `ufactory_mujoco.dynamics` Schema v4 validation subpackage and console scripts (`dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, `dynamics-report-compare`).
- Port-502 calibration extraction helpers and hard `<= 40 °/s` hardware dynamics speed ceiling; validated bare-arm torque checks across all five arm families.

### Fixed

- Aligned port-502 decoding with `xarm_ros2`, rejecting degenerate packets (e.g. `xarm5`) cleanly with exit code 2.

## [0.1.5] - 2026-11-16

### Breaking

- Top-level exports narrowed from 84 to 39 (lower-level helpers remain in submodules).
- Gripper and Jacobian API changes on `RobotInterface`, `SimRobot`, and `XArmRobot`:

  | 0.1.4 | 0.1.5 |
  | :--- | :--- |
  | `get_measured_gripper_gap()` | `get_gripper_gap(measured=True)` |
  | `set_gripper_command(mm, ...)` | `set_gripper_gap(mm / 1000, ...)` |
  | `SimRobot.get_gripper_control_output()` | `SimRobot.gripper_control_output` (property) |
  | `SimRobot.get_gripper_contact_forces(body)` | `grippers.gripper_object_contact_forces_n(model, data, spec, body)` |
  | `SimRobot.tcp_jacobian(q)` | `kinematics.pose_jacobian(model, data, site, q)` |

- Dropped the `assets` extra and unused kinematics/planning/bio-g2 helpers.

### Changed

- Dropped MuJoCo 3 support (`mujoco>=4,<5`).
- Restored full upstream visual mesh tessellation and double-sided OBJs (`inertia="shell"`).
- Added seven RealSense D435 arm assemblies and tuned Lite 6 joint PD gains.

## [0.1.4] - 2026-11-13

- Governance release (`CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`); consolidated dependencies in `pyproject.toml`; removed legacy `ufactory_mujoco.rl` subpackage and RL CI job; fixed `02_joint_control.py` combo start poses.

## [0.1.3] - 2026-11-12

- Asset sync with `ufactory_genesis` v0.3.6: vacuum gripper, Bio Gripper G2 combinations and calibrated servo, multi-hull arm/gripper collisions, Lite 6 gripper dynamics, and decimated visual OBJs (restored in 0.1.5).

## [0.1.2] - 2026-11-11

- Added depth camera models (`d405`, `d435`, `gemini_305`, `zed_x_nano`), `camera_stand`, and arm+camera assemblies with RealSense ROS license metadata.

## [0.1.1] - 2026-11-11

- Added MuJoCo 4.0 support alongside MuJoCo 3 (later dropped in 0.1.5).

## [0.1.0] - 2026-11-10

- Cleanup release: removed v1 RL checkpoint migration scripts and deprecated aliases, moved tests to `pytest`, added Ruff CI lint, and rewrote READMEs for wheel/installed usage.

## [0.0.9] - 2026-10-30

- Calibrated Gripper G2 linkage/force curve/servo and RL pick-and-place v2.

## [0.0.8] - 2026-10-28

- Five-arm dynamics validation, self-contained wheel/sdist, CI on Python 3.12–3.14, `XArmRobot`, and `--confirm-real` gate.

## [0.0.7] - 2026-10-21

- RL reaching, arm registry, YAML task configs, gripper gap commands, five-arm pick-and-place, and box packing.

## [0.0.6] - 2026-10-15

- Examples split into `simulation/` and `rl/`; kinematics, dynamics, and RRT-Connect examples.

## [0.0.5] - 2026-10-14

- RL TCP reaching for xArm 6.

## [0.0.4] - 2026-10-13

- Trajectory planning, xArm 6 + Gripper G2 pick-and-place, dynamics validation.

## [0.0.3] - 2026-10-12

- Rigid-body dynamics module and static cross-check against a real xArm 6.

## [0.0.2] - 2026-10-12

- Movable Gripper G2 and Bio Gripper G2 models.

## [0.0.1] - 2026-10-10

- MJCF models for Lite 6, xArm 5/6/7, UF850, and their grippers.
