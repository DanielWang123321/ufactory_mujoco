# Changelog

## [Unreleased]

## [0.3.0] - 2026-12-29

Added firmware-aligned C31 current-dynamics collision detection, an opt-in servo lag layer, converged gripper registry and `SimGripperProtocol` with Bio Gripper G2 grasp closed-loop simulation, explicit dynamics calibration references, upgraded quality gates and PyPI OIDC publishing, required `xarm-python-sdk>=1.18.20`, aligned MuJoCo 4.2.0 compatibility, and removed the `scipy` dependency.

### Added

- Firmware-aligned C31 current-dynamics collision detection (`collision_detection`, `collision_monitor`).
- Opt-in servo lag layer (`servo_lag`) integrated with `SimRobot`.
- Converged gripper capability registry and `SimGripperProtocol` adapters (`grippers`, `gripper_protocol`), completing Bio Gripper G2 grasp simulation.
- Upgraded quality gates (Ruff `E/F/W/B/I`, core mypy, AST layering check, pytest-xdist, `scripts/quality_check.py`) and PyPI OIDC publishing workflow.

### Changed

- Dynamics calibration references use explicit opt-in path, filename, or `auto` lookup with strict robot and serial-number validation.
- Optional `real` dependency now requires `xarm-python-sdk>=1.18.20` (legacy `tcp_offset` compatibility patch removed).
- Locked and validated runtime compatibility against MuJoCo 4.2.0.
- Removed `scipy` dependency in favor of pure-NumPy and MuJoCo implementations.

### Removed

- `--nominal-urdf` CLI alias (use `--no-calibration` or `--nominal-model`).
- Online `--source register8` calibration export (use `--source fk`).
- Legacy compatibility aliases superseded in 0.3.0: `FTSensorReader` (use `AI1500Reader`) and `create_rail_viewer` (use `RailViewer`).
- Unused test-only public APIs and parameters:
  - `CollisionChecker.set_non_arm_qpos`.
  - `XArmRobot.get_collision_sensitivity`, `XArmRobot.get_collision_rebound`, and `RICH_REPORT_COLLISION_REBOUND_MIN_BYTES`.
  - `ArmCollisionMonitor.set_tcp_load`, `ArmCollisionMonitor(..., tcp_load=...)`, `ArmCollisionMonitorConfig.qdd_source`, and `ArmCollisionMonitorConfig.qdd_lpf_tau_s` (inverse dynamics always uses `qacc`).
  - `CurrentCollisionDetector` / `BatchedCurrentCollisionDetector` `credit_goal`, `theory_torque_ratio`, and `set_min_speed`.
  - `plan_cartesian_line(..., arm_only=...)` and private helper `trajectory._arm_qpos_columns`.
  - `dynamics.profiles.default_configs_named_tuple` and `ArmControlParams.default_qpos`.
  - `RealRobotSession(..., is_radian=..., motion_mode=...)` and `RealRobotSession.move_to(..., wait=...)` (always radians, position mode, blocking `wait=True`).
  - `safety.verify_controller_robot(..., strict=False)` (always strict), `safety.evaluate_sdk_sim_replay(..., extra_failures=...)`, and public `safety.is_controller_in_simulation_mode` (privatized).
  - `DynamicsCalibration.temperatures_c_ref` field (still accepted as ignored legacy YAML metadata in schema v1).
  - `controller_fk.matrix_rpy` and `controller_fk.pose_mm_rad_to_matrix` (use `_rotations.matrix_to_rpy` / `pose_to_se3`).

## [0.2.3] - 2026-12-18

Hardened real-robot safety gates and controller state machines (non-initial-state readiness, live `get_state()` / `get_err_warn_code()` fail-closed enforcement, mid-session STOP separation, post-servo-ready encoder re-check, uncertain-motion STOP preservation, no tool/dynamics config writes in `dynamics-sim-collision-check`, virtual vs. physical `RealRobotSession` read separation, and preposition collision/limit validation), synced 13 convex collision hull groups with `ufactory_genesis`, added runtime arm joint torque overload monitoring (`ArmTorqueMonitor`) and `--no-calibration` support for read-only/dynamics checks, fixed `RailSimulation` bias-force feedforward and hardware F/T `raw` overload detection, switched `ufactory_mujoco` top-level exports to PEP 562 lazy loading, completed PyPI packaging compliance (`py.typed`, `MANIFEST.in`, excluded camera fallbacks, and absolute GitHub README links), and consolidated documentation from `docs/` into root and subdirectory READMEs.

### Added

- **Runtime arm joint torque overload monitor** (`ufactory_mujoco.torque_monitor.ArmTorqueMonitor`, `TorqueOverloadWarning`, `TorqueOverloadError`, `TorqueOverloadEvent`, `TorqueOverloadSummary`): checks combined feedforward + feedback arm torques (`data.qfrc_applied + gear * data.actuator_force`) against live `actuator_forcerange` at each step in `SimRobot` and `RailSimulation` (modes `"warn"`, `"raise"`, `"ignore"`), and gates `ufactory-mujoco dynamics` validation on zero overload steps.
- **`--no-calibration` option & repository `calibrations/` isolation**: added `--no-calibration` (preserving `--nominal-model` alias and mutual-exclusion checks with `--calibration` / `--kinematics-yaml` / `--kinematics-suffix`) to `kinematics-check`, `dynamics --mode real-read-only`, and `dynamics-{sim,hardware}-check` while keeping `--calibration` mandatory for `sdk-sim`, `real`, `pick-place`, and `box-pack`; stopped tracking `calibrations/` (now gitignored) and migrated tests to nominal-chain synthetic calibration fixtures (`tests/_helpers.py`).
- **`RailSimulation` F/T zero/reset helpers**: added gravity-compensated `RailSimulation.reset_ft_sensor()` and `RailSimulation.zero_ft_sensor()`.
- **PyPI packaging compliance & graceful camera fallback**: added PEP 561 `ufactory_mujoco/py.typed`, `MANIFEST.in`, and `exclude-package-data` excluding `gemini_305` / `zed_x_nano` meshes without open-source redistribution licenses (and `ufactory_mujoco/models/README*.md`) from wheels/sdists while preserving full models in source checkouts; `available_models()` filters missing assets and missing loads raise `ModelResourceError`; converted `README.md` links and GIFs to absolute GitHub URLs.

### Changed

- **Synced 13 convex collision hull groups** (`ufactory_genesis@8544fd4`): compacted `camera_stand` (`45 -> 15` hulls), `vacuum_gripper` (`33 -> 8`), `xarm_base_plate` (`17 -> 2`), `xarm7` `link4` (`5 -> 4`), and gripper link hulls, regenerated static MJCF XMLs, and added watertightness, outward-winding, face-count (`<= 480`), and strict convexity checks in `tests/test_converted_assets.py`.
- **Hardened hardware safety gates & simulation cleanup**: unified readiness verification on `get_state() == (0, 2)` without rejecting fault-free initial states `4`/`5` or auto-clearing errors; refused non-integer/boolean `get_state()` and non-zero `get_err_warn_code()` responses fail-closed; converted `dynamics-sim-collision-check` to write no tool/dynamics config (`tcp_offset`, `tcp_load`, `gravity_direction`, `report_tau_or_i`) with bidirectional `self_collision_params` readback; separated initial power-on STOP from mid-session/external STOP across `sdk-sim`, real handoff, `XArmRobot`, `RealRobotSession`, and initial enable windows (`_prepare_motion_stopped`); re-checked measured encoder angles after `_wait_for_servo_ready()` / `_prepare_mode(1)` before sending the first `set_servo_angle_j`; refused config restoration on uncertain motion outcomes (`_motion_outcome_uncertain`) while preserving STOP; isolated `get_state()` cleanup errors in `run_sdk_simulation()`; separated virtual (`get_servo_angle`) vs. physical (`get_joint_states`) angle reads in `RealRobotSession.move_to()`; added live `read_err_warn_code()` C22 polling during `sim-collision-check`, `XArmRobot.shutdown_suction()` return/output verification, and `preposition` joint-limit/opening-finger collision checks in `compile_hardware_program()`.
- **PEP 562 lazy top-level exports** (`ufactory_mujoco/__init__.py`): runs `configure_backend()` on import and lazily resolves the 80 public API symbols via `__getattr__` / `__dir__` (preserving all 81 `__all__` exports with faster startup/CLI response).
- **Documentation restructure & MuJoCo 4+ clarity**: removed the top-level `docs/` directory, relocated demo GIFs to `.github/media/`, simplified root `README.md` / `README_zh.md` while explicitly stating `MuJoCo < 4.0.0` is not supported (`>=4.0,<5`), and distilled package/task/real-robot, model/limitation, and dynamics/validation guides into `ufactory_mujoco/README{,_zh}.md`, `ufactory_mujoco/models/README{,_zh}.md`, and `ufactory_mujoco/dynamics/README{,_zh}.md`.

### Fixed

- **`RailSimulation` arm gravity feedforward**: arm joints on the AL0700 now get the same per-step bias-force feedforward as `SimRobot` (`qfrc_applied = qfrc_bias`, gravity and Coriolis), also while the AI1500 F/T sensor is read, and `_update_ft_sensor()` preserves `data.actuator_force` across `mj_forward`, so arm targets hold without PD droop (xArm 6 with Gripper G2 at three poses: `6–26 mrad -> < 1e-8 rad`). Rail motion metrics of example `12` change by less than `1e-6 mm`.
- **Hardware F/T overload, `sim-collision-check` C22 reporting & cleanup edge cases**: `read_hardware_ft_sensor()` now evaluates `overrange`/`overload` on total raw strain-gauge wrench `raw` instead of tared `ext`; `run_sim_collision_chain()` and pre-home checks record delayed self-collision `error_code=22`, mark remaining poses skipped, and write the CSV report while preserving STOP; `cli_hardware_check` restores captured finite controller settings on pre-motion errors without preserving STOP unnecessarily (and skips redundant restore steps on failures); `ProgramSegment.as_dict()`, `check_controller_tcp_offset()`, and `execute_hardware_program()` avoid `NaN` JSON failures and protect primary exceptions and return codes during `shutdown_suction()`; `export_model()` validates resources before creating `out_dir`; legacy `xarm-python-sdk` `read_tcp_offset()` error synchronization fixed.

## [0.2.2] - 2026-12-04

Categorized `ufactory_mujoco/models/` to match `ufactory_genesis`, compacted `camera_stand` collision hulls from 175 to 45 prisms, switched all 187 visual meshes losslessly to MuJoCo binary `.msh` (cutting `.whl` size by 43.6% to 58.1 MiB), converged runtime hardware safety gates (`dynamics --mode real` sdk-sim evidence binding, read-only `RealRobotSession`, and `--confirm-controller-sim`), locked CI to MuJoCo 4.1.0 with major composition/collision/controller speedups, and added stratified CI with automated `v*` Draft Releases. Public model names stay unchanged, while callers manually joining `MODELS_ROOT / "<part>"` should migrate to `model_dir("<part>")`, and `dynamics-sim-collision-check` replaces `--confirm-real` with `--confirm-controller-sim`.

### Added

- **Categorized model path registry** (`ufactory_mujoco.robots.MODEL_CATEGORIES`, `PART_CATEGORY`, and `model_dir`, also exported from `ufactory_mujoco`): resolves any atomic part directory under `MODELS_ROOT/<category>/<part>` (`robots/`, `end_effectors/`, `cameras/`, `mounts/`, `accessories/`) with custom `root` support.
- **AL0700 runtime saturation and tracking-error gates** (`ufactory_mujoco.linear_motor.RailConfig`): added `force_saturation_limit_s` (default `0.05 s`) and `tracking_error_limit_mm` (default `30.0 mm`); `move_to_rail_position()` monitors sustained force saturation against `actuator_forcerange` and peak tracking error, records `max_force_saturation_s` and `peak_tracking_error_mm` in the report, and raises `RuntimeError` when limits are exceeded.
- **Automated Draft Releases on `v*` tags**: added a `release` job to `.github/workflows/ci.yml` (`permissions: contents: write`) that runs after `lint`, `test`, `build`, and 3-Python `installed` checks pass, verifies tag parity against `pyproject.toml`, generates `SHA256SUMS.txt`, extracts release notes from `CHANGELOG.md`, and creates or updates a Draft GitHub Release attaching `.whl`, `.tar.gz`, and `SHA256SUMS.txt`.

### Changed

- **Categorized `ufactory_mujoco/models/` layout**: organized all 23 atomic parts under `ufactory_mujoco/models/` into 5 category subdirectories matching `ufactory_genesis` (`robots/` for `lite6`/`uf850`/`xarm5`/`xarm6`/`xarm7`, `end_effectors/` for all 7 grippers/vacuum tools, `cameras/` for `d405`/`d435`/`gemini_305`/`zed_x_nano`, `mounts/` for `camera_stand`/`robotiq_mounting`/`*_base_plate`, and `accessories/` for `al0700`/`ft_sensor`). Public APIs (`resolve_model_path`, `load_model`, `compose_spec`, `compose_model`, `SimRobot`, `ArmDynamics`, `resolve_arm_scene`, CLI) keep the same model names; callers that manually joined `MODELS_ROOT / "<part>"` should migrate to `model_dir("<part>")`.
- **`camera_stand` 45-hull collision sync**: compacted `camera_stand` collision meshes from 175 to 45 merged convex prisms matching `ufactory_genesis` (preserving the Ø34.5 mm center bore, Ø6.10 mm locating-pin hole, pogo-pin cutout, ZED X Nano rear opening, and `+0.014 mm` Gripper G2 base clearance while reducing STL count by 130 and accelerating combined simulations); verified and kept Lite6 gripper L-shaped 2-box fingertip collision matching `ufactory_genesis`.
- **Lossless visual mesh switch to MuJoCo binary `.msh`**: converted all 187 visual meshes (`170` `.obj` + `17` visual `.stl`, `565,280,072 B`) losslessly to MuJoCo binary `.msh` (`164,174,344 B` / `156.57 MiB`, keeping all `251` collision `.stl` unchanged and preserving mirrored double-sided topology on `inertia="shell"` parts and `nnormal=0` on STL-derived parts). Reduces `.whl` size from `102.85 MiB` to `58.06 MiB` (`-43.6%`), sdist `.tar.gz` to `~58.4 MiB`, and installed resource footprint to `161.37 MiB` (`47` static XMLs, `61` composed models, `438` meshes). Verified bit-exact triangle corners and normals across all 187 single-mesh compiles (`0.000e+00` error), `PSNR = ∞` (`max_px_diff = 0`) across all 23 scenes / 69 EGL views with `offsamples=0`, and zero physics drift across all 47 static (`0.000e+00`) and 61 composed (`<= 2.220e-16`) models.
- **Runtime safety gate convergence**: `dynamics --mode real` now runs `sdk-sim` first and requires bound `SdkSimEvidence` (`require_sdk_evidence=True`, matching `program_sha256`) before streaming the same 50 Hz trajectory; `RealRobotSession` defaults to `read_only=True` with scoped `MotionApproval` / `ControllerSimApproval` and `verify_ready_state()` (`get_state()`) confirmation after `motion_enable` / `set_mode` / `set_state(0)`; `dynamics-sim-collision-check` migrates its confirmation flag from `--confirm-real` to `--confirm-controller-sim` (passing `--confirm-real` exits with code `2`); `run_pick_place()` and `run_box_pack()` enforce upfront gripper-mode checks (`ConfigError`).
- **MuJoCo 4.1.0 lock, composition/collision speedups, and controller scalar fast paths**: pinned CI (`requirements-lock.txt`) to MuJoCo `4.1.0`; deferred `spec.add_key()` in `compose.py` so `_to_xml()` uses compilation-free `spec.to_file()`; stripped visual-only meshes in `CollisionChecker` (zero distance error, `xarm6` `nbuffer` `246.9 MiB -> 10.32 MiB`), removed the double-compile probe in `preflight.py`, and shared `task_checker` across hardware task stages; added equivalent `num_envs == 1, float64` scalar fast paths in `G2Controller.update()` (with torque-limit caching) and `RobotiqController.update()` (`62.74 µs -> 3.40 µs`, `18.5×`; `SimRobot._step()` on `xarm6_with_robotiq_2f_85` `87.73 µs -> 19.89 µs`, `4.4×`), and vectorized the `RailSimulation.step()` warning check.
- **Stratified CI and test runtime/memory optimization**: CI runs full `pytest` on Python 3.14 and on `v*` tags (and `-m "not slow"` on Python 3.12/3.13 for regular pushes/PRs), enables `twine check --strict`, splits the `wheel` artifact for `installed` jobs, and sets `MALLOC_ARENA_MAX=2` with adaptive MuJoCo asset cache sizing; reduced full-suite peak RSS (`8.36 GiB -> 4.20 GiB`) and wall time (`~15.5 min -> ~3.6 min` on Python 3.14.6 / MuJoCo 4.1.0) while hardening hardware mocks with `create_autospec` and `XArmAPI` signature checks.

### Fixed

- **Portable model export mesh paths**: fixed `export_model(..., copy_meshes=True)` to locate the `"assets"` path segment instead of assuming a 2-level relative path, preserving `assets/<part>/...` in portable exports (including cross-folder shared meshes such as `xarm5`).
- **Preflight grasp failure classification**: `preflight_pick_place` and `preflight_box_pack` now report explicit `"unsupported_gripper"` and `"grasp_gap"` failure reasons instead of misclassifying them as `"ik"` or `"joint_limit"`.

## [0.2.1] - 2026-12-03

Aligned with `ufactory_genesis` 0.3.11: added controller-FK per-unit calibration, AI1500 F/T control CLI (`ufactory-mujoco ft-sensor`) with the real-calibrated `+42.75 mm` sensing origin and F/T stacking, `--gripper` task overlays with straight-line `servo_j` hardware execution, `--base-plate` task scenes keeping the arm base at the origin, runtime joint dynamics profiles (`compensated` / `raw`) with motor-current torque and port-30000 motion-segment checks, MuJoCo 4.1 base-plate compatibility (`priority="1"`), and a shortened README with three feature GIFs and split `docs/` guides. Default task configurations keep their `config_sha256` hashes, while physics task reports and dynamics results differ numerically from 0.2.0 due to runtime joint dynamics injection.

### Added

- **Per-unit calibration from controller forward kinematics** (`ufactory_mujoco.controller_fk`, genesis `f404ee9`): `export-calibration` now identifies joint origins from a zero pose and single-joint sweeps (31–43 read-only FK queries), verifies them on 100 held-out poses (rigid chain ≤ 10 µm, model ≤ 1 mm / 0.5°), removes the controller TCP offset, and refuses a non-zero world offset or an unknown controller model. The register-8 export, which misses the joint-1 tilt compensation on UF850 / Lite 6 and uses other frames on xArm 5, stays available as `--source register8`.
- **AI1500 control on real controllers** (`ufactory_mujoco.ft_control`, `ufactory-mujoco ft-sensor`): enable, zero, load identification, admittance, force control and F/T collision settings with SDK 1.18.4 bounds; motion needs `--confirm-real`, sessions always return to F/T mode 0, and read-only queries avoid `get_ft_sensor_error`. `--fz` is documented as the force the arm applies along tool Z (−2 N backs off in free air). Run on one xArm 7 (firmware v2.8.2) with a bare AI1500: every subcommand, `--zero` and `--disable-on-exit`; load identification gave 0.1504 kg (model 0.150 kg); admittance and force tests ran in free air only.
- **Task grippers**: `--gripper robotiq_2f_85|robotiq_2f_140` in `pick-place` / `box-pack` (all modes), `bio_gripper_g2` and `vacuum_gripper` in `pick-place` (dry-run, sdk-sim, real; no grasp physics), on xArm 5/6/7 and UF850, with per-gripper preset overlays (`presets.<task>.<arm>.grippers`). Real controllers accept every task gripper the arm carries (`--vacuum-hardware-version 1|2` for suction); each run is gated by the unit's calibration, the controller TCP, the preflight and program checks, and the sdk-sim replay. Unlike genesis 0.3.11, there is no per-arm whitelist of hardware-validated grippers.
- **`XArmRobot`**: Robotiq 2F-85 / 2F-140 control (communication-timeout re-reads, activation without reset), `set_suction` / `shutdown_suction` for the vacuum gripper (TGPIO 0/1 or 3/4, direct output writes when the controller is paused), and `tool_load()`.
- **Real-robot gates**: controller model check by `device_type` on every hardware entry point; tool TCP offset check (10 mm / 2°; `real` refuses, `sdk-sim` warns) with a warn-only `tcp_load` comparison.
- **Arm joint dynamics profiles** (`ufactory_mujoco.joint_dynamics`, genesis `07b6d83`): `configs/joint_dynamics.yaml` holds the identified armature, damping and Coulomb frictionloss and the official `kt_output` (motor kt × gear ratio) of each arm, in a `compensated` profile (default, frictionloss 0) and a `raw` profile. A per-unit calibration YAML (schema v1, the genesis format, bound to the robot model and full serial number) overrides armature and damping, and frictionloss under `raw` only. `--dynamics-profile` and `--dynamics-calibration` on `pick-place`, `box-pack`, `export-model` and the `dynamics-*` checks; task reports and dynamics run configs record the profile, the values and the calibration hash.
- **Task scenes on the base plate**: `--base-plate` on `pick-place` / `box-pack` (config `base_plate: true`, default off) stands the arm on its UFACTORY base plate (xArm 5/6/7: 8 mm, UF850: 10 mm, Lite 6: 5 mm) in every mode. The arm base stays at the origin; the floor, the props and the task heights (`flange_grasp_z_m`, `lift_z_m`, `box_rim_z_m`, the release height), which count from the table, move down by the plate thickness, and the plate is an obstacle in the preflight and program checks. `sdk-sim` and `real` print the setting at the start and record `base_plate` and `table_z_mm`; `sim` and `dry-run` reports record them when the plate is on. Configs without the plate keep their scenes, reports and `config_sha256`.
- **Motor-current torque check**: `dynamics-hardware-check --torque-source current` (also with `--hold-current-only`) compares motor current × `kt_output` with the model and judges only the part outside a ±frictionloss band at standstill (reports keep the measured torque and add band, band use and outside-band torque per joint; `dynamics-report-compare` refuses to mix torque sources); `ArmDynamics.expected_torque` returns the torque each hardware source should read. Hardware runs with `--torque-source current` also connect read-only to TCP port 30000 (`ufactory_mujoco.dynamics.rt30000`, `ufactory_mujoco.dynamics.motion`, optional `--save-rt30000`) to report informational motion-segment diagnostics (lag alignment, per-joint rigid / +damping / full-model RMS, Coulomb amplitude ratio to `frictionloss`, and pos/neg model bias in the console and JSONL `motion_current_check`). Run on one bare xArm 6: 20/20 PASS (see `docs/validation.md`, now [ufactory_mujoco/dynamics/README.md](ufactory_mujoco/dynamics/README.md)).

### Changed

- **sdk-sim evidence schema 2**: adds end-effector rotation error (≤ 0.05 rad), a 0.02 rad joint-limit margin, and pose-only comparison for the redundant xArm 7.
- **Preflight checks the path the arm runs**: every segment except the deploy move is now checked along the TCP straight line that `SimRobot.move_tcp` runs (its 50 waypoints and IK, `preflight.tcp_line_path`), instead of the joint straight line between its end points. A blocked or unreachable line becomes a joint-space move (a detour), so the executor no longer runs a line that was not checked. Preset tasks plan the same segments as before.
- **sdk-sim** refuses to start while the arm is moving (controller state 1, or joints changing by more than 1e-4 rad within 0.5 s).
- **Hardware task runs move the TCP in straight lines** (`ufactory_mujoco.tasks.hardware`): `pick-place` / `box-pack` in `sdk-sim` and `real` mode compile every motion after the deploy move into a TCP straight line (IK on the calibrated model, 50 Hz) and stream it with `set_servo_angle_j`, instead of one point-to-point joint move per phase (whose TCP path bowed up to 35 mm off the line). The compiled program is checked before anything moves: line deviation ≤ 0.5 mm, joint speed and acceleration, a 0.02 rad joint-limit margin, and collisions at every sample with the fingers open or closed as commanded (the preflight checks open fingers only, and closed 2F-85 fingertips reach 13 mm lower). `real` now replays the same program in sdk-sim first and refuses to move unless it passes; the stream stops the arm on a tracking error over 0.05 rad, a controller error, warning, pause or stop, or late samples. Gripper actions run in position mode between streams. Reports record `executor: servo_j` (the configured executor as `requested_executor`), `hardware_program` (segments, gripper actions, floor clearance), `hardware_execution` (timing, tracking, measured TCP line deviation), `gripper_status` (Robotiq registers after closing, before and after release) and `object_detected` / `object_held_until_release`.
- **F/T stacking**: a camera stand on an AI1500 now sits on the sensor's output face instead of the arm flange, and Bio Gripper G2 and Robotiq grippers may stack on the sensor.
- **AI1500 sensing origin**: `ft_sensor_site` moves from `+32.0 mm` to `+42.75 mm` above the flange, the torque origin fitted on 24 static poses with 1 kg and 3 kg weights (`ufactory_dynamics_dataset/datasets_ft`, the two agree within 0.05 mm). The output head's CoM sits `+4.19 mm` ahead of it (0 kg fit), and the base CoM and inertia are rebalanced so the sensor stays `0.6 kg` at `+22 mm` with the same total inertia. Static torque RMS against the real sensor: 1 kg 54.1 → 6.4 mNm, 3 kg 144.6 → 15.6 mNm, 0 kg 1.30 → 1.26 mNm. Simulated torques for loads on the sensor change accordingly.
- **Arm on base plate keeps the arm base at the origin**: `<arm>_with_base_plate` and `--base-plate` compositions now place `link_base` at the origin (the controller base frame) and the plate under it at the inverse of the fitted mount, so FK and TCP poses equal the bare arm's. Before, the plate was at the origin and the arm sat at the fit offset (`xarm5`/`xarm6`/`xarm7`: −0.12 / −0.39 mm, `lite6`: +2.99 mm in x). The arm-to-plate geometry is unchanged.
- **Mounting base plates** use the frosted anodized aluminum of the camera stand and Robotiq adapter (genesis `da33fc9`).
- **Arm joint dynamics are injected at runtime** into every model the package loads, composes or exports (`load_model`, `compose_model`, `export_model`, `SimRobot`, `ArmDynamics`, `RailSimulation`, dynamics probes): armature 0.1 → 0.29–1.38 (Lite 6: 0.05 → 0.001–0.17), per-joint damping instead of three classes, and frictionloss 1.0 / 2.0 → 0 by default. The joint values in the bundled MJCF files are unchanged as the legacy baseline (`joint_dynamics=None` keeps them), and an `MjModel` passed in is never modified. Task reports and dynamics results therefore differ numerically from 0.2.0.
- **README** is now a short overview with three feature GIFs; installation, command-line, model and validation details move to `docs/` (English and Chinese), and the project structure to CONTRIBUTING.md.

### Fixed

- Task scenes follow the config: `TaskConfig.scene_spec()` / `scene_path` place the pick-place and box-pack props (cube, target, feed cubes, box) from the config's own task section, so a `--config` layout also moves the collision scene and the simulation instead of changing only the plan. A custom layout is cached as `scene_<task>_<digest>.xml` beside the preset scene.
- The Pinocchio reference URDFs are found in the categorized `ufactory_genesis` asset layout (`assets/urdf/robots/<arm>/`); the reference test fails instead of skipping when a checkout is present.
- `SimRobot` no longer counts a scene prop's free joint as an arm joint when the tool has no actuator.
- Preflight falls back to a lower IK seed when a long tool (Robotiq 2F-140) cannot reach the default seed pose.
- IK on a calibrated xArm 5: a 5-DOF chain that misses a 6D target falls back to position-priority IK and accepts up to 5 mrad of rotation residual (genesis `b501765`); converging solves are unchanged.
- sdk-sim reports write `null` for non-finite evidence values, such as `min_distance_m` when nothing comes within the query margin, instead of failing to write.
- Mounting base-plate collision geoms replace the per-geom `solmix` attribute (removed in MuJoCo 4.1) with `priority="1"`, keeping `solref="0.004 1"` so models compile cleanly on MuJoCo 4.0 and 4.1.

## [0.2.0] - 2026-11-27

Added the UFACTORY AL0700 700 mm direct-drive linear motor (`al0700`) with runtime stacking, drag-chain deformation, and servo controller; integrated Robotiq 2F-85/2F-140 grippers and the 11 mm `robotiq_mounting` adapter with a pure-NumPy controller; enabled Lite 6 depth-camera compositions, 3-hull `link6` collision geometry, and `z = 0` base alignment; and synced explicit inertials and frosted anodized aluminum materials across xArm 5/6/7, UF850, depth cameras, stands, and base plates. All 11 task `config_sha256` hashes, all 10 `--dry-run` reports, and all 4 `lite6` simulation reports remain byte-identical to 0.1.9, while the 16 `xarm5`/`xarm6`/`xarm7`/`uf850` physics reports reflect sub-micrometer deltas from the updated `link_base` inertials.

### Added

- **AL0700 700 mm Direct-Drive Linear Motor (`al0700`)**: added atomic model `ufactory_mujoco/models/al0700` (51 single-sided watertight visual OBJs with sRGB/PBR metallic/roughness materials, 9 convex collision STLs, `20 kg` volume-weighted mass `17.35 kg` fixed / `2.65 kg` carriage, `kp=20000 N/m`, `±160 N`, `1 ms` step, `2 ms` limit time constant) derived from `AL0700(Zero position).STEP` and `ufactory_robot_viewer` (BSD-3-Clause in `NOTICE`); registered `xarm{5,6,7}_with_al0700` (`23` static / `61` composed / `84` total models) and `--linear-motor` dynamic `MjSpec.attach` stacking across compatible grippers, `ft_sensor`, and cameras (rejecting `lite6`, `uf850`, and `base_plate`); implemented `ufactory_mujoco.linear_motor` (`RailConfig`, `RailController`, `DragChain`, `RailSimulation`, `RailViewer`, `move_to_rail_position`), fail-closed `SimRobot` guard, Example `12_linear_motor.py`, and regression tests `tests/test_linear_motor.py`.
- **Robotiq 2F-85, 2F-140, and `robotiq_mounting` 11 mm flange adapter** (synced from `ufactory_genesis`, excluding Hand-E): added atomic models `robotiq_mounting` (`0.118 kg` measured mass with 12 CAD `<site>`s and 2 convex collision STLs), `robotiq_2f_85` (`0..85 mm` jaw gap, `20..235 N`, `0.92 kg`, 14 double-sided OBJs + 11 collision STLs), and `robotiq_2f_140` (`0..140 mm` jaw gap, `10..125 N`, `1.00 kg`, 12 double-sided OBJs + 11 collision STLs) with BSD-3-Clause notice (`licenses/robotiq_ros.LICENSE`); wired runtime composition across `{xarm5,xarm6,xarm7,uf850}_with_robotiq_2f_{85,140}` and `xarm6_with_robotiq_2f_{85,140}_and_d435` (`22` static / `58` composed / `80` total models, with automatic `robotiq_mounting` insertion and `camera_stand` stacking, `init` keyframe for floor-reaching `uf850_with_robotiq_2f_140`, and `lite6` / `ft_sensor` rejection); and implemented pure-NumPy `ufactory_mujoco.robotiq.RobotiqController` (`kp=120, kv=10, ki=160`) + `SimRobot` closed-loop integration and fail-closed `XArmRobot` guard.
- **Lite 6 camera stand and depth camera support** (synced from `ufactory_genesis` `b33810e`): added named recipes `lite6_with_d435` and `lite6_with_gripper_and_d435` (`COMPOSED_MODELS` `46 -> 48`), enabled `compose_model` with `camera_stand` and all 4 cameras across bare Lite 6, `lite6_gripper`, and `lite6_vacuum_gripper` (`+3 mm` flange lift, zero runtime contacts), and guarded incompatible arm/gripper and `bio_gripper_g2` + camera combinations in `_recipe_for()`.

### Changed

- **Unified xArm 5/6/7 and UF850 `link_base` inertials**: updated `link_base` mass, COM, and `fullinertia` in `xarm5.xml`/`xarm6.xml`/`xarm7.xml` from the SolidWorks `Xarm+_P01` assembly (`2.788411 kg`, CoM `(-2.587, -0.269, 103.569) mm`; bare-arm total mass `11.315411 / 12.459411 / 14.572811 kg`) and in `uf850.xml` from `Arm850_P01` (`5.869631 kg`, CoM `(-0.762, -0.044, 117.610) mm`; bare-arm total mass `19.844631 kg`), synced with `ufactory_genesis`. Fixed-base arm joint dynamics remain unchanged.
- **Explicit `camera_stand` and depth camera inertials**: added physical body masses, COM offsets, and `fullinertia` tensors to `camera_stand.xml` (`0.048 kg`), `d405.xml` (`0.058 kg`), `d435.xml` (`0.075 kg`), `gemini_305.xml` (`0.068 kg`), and `zed_x_nano.xml` (`0.075 kg`) matching `ufactory_genesis`.
- **Explicit mounting base plate inertials**: added explicit `<inertial>` blocks to `xarm_base_plate.xml` (`0.3554330342 kg`, 6061 aluminum CAD), `lite6_base_plate.xml` (`0.2431144384 kg`, 6061 aluminum CAD), and `uf850_base_plate.xml` (`1.056 kg`, measured hardware mass with scaled CAD inertia tensor); fixed-base arm dynamics remain invariant.
- **Lite 6 `link6` 3-hull collision & `link_base` Z=0 alignment** (synced from `ufactory_genesis` `e583917`, `634a6d8`): replaced the single `lite6_link6_col_00.stl` hull with three exact convex hulls (`lite6_link6_col_00..02.stl`) preserving near-limit `link4`/`link6` contact detection, shifted `lite6` `link_base_white.obj` and `link_base_gray.obj` vertices `+1.71732 mm` along `+Z` so the visual bottom sits at `z = 0`, and zeroed `BASE_PLATE_MOUNT["lite6"]` Z offset (`0.0`).
- **Camera stand and silver camera housing material** (aligned with `ufactory_genesis` `4f59818`): matched `stand_anodized_aluminum`, `d405_anodized_aluminum`, `d435_anodized_aluminum`, and `gemini_305_anodized_aluminum` to the unified frosted anodized aluminum material (`rgba="0.60 0.62 0.64 1"`, `metallic="0.8"`, `roughness="0.64"`) with satin headlight specular (`0.35 0.35 0.38`) in standalone camera/stand scenes and camera-equipped arm compositions (leaving `zed_x_nano`, optical glass, and F/T-sensor scenes unchanged).

## [0.1.9] - 2026-11-24

Upgraded xArm 5/6/7 link inertials to the official `UJ_BR_2403` parameters, unified xArm meshes on `xarm6` with the production version A base, fixed Bio Gripper G2's flange mount and 11-hull collision geometry, refined Bio Gripper G2 and Gripper G2 visual meshes and materials (including frosted anodized aluminum and translucent inner silicone finger pads), and aligned all standalone gripper display poses flange-up. All 11 task `config_sha256` hashes and `lite6`/`uf850` task reports remain unchanged, while `xarm5`/`xarm6`/`xarm7` task reports reflect the updated inertials and unified `xarm5` collision meshes.

### Changed

- **xArm 5/6/7 link inertials (`UJ_BR_2403`)**: updated `link1..linkN` masses, COM offsets and full inertia tensors in `ufactory_mujoco/models/{xarm5,xarm6,xarm7}/{xarm5,xarm6,xarm7}.xml` from pre-1305 `HT_BR2` defaults to the official `xarm_ros2` `UJ_BR_2403` parameters (`>= 1305` hardware). Offline validation across `xarm5`, `xarm6` and `xarm7` reduces static `S1` gravity L2 residual mean by 91%–95% (to `0.031–0.139 Nm`), and real-hardware 20-pose `S1` validation on `xArm 6` (`XI130505L56A01`, firmware v2.8.2) reduces mean L2 torque error by 84.0% (`0.603 -> 0.097 Nm`). Updated the frozen xArm 6 3 kg payload gravity regression baseline (`ufactory_mujoco/tasks/dynamics.py`, `tests/test_dynamics_validation.py`); joint/actuator parameters (`armature`, `damping`, `frictionloss`, `forcerange`) remain unchanged for separate evaluation.
- **Unify xArm 5/6/7 meshes on `xarm6`** (synced from `ufactory_genesis` `d812529`): `xarm5` now shares all visual OBJs and 22 convex collision STLs with `xarm6` (`link3` includes `xarm6` `link4` placed at `J4 = 0`; `link4`/`link5` use `xarm6` `link5`/`link6`), and `xarm7` shares `link_base` and flange (`link7` ← `xarm6` `link6`). Removed the duplicate `xarm5` and `xarm7` `link_base`/`link7` meshes (~129 MB, 38 files; `DOUBLE_SIDED_COUNT` `51 -> 44`); kinematics and inertials are unchanged.
- **Standalone Bio Gripper G2 display orientation** (synced from `ufactory_genesis` `ebed948`): flipped `bio_gripper_g2_base_link` in `bio_gripper_g2.xml` to `pos="0 0 0.17" quat="0 1 0 0"` (adapter flange facing `+Z`, fingers and `link_tcp` pointing downward at `(0.135, 0, 0.115) m`) and updated `bio_gripper_g2/scene.xml` statistic center to `0.04 0 0.14`; `compose._mount()` now explicitly resets `quat` when mounting tools so arm combinations remain unchanged.
- **Bio Gripper G2 frosted anodized aluminum appearance** (aligned with `ufactory_genesis`): replaced the shared `silver` material in `bio_gripper_g2.xml` with dedicated `bio_g2_anodized_aluminum` (`rgba="0.60 0.62 0.64 1"`, `specular="0.72"`, `shininess="0.16"`, `reflectance="0.03"`, `metallic="0.8"`, `roughness="0.64"`) on `base_silver_vis`, `left_finger_vis`, and `right_finger_vis`, and enabled soft satin headlight specular (`0.35 0.35 0.38`) in `bio_gripper_g2/scene.xml` and composed `<arm>_with_bio_gripper` scenes.
- **Standalone Gripper G2 display orientation & 4-material base split** (synced from `ufactory_genesis`): flipped `xarm_gripper_base_link` in `gripper_g2.xml` to `pos="0 0 0.23" quat="0 1 0 0"` (flange facing `+Z`, fingers and `link_tcp` pointing downward at `(0, 0, 0.0565) m`) and updated `gripper_g2/scene.xml` statistic center to `0 0 0.14` / extent `0.25` with soft satin headlight specular (`0.35 0.35 0.38`, propagated to non-F/T `*_with_gripper` compositions); split `base.obj` into `base_white.obj` (`white`), `base_silver.obj` (`g2_anodized_aluminum`), `base_black.obj` (`black` `+Y` connector cover), and `base_anodized_black.obj` (`g2_anodized_black`, bearing cover `机械手轴承盖 A1` and 4× M3×8 countersunk screws), while keeping mounted arm+G2 kinematics and TCP `(0, 0, 0.1735) m` unchanged.
- **Standalone Vacuum Gripper, Lite6 Gripper & Lite6 Vacuum Gripper display orientation** (aligned with `ufactory_genesis`): flipped the standalone root body to flange-up (`quat="0 1 0 0"`) and centered `scene.xml` framing (`center="0 0 0.14"`) in `vacuum_gripper` (`pos="0 0 0.20"`, `suction_site` at `z = 0.074 m`), `lite6_gripper` (`pos="0 0 0.18"`, `link_tcp` at `z = 0.0964 m`), and `lite6_vacuum_gripper` (`pos="0 0 0.17"`, `suction_site` at `z = 0.109 m`); mounted arm and F/T combinations remain unchanged.
- **Gripper G2 finger inner silicone pads** (synced from `ufactory_genesis`): split `left_finger.obj` / `right_finger.obj` into opaque black finger bodies (`{left,right}_finger_black.obj`, double-sided `inertia="shell"`) and single-sided watertight inner grip pads (`{left,right}_finger_silicone.obj`, bound to translucent `g2_silicone` `rgba="0.92 0.92 0.90 0.75"` `specular="0.45"` `shininess="0.55"` `roughness="0.30"`), keeping vertex bounds and 85-opening kinematics identical across standalone `gripper_g2` and all mounted arm/F/T combinations.

### Fixed

- **Production xArm base and `xarm5` flange**: `xarm6` and `xarm7` `link_base` visual OBJs and `xarm5` `link_base` collision hulls now use the production version A base (flat top at `150.35 mm`, body `Ø95.4 mm`) instead of the prototype version B base (`152.3–152.6 mm`), and `xarm5` `link5` uses the centered `xarm6` `link6` flange mesh (fixing the `1.0 mm` off-axis visual shift). Updated `BASE_PLATE_MOUNT` for `xarm6` and `xarm7` to match `xarm5` (`(-0.00012433, -0.00038722, -0.00001016) m`, yaw `0.000002356 rad`).
- **Bio Gripper G2 flange mount and collision hulls** (synced from `ufactory_genesis` `d812529`): replaced the four per-arm `BIO_GRIPPER_MOUNT` offsets with the single yaw-only xArm-flange mount `((0.022642, 0.000814, 0.002516) m, yaw -0.00628537 rad)` across `xarm5`/`xarm6`/`xarm7`/`uf850`, moving the flange-frame TCP from `(159.7–162.0, -1.9–0, 54.2–55.0) mm` to `(157.6, 0.0, 57.5) mm`; rebuilt all 11 convex collision STLs (1 base + 5 per finger) from the G2 visuals (`bio_gripper_g2.xml` and `tests/fixtures/bio_gripper_g2_movable_visual.urdf`).
- **Bio Gripper G2 adapter plate visual mesh** (synced from `ufactory_genesis` `ebed948`): updated `bio_gripper_g2_base_silver.obj` from `bio_gripper_g2_base.glb` (105,457 vertices / 183,837 faces, doubled with `inertia="shell"`), removing the two protruding M6 mounting screw tips at 135°/-135°, restoring analytic curved surfaces and normals on the outer rim, lugs, fillets, center bore, M6/lug countersinks, and stepped locating-pin hole, and trimming face slivers at hole rims.
- **Gripper G2 flange outer circle, centering boss, and slotted locating pin** (synced from `ufactory_genesis`): rebuilt `base_silver.obj` and `base_black.obj` from the updated 4-primitive `base.glb` with analytic circular surfaces and normals across the `Ø75.0 mm` flange rim, `Ø31.5 mm` centering boss, `R = 3.00 mm` pin hole, `+Y` cover fillets, and the watertight dome-tipped slotted locating pin at `(0, -25) mm` (`r = 2.98 mm`, `z = -4.50..2.00 mm`, `-7.04°` `1.00 × 2.00 mm` slot).

## [0.1.8] - 2026-11-20

The package now stores only atomic MJCF parts; every arm + accessory combination and every pick-place / box-pack scene is assembled at runtime with MuJoCo's native `MjSpec.attach`. Models and configs moved inside the package and the custom build hook is gone. The assembly itself left supported models and numerical results unchanged (all 30 golden task reports and all 11 task `config_sha256` hashes were byte-identical to 0.1.7); the grasp, timing, start-pose and pick-place layout changes below change the pick-place and box-pack simulation reports, and the start pose and layout also change their dry-run reports. The shared pick-place layout changes the xArm 5, xArm 7, UF850 and Lite 6 pick-place `config_sha256`; the other task hashes are unchanged.

### Added

- **Native model assembly (`ufactory_mujoco.compose`)**: one `MjSpec.attach` mounting routine and the data in `ufactory_mujoco/robots.py` (recipes, tool mounting rules, combo keyframes, mount poses, task scene geometry) build all 46 named combinations from 19 atomic parts, plus custom stacks such as arm + base plate + F/T sensor + gripper + D435. Exported XML keeps authored values exactly (`compiler.savecompiled` disabled).
- **`load_model()`**: compiles a model given by name, MJCF path, `MjSpec` or `MjModel`; `SimRobot`, `XArmRobot`, `CollisionChecker`, `ArmDynamics` and `attach_payload` accept the same inputs. `TaskConfig.scene_spec()` and `config.arm_scene_spec()` return scenes in memory.
- **CLI subcommands**: `ufactory-mujoco export-model` (`--list`, custom composition flags, `--copy-meshes`), `export-calibration` and `kinematics-check`, alongside `pick-place`, `box-pack`, `dynamics` and the four `dynamics-*` entry points.
- **Task config presets**: `load_task_config(..., preset=...)`, `get_task_preset()` and `list_task_presets()`, backed by `presets:` in `configs/default.yaml`.

### Changed

- **Models**: `models/` moved to `ufactory_mujoco/models/` and holds 19 atomic part directories (39 XML files including `xarm6/scene_obstacles.xml`, 482 meshes, no symlinks). The five `*_with_gripper` combinations and the ten pick-place / box-pack scenes are generated; task props come from the presets. Mesh and material ids of base-plate and F/T + tool combinations are ordered differently; geometry, physics and rendering are unchanged.
- **Configs**: `configs/` moved to `ufactory_mujoco/configs/`; the ten task overlays are presets in `default.yaml`, which no longer repeat `robot`, `scene` or the default `executor`.
- **Packaging**: `setup.py` and `MANIFEST.in` are removed; `pyproject.toml` ships `models/` and `configs/` as package data, so the wheel layout equals the source layout.
- **Model lookup**: package runs load composites in memory; `resolve_model_path()`, `resolve_arm_scene()` and `TaskConfig.scene_path` (now computed on first use) export them to a cache keyed by installation and model name. `resolve_arm_scene` moved to `ufactory_mujoco.config`; top-level imports are unchanged.
- **Code**: `SimRobot` and `XArmRobot` share their IK and planning helpers through `RobotInterface`; `XARM_IP` is resolved by one helper; robot-key aliases live in `robots.py`.
- **Tests and CI**: the zero-warning compile check of every model runs in pytest; the CI example smoke step keeps only what pytest does not run; docs no longer hard-code model counts.
- **Keyframes and start pose**: `home` is all-zero joints on every model. xArm 5/6/7 combinations, whose tools reach below the floor at zero, add an `init` keyframe equal to `ready`; `SimRobot` and `01_load_and_view.py` start from `init` when present, otherwise from keyframe 0. `SimRobot(start=...)` takes arm joint angles or a TCP pose `(pos, quat)`. Simulated `pick-place` and `box-pack` start every arm with the TCP at `[300, 0, 300]` mm, `RPY = [180, 0, 0]°`; hardware modes start from the measured pose. The xArm 6 combination `ready` now puts the G2 TCP exactly at `(300, 0, 300)` mm (it was 2 mm low).
- **Pick-place layout**: all five arms take the cube from `(300, 0)` mm on the floor to `(300, 300)` mm and lift it to the same TCP height. xArm 5, xArm 7, UF850 and Lite 6 used to have their own spots, and the Lite 6 cube stood on a 20 mm stand. Lite 6 preset: `flange_grasp_z_m` 0.115 → 0.095, `lift_z_m` 0.24 → 0.21, `approach_m` 0.06 → 0.10.
- **Simulation docs and `--help`**: `examples/simulation/README.md` and `README_zh.md` are about a quarter of their former length: one viewer command per example, model names as a pattern, and short start-pose, real-robot and viewer sections. The option tables are gone; `--help` now also describes `--executor`, `--cycles` and `--speed` of `pick-place` / `box-pack` and `--robot`, `--samples` and `--seed` of `dynamics`, and keeps the line breaks of the task descriptions. Commands meant for watching the 3D view no longer pass `--headless`.

### Fixed

- **Gripper G2 grasps**: the finger pads use rigid contacts that take priority over the object's, and the linkage couplings are stiff, so the force-limited servo stops at the object's surface (0.5 mm instead of 3.5 mm penetration per side) with the full calibrated pinch force. Task scenes enable MuJoCo's noslip pass, so a held cube no longer creeps out of the fingers (6.4 mm slip during transport, now 0.02 mm).
- **Pick-place timing**: the arm descends from the task start, which is above the cube, to the grasp in one straight motion without stops (it used to stop above the cube). The jaw closes as soon as the TCP reaches the grasp height, and the lift starts as soon as both pads hold (about 0.45 s after closing instead of 2.5 s).

### Breaking (Internal Submodule Paths)

Top-level imports (`from ufactory_mujoco import ...`) are unchanged, and `load_model` was added. Callers importing internal submodules directly should migrate as follows:

| Removed internal path (0.1.7) | Replacement |
| :--- | :--- |
| `ufactory_mujoco.model_paths` | `ufactory_mujoco.compose` (`resolve_model_path`, `available_models`), `ufactory_mujoco.config` (`resolve_arm_scene`), `ufactory_mujoco.robots` (registry data) |
| `ufactory_mujoco.ik` | `ufactory_mujoco.kinematics` |
| `ufactory_mujoco.collision`, `ufactory_mujoco.path_planning` | `ufactory_mujoco.planning` |
| `ufactory_mujoco.task_geometry` | `ufactory_mujoco.preflight` |
| `ufactory_mujoco.g2_model`, `ufactory_mujoco.g2_controller` | `ufactory_mujoco.g2` |
| `ufactory_mujoco.bio_g2_model`, `ufactory_mujoco.bio_g2_controller` | `ufactory_mujoco.bio_g2` |
| `ufactory_mujoco.tasks.{_reporting,_motion,_command}` | `ufactory_mujoco.tasks._common` |
| `ufactory_mujoco.dynamics.{poses,runtime}` | `ufactory_mujoco.dynamics.profiles` |
| `ufactory_mujoco.dynamics.{reference,probe}` | `ufactory_mujoco.dynamics.backends` |
| `ufactory_mujoco.dynamics.plot` | `ufactory_mujoco.dynamics.report` |
| `ufactory_mujoco.data/` resources | `ufactory_mujoco/models/`, `ufactory_mujoco/configs/`; licenses in `.dist-info/licenses/` |

### Removed

- `models/*_with_gripper/` (15 XML files, 10 symlinks) and the 41 other static combination directories; `configs/{pick_place,box_pack}/`.
- `setup.py`, `MANIFEST.in`, `_build_support.py`, `scripts/gen_kinematics_params.py` (use `ufactory-mujoco export-calibration`).
- `dynamics-hardware-check --include-stress` and the stress pose plumbing; the stress pose set was always empty.
- `BioGripperG2Model`, the test-only Gripper G2 joint constants (`G2_JOINT_NAMES`, `G2_ARMATURE`, `G2_DAMPING`, `G2_FRICTIONLOSS`, `G2_MIMIC_SOLREF`, `G2_MIMIC_SOLIMP`), five unused aliases in `dynamics.analysis`, `ft_sensor.SENSOR_INTERNAL_HZ`, `xarm6_default_dynamics_configs` and `HoldTimeSeriesSample`.

## [0.1.7] - 2026-11-19

Integrated the UFACTORY AI1500 6-axis force/torque sensor (`ft_sensor`) and three official mounting base plates (`*_base_plate`), expanding `models/` from 44 to 65 model directories (141 XMLs, 482 canonical meshes) with zero modifications to existing models, and hardened hardware safety gates, trajectory/kinematics planners, API input validation, and package governance.

### Added

- **Force/Torque Sensor (`ft_sensor`)**: 13 new MJCF model directories (`ft_sensor` plus `{xarm5,xarm6,xarm7,uf850}_with_ft_sensor`, `*_with_ft_sensor_and_gripper`, and `*_with_ft_sensor_and_vacuum_gripper`) using 15 double-sided visual OBJs (`inertia="shell"`), stainless-steel adapter ring (`part_02`) and fastener materials, `<headlight specular="0.55 0.57 0.6"/>` scene lighting, and a convex collision STL hull (total `mass=0.6 kg` split into `0.45 kg` base + `0.15 kg` floating output head at `CoM +3.87 mm` ahead of the `+32.0 mm` sensing site `ft_sensor_site`, `+58.6 mm` output face, `timestep="0.001"`).
- **Sensor Reader & `SimRobot` / `XArmRobot` Integration**: `ufactory_mujoco.ft_sensor` (`AI1500Reader`, `FTSensorReader`, `SensorReading`, `apply_ft_sensor_wrench`, `clear_ft_sensor_wrench`, `is_hardware_ft_sensor_enabled`, `read_hardware_ft_sensor_config`, `read_hardware_ft_sensor`), re-exported from `ufactory_mujoco`, providing `200 Hz` (`5`-step) IEEE-754 `fp32` sampling, real-hardware `+applied` polarity, dual `raw` / `ext` (dynamically gravity- and zero-compensated) channels, optional hardware-calibrated noise (`noise_std="calibrated"`, `RAW_NOISE_STD`, `EXT_NOISE_STD`), and `±400 N / ±20 Nm` overrange / `±600 N / ±30 Nm` overload tracking. `SimRobot` attaches `AI1500Reader` automatically (`has_ft_sensor`, `ft_sensor`, `ft_sensor_reading`, `get_ft_sensor_reading()`, `reset_ft_sensor()`, `zero_ft_sensor()`); `XArmRobot` adds read-only F/T config/reading APIs (avoiding `SERVO_R16B` state-reset queries) and fail-closed bare-arm preflight/motion gates across `XArmRobot`, `tasks.dynamics`, and `dynamics` CLI when a controller reports an enabled F/T sensor.
- **Simulation Example 11**: `examples/simulation/11_force_torque_sensor.py` demonstrating dual-channel (`raw`/`ext`) baseline and `+applied` wrench verification across all 13 `ft_sensor` models plus strictly read-only live hardware F/T sampling (`--ip <ROBOT_IP> --gripper ft_sensor`).
- **Mounting Base Plates (`base_plate`)**: 8 new MJCF model directories (`{xarm,uf850,lite6}_base_plate` and `{xarm5,xarm6,xarm7,uf850,lite6}_with_base_plate`) with CAD-derived visual STLs (`group=2`), hole-filled convex collision prism STLs (`group=3`), top mounting planes at `z=0`, scene floors at `-thickness` (`-8 / -10 / -5 mm`), long edges parallel to base `Y` (with the two-chamfered long side of `xarm_base_plate` facing base `+X`), and least-squares mounting-hole alignments (`< 0.01 mm` fit residual).
- **Public API, Hardware Telemetry & Safety Controls**: exported `__version__` (`"0.1.7"`), `quat_error`, and `clear_ft_sensor_wrench` from `ufactory_mujoco`; exposed `SimRobot` public helpers (`step`, `step_hook`, `n_arm_actuators`, `has_viewer`, `viewer_is_running`, `sync_viewer`, `gripper_actuator_id`, `gripper_ctrl_range`, `gripper_qpos`, `gripper_wait_duration`); added `ControllerConfigSnapshot` / `restore_controller_config()`, `--no-return-home`, and `--gripper` hardware preflight support across `dynamics-hardware-check` and `ufactory-mujoco dynamics`; and added real-gripper telemetry fields (`gripper_actuated`, `commanded_grasp_gap_m`, `measured_grasp_gap_m`, `object_grasped_inferred`) to `--mode real` task reports.
- **Licenses & Tests**: added `licenses/ufactory_robot_viewer.LICENSE` (BSD-3-Clause) and Sections 5–6 in `NOTICE`; added `tests/test_ft_sensor.py`, `tests/test_base_plates.py`, and regression tests across `test_hardware_safety.py`, `test_dynamics_suite.py`, `test_trajectory.py`, `test_kinematics.py`, `test_preflight.py`, and `test_installable_tasks.py`.

### Changed

- Updated `pyproject.toml` version to `0.1.7` with `[tool.pytest.ini_options] pythonpath = ["."]` and bumped `ufactory_mujoco/__init__.py:__version__` to `"0.1.7"`, updated `ufactory_mujoco/robots.py` (`{xarm5,xarm6,xarm7,uf850}` F/T gripper registries while keeping `_PICK_PLACE_DIRS` unchanged), and updated `tests/test_all_models.py` (`65` models and `ft_sensor*` downward `ready` checks) and `tests/test_converted_assets.py` (`DOUBLE_SIDED_COUNT = 51`).
- Modularized `ufactory_mujoco/dynamics/cli.py:cli_hardware_check` (reducing cyclomatic complexity and deduplicating `DynamicsSample` construction), added DOF-mismatch validation (`exit 2`) in `dynamics-report-compare`, added a `141`-XML zero-warning compilation step in `.github/workflows/ci.yml`, and updated `scripts/accept_installed.py` (`>= 141` XMLs, `>= 482` meshes, `7` licenses, read-only checks for `xarm6_with_ft_sensor_and_gripper` / `xarm6_with_base_plate`, and directory/file permission restoration in `finally`).
- Updated simulation examples (`02`, `03`, `04`, `06`, `07`, `09`, `11`) to use public `SimRobot` interfaces, CWD-independent `MODELS_ROOT` paths, explicit CLI argument validation, and non-zero exit self-checks; updated `README.md`, `README_zh.md`, `examples/simulation/README.md`, and `examples/simulation/README_zh.md`.
- Note on golden task reports: all 10 `pick-place` and `box-pack` `--dry-run` preflight reports are byte-identical to `0.1.6`, and all 30 task reports remain byte-identical across Python `3.12`/`3.13`/`3.14` and MuJoCo `4.0.0`/`4.0.1`; the 20 simulation task reports reflect minor numeric refinement (`<= 0.5 mm`, e.g. `xarm7` `pick-place` `place_error_mm` improved from `3.02 mm` to `2.65 mm`) from the body-frame SLERP and deterministic `qpos0` IK seeding fixes below.

### Fixed

- **Hardware safety gates**: `tasks.dynamics` hardware preflight and shadow streams now start from measured `q_now` instead of all-zero `home` and block unmodeled non-zero `tcp_load`/`tcp_offset` or enabled F/T sensors when `--gripper` is omitted; `dynamics-hardware-check --hold-current-only` is strictly read-only (mutually exclusive with `--dry-run`/`--clear-tcp-offset`); `Ctrl-C` halts immediately via `stop()` (`set_state(4)`) without unpreflighted `return_home`, and normal exit runs collision preflight before returning home; `dynamics-sim-collision-check` requires `--confirm-real`; `XArmRobot` validates joint limits, single-step servo deltas, and trajectory start/peak-velocity bounds, flushes `sdk-sim` queues before leaving simulation mode, and stops motion cleanly in `close()`; `kinematics_validation` avoids firmware `get_inverse_kinematics()` queries that could latch `warn_code=14`; and `preflight` checks non-base floor contacts instead of globally ignoring `"world"`.
- **Planning & kinematics**: `plan_cartesian_line` now uses body-frame right-multiplied `conj(quat0) * quat1` SLERP (eliminating world-frame orientation drift), copies and normalizes input quaternions without mutating caller arrays, and marks adjacent IK jumps (`> 0.5 rad`) with `ok=False`; `plan_ptp_quintic` and `plan_ptp_lspb` reject non-finite parameters and infeasible `duration < t_min`; `JointTrajectory` validates non-empty finite non-decreasing timestamps; `manipulability` restricts singular-value calculation to ancestor-chain DOFs so mounted grippers and free bodies no longer force zero manipulability; `SimRobot` with `q=None` syncs `data.qpos` and `plan_cartesian_trajectory` slices output to `n_arm` columns; `_flange_tcp_offset` seeds IK deterministically at `model.qpos0`; and `preflight` refines collision stepping (`_CHECK_RES = 0.02 rad`).
- **API & CLI validation**: Gripper G2 / Bio Gripper G2 automatically resume their last positive speed after `speed_percent=0` pause commands; `SimRobot` and `ArmDynamics` reject `NaN`/`Inf` and out-of-range inputs; `config.py` rejects `bool` values in numeric YAML fields and merges multi-level overlays; and task CLIs return exit code `2` on `--robot` vs `--config` conflicts, task/scene mismatches, or hardware `dynamics --robot all`.

### Hardware Validation

- **xArm 6 + Gripper G2 + 8 mm base plate** (firmware `v2.8.0`, Python `3.14.6`, MuJoCo `4.0.1`): read-only `kinematics_validation`, `--hold-current-only`, and `dynamics --gripper gripper_g2 --mode real-read-only` (`max static residual 0.658 Nm`, `err/warn = 0/0`); `sdk-sim` `dynamics`, `pick-place`, and `dynamics-sim-collision-check` (`<= 0.000004 rad` physical drift, full controller load/offset/collision config restoration); single-cycle `--mode real` `dynamics` (`arrival_error_rad = 0.0`) and empty-grasp `pick-place` (`21.94 mm` closed / `83.8 mm` open, `final_joint_error_rad = 4.94e-07`, `err/warn = 0/0`); and compound-rotation `plan_cartesian_line` round-trip (`+80 mm Y, +50 mm Z`, `+0.35 rad Z + 0.15 rad X`: `sdk-sim` `2e-06 rad` drift, `--mode real` `0.1882 mm / 0.0435°` outbound and `0.1909 mm / 0.044°` return arrival error, `0.0007 mm` max lateral deviation, `err/warn = 0/0`).
- **xArm 6 + AI1500 F/T Sensor** (firmware `v2.8.0`, Python `3.14.6`, MuJoCo `4.0.1`): 6-pose static gravity calibration (`0.150 kg` floating head mass, `<= 0.013 N / 0.00124 Nm` static residual, `200 Hz` IEEE-754 `fp32` polling, calibrated `RAW_NOISE_STD`/`EXT_NOISE_STD`); bare-arm `--mode sdk-sim` blocked (exit `1`); `--gripper ft_sensor` `real-read-only` (`1.758 Nm` max static delta) and `sdk-sim` (`272` samples, `7.43e-5 rad` max joint error, `0.043 mm` max EE error, `8e-6 rad` physical drift); and `11_force_torque_sensor.py --ip` read-only live sampling (`86` samples over `0.5 s`, `err/warn = 0/0`, `state=2` preserved).

## [0.1.6] - 2026-11-17

Integrated `ufactory_genesis`-aligned Schema v4 dynamics validation and real-robot static torque verification into the public `ufactory_mujoco.dynamics` subpackage and console scripts, enforced a `<= 40 °/s` hardware dynamics speed ceiling, and validated bare-arm hardware runs across all five arm families (xArm 5, xArm 6, xArm 7, Lite 6, and UF850).

### Added

- `ufactory_mujoco.dynamics` subpackage (preserving `ArmDynamics` and `attach_payload` exports at both `ufactory_mujoco` and `ufactory_mujoco.dynamics`), adding Schema v4 validation dataclasses, five-arm 20-pose expansion (`configs/dynamics_validation_pose.yaml`), closed-loop MuJoCo PD-hold probing, independent `MujocoRneaReference` / optional `PinocchioReference` oracles, L1/L2a/L2b/L3a/L3b static diagnostics, PD tracking-saturation gating, `RealRobotSession` safety checks, CSV/JSONL/`_torque.png` reporting (gracefully skipping plots when `matplotlib` is absent), and `python -m ufactory_mujoco.dynamics <subcommand>` CLI.
- Four `ufactory_genesis`-aligned console scripts in `pyproject.toml`: `dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, and `dynamics-report-compare`.
- Shared port-502 calibration extraction helpers in `ufactory_mujoco.calibration` (`robot_name_from_firmware`, `fetch_kinematics_bytes`, `decode_kinematics_payload`, `DegenerateCalibrationError`, `export_kinematics_calibration`), reused by both `scripts/gen_kinematics_params.py` and `python -m ufactory_mujoco.dynamics export-calibration`.
- `tests/test_dynamics_suite.py` covering five-arm 20-pose simulation regressions, Schema v4 cross-repo CSV/JSONL compatibility, mocked `RealRobotSession` safety gates, `<= 40 °/s` speed-ceiling enforcement, `xarm_ros2`-aligned port-502 decode and `xarm5` degeneracy skip tests (`exit 2`), optional `PinocchioReference` cross-engine checks, and `default_validation_poses` joint-limit bounds.

### Changed

- Enforced a hard `<= 40 °/s` (`0.6981 rad/s`, `MAX_DYNAMICS_MOVE_SPEED_RAD_S`) joint speed ceiling via `validate_dynamics_move_speed` across `dynamics-hardware-check`, `dynamics-sim-collision-check`, `RealRobotSession.move_to`, `XArmRobot(..., max_joint_speed_rad_s=...)`, and `ufactory-mujoco dynamics --mode sdk-sim`/`real`.
- Updated `scripts/accept_installed.py` to track the 12th packaged YAML (`configs/dynamics_validation_pose.yaml`) and smoke-test `dynamics-sim-check`, `dynamics-hardware-check --dry-run`, and `dynamics-report-compare` under read-only wheel installations.
- Updated `.gitignore` to ignore local `reports/` and per-unit `calibrations/*.yaml` exports (retaining the tracked `calibrations/xarm6_kinematics_L56A01.yaml` test fixture).

### Fixed

- `ufactory_mujoco.calibration`: aligned `decode_kinematics_payload` directly with `xarm_ros2` (removing the legacy `abs(value) > 1.0 -> /= 1000.0` heuristic) and raised `DegenerateCalibrationError` so `export_kinematics_calibration` skips non-physical `> ±2.0 m` port-502 parallel-axis packets (e.g. `xarm5`) cleanly with exit code `2` and directs users to `--nominal-model` without writing invalid YAMLs.
- `ufactory_mujoco.kinematics_validation`: adjusted `default_validation_poses("lite6")["pose_b"]` (`J3 = 0.6 rad`) to stay within Lite 6's `joint3` range `[-0.061087, 5.23599] rad`, aligned `default_validation_poses("uf850")["ready"]` (`[0.0, -0.5, 0.0, 0.0, 0.5, 0.0]`) with `ufactory_genesis` / runtime defaults, and aligned `ik_ok` with the declared `1.0 mm` / `0.5°` tolerance on both MuJoCo and controller FK reprojections so singular wrist poses (`home`) do not fail solely on the inner solver's `0.1 mm` polish flag.

### Hardware Validation

- **xArm 5** (bare flange, firmware `v2.8.2`, `--nominal-model`, Python `3.14.6`, MuJoCo `4.0.1`): controller internal simulation self-collision check `20/20 PASS` (`0.000002 rad` physical drift); full 20-pose hardware static torque check `20/20 PASS` (`torque_l2` error `0.520–0.780 Nm`, mean `0.622 Nm`, L2a/L2b/L3a/L3b all `20/20 pass`).
- **xArm 6** (bare flange, firmware `v2.8.0`, Python `3.14.6`, MuJoCo `4.0.1`): controller internal simulation self-collision check `20/20 PASS` (`0.000000 rad` physical drift); full 20-pose hardware static torque check `20/20 PASS` (`torque_l2` error `0.470–0.765 Nm`, mean `0.619 Nm`, L2a/L2b/L3a/L3b all `20/20 pass`).
- **xArm 7** (bare flange, firmware `v2.8.2`, Python `3.14.6`, MuJoCo `4.0.1`): standard FK/IK validation `PASS` (FK `<= 0.0003 mm`, IK `<= 0.095 mm`), controller internal simulation self-collision check `20/20 PASS` (`0.000004 rad` physical drift); full 20-pose hardware static torque check `20/20 PASS` (`torque_l2` error `0.816–3.303 Nm`, mean `1.750 Nm`, L2a/L2b/L3a/L3b all `20/20 pass`).
- **Lite 6** (bare flange, firmware `v2.8.2`, Python `3.14.6`, MuJoCo `4.0.1`): standard FK/IK validation `PASS` (FK `<= 0.649 mm`, IK `<= 0.660 mm`), controller internal simulation self-collision check `20/20 PASS` (`0.000080 rad` physical drift); full 20-pose hardware static torque check `20/20 PASS` (`torque_l2` error `0.028–0.156 Nm`, mean `0.094 Nm`, L2a/L2b/L3a/L3b all `20/20 pass`).
- **UF850** (bare flange, firmware `v2.8.100`, Python `3.14.6`, MuJoCo `4.0.1`): standard FK/IK validation `PASS` (FK `<= 0.854 mm`, IK `<= 0.871 mm`), controller internal simulation self-collision check `20/20 PASS` (`0.000004 rad` physical drift); full 20-pose hardware static torque check `20/20 PASS` (`torque_l2` error `0.086–0.569 Nm`, mean `0.240 Nm`, L2a/L2b/L3a/L3b all `20/20 pass`).

## [0.1.5] - 2026-11-16

Full-precision visual meshes, multi-arm RealSense D435 assemblies, Lite 6 joint PD tuning, end of MuJoCo 3 support, and a smaller public API. Task reports for xArm 5/6/7 and UF850 are byte-identical to 0.1.4; Lite 6 simulation task reports reflect the tighter Cartesian line tracking.

### Breaking

- `ufactory_mujoco` exports 39 names instead of 84. Lower-level helpers stay importable from their submodules, for example `from ufactory_mujoco.preflight import preflight_pick_place` or `from ufactory_mujoco.grippers import gap_to_position`.
- Gripper API on `RobotInterface`, `SimRobot` and `XArmRobot`:

  | 0.1.4 | 0.1.5 |
  | :--- | :--- |
  | `get_measured_gripper_gap()` | `get_gripper_gap(measured=True)` |
  | `set_gripper_command(mm, ...)` | `set_gripper_gap(mm / 1000, ...)` |
  | `SimRobot.get_gripper_control_output()` | `SimRobot.gripper_control_output` (property) |
  | `SimRobot.get_gripper_contact_forces(body)` | `grippers.gripper_object_contact_forces_n(model, data, spec, body)` |
  | `SimRobot.tcp_jacobian(q)` | `kinematics.pose_jacobian(model, data, site, q)` |

- Removed helpers: `kinematics.pose_error`, `kinematics.condition_number` (use `np.linalg.cond(pose_jacobian(...))`), `path_planning.path_length`, `bio_g2_model.bio_g2_physics_summary`, `bio_g2_model.MASS_KG`, `bio_g2_model.BIO_G2_PHYSICS_PROFILE`, `bio_g2_model.bounded` (use `g2_model.checked`), `preflight.PACK_PHASES`, and `XArmRobot.get_controller_tcp_pose`.
- The `assets` extra is removed.

### Changed

- MuJoCo 3 is no longer supported: the requirement is `mujoco>=4,<5` (was `>=3.15,<5`). Tested with MuJoCo 4.0.0 and 4.0.1 on Python 3.12–3.14.
- Consolidated `ufactory_mujoco/resource_paths.py` into `ufactory_mujoco/model_paths.py`, inlined task config JSON hashing into `ufactory_mujoco/config.py`, and merged `scripts/check_distribution.py` into `scripts/accept_installed.py --check-dist`.
- Asset conversion and MJCF generation tools (`build_all_mjcf.py`, `build_camera_mjcf.py`, `convert_glb_to_obj.py`, `fix_g2_base_meshes.py`, `make_double_sided_objs.py`) are now maintained outside the public tree. `models/` stays the published output; `scripts/` keeps `accept_installed.py` and `gen_kinematics_params.py`.
- Pick-and-place and box-packing share one `Mover` helper for Cartesian moves and preflight detours.
- Updated `xarm5`, `xarm7`, and `uf850` combination `ready` keyframes (and `02_joint_control.py` presets) to exact Gripper G2 `(300, 0, 300) mm` downward IK poses (`RPY = (180°, 0°, 0°)`), eliminating wrist roll tilt on `xarm5`/`xarm7` and raising `uf850_with_gripper` `ready` floor clearance from `4.9 mm` to `185.5 mm`.
- Tuned Lite 6 joint position actuator PD gains (`J1–3`: `kv 200 -> 80`; `J4–6`: `kp 40/80/40 -> 160/320/160`, `kv 8/16/8 -> 6.4/12.8/6.4`) to a uniform `0.04 s` time constant, reducing Cartesian line tracking deviation in `pick-place` and `box-pack` from `6–26 mm` to `<= 0.13 mm` with zero overshoot.

### Fixed

- Creases on xArm 5/6/7, UF850 and Lite 6: dark bands at joints and polygonal outlines on rounded edges. The 0.1.3 decimation reduced rounded surfaces to a few faces and smoothed normals across creases, and MuJoCo's classic renderer flattens any corner normal more than 36.9° from its face normal. The arm and accessory visual meshes are restored to full upstream tessellation; their vertices match the ufactory_genesis v0.3.6 GLBs within 1.4e-8 m.
- Holes in the Gripper G2 housing, and smaller see-through patches on the Bio Gripper G2, vacuum gripper and arm end parts. MuJoCo culls back faces, and the converter oriented the faces of open and thin-walled parts wrongly. 36 visual OBJs are now double-sided: each face has a reversed twin with a negated normal, the equivalent of glTF `doubleSided`. Their `<mesh>` elements declare `inertia="shell"`.

### Added

- Asset tests: visual OBJ size band, a limit on the area drawn with flattened normals, and double-sided OBJs with `inertia="shell"`.
- Seven RealSense D435 arm assemblies (`{xarm5,xarm6,xarm7,uf850}_with_d435` and `{xarm5,xarm7,uf850}_with_gripper_and_d435`, 14 XMLs reusing existing meshes via relative symlinks), plus regression tests locking D435's human-eye upright view and base `Y-` (flange `+Y`) USB-C port orientation across all eight xArm/UF850 D435 assemblies.

### Removed

- `scripts/optimize_visual_objs.py`.
- `requirements-lock-mujoco3.txt` and the MuJoCo 3 CI job.
- Remaining RL-only scenes and interfaces (`models/*/scene_reach.xml`, `"reach"` in `SCENES`, `ReachWorkspace`, `RobotProfile`, `robot_profile`, `ROBOT_PROFILES`, `ScalarG2Controller`, and `ufactory_mujoco._hashing`).
- Unreferenced Lite 6 gripper collision meshes (`finger1.stl`, `finger2.stl`), the `models/gripper_g2/source/` upstream GLB/STL/URDF snapshot (keeping the 85-pose reference CSV in `tests/fixtures/`), and historical xArm 6 comparison scripts (`scripts/compare_dynamics_xarm6.py`, `scripts/compare_torque_xarm6.py`).

### Documentation

- Root READMEs (`README.md`, `README_zh.md`): added Python/MuJoCo/License/CI badges and a supported Python (3.12–3.14) / MuJoCo (4.x) version matrix with `venv` and `conda` setup examples, fixed the broken table columns in `README_zh.md`, updated the wheel filename example to `0.1.5`, and removed stale `UFACTORY_GENESIS_ROOT` / `DracoPy` references.
- Simulation READMEs (`examples/simulation/README.md`, `README_zh.md`): corrected model coverage for `02_joint_control.py` (30 arm/combo models) and `04_gripper_control.py` (19 jaw-gripper models), added multi-arm D435 and `ufactory-mujoco` examples, restructured `08_dynamics.py` notes and the real-robot / `sdk-sim` section, and split the CLI option reference into task/hardware vs script-specific tables.

## [0.1.4] - 2026-11-13

Cleanup and governance release. It removes the reinforcement-learning part and publishes the 0.1.3 asset changes, which were not released on their own. Models, meshes, task configs and task reports are byte-identical to 0.1.3.

### Added

- `CONTRIBUTING.md`, `SECURITY.md` and `CODE_OF_CONDUCT.md`.
- "Commands by Model" and "Viewer Controls" sections in the simulation READMEs, in English and Chinese. They replace the Chinese-only `docs/visual_command_guide.md`.

### Changed

- Dependencies are declared only in `pyproject.toml`. `requirements.txt`, `requirements-rl.txt` and `requirements-assets.txt` are removed; the two lock files remain. The `assets` extra is now `trimesh`, `coacd` and `pymeshlab` (`xacro` is no longer used).
- `scripts/accept_installed.py` and the CI smoke tests cover the Bio Gripper G2 and vacuum gripper models.

### Removed

- Reinforcement learning: the `ufactory_mujoco.rl` package (reach and pick-and-place environments, checkpoint contracts), `examples/rl/`, the scripts `train_reach_rl.py`, `train_pick_place_rl.py` and `measure_reach_workspace.py`, the `rl` extra, the RL tests and the `rl` CI job. The scripted pick-and-place and box-packing tasks are not affected.
- `scripts/build_model.py`, an unreferenced script that drafted the xArm 6 MJCF from `xarm_ros`.

### Fixed

- `02_joint_control.py` started combinations without their own preset (Bio Gripper G2, vacuum gripper and camera combinations) from the bare arm's all-zero pose, with the tool inside the floor, and its UF850 demo pose pushed Gripper G2 47 mm into the floor. Combinations now start from their own `ready` keyframe and the UF850 demo pose is raised.

## [0.1.3] - 2026-11-12

Asset synchronization with ufactory_genesis v0.3.6, released as part of 0.1.4. Collision geometry, Bio Gripper G2 and Lite 6 gripper dynamics and all visual meshes changed, so task reports differ from 0.1.2.

### Added

- xArm vacuum gripper (`vacuum_gripper`, 0.61 kg, 33 convex collision pieces) and its combinations `xarm5/xarm6/xarm7/uf850_with_vacuum_gripper`.
- Bio Gripper G2 combinations for xArm 5, xArm 7 and UF850 (`<arm>_with_bio_gripper`).
- Calibrated Bio Gripper G2 model and servo (`bio_g2_model.py`, `bio_g2_controller.py`): 71–150 mm gap with speed and force settings, used by `SimRobot`, `XArmRobot` and `04_gripper_control.py`.

### Changed

- Arm collision geometry: 111 convex STL pieces (17–27 per arm) replace one convex hull per link, and `link_base` has explicit inertial parameters.
- Gripper G2: the base collision shape is split into 10 convex pieces and the locating pin stays within its 3 mm radius. This removes the overlap with the camera bracket.
- Bio Gripper G2: calibrated 0.79 kg dynamics (was 0.4125 kg) and 5 convex collision pieces.
- Lite 6 gripper: jaw gap 20–38 mm, two-box finger collision shapes and a ±3 N drive (`kp 700`, `kv 20`). The Lite 6 pick-and-place and box-packing tasks use a 30 mm, 17 g cube, and box packing also passes with `servo_j`.
- Visual OBJ meshes were decimated with a crease-preserving quadric edge collapse, from 548.92 MB to 89.54 MB (5.64 M to 1.34 M faces). The wheel shrinks from 102 MiB to 36 MiB and its installed resources from 566 MiB to 128 MiB. A full test run now peaks at about 3 GB of memory instead of 7 GB.

## [0.1.2] - 2026-11-11

Depth camera and camera bracket models. Existing robot XMLs, meshes, task configs, task reports, and RL checkpoint hashes are byte-identical to 0.1.1.

### Added

- Four depth camera models (`d405`, `d435`, `gemini_305`, `zed_x_nano`), the UFACTORY mounting bracket (`camera_stand`), four bracket assemblies (`camera_stand_with_{d405,d435,gemini_305,zed_x_nano}`), and four xArm 6 + Gripper G2 + bracket + camera assemblies (`xarm6_with_gripper_and_{d405,d435,gemini_305,zed_x_nano}`), generated via `scripts/build_camera_mjcf.py` (13 new model directories, 26 XMLs, 189 canonical STL meshes).
- Split anodized-aluminum housing and glossy optical-glass visual meshes (`group=2`), box and 175-piece convex-prism collision geometry preserving the bracket's 34.5 mm center bore (`group=3`, `mass=0`), and mounting / screw-hole `<site>` frames (`group=4`).
- `licenses/realsense_ros.LICENSE` (Apache-2.0 for RealSense D405/D435 visual meshes) and updated `NOTICE` / `pyproject.toml` license metadata.
- `tests/test_camera_models.py` verifying binary STL bounds against vendor specs, collision probes, screw-hole alignment (`<= 0.055 mm`), visual-mesh mounting-plane clearance, flange clearance partitioning, and full-stroke Gripper G2 finger clearance.

### Fixed

- `SimRobot` now resets keyframeless passive models (`nkey == 0`) with `mj_resetData` instead of raising `FatalError: invalid keyframe index 0`, so `04_gripper_control.py` cleanly exits with code `2` on passive accessories.

## [0.1.1] - 2026-11-11

MuJoCo 4.0 support: no new features and no change to the simulation code. On MuJoCo 3.15 and 3.16, task reports are byte-identical to 0.1.0.

### Changed

- The MuJoCo requirement is `>=3.15,<5` (was `>=3.15,<4`). Tested with 3.15.0, 3.16.0, 3.17.0 and 4.0.0 on Python 3.12–3.14.
- `requirements-lock.txt` pins MuJoCo 4.0.0 (`mujoco`, `mujoco-core`, `mujoco-studio`). `requirements-lock-mujoco3.txt` holds the MuJoCo 3.16.0 set. CI runs the tests with both.
- RL benchmarks now come from policies retrained on MuJoCo 4.0.0 with the published recipes: reach succeeds on 97.1–100 % of two 512-target groups per arm, pick-and-place on 1000 of 1000 held-out episodes. Checkpoints are interchangeable between MuJoCo 3.16 and 4.0: those trained on MuJoCo 3 keep their success rates on 4.0.0 (pick-and-place 98.5 % against 98.1 %).
- Results on MuJoCo 4.0.0 differ numerically from 3.16.0 in 19 of the 30 reference task reports (placement error by at most 1.0 mm). Exit codes and task outcomes are the same, and the scripted expert still succeeds in 64 of 64 episodes.

### Fixed

- `provenance.json` records the MuJoCo version when only `mujoco-core` is installed.
- CI steps that pipe their output through `tee` now fail when the command fails.

### Documentation

- README: how to upgrade an existing environment from MuJoCo 3 to MuJoCo 4 (uninstall first), the two lock files, and a note that results differ between MuJoCo versions.

## [0.1.0] - 2026-11-10

Cleanup release: no new features. Simulation behaviour, task reports and checkpoint hashes are unchanged.

### Removed

- `scripts/migrate_pick_place_checkpoint.py` and the v1 checkpoint migration path. v1 pick-and-place checkpoints (46-dim observations) are rejected; retrain with the current recipe.
- `scripts/seed_sensitivity_experiment.py` (server-specific experiment driver).
- Deprecated aliases and unused helpers: `XArm6ReachEnv` and `XArm6PickPlaceEnv` (use `ReachEnv` and `PickPlaceEnv`), `rl.TARGET_LOW`/`TARGET_HIGH`, `ForceCurvePoint`, `gap_to_drive`, `calibration.sha256_file`, `gripper_g2_gap_m_to_sdk_pos_mm`, `GRIPPER_G2_JOINT_VELOCITY_RAD_S`, `rl.write_artifact_inventory`.
- Internal planning notes (`docs/internal/`) are no longer tracked.

### Changed

- RL evaluation helpers moved to `ufactory_mujoco.rl.evaluation` (new: `pick_place_env_kwargs`). `examples/rl/*/evaluate.py` are thin command-line wrappers and still re-export these names.
- Shared helpers: `tasks/_motion.py` (pick-place and box-pack motion), `_hashing.py` (SHA-256), `grippers.GRIPPER_ACTUATOR_NAMES`.
- Runtime error messages are in English. Preflight phase names, which are report keys, are unchanged.
- `ScalarG2Controller` is exported from `ufactory_mujoco`.
- Tests run with `pytest` (`pip install -e ".[test]"`); `tests/test_batch9_hardware_safety.py` is now `tests/test_hardware_safety.py`. Ruff settings live in `pyproject.toml`, and CI has a lint job.
- RL benchmarks were re-measured on MuJoCo 3.16.0 with the same checkpoints; success rates moved by at most 0.2 percentage points.

### Fixed

- `SimRobot()` without a model path loads `MODELS_ROOT/xarm6/scene.xml`, so it works from an installed wheel and honours `UFACTORY_MUJOCO_MODELS`.
- Documentation errors: Gripper G2 speed/force defaults (100 %), `--ip` default (`XARM_IP`), viewer shortcuts, `01 --headless` behaviour, reach observation sizes.

### Documentation

- READMEs rewritten with a quick start, supported robots and tasks, environment variables, how to obtain RL weights (they are not distributed), and known limitations. Option tables added for the RL scripts.

## [0.0.9] - 2026-10-30

- Calibrated Gripper G2 linkage, force table and servo; updated G2 assets for the standalone gripper and the four arm combinations.
- RL pick-and-place v2: model-hash contract, 70-dim observations, randomized spawns, pure PPO trained from scratch.

## [0.0.8] - 2026-10-28

- Five-arm dynamics validation (`ufactory-mujoco dynamics`), self-contained wheel and sdist with the `ufactory-mujoco` commands, CI on Python 3.12–3.14.
- RL recipes and checkpoint contracts, first RL pick-and-place, `XArmRobot` with per-unit calibration, `sdk-sim` and the `--confirm-real` safety gate.

## [0.0.7] - 2026-10-21

- RL reaching for all five arms with the 5 mm success criterion.
- Arm registry and strict YAML task configs, gripper gap commands with bilateral contact checks, five-arm pick-and-place with preflight and `--dry-run`, five-arm box packing.

## [0.0.6] - 2026-10-15

- Examples split into `simulation/` and `rl/`; kinematics, dynamics and RRT-Connect obstacle-avoidance examples.

## [0.0.5] - 2026-10-14

- RL TCP reaching for xArm 6 (Gymnasium environment and PPO training).

## [0.0.4] - 2026-10-13

- Trajectory planning, xArm 6 + Gripper G2 pick-and-place, dynamics validation.

## [0.0.3] - 2026-10-12

- Rigid-body dynamics module and a static cross-check against a real xArm 6 with a 3 kg payload.

## [0.0.2] - 2026-10-12

- Movable Gripper G2 and Bio Gripper G2 models.

## [0.0.1] - 2026-10-10

- MJCF models for Lite 6, xArm 5/6/7, UF850 and their grippers.
