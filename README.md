# ufactory_mujoco

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![MuJoCo](https://img.shields.io/badge/mujoco-4.x-lightgrey) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![CI](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml)

[English](README.md) | [中文](README_zh.md) · [Changelog](CHANGELOG.md)

MuJoCo simulation suite for UFACTORY robots (Lite 6, xArm 5/6/7, UF850), grippers, depth cameras, force/torque sensor, mounting base plates, and AL0700 700 mm linear motor: detailed MJCF models, kinematics and dynamics tools, motion planning, scripted manipulation tasks, and a gated interface to a real xArm.

## Quick Start

Requires Python **3.12–3.14** (see [Installation](#installation)).

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python -m pip install -e .
python examples/simulation/01_load_and_view.py --model xarm6_with_gripper --pose ready
```

Without a display, run a task headless: `ufactory-mujoco pick-place --robot xarm6 --headless`.

## Features

- **Models**: all five arms, seven end effectors (including Robotiq 2F-85 and 2F-140 via the 11 mm `robotiq_mounting` flange adapter), four depth cameras, camera bracket, AI1500 6-axis force/torque sensor (`ft_sensor` with deterministic `200 Hz` `AI1500Reader`), mounting base plates (`*_base_plate`), and the AL0700 700 mm direct-drive linear motor (`al0700` for xArm 5/6/7, supporting dynamic accessory stacking and runtime drag-chain visual linkage via `linear_motor.py`). Only the atomic parts are stored as MJCF (`ufactory_mujoco/models/`); every arm + accessory combination and task scene is assembled at runtime with MuJoCo's native `MjSpec.attach` (`compose.py`), including custom multi-accessory stacks and static export via `ufactory-mujoco export-model`. Visual meshes and multi-convex collision shapes stay separate; Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 use calibrated dynamics and rate-limited position/force servos (`g2.py`, `bio_g2.py`, `robotiq.py`).
- **Kinematics and planning**: FK, Jacobians, damped least-squares IK, quintic/LSPB/spline trajectories, Cartesian lines, collision checking, and RRT-Connect (`kinematics.py`, `trajectory.py`, `planning.py`).
- **Dynamics**: mass matrix, gravity/Coriolis, inverse/forward dynamics, payloads, five-arm motion validation (`tasks/dynamics.py`), and `ufactory_genesis`-aligned Schema v4 static torque validation (`dynamics-sim-check`, `dynamics-sim-collision-check`, `dynamics-hardware-check`, `dynamics-report-compare` in `dynamics/`).
- **Scripted tasks**: cube pick-and-place and box packing for five arm/gripper pairs, with preflight (joint limits, penetration, RRT-Connect detours) and JSON reports (`tasks/`, `preflight.py`).
- **Real robot**: `XArmRobot` is read-only by default; motion needs a per-unit calibration, controller checks, and `--confirm-real`. `sdk-sim` replays trajectories in the controller's built-in simulator (`xarm_robot.py`, `calibration.py`, `safety.py`).

## Supported Robots and Tasks

| Arm | Built gripper models | `pick-place` / `box-pack` | `dynamics` |
| :--- | :--- | :--- | :---: |
| `lite6` | `lite6_gripper`, `lite6_vacuum_gripper` | with `lite6_gripper` | yes |
| `xarm5` | `gripper_g2`, `bio_gripper_g2`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper` | with `gripper_g2` | yes |
| `xarm6` | `gripper_g2`, `bio_gripper_g2`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper` | with `gripper_g2` | yes |
| `xarm7` | `gripper_g2`, `bio_gripper_g2`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper` | with `gripper_g2` | yes |
| `uf850` | `gripper_g2`, `bio_gripper_g2`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper` | with `gripper_g2` | yes |

Named models cover 5 bare arms, 7 end effectors (`gripper_g2`, `bio_gripper_g2`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `lite6_gripper`, `lite6_vacuum_gripper`), the `robotiq_mounting` flange adapter, 4 depth cameras (`d405`, `d435`, `gemini_305`, `zed_x_nano`), camera stands, the AI1500 F/T sensor, mounting base plates (`{xarm,uf850,lite6}_base_plate`), the AL0700 linear motor (`al0700` and `xarm{5,6,7}_with_al0700`, plus `--linear-motor` dynamic accessory stacks), and arm + accessory combinations. `ufactory-mujoco export-model --list` prints every name. Load a model with `01_load_and_view.py --model <name>`, or export a standalone MJCF directory with `ufactory-mujoco export-model <name> --out-dir <dir>`; model names are explained in [examples/simulation/README.md](examples/simulation/README.md#models).

`--gripper` selects another task gripper on xArm 5/6/7 and UF850: `robotiq_2f_85` and `robotiq_2f_140` (pick-place and box-pack, all modes); `bio_gripper_g2` and `vacuum_gripper` (pick-place `--mode dry-run`/`sdk-sim`/`real` only, empty grasps without grasp physics; `--vacuum-hardware-version 1|2`). Real controllers accept every task gripper the arm carries; each run is gated by the unit's calibration, the controller TCP, the preflight and program checks, and the sdk-sim replay. Combinations run on real arms so far: Gripper G2 pick-place and box-pack (firmware v2.8.0) and Robotiq 2F-85 pick-place (v2.8.2) on xArm 6, Bio Gripper G2 pick-place and Gripper G2 box-pack (v2.8.2) on xArm 7, and vacuum pick-place on xArm 5 (v2.8.2, vacuum hardware version 1; four single-cycle empty-grasp runs, suction switching confirmed on site).

## Installation

| Component | Supported range | Verified versions | Notes |
| :--- | :--- | :--- | :--- |
| **Python** | **3.12, 3.13, 3.14** (`>=3.12`) | `3.12.13`, `3.13.13`, `3.14.6` | Covered by CI and release checks; **Python ≤ 3.11 is unsupported**; Python ≥ 3.15 is untested |
| **MuJoCo** | **≥ 4.0, < 5** | `4.0.0`, `4.0.1` | MuJoCo 3.x is no longer supported from `v0.1.5` |
| Core deps | `numpy>=2.0,<3`, `scipy>=1.14,<2`, `pyyaml>=6.0,<7` | see `requirements-lock.txt` | Installed automatically with `pip install -e .` |
| `.[test]` (optional) | `pytest>=8` | — | Needed only to run the unit test suite |
| `xarm-python-sdk` (optional) | matching controller SDK | — | Needed only for `--mode sdk-sim` / `real` / `real-read-only`, `dynamics-hardware-check` / `dynamics-sim-collision-check`, and calibration export |
| `matplotlib` (optional) | `>=3.8` | — | Optional; generates `_torque.png` comparison plots in `dynamics-hardware-check` (skipped when absent) |

The visual meshes are large, so clone with `--depth 1`. Create an isolated environment with `venv` or `conda`:

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco

# Option A: venv (Python 3.12 / 3.13 / 3.14)
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e .

# Option B: conda (Python 3.12 / 3.13 / 3.14)
conda create -n ufactory python=3.14 -y && conda activate ufactory
python -m pip install -e .
```

`requirements-lock.txt` pins the exact versions verified in CI (MuJoCo 4.0.0).

**Upgrading an existing environment from MuJoCo 3 to MuJoCo 4**: MuJoCo 4 splits its Python package into `mujoco-core`, `mujoco-studio` and `mujoco`. Upgrading in place (`pip install -U mujoco`) leaves a broken installation, and `import mujoco` then fails with an error about missing `mujoco-core` bindings. Uninstall first:

```bash
pip uninstall -y mujoco && pip install "mujoco>=4,<5"
```

If the environment is already broken, repair it with `pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio`. New environments are not affected.

**Wheel**: [GitHub Releases](https://github.com/DanielWang123321/ufactory_mujoco/releases) from v0.1.0 on include a self-contained wheel with all models, scenes, task configs and licenses bundled. Install it with `pip install ufactory_mujoco-<version>-py3-none-any.whl`; the `ufactory-mujoco` and `dynamics-*` commands then run from any directory. Build one yourself with `python -m build`.

## Command-Line Tasks

```bash
ufactory-mujoco pick-place --robot xarm6
ufactory-mujoco box-pack --robot lite6 --cycles 3
ufactory-mujoco dynamics --robot all --headless --report reports/dynamics.json
ufactory-mujoco export-model xarm6_with_ft_sensor_and_gripper --out-dir exported/xarm6_ft_g2
ufactory-mujoco export-calibration <ROBOT_IP> --output-dir calibrations
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP> --calibration calibrations/xarm6_kinematics_<SN>.yaml
ufactory-mujoco ft-sensor status --robot xarm6 --ip <ROBOT_IP>
```

- `export-calibration` identifies the per-unit joint origins from the controller's own forward kinematics (read-only, about 140 FK queries; the arm does not move) and checks them on 100 held-out poses (1 mm / 0.5°). `--source register8` copies the port-502 register block instead, which is wrong on xArm 5, UF850 and Lite 6.
- `ft-sensor` reads and controls a real AI1500: `status`, `enable`, `disable`, `zero`, and `identify-load`, `admittance-test`, `force-test` (these move the arm and need `--confirm-real`). The control loops run in the controller; the command only configures them and always returns the sensor to mode 0. `force-test --fz` is the force the arm applies along tool Z: the default −2 N backs the tool off toward the flange in free air, and a positive value presses against a surface ahead of the tool.
- Real runs check the controller model (`device_type`) and compare its TCP offset with the selected tool (10 mm / 2°; `real` refuses a mismatch, `sdk-sim` warns).
- `--dynamics-profile {compensated,raw}` and `--dynamics-calibration <YAML>` select the arm joint dynamics for `pick-place` / `box-pack` simulation, `export-model`, and the `dynamics-*` checks (see Model Notes). `dynamics-hardware-check --torque-source current` compares motor current × `kt_output` instead of the controller's estimated torque, judging only the part outside a ±frictionloss band at standstill; the reports keep the measured torque and add the band, band use and outside-band torque per joint, and `dynamics-report-compare` refuses to compare reports of different torque sources. Hardware runs with `--torque-source current` also record the read-only port-30000 250 Hz stream during pose-to-pose moves (`--save-rt30000` saves the raw `.npz`) and output an informational motion-segment check (per-joint rigid / +damping / full-model RMS, Coulomb ratio to `frictionloss`, and pos/neg model bias in the console and JSONL).

- `python -m ufactory_mujoco <command>` is equivalent. Examples `05`, `08` and `10` run the same code.
- `pick-place`, `box-pack` and `dynamics` open the viewer; `--headless` runs them without it.
- `COMMAND --help` lists the options.
- `--dry-run` only runs the preflight and never steps physics.
- Exit codes: `0` success, `1` runtime, preflight, safety-gate, missing model resource (`UFACTORY_MUJOCO_MODELS`), or report failure, `2` invalid arguments or configuration (including task/scene mismatch).
- `--report` paths are relative to the current directory; parent directories are created.
- Hardware modes (`--mode sdk-sim` / `real`, and `real-read-only` for `dynamics`) need `--ip` (or `XARM_IP`) and a matching `--calibration` YAML. `real` also needs `--confirm-real`. `sdk-sim` and `real` run one cycle only.
- In `sdk-sim` and `real`, `pick-place` and `box-pack` move the TCP in straight lines: after a point-to-point move from the measured pose, every motion is solved by IK on the calibrated model and streamed at 50 Hz with `set_servo_angle_j` (`executor: servo_j` in the report, whatever `--executor` says). `real` first replays the same stream in sdk-sim and refuses to move unless it passes; the report adds `hardware_program`, `hardware_execution`, `gripper_status` and `object_detected` / `object_held_until_release`.
- `--base-plate` (config `base_plate: true`) stands the `pick-place` / `box-pack` arm on its UFACTORY base plate (xArm 5/6/7: 8 mm, UF850: 10 mm, Lite 6: 5 mm). The arm base stays at the origin, the controller's base frame; the floor and the props move down by the plate thickness, and so do the task heights (`flange_grasp_z_m`, `lift_z_m`, `box_rim_z_m`, the release height), which count from the table. Use it only with the plate fitted: without the plate the model table lies below the real one. `sdk-sim` and `real` print the setting and the table height at the start, and their reports record `base_plate` and `table_z_mm`; `sim` and `dry-run` reports record them when the plate is on.

| Environment variable | Effect |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | Use another model tree instead of the bundled or repository models |
| `XARM_IP` | Default controller IP for hardware modes |
| `MUJOCO_GL` | Linux OpenGL backend (`egl`, `osmesa`); not needed for `--headless` |

## Platform Notes

- **macOS**: start GUI examples with `mjpython` (shipped with `mujoco`), e.g. `mjpython examples/simulation/01_load_and_view.py`. `--headless` works with plain `python`.
- **Windows**: the viewer works with plain `python`.
- **Headless Linux**: `--headless` needs no display or OpenGL; do not set `MUJOCO_GL` for it. With `01_load_and_view.py` it only loads the model and prints a summary. `MUJOCO_GL=egl` needs `libegl1`, `MUJOCO_GL=osmesa` needs `libosmesa6`. To open the viewer on a server without a display, use `xvfb-run -a python examples/simulation/01_load_and_view.py`.

## Documentation

| Topic | Document |
| :--- | :--- |
| Simulation examples `01`–`12`, model names, start poses, hardware commands, viewer controls | [examples/simulation/README.md](examples/simulation/README.md) ([中文](examples/simulation/README_zh.md)) |
| Contributing, security policy, code of conduct | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| Release history | [CHANGELOG.md](CHANGELOG.md) |

## Running Tests

```bash
python -m pip install -e ".[test]"
python -m pytest tests
ruff check .                      # lint as in CI (pip install ruff)
```

Tests that need optional packages (`trimesh`, `pinocchio`, `DracoPy`) or maintainer-only source snapshots are skipped automatically when absent.

## Known Limitations

- The 20-pose static torque comparison (`dynamics-hardware-check`, default `--torque-source estimated`, aligned with `ufactory_genesis` Schema v4, hardware joint speed capped at `<= 40 °/s`) compares against the **controller's estimated torque** (read via SDK `get_joint_states` / `get_joints_torque`, the same firmware signal as `Estimated Joint Torques` in bytes 229–256 of controller [TCP port 30000](https://docs.supportarticle.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port.html#_1-port-30000)). By controller design, at standstill this output is the firmware's built-in gravity model including the configured payload (changing the payload setting shifts it directly while motor current does not change), so the L2 errors and `UJ_BR_2403` A/B re-validations below check agreement between this package's rigid-body model and the firmware model rather than an independent physical torque measurement. Bare-arm comparisons across all five arm families under Python 3.14.6 and MuJoCo 4.0.1: one xArm 5 (firmware v2.8.2, `--nominal-model`; 20/20 PASS, L2 torque error 0.520–0.780 Nm — controller port-502 `0x08` returns degenerate parallel-axis kinematics, so the register-based export (now `--source register8`) skipped with exit code `2`, and the nominal MJCF matches static torques while carrying `~2.6–4.2 mm` Cartesian FK difference vs controller POE; re-validated on `XF130505D43A02` with `UJ_BR_2403` inertials, the vacuum gripper and the controller-FK calibration: 18 poses (the two zero poses put the tool into the floor), L2 torque error 0.026–0.244 Nm, mean 0.096 Nm, against 0.514–0.762 Nm with the genesis v0.3.11 inertials), one xArm 6 (firmware v2.8.0; 20/20 PASS, L2 torque error 0.470–0.765 Nm; re-validated on `XI130505L56A01`, firmware v2.8.2, with updated `UJ_BR_2403` inertials: 20/20 PASS, L2 torque error 0.029–0.183 Nm, mean 0.097 Nm), one xArm 7 (firmware v2.8.2; 20/20 PASS, L2 torque error 0.816–3.303 Nm; re-validated on `XS130510D43A04`, firmware v2.8.100, with `UJ_BR_2403` inertials and the controller-FK calibration: 20/20 PASS, L2 torque error 0.127–0.453 Nm, mean 0.244 Nm, against 0.823–3.197 Nm with the genesis v0.3.11 inertials), one Lite 6 (firmware v2.8.2; 20/20 PASS, L2 torque error 0.028–0.156 Nm), and one UF850 (firmware v2.8.100; 20/20 PASS, L2 torque error 0.086–0.569 Nm); the 3 kg payload static torque comparison (≤ 2.5 %) was likewise read from `get_joints_torque()` in a single historical run.
- Measured physical torque validation uses motor current (`dynamics-hardware-check --torque-source current`, matching `arm.currents` and `actual_current` in bytes 201–228 of port 30000), run on one bare xArm 6 (`XI130505L56A01`, firmware v2.8.2): 20/20 PASS. At every hold, motor current × `kt_output` lay within ±frictionloss of the reference gravity (at most 84 % of the band; per-joint RMS 0.38–0.94 Nm), so at standstill the check bounds the torque only to that band. `arm.currents` (rich report, about 5 Hz) matched the 250 Hz port-30000 `actual_current` within 7 mA. On the moves between poses recorded at 250 Hz, `ArmDynamics.expected_torque(source="current")` matched the measured torque with 0.32–0.91 Nm RMS per joint (rigid-body torque alone: 2.1–9.2 Nm; 0.21–0.82 Nm after lag alignment and 20 Hz `actual_qdd` filtering). `dynamics-hardware-check --torque-source current` now runs this port-30000 motion-segment check automatically as informational output only; pass/fail thresholds await real-robot runs on xArm 5/7, Lite 6, and UF850.
- The vacuum grippers (`lite6_vacuum_gripper`, `vacuum_gripper` and their arm combinations) are static models without a suction model; on a real controller `XArmRobot.set_suction` drives the TGPIO outputs. They, standalone cameras, `camera_stand*`, `<arm>_with_d435`, `ft_sensor`, `<arm>_with_ft_sensor`, `robotiq_mounting`, `*_base_plate`, `<arm>_with_base_plate`, `al0700`, and `xarm*_with_al0700` have no jaw actuator, so `04_gripper_control.py` rejects them (exit code `2`). `XArmRobot` drives Robotiq 2F-85/2F-140 (status check with communication-timeout re-reads, activation without reset, register position commands); real task runs accept them on every arm that carries them (see Supported Robots and Tasks). `SimRobot` rejects AL0700 linear-motor models (`ValueError`); use `RailSimulation` / `RailController` (`12_linear_motor.py`).
- AL0700 linear motor (`al0700`): compatible exclusively with `xarm5`, `xarm6`, and `xarm7` (mutually exclusive with `*_base_plate`; `lite6` and `uf850` are rejected). Dynamics allocate the official `20 kg` total mass by convex volume (`17.3515 kg` fixed assembly, `2.6485 kg` carriage) with bounding-box inertials and uncalibrated servo parameters (`kp=20000 N/m`, `dampratio=1`, peak `±160 N`, `1 ms` step, `2 ms` soft-limit time constant; thermal and `62 N` continuous-thrust limits are not modeled). The CAD geometry keeps its `107.02 mm` mounting height (vs `114.6 mm` datasheet) without scaling, and drag-chain `part_35` is visual-only (unverified ~`920 mm` chain length, no link-level dynamics); universal XML loaders do not execute runtime drag-chain deformation.
- Depth camera and `camera_stand` models provide visual geometry, mounting/screw-hole `<site>`s (`group=4`), approximate collision geometry (`group=3`), and explicit body masses/inertias (`camera_stand`: `48 g`, `d405`: `58 g`, `d435`: `75 g`, `gemini_305`: `68 g`, `zed_x_nano`: `75 g`), with no MuJoCo `<camera>` optical sensor.
- The `ft_sensor` models represent the UFACTORY AI1500 (`0.6 kg` total split into `0.45 kg` fixed base and `0.15 kg` floating output head at `CoM +4.19 mm` ahead of the `+42.75 mm` sensing site `ft_sensor_site` (the torque origin measured on a real AI1500 with 1 kg and 3 kg weights), `+58.6 mm` output face, `1 ms` physics / `200 Hz` IEEE-754 `fp32` sampling, `±400 N / ±20 Nm` overrange, `±600 N / ±30 Nm` overload) with real-hardware polarity (`+` = external wrench applied onto the output face), dual `raw` (floating head + downstream gravity) and `ext` (dynamically gravity- and zero-compensated) channels, optional calibrated noise (`noise_std="calibrated"`), and `XArmRobot` read-only hardware bridge + fail-closed `--gripper ft_sensor*` preflight gates (avoiding `SERVO_R16B` queries); hysteresis, crosstalk, thermal drift, and controller low-pass filter dynamics are not modeled. Lite 6 (`lite6`) has no `ft_sensor` combinations. Bio Gripper G2 and Robotiq stack on the sensor in custom compositions (`--ft-sensor --gripper ...`), and a camera stand sits on the sensor's output face.
- Backend semantics (`RobotInterface`): `SimRobot.move_tcp` interpolates a straight Cartesian line with SLERP, whereas `XArmRobot.move_tcp` solves endpoint IK and moves in joint space (`XArmRobot.move_joints` is capped by `max_joint_speed_rad_s`, and `SimRobot(..., wait=False)` skips only the trailing `settle`); use `plan_cartesian_trajectory` + `execute_trajectory` when identical straight-line Cartesian paths are required across simulation and hardware. For Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140, `speed_percent=0` pauses jaw motion while holding contact preload, and subsequent calls omitting `speed_percent` automatically resume at the last positive speed.
- Mounting base plates (`*_base_plate`) use hole-filled convex collision prisms (`group=3`) for solid mounting-clearance simulation; visual meshes (`group=2`) retain all through-holes and slots, so collision probes are not suitable for simulating bolts passing through plate holes. In `<arm>_with_base_plate` and `--base-plate` compositions, `link_base` stays at the origin (the controller base frame), so FK and TCP poses equal the bare arm's; the plate sits under it at the inverse of the least-squares fit of its mounting holes and surface (plate offset `xarm5`/`xarm6`/`xarm7`: `Δx ≈ +0.12 mm`, `Δy ≈ +0.39 mm`; `lite6`: `Δx ≈ -2.99 mm`).
- Task reports are byte-identical on MuJoCo 4.0.0 and 4.0.1; other MuJoCo versions can change results numerically.

## Project Structure

```text
calibrations/              Per-unit kinematic calibration YAML (serial-bound, SHA-256 fingerprinted)
ufactory_mujoco/
  models/                  Atomic MJCF parts with their meshes, and the xarm6 obstacle scene
  configs/                 Task and validation configs: default.yaml (with per-task/arm presets),
                           dynamics_validation_pose.yaml, joint_dynamics.yaml (arm joint dynamics profiles)
  sim_robot.py             SimRobot: physics stepping, joint/TCP/gripper/FT-sensor control, viewer
  xarm_robot.py            XArmRobot: real xArm, read-only unless motion is approved
  robot_interface.py       Common interface of SimRobot and XArmRobot
  robots.py                Model registry data: arms, composite recipes, mounting data
  compose.py               MjSpec.attach assembly, task scenes, model loading and export
  config.py                Strict YAML task configs, presets, and content hashing
  calibration.py           Per-unit calibration, model patching, TCP/flange transforms
  joint_dynamics.py        Arm joint dynamics profiles, per-unit dynamics calibration, runtime injection
  safety.py                Hardware safety gate and sdk-sim replay
  kinematics_validation.py Read-only FK/IK comparison with the controller
  ft_sensor.py             AI1500 6-axis F/T sensor 200 Hz reader and local wrench helper
  linear_motor.py          AL0700 700 mm linear motor controller, drag-chain deformation, and RailSimulation/RailViewer
  g2.py                    Gripper G2 linkage model, force table, and vectorized position/force servo
  bio_g2.py                Bio Gripper G2 calibrated model and rate-limited position/force servo
  robotiq.py               Robotiq 2F-85 / 2F-140 linkage model, datasheet curve, and position/force servo
  grippers.py              Gripper specs, gap mapping, finger contact checks and forces
  preflight.py             Grasp geometry and pick-place/box-pack preflight with RRT-Connect detours
  kinematics.py            FK, Jacobians, manipulability, and DLS IK
  trajectory.py            JointTrajectory, quintic/LSPB, spline, Cartesian line
  planning.py              Collision/clearance queries, RRT-Connect, and path shortcutting
  dynamics/                Mass matrix, gravity/Coriolis, inverse/forward dynamics, payload, and Schema v4 torque validation CLI (`dynamics-*`)
  tasks/                   pick-place, box-pack and dynamics commands (sharing _common.py)
  cli.py, __main__.py      `ufactory-mujoco` / `python -m ufactory_mujoco` entry point
  viewer.py                Passive viewer with Linux GLFW/X11 handling
examples/simulation/       Examples 01–12
scripts/                   Distribution and installed-wheel verification (`accept_installed.py`)
tests/                     Test suite (pytest)
```

## Model Notes

- Kinematics and inertia come from the official UFACTORY definitions ([xarm_ros](https://github.com/xArm-Developer/xarm_ros), [xarm_ros2](https://github.com/xArm-Developer/xarm_ros2), [ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis)); xArm 5/6/7 (`>= 1305`) link inertials use the official `UJ_BR_2403` parameter set.
- Arm joint armature, damping and frictionloss are injected at runtime from `ufactory_mujoco/configs/joint_dynamics.yaml` (the same values as `ufactory_genesis` `07b6d83`, identified from measured motor currents with the official `kt_output` = motor kt × gear ratio). `compensated` (default) uses the physical armature and damping with zero frictionloss, because the controller servo compensates dry friction; `raw` adds the physical Coulomb frictionloss. A per-unit calibration YAML (schema v1, the `ufactory_genesis` format, bound to one robot model and full serial number) overrides armature and damping, and frictionloss under `raw` only. `load_model`, `compose_model`, `SimRobot`, `ArmDynamics`, `RailSimulation`, the dynamics checks and `export-model` apply it; the joint values in the bundled MJCF files are the legacy baseline, so load models through the package or export them to get the profile. To compare with hardware, the controller's estimated torque excludes firmware friction (rigid body + armature, `ArmDynamics.expected_torque(..., source="estimated")`; at standstill it is the firmware gravity model output including the configured payload), while motor current × `kt_output` also contains damping and Coulomb friction (`source="current"`). In MuJoCo replays of the 40 s excitation runs recorded in `ufactory_genesis` on one xArm 5, xArm 6, xArm 7 and UF850, `raw` predicts motor current 40–63 % better than the legacy MJCF values, while `compensated` does not.
- Actuator parameters follow [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) conventions; Lite 6 joint PD gains are tuned to a uniform `0.04 s` time constant for accurate Cartesian line tracking, while Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 use calibrated servo models.
- Visual meshes (`group=2`, `contype=0 conaffinity=0`) and collision meshes (`group=3`) are kept separate. Camera and bracket mounting frames and screw holes are exposed as `<site>` elements in `group=4` (D435 includes a `0.055 mm` normal clearance so its ROS visual mesh stays outside the bracket plane; mounted `d435` assemblies orient the camera for a human-eye upright view with its USB-C port on flange `+Y` / base `Y-` in tool-down poses).

## License

Code: MIT (see `LICENSE`). Robot and accessory models include assets derived from UFACTORY (`xarm_ros`, BSD-3-Clause; `ufactory_genesis`, MIT; `ufactory_robot_viewer`, BSD-3-Clause), Robotiq ROS (`robotiq-ros`, BSD-3-Clause), Intel RealSense ROS (`realsense-ros`, Apache-2.0), and published Orbbec / Stereolabs / UFACTORY mechanical CAD; see `NOTICE`.
