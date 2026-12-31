[English](README.md) | [中文](README_zh.md) · [Package](../README.md) · [README](../../README.md)

# Dynamics and Torque Validation

Rigid-body dynamics utilities (`ArmDynamics`), runtime joint dynamics injection (`joint_dynamics.py`), 20-pose torque validation CLIs (`dynamics-*`), and hardware torque validation records.

## Runtime Joint Dynamics

Arm joint armature, damping, and frictionloss are injected at runtime from `ufactory_mujoco/configs/joint_dynamics.yaml` (the same values as `ufactory_genesis` `07b6d83`, identified from measured motor currents with the official `kt_output` = motor kt × gear ratio):

- **`compensated` (default)**: uses the physical armature and damping with zero frictionloss, because the controller servo compensates dry friction.
- **`coulomb`**: adds the physical Coulomb frictionloss.
- **Per-unit calibration YAML** (bound to one robot model and full serial number): overrides armature and damping, and frictionloss under `coulomb` only. Never loaded implicitly—opt in via `--dynamics-calibration <path|filename|auto>` (or `XARM_DYNAMICS_CALIBRATION`), with bare filenames and `auto` searched in `--dynamics-calibration-dir` → `XARM_DYNAMICS_CALIBRATION_DIR` → `./calibrations` → `<repo>/calibrations` (`dynamics_calibration_<SN>.yaml`, `<arm>_dynamics_<SN>.yaml`, `<arm>_dynamics_<SN[-6:]>.yaml`) and strictly validated against the robot key and known SN (`auto` requires `--ip` or a kinematic calibration YAML on `dynamics-{sim,hardware}-check`, or `--calibration <kinematics.yaml>` on `pick-place`/`box-pack`/`dynamics` simulation; offline `export-model` accepts an explicit path or bare filename only).
- **Injection scope**: `load_model`, `compose_model`, `SimRobot`, `ArmDynamics`, `RailSimulation`, the `dynamics-*` checks, `pick-place`/`box-pack`/`dynamics` simulation, and `export-model` apply this selection. The joint values stored inside the bundled MJCF files are the legacy baseline, so load models through the package or export them with `export-model` to obtain the active joint-friction mode.
- **Hardware torque definitions**: the controller's estimated torque excludes firmware friction (rigid body + armature, `ArmDynamics.expected_torque(..., source="estimated")`; at standstill it is the firmware gravity model output including the configured payload), while motor current × `kt_output` also includes damping and Coulomb friction (`source="current"`).
- **40 s excitation replays**: in MuJoCo replays of the 40 s excitation runs recorded in `ufactory_genesis` on one xArm 5, xArm 6, xArm 7, and UF850, `coulomb` predicts motor current 40–63% better than the legacy MJCF values, while `compensated` does not.

## Verification CLI

Use these standalone `dynamics-*` commands for 20-pose static-torque, controller-sim self-collision, and port-30000 motor-current validation (for self-contained MuJoCo dynamics checks or single-trajectory `sdk-sim` / `real` task runs, use `ufactory-mujoco dynamics` in [Package README](../README.md#command-line-interface)).

| Command | Purpose | Dynamics flags | Calibration / safety checks |
| :--- | :--- | :--- | :--- |
| `dynamics-sim-check` | Same-model MuJoCo consistency checks (`mujoco-rnea`) | `--joint-friction`, `--dynamics-calibration`, `--dynamics-calibration-dir` | Simulation only; defaults to nominal MJCF, optional `--calibration` (or `--ip` auto-sync) |
| `dynamics-sim-collision-check` | Controller internal sim check without moving physical joints | Not accepted | Requires `--confirm-controller-sim`; does not write tool/dynamics config (leaves `tcp_offset`, `tcp_load`, `gravity_direction`, `report_tau_or_i` unchanged; rejects `--clear-tcp-offset` with exit `2`); switches sim mode, self-collision, and ready/stop as needed; fails closed on exit readback change/error |
| `dynamics-hardware-check` | Real 20-pose torque check (joint speed capped at `<= 40 °/s`) | `--joint-friction`, `--dynamics-calibration`, `--dynamics-calibration-dir` | Read-only bare-arm precheck (`is_simulation_robot=False`, F/T off, `tcp_load` mass & CoM `0`, `tcp_offset=0`, `world_offset=0`, `gravity_direction=[0, 0, -1]`, `report_tau_or_i=0` for `estimated` or readable `arm.currents` for `current`; never writes tool/dynamics config, rejects retired `--clear-tcp-offset` / `--clear-tcp-load` with exit `2`, and fails closed on exit readback drift); aborts if pose 1 fails; refuses unsafe `return_home()`; `--dry-run` computes MuJoCo PD hold torques without connecting to hardware; `--confirm-real` required for hardware motion |
| `dynamics-report-compare` | Compare two JSONL/CSV validation reports | Not accepted | Refuses to compare reports with different `--torque-source` |

- **Calibration lookup (`dynamics-*-check`)**: explicit `--calibration` (alias `--kinematics-yaml`) overrides lookup; otherwise when `--ip` is set, read-only controller FK auto-sync runs and compares/writes `<repo>/calibrations/<robot>_kinematics_<SN>.yaml`. Pure offline simulation defaults to the nominal MJCF model.
- **Motor-current mode (`dynamics-hardware-check --torque-source current`)**: compares motor current × `kt_output` instead of controller estimated torque, judging only the part outside a `±frictionloss` band at standstill. Reports retain the measured torque and add the band, band use, and outside-band torque per joint. Hardware runs also record the read-only port-30000 250 Hz stream during pose-to-pose moves (`--save-rt30000` saves the raw `.npz`) and print an informational motion-segment check (per-joint rigid / +damping / full-model RMS, Coulomb ratio to `frictionloss`, and pos/neg model bias in the console and JSONL).

### Reading the static checks

`--reference-backend auto` selects `mujoco-rnea`. It loads the same arm MJCF in a separate MuJoCo instance and clears armature, damping and friction. **L2b** compares the PD hold with gravity at the simulated angles `q_actual`. **L3a** compares the mass matrices there after subtracting the simulated armature. Both checks can pass with the same incorrect link parameters on both sides.

**L3b** compares gravity at the measured angles `q_real` with the raw hardware torque. In current mode L3b counts only the excess outside `G(q_real) ± frictionloss`. **L1** and the joint report use the PD hold as their band center. JSONL keeps the command `q`, simulated `q_actual` and measured `q_real` in radians. Simulation-only runs omit L3b. Older reports used simulated angles for L3b and may lack `q_real`.

The NumPy tests cross-check the algorithms using the same MJCF. Separate tests compare each moving link's mass, center of mass and inertia tensor with the [pinned xarm_ros2 data](../../tests/fixtures/arm_inertial_reference.yaml). This detects changes from the published parameters. It cannot establish the physical parameters of a particular arm.

## Static Torque Validation (Estimated)

> **Historical Snapshot Context**: The initial bare-arm readings below were collected against pre-`UJ_BR_2403` (`HT_BR2` / `ufactory_genesis v0.3.11`) inertials under Python 3.14.6, MuJoCo 4.0.1, and the noted firmware versions, before `UJ_BR_2403` was merged into the public xArm 5/6/7 models (`>= 0.1.5`). Because bundled xArm 5/6/7 MJCFs now ship with `UJ_BR_2403` inertials by default, offline `HT_BR2` vs `UJ_BR_2403` A/B scripts require passing an explicit pre-merge baseline model snapshot; the recorded offline replay datasets and firmware-scoped historical runs remain valid provenance records.

The 20-pose static torque comparison (`dynamics-hardware-check`, default `--torque-source estimated`, hardware joint speed capped at `<= 40 °/s`) compares against the **controller's estimated torque** (SDK `get_joint_states` / `get_joints_torque`, matching `Estimated Joint Torques` in bytes 229–256 of controller [TCP port 30000](https://docs.supportarticle.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port.html#_1-port-30000)). By controller design, at standstill this output is the firmware's built-in gravity model including the configured payload (changing the payload setting shifts it directly while motor current does not change), so these L2 errors check agreement between this package's rigid-body model and the firmware model rather than an independent physical torque measurement.

| Arm | Initial bare-arm run (Python 3.14.6, MuJoCo 4.0.1) | `UJ_BR_2403` A/B re-validation |
| :--- | :--- | :--- |
| `xarm5` | Firmware v2.8.2, `--nominal-model` (`20/20 PASS`, L2 error `0.520–0.780 Nm`); port-502 `0x08` returns degenerate parallel-axis kinematics (historical `--source register8`, removed in `0.3.0`, skipped with exit `2`; nominal MJCF matches static torques while carrying `~2.6–4.2 mm` Cartesian FK difference vs controller POE) | `XF130505D43A02` with `UJ_BR_2403`, vacuum gripper & controller-FK calibration: 18 poses (two zero poses put tool into floor), L2 error `0.026–0.244 Nm`, mean `0.096 Nm` (vs `0.514–0.762 Nm` with genesis v0.3.11 inertials) |
| `xarm6` | Firmware v2.8.0 (`20/20 PASS`, L2 error `0.470–0.765 Nm`) | `XI130505L56A01`, firmware v2.8.2 (`20/20 PASS`, L2 error `0.029–0.183 Nm`, mean `0.097 Nm`) |
| `xarm7` | Firmware v2.8.2 (`20/20 PASS`, L2 error `0.816–3.303 Nm`) | `XS130510D43A04`, firmware v2.8.100 with `UJ_BR_2403` & controller-FK calibration (`20/20 PASS`, L2 error `0.127–0.453 Nm`, mean `0.244 Nm`, vs `0.823–3.197 Nm` with genesis v0.3.11 inertials) |
| `lite6` | Firmware v2.8.2 (`20/20 PASS`, L2 error `0.028–0.156 Nm`) | — |
| `uf850` | Firmware v2.8.100 (`20/20 PASS`, L2 error `0.086–0.569 Nm`) | — |

The earlier 3 kg payload static torque comparison (`<= 2.5%`) was likewise read from `get_joints_torque()` in a single historical run.

## Motor-Current Torque Validation

- Measured physical torque validation uses motor current (`dynamics-hardware-check --torque-source current`, matching `arm.currents` and `actual_current` in bytes 201–228 of port 30000), run on one bare xArm 6 (`XI130505L56A01`, firmware v2.8.2): `20/20 PASS`.
- At every hold, motor current × `kt_output` lay within `±frictionloss` of the reference gravity (at most 84% of the band; per-joint RMS `0.38–0.94 Nm`), so at standstill the check bounds the torque only to that band. `arm.currents` (rich report, ~5 Hz) matched the 250 Hz port-30000 `actual_current` within `7 mA`.
- On moves between poses recorded at 250 Hz, `ArmDynamics.expected_torque(source="current")` matched measured torque with `0.32–0.91 Nm` RMS per joint (rigid-body torque alone: `2.1–9.2 Nm`; `0.21–0.82 Nm` after lag alignment and 20 Hz `actual_qdd` filtering). `dynamics-hardware-check --torque-source current` runs this port-30000 motion-segment check automatically as informational output only; pass/fail thresholds await real-robot runs on xArm 5/7, Lite 6, and UF850.
