[English](cli.md) | [中文](cli_zh.md) · [README](../README.md)

# Command-Line Tasks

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
- `ft-sensor` reads and controls a real AI1500: `status` is read-only; `enable`, `disable`, and `zero` write controller state without `--confirm-real`; `identify-load`, `admittance-test`, and `force-test` move the arm and require `--confirm-real` (they do not require per-unit kinematics calibration or `sdk-sim` replay). The control loops run in the controller; `disable`, `admittance-test`, and `force-test` return the sensor to mode 0 on exit (`enable`, `zero`, and `identify-load` leave the sensor mode active). `force-test --fz` is the force the arm applies along tool Z: the default −2 N backs the tool off toward the flange in free air, and a positive value presses against a surface ahead of the tool.
- Hardware connections (`XArmRobot`, `RealRobotSession`, `ft-sensor`, `export-calibration`, `kinematics-check`) check the controller model (`device_type`); `pick-place` / `box-pack` / `dynamics` real and `sdk-sim` task runs also compare the controller TCP offset against the selected tool (10 mm / 2°; `real` refuses a mismatch, `sdk-sim` warns), `dynamics-hardware-check` checks bare-arm Z offset (unless `--clear-tcp-offset`), and `ft-sensor` does not check TCP offset.
- `--dynamics-profile {compensated,raw}` and `--dynamics-calibration <YAML>` select the arm joint dynamics for `pick-place` / `box-pack` simulation, `export-model`, `dynamics-hardware-check`, and `dynamics-sim-check` (they are not accepted by `dynamics-sim-collision-check`, `dynamics-report-compare`, or `ufactory-mujoco dynamics`; see [Model Notes](models.md#model-notes)). `dynamics-sim-collision-check` enters controller internal simulation mode without moving physical joints, requires `--confirm-controller-sim` (while `--confirm-real` is reserved for commands that move the physical arm), writes no tool or dynamics config (never modifies `tcp_offset`, `tcp_load`, `gravity_direction`, or `report_tau_or_i`; it still switches simulation mode, self-collision detection, and ready/stop states as needed, rejecting `--clear-tcp-offset` with exit code `2`), and fails closed if controller exit readback detects changed settings or controller errors; `dynamics-hardware-check` aborts immediately if the first pose fails and refuses unsafe `return_home()`, while `ufactory-mujoco dynamics` simulation checks additionally require `torque_overload_steps == 0`. `dynamics-hardware-check --torque-source current` compares motor current × `kt_output` instead of the controller's estimated torque, judging only the part outside a ±frictionloss band at standstill; the reports keep the measured torque and add the band, band use and outside-band torque per joint, and `dynamics-report-compare` refuses to compare reports of different torque sources. Hardware runs with `--torque-source current` also record the read-only port-30000 250 Hz stream during pose-to-pose moves (`--save-rt30000` saves the raw `.npz`) and output an informational motion-segment check (per-joint rigid / +damping / full-model RMS, Coulomb ratio to `frictionloss`, and pos/neg model bias in the console and JSONL).
- `python -m ufactory_mujoco <command>` is equivalent. Examples `05`, `08` and `10` run the same code.
- `pick-place`, `box-pack` and `dynamics` open the viewer; `--headless` runs them without it (e.g., `ufactory-mujoco pick-place --robot xarm6 --headless`).
- `COMMAND --help` lists the options.
- `--dry-run` skips physics stepping and runs only the preflight for `pick-place` (`05`) and `box-pack` (`10`); `dynamics` (`08`) has no `--dry-run` option, and `dynamics-hardware-check --dry-run` still computes MuJoCo PD hold torques without connecting to hardware.
- Exit codes: `0` success, `1` runtime, preflight, safety-gate, missing model resource (`UFACTORY_MUJOCO_MODELS`), or report failure, `2` invalid arguments or configuration (including task/scene mismatch).
- `--report` paths are relative to the current directory; parent directories are created.
- Hardware modes (`--mode sdk-sim` / `real`, and `real-read-only` for `dynamics`) need `--ip` (or `XARM_IP`) and a matching `--calibration` YAML. `real` also needs `--confirm-real`. `sdk-sim` and `real` run one cycle only.
- In `sdk-sim` and `real`, `pick-place` and `box-pack` move the TCP in straight lines (`dynamics` moves through its preset joint trajectory): `sdk-sim` replays the 50 Hz `set_servo_angle_j` stream (after a point-to-point deploy move for tasks) and returns early with `executor: servo_j`, `hardware_program`, and `sdk_sim`; `real` requires that replay to pass first, streams the same verified sequence to the physical arm, and also records `hardware_execution`, `gripper_status`, and `object_detected` / `object_held_until_release` (`dynamics --mode real` records `sdk_sim` and `real_motion.stream`).
- `--base-plate` (config `base_plate: true`) stands the `pick-place` / `box-pack` arm on its UFACTORY base plate (xArm 5/6/7: 8 mm, UF850: 10 mm, Lite 6: 5 mm). The arm base stays at the origin, the controller's base frame; the floor and the props move down by the plate thickness, and so do the task heights (`flange_grasp_z_m`, `lift_z_m`, `box_rim_z_m`, the release height), which count from the table. Use it only with the plate fitted: without the plate the model table lies below the real one. `sdk-sim` and `real` print the setting and the table height at the start, and their reports record `base_plate` and `table_z_mm`; `sim` and `dry-run` reports record them when the plate is on.

| Environment variable | Effect |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | Use another model tree instead of the bundled or repository models |
| `XARM_IP` | Default controller IP for hardware modes |
| `MUJOCO_GL` | Linux OpenGL backend (`egl`, `osmesa`); not needed for `--headless` |

## Task Grippers

`--gripper` selects another task gripper on xArm 5/6/7 and UF850: `robotiq_2f_85` and `robotiq_2f_140` (pick-place and box-pack, all modes); `bio_gripper_g2` and `vacuum_gripper` (pick-place `--mode dry-run`/`sdk-sim`/`real` only, empty grasps without grasp physics; `--vacuum-hardware-version 1|2`). Real controllers accept every task gripper the arm carries; each run is gated by the unit's calibration, the controller TCP, the preflight and program checks, and the sdk-sim replay. See [Real-Robot Task Runs](validation.md#real-robot-task-runs) for combinations run on real arms so far.
