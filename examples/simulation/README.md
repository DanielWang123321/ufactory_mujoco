# Simulation Examples (`examples/simulation`)

[English](README.md) | [中文](README_zh.md)

The examples need only the core install ([installation](../../README.md#installation)). The commands below open the 3D viewer; on macOS start them with `mjpython` instead of `python`. Add `--headless` to run without a viewer, for example on CI or a server: the scripts then print their checks, and `load_and_view.py` prints a model summary. `--help` lists the options of every script.

> Algorithmic demos (`cartesian_ik`, `trajectory_planning`, `kinematics`, `joint_obstacle_avoidance`), contact-rich manipulation & Sim-to-Real tasks, and batched CPU reinforcement-learning examples (`reach`, `pick_place`) live in [`ufactory_mujoco_examples`](https://github.com/DanielWang123321/ufactory_mujoco_examples).

## Examples

| Script | What it shows | Models |
| :--- | :--- | :--- |
| `load_and_view.py` | Any model in the viewer | all |
| `joint_control.py` | Quintic joint moves; bare `xarm6` runs the 20 dynamics-check poses | with an arm (excluding AL0700 linear-motor models) |
| `gripper_control.py` | Close, open, half open; Gripper G2, Bio Gripper G2, and Robotiq 2F-85/2F-140 take `--speed-percent` and `--force-percent` | with a jaw gripper |
| `pick_place.py` | Cube pick-and-place with trajectory check | `--robot`, five arms |
| `dynamics.py` | Dynamics checks, then a monitored home → ready → target → ready motion | `--robot`, five bare arms |
| `box_pack.py` | Cubes dropped into a box | `--robot`, five arms |
| `force_torque_sensor.py` | AI1500 force/torque readings at 200 Hz | with `ft_sensor` |
| `linear_motor.py` | AL0700 700 mm linear rail control, drag-chain deformation, and stacked arms | `al0700`, `xarm5`/`6`/`7` (`--arm <arm> --gripper ...` or `--model`) |

## Running

```bash
python examples/simulation/load_and_view.py --model xarm6_with_gripper
python examples/simulation/joint_control.py --model lite6
python examples/simulation/gripper_control.py --model xarm6_with_bio_gripper --speed-percent 50
python examples/simulation/pick_place.py --robot lite6
python examples/simulation/dynamics.py --robot uf850
python examples/simulation/box_pack.py --robot xarm7 --cycles 3
python examples/simulation/force_torque_sensor.py --model xarm6_with_ft_sensor_and_vacuum_gripper
python examples/simulation/linear_motor.py --model xarm6_with_al0700 --round-trips 2
```

- `pick_place.py`, `dynamics.py` and `box_pack.py` run the same code as `ufactory-mujoco pick-place`, `dynamics` and `box-pack`. `--robot` selects the arm (`lite6`, `xarm5`, `xarm6`, `xarm7`, `uf850`); `pick_place.py` and `box_pack.py` mount the Lite 6 gripper on `lite6` and Gripper G2 on the others; `--gripper` selects another task gripper (see [Task Grippers](../../ufactory_mujoco/README.md#task-grippers)). `--report <file>` writes a JSON report, and `--dry-run` (available in `pick_place.py` and `box_pack.py` only; `dynamics.py` has no `--dry-run`) runs only the trajectory check without stepping physics.
- Static torque checks aligned with `ufactory_genesis` have their own commands: `dynamics-sim-check` in simulation, `dynamics-hardware-check` on a real arm, and `dynamics-report-compare` to compare two reports.

## Models

`--model` takes a model name or an MJCF path. `ufactory-mujoco export-model --list` prints every name. Combinations are named `<arm>_with_<parts>`:

| Arm | `<parts>` |
| :--- | :--- |
| `xarm5`, `xarm6`, `xarm7` | `gripper` (Gripper G2), `bio_gripper`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `d435`, `gripper_and_d435`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper`, `base_plate`, `al0700` (for stacked rail models use `linear_motor.py --arm <arm> --gripper ...` or `--model`; `--linear-motor` is an option on `ufactory-mujoco export-model`) |
| `uf850` | `gripper` (Gripper G2), `bio_gripper`, `robotiq_2f_85`, `robotiq_2f_140`, `vacuum_gripper`, `d435`, `gripper_and_d435`, `ft_sensor`, `ft_sensor_and_gripper`, `ft_sensor_and_vacuum_gripper`, `base_plate` |
| `xarm6` only | `gripper_and_d405`, `gripper_and_gemini_305` (source-only), `gripper_and_zed_x_nano` (source-only), `robotiq_2f_85_and_d435`, `robotiq_2f_140_and_d435` |
| `lite6` | `gripper` (Lite 6 gripper), `vacuum_gripper`, `d435`, `gripper_and_d435`, `base_plate` |

For standalone parts (grippers, `robotiq_mounting`, depth cameras, `camera_stand*`, `ft_sensor`, base plates, `al0700`) and wheel-excluded cameras (`gemini_305`, `zed_x_nano`), see [Supported Models](../../ufactory_mujoco/models/README.md#supported-models). All standalone parts open in `load_and_view.py`; `gripper_control.py` also runs the five standalone jaw grippers, and `force_torque_sensor.py` runs `ft_sensor`. A script exits with code `2` when it cannot run the given model.

## Start Pose

- `home` sets every **arm joint** to zero on every model (mounted tools/grippers keep their own default `qpos`).
- `ready` points the tool down. On xArm and UF850 models with a tool, camera or F/T sensor it puts the Gripper G2 TCP at `(300, 0, 300)` mm, and the other tools use the same joint angles. Lite 6 models use the factory pose `[0, 9.9, 31.8, 0, 21.9, 0]°`. Bare xArm and UF850 arms, also on a base plate, keep `ready` at zero.
- Models whose mounted tool reaches below the floor at zero (xArm 5/6/7 combinations and `uf850` with `robotiq_2f_140`) also have `init`, equal to `ready`.
- The examples pick the start keyframe in order `init` → first keyframe → `qpos0`; `load_and_view.py --pose` accepts only `init`, `home`, or `ready`. `pick_place.py` and `box_pack.py` start every arm with the TCP at `(300, 0, 300)` mm pointing down. In `pick_place.py` default presets (`default.yaml`), this is straight above the cube, which every arm carries from `(300, 0)` to `(300, 300)` mm (`bio_gripper_g2` uses its own preset coordinates `(380, -120)` → `(380, 120)` mm).
- Standalone `al0700` and `xarm{5,6,7}_with_al0700` define `home`/`ready` and start at `home` (`0 mm` rail travel); stacked rail models carrying floor-reaching tools start from `init`.
- The standalone jaw grippers define `open` and `close` keyframes; the other standalone parts have none.

## Real Robot

Hardware modes need `pip install "xarm-python-sdk>=1.18.20"` (or `pip install "ufactory_mujoco[real]"`) and (for `sdk-sim` / `real` tasks) a per-unit calibration exported into gitignored `calibrations/`. For full calibration lookup order, TCP offset checks, and safety checks across every entry point, see [Real-Robot Modes and Safety Checks](../../ufactory_mujoco/README.md#real-robot-modes-and-safety-checks). Replace the IP below with your controller's.

```bash
# 1. Export this arm's calibration to calibrations/<arm>_kinematics_<SN_LAST6>.yaml
ufactory-mujoco export-calibration 192.168.1.60 --output-dir calibrations

# 2. Read-only checks: the arm does not move (or pass --no-calibration to use the standard uncalibrated model)
ufactory-mujoco kinematics-check --robot xarm6 --ip 192.168.1.60 --calibration calibrations/xarm6_kinematics_<SN_LAST6>.yaml
python examples/simulation/dynamics.py --robot xarm6 --mode real-read-only --ip 192.168.1.60 --calibration calibrations/xarm6_kinematics_<SN_LAST6>.yaml
python examples/simulation/force_torque_sensor.py --ip 192.168.1.60 --robot xarm6 --gripper ft_sensor   # calibration optional

# 3. Replay in the controller's built-in simulator: the arm does not move
python examples/simulation/pick_place.py --robot xarm6 --mode sdk-sim --ip 192.168.1.60 --calibration calibrations/xarm6_kinematics_<SN_LAST6>.yaml

# 4. Real motion: clear the workspace and keep the E-stop within reach
python examples/simulation/pick_place.py --robot xarm6 --mode real --confirm-real --ip 192.168.1.60 --calibration calibrations/xarm6_kinematics_<SN_LAST6>.yaml
dynamics-hardware-check --robot xarm6 --ip 192.168.1.60 --confirm-real --require-reference
```

- `--mode real` runs a single cycle. It starts only with `--confirm-real`, a controller without errors, and a trajectory check that passes from the measured joint pose. In `pick_place.py` and `box_pack.py` it also drives the gripper.
- The hardware dynamics checks limit joint speed to 40 °/s. Arms whose calibration export is skipped (older serial numbers) run them with `--no-calibration` (alias `--nominal-model`).
- When a tool is mounted, pass `--gripper <name>` to `dynamics.py` so that its trajectory check includes the tool.

## Viewer Controls

Press `F1` in the viewer for the full list.

- **Left drag**: rotate. **Right drag**: pan. **Scroll**: zoom.
- **Double-click**: select a body. **Ctrl + left / right drag**: apply a torque / force to it.
- **Space**: pause. **Backspace**: reset. Both work only in `load_and_view.py`; the other examples step the physics themselves.
- **C** / **F**: contact points / forces. **0–5**: geom groups (`2` visual meshes, `3` collision meshes). Turn on site group `4` in the right panel to see mounting sites and screw holes.
- **Tab** / **Shift + Tab**: show or hide the left / right panel.
