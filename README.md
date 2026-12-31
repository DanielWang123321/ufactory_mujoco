# ufactory_mujoco

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![MuJoCo](https://img.shields.io/badge/mujoco-%3E%3D4.0%2C%3C5-lightgrey) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![CI](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml)

MuJoCo simulation of UFACTORY robot arms (Lite 6, xArm 5/6/7, UF850), end effectors, sensors, and manipulation tasks.

[中文](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/README_zh.md) | [Installation](#installation) | [Simulation](#simulation) | [Documentation](#documentation)

## Installation

Requires Python **3.12–3.14** and **MuJoCo >= 4.0, < 5** (`< 4.0.0` is not supported):

```bash
# Pure simulation (PyPI)
pip install ufactory_mujoco

# Optional: real-robot control and sdk-sim (xarm-python-sdk >= 1.18.20)
pip install "ufactory_mujoco[real]"   # or: pip install "xarm-python-sdk>=1.18.20"
```

For `examples/` scripts, source-only cameras (`gemini_305`, `zed_x_nano`), or development, clone the repo with `--depth 1` and run `pip install -e .` (test tools are in `[test]`). See [pyproject.toml](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/pyproject.toml) and [CONTRIBUTING.md](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/CONTRIBUTING.md) for full dependencies and checks.

## Simulation

<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/DanielWang123321/ufactory_mujoco/master/.github/media/pick_place.gif" alt="pick-place task" width="100%"></td>
    <td align="center"><img src="https://raw.githubusercontent.com/DanielWang123321/ufactory_mujoco/master/.github/media/box_pack.gif" alt="box-pack task" width="100%"></td>
    <td align="center"><img src="https://raw.githubusercontent.com/DanielWang123321/ufactory_mujoco/master/.github/media/linear_motor.gif" alt="AL0700 linear motor" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><code>pick-place</code> across grippers</td>
    <td align="center"><code>box-pack</code> with trajectory check</td>
    <td align="center">AL0700 linear motor</td>
  </tr>
</table>

Supports Lite6, xArm5, xArm6, xArm7, and UF850. See [supported models and accessories](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/models/README.md).

- [Model loading and visualization](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/examples/simulation/README.md#examples): 5 arms, 7 end effectors, depth cameras, AI1500 F/T sensor, base plates, and AL0700 linear motor (`MjSpec.attach` assembly and `export-model`).
- [Kinematics, motion planning, and RL examples](https://github.com/DanielWang123321/ufactory_mujoco_examples): FK/IK, collision-free planning, trajectory demos (`examples/basics`), contact-rich manipulation & Sim-to-Real tasks, and batched CPU RL (`examples/rl`); controller [FK/IK check](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/README.md#command-line-interface).
- [Scripted manipulation tasks](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/README.md#command-line-interface): `ufactory-mujoco pick-place` and `box-pack` across grippers with trajectory check and JSON reports.
- [Dynamics simulation](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/dynamics/README.md#runtime-joint-dynamics): mass matrix, inverse/forward dynamics, payloads, and runtime `joint_dynamics.yaml` parameters.

## Documentation

- [Package CLI and real-robot operation](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/README.md)
- [Models and limitations](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/models/README.md)
- [Dynamics and torque validation](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/dynamics/README.md)
- [Contributing and tests](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/CONTRIBUTING.md) · [Security](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/SECURITY.md) · [Changelog](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/CHANGELOG.md)

Real-robot interfaces are read-only by default; real motion requires per-unit calibration, trajectory checks, and explicit `--confirm-real` (task-specific safety checks are detailed in [SECURITY.md](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/SECURITY.md) and [real-robot safety checks](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/ufactory_mujoco/README.md#real-robot-modes-and-safety-checks)).

## License

Code is MIT licensed ([LICENSE](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/LICENSE)); robot and accessory models include upstream assets with separate attribution in [NOTICE](https://github.com/DanielWang123321/ufactory_mujoco/blob/master/NOTICE).
