# ufactory_mujoco

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![MuJoCo](https://img.shields.io/badge/mujoco-4.x-lightgrey) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![CI](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml)

[English](README.md) | [中文](README_zh.md) · [更新记录](CHANGELOG.md)

基于 MuJoCo 的 UFACTORY 机械臂（Lite 6、xArm 5/6/7、UF850）及配件仿真套件，提供运动学、动力学、轨迹规划、脚本化操作任务，以及带安全门的 xArm 真机接口。

<table>
  <tr>
    <td align="center"><img src="docs/media/pick_place.gif" alt="pick-place 抓放任务" width="100%"></td>
    <td align="center"><img src="docs/media/box_pack.gif" alt="box-pack 装箱任务" width="100%"></td>
    <td align="center"><img src="docs/media/linear_motor.gif" alt="AL0700 直线滑轨" width="100%"></td>
  </tr>
  <tr>
    <td align="center">多夹爪 <code>pick-place</code> 抓放（G2 / Robotiq 2F-85 / 2F-140）</td>
    <td align="center">带预检的 <code>box-pack</code> 装箱</td>
    <td align="center">AL0700 直线滑轨与拖链随动</td>
  </tr>
</table>

## 功能

- **模型**：5 款机械臂、7 款末端工具（UFACTORY 与 Robotiq）、4 款深度相机、AI1500 六维力矩传感器、安装底板、AL0700 直线滑轨；运行时由 `MjSpec.attach` 装配组合，可用 `export-model` 导出独立 MJCF。
- **运动学与规划**：正运动学、雅可比、DLS 逆解、五次/LSPB/样条与笛卡尔直线轨迹、碰撞检测与 RRT-Connect。
- **动力学**：质量矩阵、重力/科氏力、正逆动力学、负载与对齐真机的静态力矩验证（[验证记录](docs/validation_zh.md)）。
- **脚本化任务**：全部 5 款机械臂的方块抓放与装箱，带预检和 JSON 报告。
- **真机**：默认只读；`pick-place`、`box-pack` 与 `dynamics` 的 `--mode real` 需要单机标定、`sdk-sim` 重放与 `--confirm-real`（`dynamics-hardware-check`、`ft-sensor` 等独立命令采用各自的安全校验与 `--confirm-real`，见[命令行任务](docs/cli_zh.md)）。

## 快速上手

需要 Python **3.12–3.14** 与 MuJoCo **4.x**（见[安装](#安装)）。

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python -m pip install -e .
python examples/simulation/01_load_and_view.py --model xarm6_with_gripper --pose ready
ufactory-mujoco box-pack --robot xarm7 --cycles 3
```

无显示器时可加 `--headless`；macOS 上请用 `mjpython` 启动带视窗的脚本。

## 支持的模型

| 机械臂 | 末端工具与传感器 | 安装底座 | `pick-place` / `box-pack` / `dynamics` |
| :--- | :--- | :--- | :--- |
| `lite6` | `lite6_gripper`、`lite6_vacuum_gripper`、`d435` | `lite6_base_plate` | 任务配 `lite6_gripper`，`dynamics` 支持 |
| `xarm5`、`xarm6`、`xarm7`、`uf850` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、深度相机 | `xarm_base_plate`、`uf850_base_plate`、`al0700`（xArm 5/6/7） | 任务默认 `gripper_g2`（其他见[任务夹爪](docs/cli_zh.md#任务夹爪)），`dynamics` 支持 |

`ufactory-mujoco export-model --list` 列出全部模型名称；详见[模型与限制](docs/models_zh.md)与 [examples/simulation/README_zh.md](examples/simulation/README_zh.md#模型)。

## 安装

需要 Python **3.12–3.14** 与 MuJoCo **4.x**，使用 `--depth 1` 克隆后执行 `python -m pip install -e .` 安装。版本范围、`requirements-lock.txt`、MuJoCo 3 升级到 4、自包含 wheel 与平台说明见[安装说明](docs/installation_zh.md)。

## 命令行

```bash
ufactory-mujoco pick-place --robot xarm6
ufactory-mujoco box-pack --robot lite6 --cycles 3
ufactory-mujoco dynamics --robot all --headless --report reports/dynamics.json
ufactory-mujoco export-model xarm6_with_ft_sensor_and_gripper --out-dir exported/xarm6_ft_g2
```

`命令 --help` 列出参数；单机标定导出、力矩传感器控制、真机模式、`--base-plate`、环境变量与退出码见[命令行任务](docs/cli_zh.md)。

## 文档

| 内容 | 文档 |
| :--- | :--- |
| 安装、依赖表、MuJoCo 3→4 升级、wheel、平台说明 | [docs/installation_zh.md](docs/installation_zh.md)（[English](docs/installation.md)） |
| 命令行任务、真机参数、任务夹爪、环境变量 | [docs/cli_zh.md](docs/cli_zh.md)（[English](docs/cli.md)） |
| 支持的模型、动力学注入说明与限制 | [docs/models_zh.md](docs/models_zh.md)（[English](docs/models.md)） |
| 真机力矩验证与真机任务运行记录 | [docs/validation_zh.md](docs/validation_zh.md)（[English](docs/validation.md)） |
| 仿真示例 `01`–`12`、模型名、起始姿态与视窗操作 | [examples/simulation/README_zh.md](examples/simulation/README_zh.md)（[English](examples/simulation/README.md)） |
| 项目结构、贡献指南、安全策略、行为准则（英文） | [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| 版本历史 | [CHANGELOG.md](CHANGELOG.md) |

## 运行测试

```bash
python -m pip install -e ".[test]"
python -m pytest tests
ruff check .                      # 与 CI 相同的静态检查（pip install ruff）
```

缺少可选包（`trimesh`、`pinocchio`、`DracoPy`）或维护者本地源快照时，相关测试自动跳过。

## 许可

代码采用 MIT（见 `LICENSE`）。机器人与配件模型源自 UFACTORY 资产（`xarm_ros`，BSD-3-Clause；`ufactory_genesis`，MIT；`ufactory_robot_viewer`，BSD-3-Clause）、Robotiq ROS（`robotiq-ros`，BSD-3-Clause）、Intel RealSense ROS（`realsense-ros`，Apache-2.0）以及奥比中光 / Stereolabs / UFACTORY 公开机械 CAD，详见 `NOTICE`。
