# ufactory_mujoco

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![MuJoCo](https://img.shields.io/badge/mujoco-%3E%3D4.0%2C%3C5-lightgrey) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![CI](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml)

基于 MuJoCo 的 UFACTORY 机械臂（Lite 6、xArm 5/6/7、UF850）、末端工具、传感器与操作任务仿真套件。

[English](README.md) | [安装](#安装) | [仿真](#仿真) | [文档](#文档)

## 安装

需要 Python **3.12–3.14** 与 **MuJoCo >= 4.0, < 5**（不兼容 `< 4.0.0`）：

```bash
# 纯仿真（PyPI）
pip install ufactory_mujoco

# 可选：真机控制与 sdk-sim（要求 xarm-python-sdk >= 1.18.20）
pip install "ufactory_mujoco[real]"   # 或：pip install "xarm-python-sdk>=1.18.20"
```

运行 `examples/` 脚本、使用仅源码相机模型（`gemini_305`、`zed_x_nano`）或参与开发，请以 `--depth 1` 克隆仓库后执行 `pip install -e .`（测试依赖在 `[test]`）。完整依赖与检查命令见 [pyproject.toml](pyproject.toml) 和 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 仿真

<table>
  <tr>
    <td align="center"><img src=".github/media/pick_place.gif" alt="pick-place 抓放任务" width="100%"></td>
    <td align="center"><img src=".github/media/box_pack.gif" alt="box-pack 装箱任务" width="100%"></td>
    <td align="center"><img src=".github/media/linear_motor.gif" alt="AL0700 直线滑轨" width="100%"></td>
  </tr>
  <tr>
    <td align="center">多夹爪 <code>pick-place</code> 抓放</td>
    <td align="center">带轨迹检查的 <code>box-pack</code> 装箱</td>
    <td align="center">AL0700 直线滑轨</td>
  </tr>
</table>

支持 Lite6、xArm5、xArm6、xArm7 和 UF850，详见[支持的模型与配件](ufactory_mujoco/models/README_zh.md)。

- [模型加载与可视化](examples/simulation/README_zh.md#示例)：5 款机械臂、7 款末端工具、深度相机、AI1500 六维力矩传感器、安装底板与 AL0700 直线滑轨（`MjSpec.attach` 装配及 `export-model`）。
- [运动学、轨迹规划与强化学习示例](https://github.com/DanielWang123321/ufactory_mujoco_examples)：正逆解、避障规划与轨迹演示（`examples/basics`）、接触操作与 Sim-to-Real 任务、批量 CPU RL 示例（`examples/rl`），以及对照控制器的 [FK/IK 校验](ufactory_mujoco/README_zh.md#命令行)。
- [脚本化操作任务](ufactory_mujoco/README_zh.md#命令行)：支持多夹爪的 `ufactory-mujoco pick-place` 与 `box-pack`，带轨迹检查和 JSON 报告。
- [动力学仿真](ufactory_mujoco/dynamics/README_zh.md#运行时关节动力学注入)：质量矩阵、正逆动力学、负载与运行时 `joint_dynamics.yaml` 参数配置。

## 文档

- [命令行与真机操作说明](ufactory_mujoco/README_zh.md)
- [模型与限制](ufactory_mujoco/models/README_zh.md)
- [动力学与力矩验证](ufactory_mujoco/dynamics/README_zh.md)
- [贡献与测试指南](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [更新记录](CHANGELOG.md)

真机接口默认只读；真实运动需单机标定、轨迹检查与显式 `--confirm-real`（各类安全检查详见 [SECURITY.md](SECURITY.md) 与[真机模式与安全检查](ufactory_mujoco/README_zh.md#真机模式与安全检查)）。

## 许可

代码采用 MIT 许可（[LICENSE](LICENSE)）；机器人与配件模型包含上游开源资产，独立归属说明见 [NOTICE](NOTICE)。
