[English](installation.md) | [中文](installation_zh.md) · [README](../README_zh.md)

# 安装

| 组件 | 支持范围 | 已验证版本 | 说明 |
| :--- | :--- | :--- | :--- |
| **Python** | **3.12、3.13、3.14** (`>=3.12`) | `3.12.13`、`3.13.13`、`3.14.6` | 普通 CI 在 3.14 跑全量、`3.12`/`3.13` 跑 `-m "not slow"`，`v*` 标签或手动全矩阵在三版本均跑全量；本地验收（`dev/accept.sh`）默认单测 `py314`（加 `--all-envs` 测三版本）；**不支持 Python ≤ 3.11**；Python ≥ 3.15 未测试 |
| **MuJoCo** | **≥ 4.0、< 5** | `4.0.0`、`4.0.1`、`4.1.0` | 自 `v0.1.5` 起不再支持 MuJoCo 3.x |
| 核心依赖 | `numpy>=2.0,<3`、`scipy>=1.14,<2`、`pyyaml>=6.0,<7` | 见 `requirements-lock.txt` | 执行 `pip install -e .` 时自动安装 |
| `.[test]`（可选） | `pytest>=8` | — | 仅运行单元测试套件时需要 |
| `xarm-python-sdk`（可选） | 与控制器匹配的版本 | — | 仅 `--mode sdk-sim` / `real` / `real-read-only`、`ft-sensor`、`kinematics-check`、`11_force_torque_sensor.py --ip`、`dynamics-sim-check --ip`（查询序列号）、`dynamics-hardware-check` / `dynamics-sim-collision-check` 与 `export-calibration` 需要 |
| `matplotlib`（可选） | `>=3.8` | — | 可选；用于在 `dynamics-hardware-check` 生成 `_torque.png` 力矩对比图（未安装时自动跳过） |

网格体积较大，请使用 `--depth 1` 克隆，并在 Python **3.12–3.14** 环境中安装：

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python -m pip install -e .
```

`requirements-lock.txt` 固定了 CI 测试使用的精确版本（MuJoCo 4.1.0）。

**把已有环境从 MuJoCo 3 升级到 MuJoCo 4**：MuJoCo 4 把 Python 包拆成了 `mujoco-core`、`mujoco-studio` 和 `mujoco`。原地升级（`pip install -U mujoco`）会得到损坏的安装，之后 `import mujoco` 报错，提示缺少 `mujoco-core`。请先卸载再安装：

```bash
pip uninstall -y mujoco && pip install "mujoco>=4,<5"
```

环境已经损坏时，用 `pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio` 修复。新建的环境不受影响。

**wheel / PyPI**：可通过 PyPI（`pip install ufactory_mujoco`）或 [GitHub Release](https://github.com/DanielWang123321/ufactory_mujoco/releases) 附带的 wheel 安装，随包提供核心模型、场景、任务配置和许可证，`ufactory-mujoco` 与 `dynamics-*` 命令可在任意目录运行（可用 `python -m build` 自行构建）。受第三方 CAD 再分发限制，wheel 与 sdist 分发包不含 `gemini_305` 与 `zed_x_nano` 相机资产（缺失时加载会抛出 `ModelResourceError`）；如在安装版中需要这两款相机，请从源码可编辑安装（`pip install -e .`）或将环境变量 `UFACTORY_MUJOCO_MODELS` 指向源码仓库的 `ufactory_mujoco/models` 目录。

## 平台说明

- **macOS**：GUI 示例用 `mujoco` 自带的 `mjpython` 启动，如 `mjpython examples/simulation/01_load_and_view.py`；`--headless` 用普通 `python` 即可。
- **Windows**：查看器用普通 `python` 即可。
- **无显示器的 Linux**：`--headless` 不需要显示器和 OpenGL，不要为此设置 `MUJOCO_GL`。`01_load_and_view.py` 的 `--headless` 只加载模型并打印摘要。`MUJOCO_GL=egl` 需要 `libegl1`，`MUJOCO_GL=osmesa` 需要 `libosmesa6`。在无显示器的服务器上打开查看器可用 `xvfb-run -a python examples/simulation/01_load_and_view.py`。
