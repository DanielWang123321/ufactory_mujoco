[English](installation.md) | [中文](installation_zh.md) · [README](../README_zh.md)

# 安装

| 组件 | 支持范围 | 已验证版本 | 说明 |
| :--- | :--- | :--- | :--- |
| **Python** | **3.12、3.13、3.14** (`>=3.12`) | `3.12.13`、`3.13.13`、`3.14.6` | CI 与发版验收全量覆盖三版本；**不支持 Python ≤ 3.11**；Python ≥ 3.15 未测试 |
| **MuJoCo** | **≥ 4.0、< 5** | `4.0.0`、`4.0.1` | 自 `v0.1.5` 起不再支持 MuJoCo 3.x |
| 核心依赖 | `numpy>=2.0,<3`、`scipy>=1.14,<2`、`pyyaml>=6.0,<7` | 见 `requirements-lock.txt` | 执行 `pip install -e .` 时自动安装 |
| `.[test]`（可选） | `pytest>=8` | — | 仅运行单元测试套件时需要 |
| `xarm-python-sdk`（可选） | 与控制器匹配的版本 | — | 仅 `--mode sdk-sim` / `real` / `real-read-only`、`dynamics-hardware-check` / `dynamics-sim-collision-check` 与标定导出需要 |
| `matplotlib`（可选） | `>=3.8` | — | 可选；用于在 `dynamics-hardware-check` 生成 `_torque.png` 力矩对比图（未安装时自动跳过） |

网格体积较大，请使用 `--depth 1` 克隆。可通过 `venv` 或 `conda` 创建隔离环境：

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco

# 方式 A：venv（Python 3.12 / 3.13 / 3.14）
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e .

# 方式 B：conda（Python 3.12 / 3.13 / 3.14）
conda create -n ufactory python=3.14 -y && conda activate ufactory
python -m pip install -e .
```

`requirements-lock.txt` 固定了 CI 测试使用的精确版本（MuJoCo 4.0.0）。

**把已有环境从 MuJoCo 3 升级到 MuJoCo 4**：MuJoCo 4 把 Python 包拆成了 `mujoco-core`、`mujoco-studio` 和 `mujoco`。原地升级（`pip install -U mujoco`）会得到损坏的安装，之后 `import mujoco` 报错，提示缺少 `mujoco-core`。请先卸载再安装：

```bash
pip uninstall -y mujoco && pip install "mujoco>=4,<5"
```

环境已经损坏时，用 `pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio` 修复。新建的环境不受影响。

**wheel**：自 v0.1.0 起，[GitHub Release](https://github.com/DanielWang123321/ufactory_mujoco/releases) 附带自包含 wheel，内含全部模型、场景、任务配置和许可证。用 `pip install ufactory_mujoco-<version>-py3-none-any.whl` 安装后，`ufactory-mujoco` 与 `dynamics-*` 命令可在任意目录运行。也可用 `python -m build` 自行构建。

## 平台说明

- **macOS**：GUI 示例用 `mujoco` 自带的 `mjpython` 启动，如 `mjpython examples/simulation/01_load_and_view.py`；`--headless` 用普通 `python` 即可。
- **Windows**：查看器用普通 `python` 即可。
- **无显示器的 Linux**：`--headless` 不需要显示器和 OpenGL，不要为此设置 `MUJOCO_GL`。`01_load_and_view.py` 的 `--headless` 只加载模型并打印摘要。`MUJOCO_GL=egl` 需要 `libegl1`，`MUJOCO_GL=osmesa` 需要 `libosmesa6`。在无显示器的服务器上打开查看器可用 `xvfb-run -a python examples/simulation/01_load_and_view.py`。
