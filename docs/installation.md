[English](installation.md) | [中文](installation_zh.md) · [README](../README.md)

# Installation

| Component | Supported range | Verified versions | Notes |
| :--- | :--- | :--- | :--- |
| **Python** | **3.12, 3.13, 3.14** (`>=3.12`) | `3.12.13`, `3.13.13`, `3.14.6` | Regular CI runs full `pytest` on 3.14 and `-m "not slow"` on 3.12 / 3.13 (all three run the full suite on `v*` tags and manual full-matrix runs); local `dev/accept.sh` defaults to `py314` (`--all-envs` for all three); **Python ≤ 3.11 is unsupported**; Python ≥ 3.15 is untested |
| **MuJoCo** | **≥ 4.0, < 5** | `4.0.0`, `4.0.1`, `4.1.0` | MuJoCo 3.x is no longer supported from `v0.1.5` |
| Core deps | `numpy>=2.0,<3`, `scipy>=1.14,<2`, `pyyaml>=6.0,<7` | see `requirements-lock.txt` | Installed automatically with `pip install -e .` |
| `.[test]` (optional) | `pytest>=8` | — | Needed only to run the unit test suite |
| `xarm-python-sdk` (optional) | matching controller SDK | — | Needed only for `--mode sdk-sim` / `real` / `real-read-only`, `ft-sensor`, `kinematics-check`, `11_force_torque_sensor.py --ip`, `dynamics-sim-check --ip` (SN lookup), `dynamics-hardware-check` / `dynamics-sim-collision-check`, and `export-calibration` |
| `matplotlib` (optional) | `>=3.8` | — | Optional; generates `_torque.png` comparison plots in `dynamics-hardware-check` (skipped when absent) |

The visual meshes are large, so clone with `--depth 1` and install in a Python **3.12–3.14** environment:

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python -m pip install -e .
```

`requirements-lock.txt` pins the exact versions verified in CI (MuJoCo 4.1.0).

**Upgrading an existing environment from MuJoCo 3 to MuJoCo 4**: MuJoCo 4 splits its Python package into `mujoco-core`, `mujoco-studio` and `mujoco`. Upgrading in place (`pip install -U mujoco`) leaves a broken installation, and `import mujoco` then fails with an error about missing `mujoco-core` bindings. Uninstall first:

```bash
pip uninstall -y mujoco && pip install "mujoco>=4,<5"
```

If the environment is already broken, repair it with `pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio`. New environments are not affected.

**Wheel / PyPI**: install from PyPI (`pip install ufactory_mujoco`) or the wheel attached to [GitHub Releases](https://github.com/DanielWang123321/ufactory_mujoco/releases) to bundle core models, scenes, task configs, and licenses so `ufactory-mujoco` and `dynamics-*` run from any directory (`python -m build` builds locally). Due to third-party CAD redistribution limits, packaged distributions (PyPI wheel and sdist) exclude `gemini_305` and `zed_x_nano` camera assets; loading them without a source checkout raises `ModelResourceError`. To use those two cameras with a wheel install, clone the repository and set `UFACTORY_MUJOCO_MODELS=/path/to/ufactory_mujoco/ufactory_mujoco/models` (or install editable `pip install -e .` from source).

## Platform Notes

- **macOS**: start GUI examples with `mjpython` (shipped with `mujoco`), e.g. `mjpython examples/simulation/01_load_and_view.py`. `--headless` works with plain `python`.
- **Windows**: the viewer works with plain `python`.
- **Headless Linux**: `--headless` needs no display or OpenGL; do not set `MUJOCO_GL` for it. With `01_load_and_view.py` it only loads the model and prints a summary. `MUJOCO_GL=egl` needs `libegl1`, `MUJOCO_GL=osmesa` needs `libosmesa6`. To open the viewer on a server without a display, use `xvfb-run -a python examples/simulation/01_load_and_view.py`.
