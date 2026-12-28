# Contributing to ufactory_mujoco

Bug reports, fixes and improvements are welcome. For a larger change (a new model, a new task), open an issue first so the approach can be agreed before you invest time.

## Development Setup

Python 3.12–3.14. The meshes are large, so clone with `--depth 1`.

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python3.13 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"
python -m pip install ruff==0.17.1 "mypy>=1.14"
```

Dependencies are declared only in `pyproject.toml`.

`requirements-lock.txt` (MuJoCo 4.2.0) pins the versions CI tests with (upstream PyPI MuJoCo 4.x pre-built macOS wheels target Apple Silicon `arm64` only). To reproduce a CI failure, install it first: `pip install -r requirements-lock.txt -e ".[test]"`.

## Checks

```bash
python scripts/quality_check.py --mode static               # Ruff E/F/W/B/I, core mypy, AST layering, links, CLI docs
python scripts/quality_check.py --mode fast --workers 2     # static gates + pytest -m "not slow" -n 2 --dist=loadfile
python -m pytest tests -m "not slow" -n 2 --dist=loadfile   # day to day (parallel via pytest-xdist)
python -m pytest tests -n 2 --dist=loadfile                 # full suite (CI runs this on py3.14 and on v* tags)
```

- Individual static gates can also be invoked directly: `ruff check .`, `python scripts/check_architecture.py`, `python scripts/check_links.py`, and `python scripts/check_cli_docs.py`.
- Tests that need an optional package are skipped when it is missing.
- Tests that take 5 s or more (all parametrized cases together) carry `@pytest.mark.slow`: model and combination sweeps, full task simulations and example subprocesses. Mark a new test the same way when it takes that long.
- `tests/conftest.py` scales MuJoCo's asset cache budget automatically when `pytest-xdist` runs multiple workers (`PYTEST_XDIST_WORKER_COUNT`), and `scripts/quality_check.py` defaults `MALLOC_ARENA_MAX=2`. Always pair `-n` with `--dist=loadfile` so module-level `gc.collect()` / `malloc_trim(0)` boundaries stay intact and heavy asset modules (e.g. `test_linear_motor.py`, ~8.1 GiB single-worker peak) are not duplicated across workers. Measured on Python 3.14.6 + MuJoCo 4.2.0 (`-m "not slow"`, 917 passed): serial ~243 s, `-n 2` ~144 s (`1.69x`), `-n 4` ~95 s (`2.56x`). Run one `pytest` invocation at a time.
- While iterating, run the files that cover your change, for example `python -m pytest tests/test_robot_control.py`.
- Examples must keep running with `--headless`. CI and local release acceptance invoke [scripts/smoke_examples.sh](scripts/smoke_examples.sh).

CI runs these jobs on every pull request (`.github/workflows/ci.yml`):

| Job | Checks |
| :--- | :--- |
| `lint` | `python scripts/quality_check.py --mode static` (Ruff `E/F/W/B/I` with ruff 0.17.1, 26-module core-domain `mypy`, pure-AST forbidden-import/layering/cycle check, Markdown link check, and live CLI/doc consistency check) |
| `test` | full `pytest -n 2 --dist=loadfile` on Python 3.14 and `-m "not slow" -n 2 --dist=loadfile` on Python 3.12 / 3.13 for PRs/pushes (all three run the full suite on `v*` tags and manual full-matrix runs), plus headless example smoke checks via `scripts/smoke_examples.sh` |
| `compat-mujoco-401` | Python 3.12 + MuJoCo 4.0.1 compatibility gate covering C31 collision monitoring, servo lag, and version guards |
| `build` | sdist and wheel, `twine check --strict`, `scripts/accept_installed.py --check-dist` |
| `installed` | the wheel installed into a clean environment on Python 3.12, 3.13 and 3.14, checked by `scripts/accept_installed.py` |
| `release` | `v*` tag pushes only: after all checks pass, verifies tag parity with `pyproject.toml`, writes `SHA256SUMS.txt`, and creates/updates a Draft GitHub Release with wheel, sdist, checksums, and extracted changelog notes |

PyPI / TestPyPI publishing is handled separately by `.github/workflows/publish.yml` via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish@release/v1`, `id-token: write`, no long-lived API tokens): publishing a GitHub Release automatically builds, verifies, smoke-tests, and publishes to the `pypi` environment; manual `workflow_dispatch` supports targeting `testpypi` (default) or `pypi`.

### Release Acceptance

Maintainers run local acceptance before pushing a release using scripts under gitignored `dev/` (absent in clean git checkouts): `dev/accept.sh [--all-envs] <label>`. It defaults to `py314` (MuJoCo 4.x) with fail-fast, leaving the 3-Python matrix (`3.12` / `3.13` / `3.14`) to CI (pass `--all-envs` to run all three locally; configurable via `CONDA_ENVS_DIR`, `ACCEPT_ENVS`, `ACCEPT_LINT_ENV`, `ACCEPT_TOOLS_ENV`, and `ACCEPT_OUTPUT_ROOT`; MuJoCo 3 is not tested):

- `ruff check .`, `git diff --check`, and `python scripts/check_links.py`;
- the full `pytest` suite (including zero-warning compilation of all static and composed models in `test_all_models.py`) and `scripts/smoke_examples.sh`;
- sdist and wheel built from the tree, `twine check --strict`, `scripts/accept_installed.py --check-dist`, and the wheel installed into a clean virtual environment and checked by `scripts/accept_installed.py`.

For behaviour-preserving refactors, the 30-report byte-for-byte zero-drift check (`pick-place` and `box-pack` variants for the five arms, written with `--report`) can be run on demand via `dev/accept_golden.sh [--all-envs] record <label>` to record a baseline, followed by `dev/accept_golden.sh [--all-envs] compare <label> <baseline_dir>` to verify zero drift (`CONDA_ENVS_DIR`, `GOLDEN_ENVS`, and `ACCEPT_OUTPUT_ROOT` overrides supported).

Commits that are not pushed do not need this acceptance.

## Changes That Need Extra Care

**Models and meshes.** The atomic MJCF parts (grouped under `ufactory_mujoco/models/` into `robots/`, `end_effectors/`, `cameras/`, `mounts/`, and `accessories/`) and meshes are generated by the maintainers' internal asset tools, which are not part of this repository. Combinations and the pick-place / box-pack scenes are assembled at runtime by `ufactory_mujoco/compose.py` from these parts and the data in `ufactory_mujoco/robots.py`; task props come from the presets in `ufactory_mujoco/configs/default.yaml`. Do not edit generated files by hand; report model or mesh problems in an issue. Visual meshes keep the full upstream tessellation. `robots/xarm6/scene_obstacles.xml` is maintained by hand and may be changed in a pull request.

**Real robot.** Tests and CI never connect to a robot. A change to `ufactory_mujoco/xarm_robot.py`, `ufactory_mujoco/safety.py` or a hardware mode must keep the read-only default and the `--confirm-real` gate. Say in the pull request how you tested it (`sdk-sim` or a real arm). Do not add the controller address, serial number or calibration file of your own robot.

**Third-party assets.** A new asset keeps its upstream license. Record its source in `NOTICE` and add the license text to `licenses/`.

## Project Structure

```text
.github/media/             README demo GIFs
calibrations/              Local gitignored output dir for per-unit kinematic calibration YAMLs (created by export-calibration)
ufactory_mujoco/           Package CLI, tasks, safety gates, and backend docs (`README.md`, `README_zh.md`)
  models/                  Atomic MJCF parts (`robots/`, `end_effectors/`, `cameras/`, `mounts/`,
                           `accessories/`) with meshes, `robots/xarm6/scene_obstacles.xml`, and model docs (`README.md`, `README_zh.md`)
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
  torque_monitor.py        Runtime arm joint torque overload monitor
  collision_detection.py   Firmware-aligned C31 current-dynamics collision detector (single and batched)
  collision_monitor.py     Closed-loop MuJoCo C31 collision monitor with latch and single-shot rebound
  servo_lag.py             Opt-in arm servo lag layer (delay + LPF or native MuJoCo delay/nsample)
  g2.py                    Gripper G2 linkage model, force table, and vectorized position/force servo
  bio_g2.py                Bio Gripper G2 calibrated model and rate-limited position/force servo
  robotiq.py               Robotiq 2F-85 / 2F-140 linkage model, datasheet curve, and position/force servo
  grippers.py              Gripper capability registry (`GripperActuationKind`, `GRIPPER_SPECS`), gap mapping, finger contact checks and forces
  gripper_protocol.py      Lightweight `SimGripperProtocol` and MuJoCo end-effector backend adapters
  preflight.py             Grasp geometry and pick-place/box-pack preflight with RRT-Connect detours
  kinematics.py            FK, Jacobians, manipulability, and DLS IK
  trajectory.py            JointTrajectory, quintic/LSPB, spline, Cartesian line
  planning.py              Collision/clearance queries, RRT-Connect, and path shortcutting
  dynamics/                Mass matrix, gravity/Coriolis, inverse/forward dynamics, payload, Schema v4 torque validation CLI (`dynamics-*`), and validation docs (`README.md`, `README_zh.md`)
  tasks/                   pick-place, box-pack and dynamics commands (sharing _common.py)
  cli.py, __main__.py      `ufactory-mujoco` / `python -m ufactory_mujoco` entry point
  viewer.py                Passive viewer with Linux GLFW/X11 handling
examples/simulation/       Examples 01–12
scripts/                   Verification, quality gate, and smoke scripts (`quality_check.py`, `check_architecture.py`, `check_cli_docs.py`, `check_links.py`, `accept_installed.py`, `smoke_examples.sh`)
tests/                     Test suite (pytest)
```

## Documentation

- `README.md` and `README_zh.md` describe the same content, as does each subdirectory `README.md` / `README_zh.md` pair under `ufactory_mujoco/` and `examples/`. Update both languages.
- Add user-visible changes to `CHANGELOG.md`.
- Measured numbers (accuracy, timing, sizes) state the Python and MuJoCo versions they were measured with. When behaviour changes, measure again instead of copying old numbers.

## Commits and Pull Requests

- Commit messages follow `type(scope): summary`, with the types `feat`, `fix`, `docs`, `test`, `build`, `chore`, `refactor` and `perf`. Example: `fix(examples): keep 02_joint_control demo poses off the floor`.
- Keep one logical change per commit. A generator change and the files it regenerates belong in the same commit.
- A pull request must pass every CI job. Describe what changed, how you tested it, and any change in simulation or benchmark results.

## Security and Conduct

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Participation in this project is covered by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Contributions are released under the repository's MIT license (see [LICENSE](LICENSE)).
