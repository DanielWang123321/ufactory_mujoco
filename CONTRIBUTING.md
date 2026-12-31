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

Dependencies are declared only in `pyproject.toml`. Core runtime dependencies exclude `xarm-python-sdk`; `.[test]` includes `xarm-python-sdk>=1.18.20` for offline `XArmAPI` autospec signature checks.

`requirements-lock.txt` (MuJoCo 4.2.0) pins the versions CI tests with (upstream PyPI MuJoCo 4.x pre-built macOS wheels target Apple Silicon `arm64` only). To reproduce a CI failure, install it first: `pip install -r requirements-lock.txt -e ".[test]"`.

## Checks

```bash
python scripts/quality_check.py --mode static               # Ruff E/F/W/B/I, core mypy, AST layering, links, CLI docs
python scripts/quality_check.py --mode fast --workers 2     # static checks + pytest -m "not slow" -n 2 --dist=loadfile
python scripts/quality_check.py --mode release              # full pre-release check + build/twine + clean-venv wheel check
python -m pytest tests -m "not slow" -n 2 --dist=loadfile   # day to day (parallel via pytest-xdist)
python -m pytest tests                                      # full suite (CI runs this serially on py3.14 and on v* tags)
```

- Individual static checks can also be invoked directly: `ruff check .`, `python scripts/check_architecture.py`, `python scripts/check_links.py`, and `python scripts/check_cli_docs.py`.
- Tests that need an optional package are skipped when it is missing.
- Tests that take 5 s or more (all parametrized cases together) carry `@pytest.mark.slow`: model and combination sweeps, full task simulations and example subprocesses. Mark a new test the same way when it takes that long.
- `tests/conftest.py` scales MuJoCo's asset cache budget automatically when `pytest-xdist` runs multiple workers (`PYTEST_XDIST_WORKER_COUNT`), and `scripts/quality_check.py` defaults `MALLOC_ARENA_MAX=2`. Always pair `-n` with `--dist=loadfile` so module-level `gc.collect()` / `malloc_trim(0)` boundaries stay intact and heavy asset modules (such as `test_linear_motor.py`) are not duplicated across workers. Run one `pytest` invocation at a time.
- While iterating, run the files that cover your change, for example `python -m pytest tests/test_robot_control.py`.
- Examples must keep running with `--headless`. CI and local release acceptance invoke [scripts/smoke_examples.sh](scripts/smoke_examples.sh).

CI runs these jobs on every pull request (`.github/workflows/ci.yml`):

| Job | Checks |
| :--- | :--- |
| `lint` | `python scripts/quality_check.py --mode static` (Ruff `E/F/W/B/I`, core-domain `mypy`, `mypy --strict` public re-exports, pure-AST forbidden-import/layering/cycle check, Markdown link check, and live CLI/doc consistency check) |
| `test` | serial full `pytest` on Python 3.14 and on `v*` tags / manual full-matrix runs (avoids 16 GiB runner OOM on heavy asset suites), and `-m "not slow" -n 2 --dist=loadfile` on Python 3.12 / 3.13 for PRs/pushes, plus headless example smoke checks via `scripts/smoke_examples.sh` |
| `compat-mujoco-401` | Python 3.12 + MuJoCo 4.0.1 compatibility check covering C31 collision monitoring, servo lag, and version guards |
| `sdk-contract` | Python 3.13 + `xarm-python-sdk==1.18.20` offline packet, signature, and safety tests |
| `build` | sdist and wheel, `twine check --strict`, `scripts/accept_installed.py --check-dist` |
| `installed` | the wheel installed into a clean environment on Python 3.12, 3.13 and 3.14, checked by `scripts/accept_installed.py` |
| `release` | `v*` tag pushes only: after all checks pass, verifies tag parity with `pyproject.toml`, writes `SHA256SUMS.txt`, and creates/updates a Draft GitHub Release with wheel, sdist, checksums, and extracted changelog notes |

PyPI / TestPyPI publishing is handled separately by `.github/workflows/publish.yml` via OIDC Trusted Publishing (`pypa/gh-action-pypi-publish@release/v1`, `id-token: write`, no long-lived API tokens): publishing a **non-prerelease** GitHub Release verifies tag/HEAD parity and successful tag-push `ci.yml` completion, downloads the CI-verified Release wheel/sdist and `SHA256SUMS.txt`, validates metadata/resources/checksums and clean-venv wheel smoke checks (including `__version__` parity), and publishes to the `pypi` environment. GitHub prereleases are blocked from production PyPI. Manual `workflow_dispatch` supports targeting `testpypi` (default, builds from ref) or `pypi` (requires an already-published non-prerelease GitHub Release for the tag).

### Release Acceptance

Before tagging a release, maintainers run `python scripts/quality_check.py --mode release` (requires `build` and `twine`; runs static checks, full `pytest`, `scripts/smoke_examples.sh`, clean-worktree sdist/wheel build, `twine check --strict`, archive verification, and clean-venv wheel acceptance via `scripts/accept_installed.py`). Pass `--python <interpreter>` to validate additional Python 3.12–3.14 environments, `--tools-python <interpreter>` when `build`/`twine` live in a separate tooling environment, and `--out-dir <dir>` to retain built distributions and acceptance reports. Local commits that are not pushed and ordinary branch pushes do not need full release acceptance.

## Changes That Need Extra Care

**Models and meshes.** The atomic MJCF parts (grouped under `ufactory_mujoco/models/` into `robots/`, `end_effectors/`, `cameras/`, `mounts/`, and `accessories/`) and meshes are generated by the maintainers' internal asset tools, which are not part of this repository. Combinations and the pick-place / box-pack scenes are assembled at runtime by `ufactory_mujoco/compose.py` from these parts and the data in `ufactory_mujoco/robots.py`; task props come from the presets in `ufactory_mujoco/configs/default.yaml`. Do not edit generated files by hand; report model or mesh problems in an issue. Visual meshes keep the full upstream tessellation. `robots/xarm6/scene_obstacles.xml` is maintained by hand and may be changed in a pull request.

**Real robot.** Tests and CI never connect to a robot. A change to `ufactory_mujoco/xarm_robot.py`, `ufactory_mujoco/safety.py` or a hardware mode must keep the read-only default and the `--confirm-real` check. Say in the pull request how you tested it (`sdk-sim` or a real arm). Do not add the controller address, serial number or calibration file of your own robot.

**Third-party assets.** A new asset keeps its upstream license. Record its source in `NOTICE` and add the license text to `licenses/`.

## Project Structure

```text
.github/media/             README demo GIFs
calibrations/              Local gitignored output dir for per-unit kinematic calibration YAMLs (created by export-calibration)
ufactory_mujoco/           Core Python package (see ufactory_mujoco/README.md for module details)
  models/                  Atomic MJCF parts (`robots/`, `end_effectors/`, `cameras/`, `mounts/`, `accessories/`) and model docs
  configs/                 Task presets (`default.yaml`), validation poses (`dynamics_validation_pose.yaml`), joint dynamics (`joint_dynamics.yaml`)
  dynamics/                Rigid-body dynamics, 20-pose torque validation CLIs (`dynamics-*`), and validation docs
  tasks/                   Scripted `pick-place`, `box-pack`, and `dynamics` task runners
examples/simulation/       Headless/interactive hardware and model simulation examples
scripts/                   Static quality checks, architecture/link/CLI checkers, wheel acceptance, and example smoke checks
tests/                     Pytest suite
```

## Documentation

- `README.md` and `README_zh.md` describe the same content, as does each subdirectory `README.md` / `README_zh.md` pair under `ufactory_mujoco/` and `examples/`. Update both languages.
- Add user-visible changes to `CHANGELOG.md`.
- Measured numbers (accuracy, timing, sizes) state the Python and MuJoCo versions they were measured with. When behaviour changes, measure again instead of copying old numbers.

## Commits and Pull Requests

- Commit messages follow `type(scope): summary`, with the types `feat`, `fix`, `docs`, `test`, `build`, `chore`, `refactor` and `perf`. Example: `fix(examples): keep joint_control demo poses off the floor`.
- Keep one logical change per commit. A generator change and the files it regenerates belong in the same commit.
- A pull request must pass every CI job. Describe what changed, how you tested it, and any change in simulation or benchmark results.

## Security and Conduct

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Participation in this project is covered by the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Contributions are released under the repository's MIT license (see [LICENSE](LICENSE)).
