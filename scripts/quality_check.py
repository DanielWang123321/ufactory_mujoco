"""Cross-environment Python quality gate entry point for ufactory_mujoco.

Runs Ruff (E/F/W/B/I), core-domain mypy, pure-AST architecture/layering checks,
Markdown link checks, CLI/doc consistency checks, and optional pytest (with
optional pytest-xdist parallelism). Works identically across Python 3.12–3.14
without bash-only dependencies.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Typed core-domain modules checked by mypy in CI and local quality runs.
CORE_MYPY_TARGETS: tuple[str, ...] = (
    "ufactory_mujoco/_arm_mapping.py",
    "ufactory_mujoco/_gripper_math.py",
    "ufactory_mujoco/_rotations.py",
    "ufactory_mujoco/_sdk.py",
    "ufactory_mujoco/_sim_step.py",
    "ufactory_mujoco/bio_g2.py",
    "ufactory_mujoco/collision_detection.py",
    "ufactory_mujoco/collision_monitor.py",
    "ufactory_mujoco/config.py",
    "ufactory_mujoco/dynamics/motion.py",
    "ufactory_mujoco/dynamics/plotting.py",
    "ufactory_mujoco/dynamics/profiles.py",
    "ufactory_mujoco/dynamics/report.py",
    "ufactory_mujoco/dynamics/rt30000.py",
    "ufactory_mujoco/ft_sensor.py",
    "ufactory_mujoco/g2.py",
    "ufactory_mujoco/gripper_protocol.py",
    "ufactory_mujoco/grippers.py",
    "ufactory_mujoco/joint_dynamics.py",
    "ufactory_mujoco/kinematics.py",
    "ufactory_mujoco/planning.py",
    "ufactory_mujoco/robot_interface.py",
    "ufactory_mujoco/robotiq.py",
    "ufactory_mujoco/robots.py",
    "ufactory_mujoco/servo_lag.py",
    "ufactory_mujoco/torque_monitor.py",
    "ufactory_mujoco/trajectory.py",
)


def _run_step(name: str, cmd: list[str]) -> tuple[bool, float]:
    print(f"\n==> [{name}] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    env = dict(os.environ)
    env.setdefault("MALLOC_ARENA_MAX", "2")
    proc = subprocess.run(cmd, cwd=ROOT, env=env)
    elapsed = time.monotonic() - t0
    status = "PASS" if proc.returncode == 0 else f"FAIL (exit {proc.returncode})"
    print(f"<== [{name}] {status} ({elapsed:.2f}s)", flush=True)
    return proc.returncode == 0, elapsed


def _interpreter_has_module(python_exe: str, module_name: str) -> bool:
    """Return True when ``module_name`` is importable in the target ``python_exe`` environment."""
    try:
        same_interp = Path(python_exe).resolve() == Path(sys.executable).resolve()
    except OSError:
        same_interp = python_exe == sys.executable
    if same_interp:
        return importlib.util.find_spec(module_name) is not None
    try:
        proc = subprocess.run(
            [
                python_exe,
                "-c",
                f"import importlib.util, sys; sys.exit(0 if importlib.util.find_spec({module_name!r}) else 1)",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0


def _build_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    py = args.python
    steps: list[tuple[str, list[str]]] = [
        ("ruff", [py, "-m", "ruff", "check", "."]),
    ]
    if not args.skip_mypy:
        steps.append(("mypy-core", [py, "-m", "mypy", *CORE_MYPY_TARGETS]))
        steps.append(
            (
                "mypy-reexports",
                [
                    py,
                    "-m",
                    "mypy",
                    "--strict",
                    "--follow-imports=silent",
                    "-c",
                    "from ufactory_mujoco import SimRobot, ArmDynamics, ArmCollisionMonitor, ServoLagConfig; "
                    "from ufactory_mujoco.g2 import checked; "
                    "from ufactory_mujoco.calibration import rpy_to_matrix, matrix_to_rpy; "
                    "from ufactory_mujoco.config import ConfigError",
                ],
            )
        )
    steps.append(("architecture-ast", [py, str(ROOT / "scripts/check_architecture.py")]))
    steps.append(("markdown-links", [py, str(ROOT / "scripts/check_links.py")]))
    steps.append(("cli-docs", [py, str(ROOT / "scripts/check_cli_docs.py")]))

    if args.mode in ("fast", "full"):
        pytest_cmd = [py, "-m", "pytest", "tests"]
        if args.mode == "fast":
            pytest_cmd.extend(["-m", "not slow"])
        if args.workers > 1:
            if _interpreter_has_module(py, "xdist"):
                pytest_cmd.extend(["-n", str(args.workers), "--dist=loadfile"])
            else:
                print(
                    f"NOTE: pytest-xdist not installed for {py}; running pytest serially.",
                    file=sys.stderr,
                )
        pytest_cmd.append("-q")
        steps.append((f"pytest-{args.mode}", pytest_cmd))
    return steps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-environment quality gate for ufactory_mujoco.")
    parser.add_argument(
        "--mode",
        choices=("static", "fast", "full"),
        default="static",
        help=(
            "static (default): lint/mypy/AST/links/CLI-docs; "
            "fast: static + non-slow pytest; full: static + all pytest"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="pytest-xdist worker count when running pytest (default: 1; recommended 2 on CI / 2-4 locally)",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke checks with (default: current interpreter)",
    )
    parser.add_argument(
        "--skip-mypy",
        action="store_true",
        help="Skip core-domain mypy check (for environments without mypy installed)",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Run all remaining steps even after a failure and summarize at the end",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    results: list[tuple[str, bool, float]] = []
    for name, cmd in _build_steps(args):
        ok, elapsed = _run_step(name, cmd)
        results.append((name, ok, elapsed))
        if not ok and not args.keep_going:
            break

    print("\nSummary:")
    for name, ok, elapsed in results:
        print(f"  {name:<18} {'PASS' if ok else 'FAIL'} ({elapsed:.2f}s)")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
