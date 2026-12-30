"""Cross-environment Python quality check entry point for ufactory_mujoco.

Runs Ruff (E/F/W/B/I), core-domain mypy, pure-AST architecture/layering checks,
Markdown link checks, CLI/doc consistency checks, optional pytest (with optional
pytest-xdist parallelism), and full release packaging + clean-venv wheel
acceptance (`--mode release`). Works identically across Python 3.12–3.14.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _default_env(extra: dict[str, str] | None = None, *, unset: tuple[str, ...] = ()) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("MALLOC_ARENA_MAX", "2")
    for key in unset:
        env.pop(key, None)
    if extra:
        env.update(extra)
    return env


def _run_step(
    name: str,
    cmd: list[str],
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
) -> tuple[bool, float]:
    print(f"\n==> [{name}] {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, env=_default_env() if env is None else env)
    elapsed = time.monotonic() - t0
    status = "PASS" if proc.returncode == 0 else f"FAIL (exit {proc.returncode})"
    print(f"<== [{name}] {status} ({elapsed:.2f}s)", flush=True)
    return proc.returncode == 0, elapsed


def _interpreter_has_module(python_exe: str, module_name: str) -> bool:
    """Return True when ``module_name`` is importable in the target ``python_exe`` environment."""
    try:
        proc = subprocess.run(
            [
                python_exe,
                "-B",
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


def _resolve_tool_cmd(python_exe: str, tools_python: str | None, module_name: str) -> list[str] | None:
    """Resolve ``<py> -m <module>`` across target/tools interpreters, falling back to ``PATH`` CLI."""
    candidates: list[str] = []
    if tools_python:
        candidates.append(tools_python)
    if python_exe not in candidates:
        candidates.append(python_exe)
    for cand in candidates:
        if _interpreter_has_module(cand, module_name):
            return [cand, "-m", module_name]
    cli = shutil.which(module_name)
    if cli:
        return [cli]
    return None


def _export_clean_worktree(src_root: Path, dst_src: Path) -> None:
    """Copy git-tracked + non-ignored untracked files (excluding staged/unstaged deletions) to ``dst_src``."""
    dst_src.mkdir(parents=True, exist_ok=True)
    listed = subprocess.run(
        ["git", "ls-files", "-z", "-co", "--exclude-standard"],
        cwd=src_root,
        capture_output=True,
        check=True,
    )
    deleted = subprocess.run(
        ["git", "ls-files", "-z", "-d"],
        cwd=src_root,
        capture_output=True,
        check=True,
    )
    deleted_set = {p for p in deleted.stdout.decode("utf-8").split("\0") if p}
    rel_paths = sorted(
        p for p in listed.stdout.decode("utf-8").split("\0") if p and p not in deleted_set
    )
    for rel in rel_paths:
        src_path = src_root / rel
        if not src_path.is_file() and not src_path.is_symlink():
            continue
        dst_path = dst_src / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if src_path.is_symlink():
            dst_path.symlink_to(os.readlink(src_path))
        else:
            shutil.copy2(src_path, dst_path)


def _run_release_packaging(
    python_exe: str,
    *,
    tools_python: str | None,
    work_dir: Path,
    keep_going: bool,
    src_root: Path = ROOT,
) -> list[tuple[str, bool, float]]:
    """Build sdist/wheel from a clean tree snapshot, run twine/archive checks, and test clean-venv install."""
    results: list[tuple[str, bool, float]] = []

    build_cmd_prefix = None
    for cand in ([tools_python, python_exe] if tools_python else [python_exe]):
        if cand and _interpreter_has_module(cand, "build"):
            build_cmd_prefix = [cand, "-m", "build"]
            break
    twine_cmd_prefix = _resolve_tool_cmd(python_exe, tools_python, "twine")

    if build_cmd_prefix is None or twine_cmd_prefix is None:
        missing = [
            name
            for name, prefix in (("build", build_cmd_prefix), ("twine", twine_cmd_prefix))
            if prefix is None
        ]
        print(
            f"ERROR: --mode release requires {', '.join(missing)} "
            "(install via `pip install build twine` or pass `--tools-python <interpreter>`).",
            file=sys.stderr,
        )
        return [("release-tools", False, 0.0)]

    src_copy = work_dir / "src"
    dist_dir = work_dir / "dist"
    ref_json = work_dir / "reference.json"
    dist_json = work_dir / "distribution.json"
    venv_dir = work_dir / "venv"
    installed_out = work_dir / "installed"
    empty_dir = work_dir / "empty"

    t0 = time.monotonic()
    print(f"\n==> [pkg-snapshot] exporting clean worktree into {src_copy}", flush=True)
    try:
        _export_clean_worktree(src_root, src_copy)
        snap_ok = True
    except Exception as exc:
        print(f"ERROR exporting clean worktree: {exc}", file=sys.stderr)
        snap_ok = False
    snap_elapsed = time.monotonic() - t0
    print(f"<== [pkg-snapshot] {'PASS' if snap_ok else 'FAIL'} ({snap_elapsed:.2f}s)", flush=True)
    results.append(("pkg-snapshot", snap_ok, snap_elapsed))
    if not snap_ok:
        return results

    src_env = _default_env({"PYTHONPATH": str(src_copy)})
    accept_script = str(src_copy / "scripts" / "accept_installed.py")

    pkg_steps: list[tuple[str, list[str], Path, dict[str, str]]] = [
        (
            "pkg-reference",
            [python_exe, accept_script, "--record-reference", str(ref_json)],
            src_copy,
            src_env,
        ),
        (
            "pkg-build",
            [*build_cmd_prefix, "--outdir", str(dist_dir)],
            src_copy,
            _default_env(),
        ),
    ]
    for name, cmd, step_cwd, step_env in pkg_steps:
        ok, elapsed = _run_step(name, cmd, cwd=step_cwd, env=step_env)
        results.append((name, ok, elapsed))
        if not ok and not keep_going:
            return results

    dist_archives = sorted(str(p) for p in dist_dir.glob("*") if p.is_file()) if dist_dir.is_dir() else []
    if not dist_archives:
        results.append(("pkg-twine", False, 0.0))
        if not keep_going:
            return results
    else:
        ok, elapsed = _run_step("pkg-twine", [*twine_cmd_prefix, "check", "--strict", *dist_archives])
        results.append(("pkg-twine", ok, elapsed))
        if not ok and not keep_going:
            return results

    ok, elapsed = _run_step(
        "pkg-check-dist",
        [
            python_exe,
            accept_script,
            "--check-dist",
            str(dist_dir),
            "--reference",
            str(ref_json),
            "--report",
            str(dist_json),
        ],
        cwd=src_copy,
        env=src_env,
    )
    results.append(("pkg-check-dist", ok, elapsed))
    if not ok and not keep_going:
        return results

    wheels = sorted(dist_dir.glob("ufactory_mujoco-*.whl")) if dist_dir.is_dir() else []
    if len(wheels) != 1:
        print(f"ERROR: expected exactly 1 wheel in {dist_dir}, found {[w.name for w in wheels]}", file=sys.stderr)
        results.append(("pkg-install-accept", False, 0.0))
        return results

    installed_out.mkdir(parents=True, exist_ok=True)
    empty_dir.mkdir(parents=True, exist_ok=True)
    venv_py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    lock_file = src_copy / "requirements-lock.txt"
    pip_install_cmd = [str(venv_py), "-m", "pip", "install"]
    if lock_file.is_file():
        pip_install_cmd.extend(["-c", str(lock_file)])
    pip_install_cmd.append(str(wheels[0]))

    clean_env = _default_env(unset=("PYTHONPATH",))
    install_steps: list[tuple[str, list[str], Path, dict[str, str]]] = [
        ("venv-create", [python_exe, "-m", "venv", str(venv_dir)], work_dir, clean_env),
        ("venv-install", pip_install_cmd, empty_dir, clean_env),
        ("venv-pip-check", [str(venv_py), "-m", "pip", "check"], empty_dir, clean_env),
        (
            "pkg-install-accept",
            [
                str(venv_py),
                "-I",
                accept_script,
                "--reference",
                str(ref_json),
                "--out-dir",
                str(installed_out),
            ],
            empty_dir,
            clean_env,
        ),
    ]
    for name, cmd, step_cwd, step_env in install_steps:
        ok, elapsed = _run_step(name, cmd, cwd=step_cwd, env=step_env)
        results.append((name, ok, elapsed))
        if not ok and not keep_going:
            return results

    return results


def _build_steps(
    args: argparse.Namespace, *, reexport_config: str | None = None
) -> list[tuple[str, list[str]]]:
    py = args.python
    steps: list[tuple[str, list[str]]] = [
        ("ruff", [py, "-m", "ruff", "check", "."]),
    ]
    if not args.skip_mypy:
        steps.append(("mypy-core", [py, "-m", "mypy"]))
        reexport_cmd = [py, "-m", "mypy"]
        if reexport_config is not None:
            reexport_cmd.extend(["--config-file", reexport_config])
        reexport_cmd.extend([
            "--strict",
            "--python-version",
            "3.12",
            "--ignore-missing-imports",
            "--follow-imports=silent",
            "-c",
            "from ufactory_mujoco import SimRobot, ArmDynamics, ArmCollisionMonitor, ServoLagConfig; "
            "from ufactory_mujoco.g2 import checked; "
            "from ufactory_mujoco.calibration import rpy_to_matrix, matrix_to_rpy; "
            "from ufactory_mujoco.config import ConfigError",
        ])
        steps.append(("mypy-reexports", reexport_cmd))
    steps.append(("architecture-ast", [py, str(ROOT / "scripts/check_architecture.py")]))
    steps.append(("markdown-links", [py, str(ROOT / "scripts/check_links.py")]))
    steps.append(("cli-docs", [py, str(ROOT / "scripts/check_cli_docs.py")]))

    if args.mode in ("fast", "full", "release"):
        pytest_label = "pytest-fast" if args.mode == "fast" else "pytest-full"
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
        steps.append((pytest_label, pytest_cmd))

    if args.mode == "release":
        steps.append(("smoke-examples", ["bash", str(ROOT / "scripts/smoke_examples.sh")]))

    return steps


def _prepare_out_dir(out_dir: Path) -> Path:
    if out_dir.is_symlink():
        raise ValueError(f"Refusing symlinked --out-dir: {out_dir}")
    resolved = out_dir.resolve()
    if resolved.exists():
        raise ValueError(f"Refusing to overwrite existing --out-dir: {resolved}")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-environment quality check for ufactory_mujoco.")
    parser.add_argument(
        "--mode",
        choices=("static", "fast", "full", "release"),
        default="static",
        help=(
            "static (default): lint/mypy/AST/links/CLI-docs; "
            "fast: static + non-slow pytest; full: static + all pytest; "
            "release: full + example smoke + sdist/wheel build, twine, and clean-venv install acceptance"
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
        "--tools-python",
        default=None,
        help="Optional Python interpreter providing `build` and `twine` in --mode release",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional non-existent directory to retain build/wheel acceptance artifacts in --mode release",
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
    if args.out_dir is not None and args.mode != "release":
        parser.error("--out-dir is only supported with --mode release")

    retained_dir: Path | None = None
    if args.out_dir is not None:
        try:
            retained_dir = _prepare_out_dir(args.out_dir)
        except ValueError as exc:
            parser.error(str(exc))

    results: list[tuple[str, bool, float]] = []
    py_bin_dir = str(Path(args.python).resolve().parent)
    smoke_env = _default_env({
        "PYTHON": args.python,
        "PATH": f"{py_bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
    })

    # Minimal config overrides pyproject.toml's [tool.mypy].files, which otherwise rejects `-c`.
    with tempfile.TemporaryDirectory() as tmp_dir:
        reexport_cfg = Path(tmp_dir) / "mypy.ini"
        reexport_cfg.write_text("[mypy]\n", encoding="utf-8")
        aborted = False
        for name, cmd in _build_steps(args, reexport_config=str(reexport_cfg)):
            step_env = smoke_env if name == "smoke-examples" else None
            ok, elapsed = _run_step(name, cmd, env=step_env)
            results.append((name, ok, elapsed))
            if not ok and not args.keep_going:
                aborted = True
                break

        if args.mode == "release" and not aborted:
            work_dir = retained_dir if retained_dir is not None else (Path(tmp_dir) / "release")
            work_dir.mkdir(parents=True, exist_ok=True)
            pkg_results = _run_release_packaging(
                args.python,
                tools_python=args.tools_python,
                work_dir=work_dir,
                keep_going=args.keep_going,
            )
            results.extend(pkg_results)
            if retained_dir is not None:
                # Drop transient source copy and venv while keeping dist/, reference.json, and acceptance reports.
                shutil.rmtree(retained_dir / "src", ignore_errors=True)
                shutil.rmtree(retained_dir / "venv", ignore_errors=True)
                shutil.rmtree(retained_dir / "empty", ignore_errors=True)

    print("\nSummary:")
    for name, ok, elapsed in results:
        print(f"  {name:<20} {'PASS' if ok else 'FAIL'} ({elapsed:.2f}s)")
    return 0 if results and all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
