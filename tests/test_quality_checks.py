"""Tests for static architecture rules, CLI/doc consistency, and worker-aware cache sizing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shared_smoke_script_and_ci_wiring() -> None:
    """scripts/smoke_examples.sh exists, is valid bash, and CI invokes it directly."""
    import subprocess

    smoke = ROOT / "scripts" / "smoke_examples.sh"
    assert smoke.is_file()
    res = subprocess.run(["bash", "-n", str(smoke)], cwd=ROOT, text=True, capture_output=True, timeout=15)
    assert res.returncode == 0, res.stderr

    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "bash scripts/smoke_examples.sh" in ci_text


def test_architecture_ast_has_no_violations():
    arch = _load_script("check_architecture")
    assert arch.check_architecture() == []


def test_architecture_ast_detects_forbidden_import(tmp_path: Path):
    arch = _load_script("check_architecture")
    pkg = tmp_path / "ufactory_mujoco"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "robots.py").write_text(
        "import pinocchio\nimport torch\nfrom scipy.signal import butter\n",
        encoding="utf-8",
    )
    problems = arch.check_architecture(pkg)
    assert any("forbidden import 'pinocchio'" in msg for msg in problems)
    assert any("forbidden import 'torch'" in msg for msg in problems)
    assert any("forbidden import from 'scipy.signal'" in msg for msg in problems)


def test_architecture_ast_detects_layer_violation_and_cycle(tmp_path: Path):
    arch = _load_script("check_architecture")
    pkg = tmp_path / "ufactory_mujoco"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "robots.py").write_text("from . import sim_robot\n", encoding="utf-8")
    (pkg / "sim_robot.py").write_text("from . import robots\n", encoding="utf-8")
    problems = arch.check_architecture(pkg)
    assert any("must not import internal modules" in msg for msg in problems)
    assert any("top-level import cycle" in msg for msg in problems)
    assert any("layer violation" in msg for msg in problems)


def test_cli_docs_consistency_passes():
    cli_docs = _load_script("check_cli_docs")
    assert cli_docs.check_cli_docs() == []


def test_conftest_default_cache_scales_with_xdist_workers(monkeypatch: pytest.MonkeyPatch):
    import conftest

    monkeypatch.delenv("UFACTORY_MUJOCO_CACHE_MIB", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    single = conftest._default_cache_mib()

    monkeypatch.setenv("PYTEST_XDIST_WORKER_COUNT", "4")
    quad = conftest._default_cache_mib()
    assert 256 <= quad < single

    monkeypatch.setenv("UFACTORY_MUJOCO_CACHE_MIB", "512")
    assert conftest._default_cache_mib() == 512


def test_quality_check_core_mypy_targets_exist():
    import tomllib

    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    files = cfg["tool"]["mypy"]["files"]
    assert len(files) >= 20
    assert "ufactory_mujoco/safety.py" in files
    assert "ufactory_mujoco/sim_robot.py" in files
    for rel in files:
        assert (ROOT / rel).is_file(), f"Missing core mypy target: {rel}"


def test_publish_workflow_uses_oidc_without_static_tokens():
    import yaml

    wf = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    assert "publish-testpypi" in jobs and "publish-pypi" in jobs
    for job_name in ("publish-testpypi", "publish-pypi"):
        job = jobs[job_name]
        assert job["permissions"]["id-token"] == "write"
        publish_steps = [s for s in job["steps"] if "gh-action-pypi-publish" in str(s.get("uses", ""))]
        assert len(publish_steps) == 1
        assert "password" not in publish_steps[0].get("with", {})


def test_n05_quality_check_probes_target_interpreter_for_xdist(monkeypatch, tmp_path: Path):
    """N05 & 15: _build_steps checks xdist in --python target interpreter, including symlinked venvs."""
    import argparse
    import subprocess
    import sys

    qc = _load_script("quality_check")
    real_run = subprocess.run

    def _make_args(py_path: str) -> argparse.Namespace:
        return argparse.Namespace(
            mode="fast",
            workers=2,
            python=py_path,
            skip_mypy=True,
            keep_going=False,
        )

    # Symlinked minimal venv sharing the exact same Python binary (Path.resolve() == sys.executable.resolve())
    # but isolated via pyvenv.cfg without xdist installed must report False.
    venv_py = tmp_path / "venv" / "bin" / "python"
    venv_py.parent.mkdir(parents=True)
    venv_py.symlink_to(sys.executable)
    (tmp_path / "venv" / "pyvenv.cfg").write_text(
        f"home = {Path(sys.executable).parent}\ninclude-system-site-packages = false\n",
        encoding="utf-8",
    )
    probe_code = "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('xdist') else 1)"
    actual_probe = real_run([str(venv_py), "-B", "-c", probe_code], check=False)
    assert qc._interpreter_has_module(str(venv_py), "xdist") is (actual_probe.returncode == 0)
    assert qc._interpreter_has_module(str(venv_py), "xdist") is False

    # Direction 1: launcher has xdist, target does NOT -> no -n flag.
    monkeypatch.setattr(
        qc.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=1),
    )
    steps_no = dict(qc._build_steps(_make_args("/fake/py_without_xdist")))
    assert "-n" not in steps_no["pytest-fast"]

    # Direction 2: launcher does NOT have xdist, target DOES -> includes -n 2 --dist=loadfile.
    monkeypatch.setattr(
        qc.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0),
    )
    steps_yes = dict(qc._build_steps(_make_args("/fake/py_with_xdist")))
    assert "-n" in steps_yes["pytest-fast"] and "--dist=loadfile" in steps_yes["pytest-fast"]


def test_quality_check_release_mode_steps_and_packaging_checks(monkeypatch, tmp_path: Path):
    """--mode release schedules full pytest + smoke_examples, guards --out-dir, and snapshots clean git tree."""
    import argparse
    import subprocess
    import zipfile

    qc = _load_script("quality_check")

    rel_args = argparse.Namespace(
        mode="release",
        workers=1,
        python="/fake/py",
        tools_python=None,
        out_dir=None,
        skip_mypy=False,
        keep_going=False,
    )
    step_names = [name for name, _ in qc._build_steps(rel_args)]
    assert "pytest-full" in step_names
    assert "smoke-examples" in step_names

    # --out-dir refuses non-release mode, existing directories, and symlinks.
    with pytest.raises(SystemExit):
        qc.main(["--mode", "static", "--out-dir", str(tmp_path / "unused")])
    existing = tmp_path / "existing_out"
    existing.mkdir()
    (existing / "keep.txt").write_text("safe", encoding="utf-8")
    with pytest.raises(SystemExit):
        qc.main(["--mode", "release", "--out-dir", str(existing)])
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "safe"
    sym_out = tmp_path / "sym_out"
    sym_out.symlink_to(existing, target_is_directory=True)
    with pytest.raises(SystemExit):
        qc.main(["--mode", "release", "--out-dir", str(sym_out)])

    # Clean worktree snapshot copies tracked + untracked non-ignored files while excluding gitignored/deleted files.
    repo = tmp_path / "mini_repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / ".gitignore").write_text("dev/\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("ok", encoding="utf-8")
    (repo / "deleted.txt").write_text("gone", encoding="utf-8")
    (repo / "scripts" / "accept_installed.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "requirements-lock.txt").write_text("numpy==2.0.0\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
    (repo / "deleted.txt").unlink()
    (repo / "untracked.txt").write_text("new", encoding="utf-8")
    (repo / "dev").mkdir()
    (repo / "dev" / "secret.txt").write_text("ignored", encoding="utf-8")

    snap_dst = tmp_path / "snap"
    qc._export_clean_worktree(repo, snap_dst)
    assert (snap_dst / "tracked.txt").is_file()
    assert (snap_dst / "untracked.txt").is_file()
    assert not (snap_dst / "deleted.txt").exists()
    assert not (snap_dst / "dev").exists()

    # Missing build/twine fails fast with release-tools stage.
    monkeypatch.setattr(qc, "_interpreter_has_module", lambda _py, _mod: False)
    monkeypatch.setattr(qc.shutil, "which", lambda _name: None)
    fail_res = qc._run_release_packaging("/fake/py", tools_python=None, work_dir=tmp_path / "w1", keep_going=False)
    assert fail_res == [("release-tools", False, 0.0)]

    # Simulated full packaging pipeline with --tools-python executes all 8 stages cleanly.
    monkeypatch.setattr(
        qc,
        "_interpreter_has_module",
        lambda py, mod: (py == "/tools/py" and mod in ("build", "twine")),
    )
    executed: list[tuple[str, list[str]]] = []

    def _fake_run_step(name: str, cmd: list[str], *, cwd: Path = ROOT, env=None) -> tuple[bool, float]:
        del cwd, env
        executed.append((name, cmd))
        if name == "pkg-build":
            out_idx = cmd.index("--outdir") + 1
            d = Path(cmd[out_idx])
            d.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(d / "ufactory_mujoco-0.3.0-py3-none-any.whl", "w") as zf:
                zf.writestr("ufactory_mujoco/__init__.py", "")
            (d / "ufactory_mujoco-0.3.0.tar.gz").write_bytes(b"sdist")
        return True, 0.01

    monkeypatch.setattr(qc, "_run_step", _fake_run_step)
    ok_res = qc._run_release_packaging(
        "/target/py",
        tools_python="/tools/py",
        work_dir=tmp_path / "w2",
        keep_going=False,
        src_root=repo,
    )
    assert [name for name, ok, _ in ok_res if ok] == [
        "pkg-snapshot",
        "pkg-reference",
        "pkg-build",
        "pkg-twine",
        "pkg-check-dist",
        "venv-create",
        "venv-install",
        "venv-pip-check",
        "pkg-install-accept",
    ]
    cmds_by_name = dict(executed)
    assert cmds_by_name["pkg-build"][:3] == ["/tools/py", "-m", "build"]
    assert cmds_by_name["pkg-twine"][:3] == ["/tools/py", "-m", "twine"]
    assert "-c" in cmds_by_name["venv-install"]
    assert "-I" in cmds_by_name["pkg-install-accept"]


def test_accept_installed_verify_release_meta(tmp_path: Path):
    """verify_release_meta enforces tag/HEAD/version parity, prerelease refusal, and CHANGELOG heading."""
    import subprocess

    ai = _load_script("accept_installed")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "ci@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "CI"], cwd=repo, check=True)
    pyproject = repo / "pyproject.toml"
    changelog = repo / "CHANGELOG.md"
    pyproject.write_text('[project]\nname = "ufactory_mujoco"\nversion = "1.2.3"\n', encoding="utf-8")
    changelog.write_text("# Changelog\n\n## [1.2.3] - 2026-12-29\n\n- ok\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "release"], cwd=repo, check=True)
    subprocess.run(["git", "tag", "v1.2.3"], cwd=repo, check=True)
    head_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    gh_out = tmp_path / "github_output"
    meta = ai.verify_release_meta(
        event_name="release",
        target_index="pypi",
        release_tag="refs/tags/v1.2.3",
        pyproject_path=pyproject,
        changelog_path=changelog,
        repo_dir=repo,
        github_output=gh_out,
    )
    assert meta == {
        "target_index": "pypi",
        "expected_tag": "v1.2.3",
        "tag_commit": head_sha,
        "pkg_version": "1.2.3",
    }
    assert f"tag_commit={head_sha}" in gh_out.read_text(encoding="utf-8")

    # Prerelease GitHub release or prerelease package version refused for PyPI
    with pytest.raises(SystemExit, match="prerelease"):
        ai.verify_release_meta(
            event_name="release",
            target_index="pypi",
            release_tag="v1.2.3",
            release_prerelease=True,
            pyproject_path=pyproject,
            changelog_path=changelog,
            repo_dir=repo,
        )

    # Missing tag refused for PyPI
    with pytest.raises(SystemExit, match="does not exist"):
        ai.verify_release_meta(
            event_name="release",
            target_index="pypi",
            release_tag="v9.9.9",
            pyproject_path=pyproject,
            changelog_path=changelog,
            repo_dir=repo,
        )

    # TestPyPI allows branch dispatch without a v-tag or matching CHANGELOG heading
    changelog.write_text("# Changelog\n", encoding="utf-8")
    test_meta = ai.verify_release_meta(
        event_name="workflow_dispatch",
        target_index="testpypi",
        input_ref="refs/heads/master",
        pyproject_path=pyproject,
        changelog_path=changelog,
        repo_dir=repo,
    )
    assert test_meta["expected_tag"] == "" and test_meta["target_index"] == "testpypi"

    # PyPI refuses missing CHANGELOG heading and mismatched tag/version
    changelog.write_text("# Changelog\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="CHANGELOG"):
        ai.verify_release_meta(
            event_name="release",
            target_index="pypi",
            release_tag="v1.2.3",
            pyproject_path=pyproject,
            changelog_path=changelog,
            repo_dir=repo,
        )

    pyproject.write_text('[project]\nname = "ufactory_mujoco"\nversion = "1.2.3a1"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="prerelease/dev"):
        ai.verify_release_meta(
            event_name="release",
            target_index="pypi",
            release_tag="v1.2.3",
            pyproject_path=pyproject,
            changelog_path=changelog,
            repo_dir=repo,
        )


def test_workflow_publish_and_ci_release_checks():
    """Verify publish delegates metadata check to accept_installed and CI release job dependencies."""
    import yaml

    pub = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    build_job = pub["jobs"]["build-and-verify"]
    assert "prerelease" in str(build_job.get("if", ""))
    assert "prerelease" in str(pub["jobs"]["publish-pypi"].get("if", ""))
    build_steps = build_job["steps"]
    verify_step = next(s for s in build_steps if s.get("name") == "Verify version parity and CHANGELOG entry")
    assert "scripts/accept_installed.py --verify-release-meta" in verify_step["run"]

    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert "sdk-contract" in ci["jobs"]
    release_needs = ci["jobs"]["release"]["needs"]
    assert "compat-mujoco-401" in release_needs
    assert "sdk-contract" in release_needs


def test_accept_installed_checksums_and_release_notes(tmp_path: Path):
    """accept_installed release helpers validate version/archives, emit SHA256SUMS, and render notes."""
    import zipfile

    ai = _load_script("accept_installed")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "ufactory_mujoco"\nversion = "9.8.7"\n', encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(
        "# Changelog\n\n## [9.8.7] - 2026-12-28\n\nRelease overview.\n\n### Added\n- Feature X\n",
        encoding="utf-8",
    )
    whl = dist_dir / "ufactory_mujoco-9.8.7-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("ufactory_mujoco/models/dummy.xml", "<mujoco/>")
    sdist = dist_dir / "ufactory_mujoco-9.8.7.tar.gz"
    sdist.write_bytes(b"fake-sdist")

    notes = tmp_path / "release_notes.md"
    ai.prepare_release_notes(
        dist_dir,
        tag="v9.8.7",
        notes_path=notes,
        pyproject_path=pyproject,
        changelog_path=changelog,
        repo="org/repo",
    )
    sums = (dist_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert whl.name in sums and sdist.name in sums
    rendered = notes.read_text(encoding="utf-8")
    assert "Release overview." in rendered and "Feature X" in rendered and whl.name in rendered

    with pytest.raises(SystemExit):
        ai.write_checksums(dist_dir, pyproject_path=pyproject, expected_version="9.8.8")


def test_package_guards_optional_xarm_sdk_imports():
    """Package modules must guard optional xarm-python-sdk imports via try/except ImportError."""
    import ast

    def _has_importorskip(stmt: ast.stmt) -> bool:
        for child in ast.walk(stmt):
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr == "importorskip"
            ):
                return True
        return False

    def _is_xarm_import(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Import):
            return any(alias.name == "xarm" or alias.name.startswith("xarm.") for alias in stmt.names)
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            return stmt.module == "xarm" or stmt.module.startswith("xarm.")
        return False

    def _scan_body(stmts: list[ast.stmt], *, inside_import_try: bool, path: Path, violations: list[str]) -> None:
        guarded = inside_import_try
        for stmt in stmts:
            if _has_importorskip(stmt):
                guarded = True
            if _is_xarm_import(stmt) and not guarded:
                violations.append(f"{path.relative_to(ROOT)}:{stmt.lineno}")
            if isinstance(stmt, ast.Try):
                import_exc_names = {"ImportError", "ModuleNotFoundError", "Exception"}
                catches_import = any(
                    h.type is None
                    or (isinstance(h.type, ast.Name) and h.type.id in import_exc_names)
                    for h in stmt.handlers
                )
                _scan_body(
                    stmt.body,
                    inside_import_try=inside_import_try or catches_import,
                    path=path,
                    violations=violations,
                )
                for h in stmt.handlers:
                    _scan_body(h.body, inside_import_try=inside_import_try, path=path, violations=violations)
                _scan_body(stmt.orelse, inside_import_try=inside_import_try, path=path, violations=violations)
                _scan_body(stmt.finalbody, inside_import_try=inside_import_try, path=path, violations=violations)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_body(stmt.body, inside_import_try=False, path=path, violations=violations)
            else:
                for attr in ("body", "orelse"):
                    sub = getattr(stmt, attr, None)
                    if isinstance(sub, list):
                        _scan_body(sub, inside_import_try=guarded, path=path, violations=violations)

    violations: list[str] = []
    for path in sorted((ROOT / "ufactory_mujoco").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        _scan_body(tree.body, inside_import_try=False, path=path, violations=violations)
    assert violations == [], f"Unguarded optional xarm imports in package: {violations}"
