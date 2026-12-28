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
    (pkg / "robots.py").write_text("import torch\nfrom scipy.signal import butter\n", encoding="utf-8")
    problems = arch.check_architecture(pkg)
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
    qc = _load_script("quality_check")
    assert len(qc.CORE_MYPY_TARGETS) >= 20
    for rel in qc.CORE_MYPY_TARGETS:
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


def test_n05_quality_check_probes_target_interpreter_for_xdist(monkeypatch):
    """N05: _build_steps checks xdist in --python target interpreter rather than the launcher."""
    import argparse
    import subprocess

    qc = _load_script("quality_check")

    def _make_args(py_path: str) -> argparse.Namespace:
        return argparse.Namespace(
            mode="fast",
            workers=2,
            python=py_path,
            skip_mypy=True,
            keep_going=False,
        )

    # Direction 1: launcher has xdist, target does NOT -> no -n flag.
    monkeypatch.setattr(
        qc.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=1),
    )
    steps_no = dict(qc._build_steps(_make_args("/fake/py_without_xdist")))
    assert "-n" not in steps_no["pytest-fast"]

    # Direction 2: launcher does NOT have xdist, target DOES -> includes -n 2 --dist=loadfile.
    monkeypatch.setattr(qc.importlib.util, "find_spec", lambda _name: None)
    monkeypatch.setattr(
        qc.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, returncode=0),
    )
    steps_yes = dict(qc._build_steps(_make_args("/fake/py_with_xdist")))
    assert "-n" in steps_yes["pytest-fast"] and "--dist=loadfile" in steps_yes["pytest-fast"]


def test_n03_n04_a17_workflow_publish_and_ci_release_gates():
    """N03, N04, A17: verify publish tag/HEAD commit parity, isolated wheel import check, and CI release.needs."""
    import yaml

    pub = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    build_steps = pub["jobs"]["build-and-verify"]["steps"]
    verify_step = next(s for s in build_steps if s.get("name") == "Verify version parity and CHANGELOG entry")
    verify_run = verify_step["run"]
    assert "refs/tags/" in verify_run and "HEAD^{commit}" in verify_run
    assert "GITHUB_REF_TYPE" in verify_step["env"]

    smoke_step = next(s for s in build_steps if s.get("name") == "Clean-venv wheel install smoke check")
    smoke_run = smoke_step["run"]
    assert "/tmp/publish-smoke-cwd" in smoke_run
    assert "python -I -c" in smoke_run
    assert "is_relative_to" in smoke_run

    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    release_needs = ci["jobs"]["release"]["needs"]
    assert "compat-mujoco-401" in release_needs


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
