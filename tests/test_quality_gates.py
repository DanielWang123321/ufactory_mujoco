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


def test_architecture_ast_has_no_violations():
    arch = _load_script("check_architecture")
    assert arch.check_architecture() == []


def test_architecture_ast_detects_forbidden_import(tmp_path: Path):
    arch = _load_script("check_architecture")
    pkg = tmp_path / "ufactory_mujoco"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "robots.py").write_text("import torch\n", encoding="utf-8")
    problems = arch.check_architecture(pkg)
    assert any("forbidden import 'torch'" in msg for msg in problems)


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
