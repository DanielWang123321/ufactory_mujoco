"""Tests for PyPI packaging readiness, PEP 561 typing marker, README URLs, and camera exclusions."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib

import pytest

from ufactory_mujoco import (
    WHEEL_EXCLUDED_CAMERAS,
    ModelResourceError,
    available_models,
    compose_model,
    load_model,
    resolve_model_path,
)
from ufactory_mujoco import compose as compose_mod
from ufactory_mujoco import robots as robots_mod

ROOT = Path(__file__).resolve().parent.parent


def _mirror_models_without_excluded(dest: Path) -> Path:
    src = robots_mod.MODELS_ROOT
    for category_dir in sorted(src.iterdir()):
        if not category_dir.is_dir():
            continue
        dst_cat = dest / category_dir.name
        dst_cat.mkdir(parents=True, exist_ok=True)
        for model_dir in sorted(category_dir.iterdir()):
            if category_dir.name == "cameras" and model_dir.name in WHEEL_EXCLUDED_CAMERAS:
                continue
            (dst_cat / model_dir.name).symlink_to(model_dir, target_is_directory=True)
    return dest


def test_pep561_marker_manifest_and_pyproject_metadata() -> None:
    """Verify py.typed, MANIFEST.in pruning, and pyproject.toml package exclusions."""
    py_typed = ROOT / "ufactory_mujoco" / "py.typed"
    assert py_typed.is_file()

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    classifiers = pyproject["project"]["classifiers"]
    assert "Typing :: Typed" in classifiers

    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["ufactory_mujoco"]
    assert "py.typed" in pkg_data

    excluded = pyproject["tool"]["setuptools"]["exclude-package-data"]["ufactory_mujoco"]
    for cam in WHEEL_EXCLUDED_CAMERAS:
        assert any(f"cameras/{cam}/" in entry for entry in excluded), f"pyproject missing exclusion for {cam}"

    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for cam in WHEEL_EXCLUDED_CAMERAS:
        assert f"prune ufactory_mujoco/models/cameras/{cam}" in manifest


def test_readme_uses_absolute_github_urls_and_no_relative_paths() -> None:
    """PyPI long_description (README.md) must have zero relative links or relative <img src>."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)

    for target in re.findall(r"\]\(([^)\s]+)\)", stripped):
        assert target.startswith(("https://", "#")), f"Relative README Markdown link: {target}"

    for src in re.findall(r'<img\b[^>]*\bsrc="([^"]+)"', stripped):
        assert src.startswith("https://raw.githubusercontent.com/"), f"Non-raw README image src: {src}"


def test_excluded_cameras_graceful_degradation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When gemini_305 and zed_x_nano are absent (as in PyPI wheel), discovery skips them and loads raise."""
    filtered_root = _mirror_models_without_excluded(tmp_path / "models")
    monkeypatch.setattr(robots_mod, "MODELS_ROOT", filtered_root)
    monkeypatch.setattr(compose_mod, "MODELS_ROOT", filtered_root)

    models = available_models()
    assert "xarm6" in models
    assert "d435" in models
    assert "xarm6_with_gripper_and_d435" in models

    for cam in WHEEL_EXCLUDED_CAMERAS:
        assert cam not in models
        assert f"camera_stand_with_{cam}" not in models
        assert f"xarm6_with_gripper_and_{cam}" not in models

        with pytest.raises(ModelResourceError, match="UFACTORY_MUJOCO_MODELS"):
            load_model(cam)
        with pytest.raises(ModelResourceError, match="UFACTORY_MUJOCO_MODELS"):
            resolve_model_path(cam)
        with pytest.raises(ModelResourceError, match="UFACTORY_MUJOCO_MODELS"):
            compose_model(f"xarm6_with_gripper_and_{cam}")
        with pytest.raises(ModelResourceError, match="UFACTORY_MUJOCO_MODELS"):
            resolve_model_path(f"xarm6_with_gripper_and_{cam}")


def test_export_model_failure_creates_no_empty_dir_and_release_metadata_023(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ufactory_mujoco
    from ufactory_mujoco import export_model

    filtered_root = _mirror_models_without_excluded(tmp_path / "models")
    monkeypatch.setattr(robots_mod, "MODELS_ROOT", filtered_root)
    monkeypatch.setattr(compose_mod, "MODELS_ROOT", filtered_root)

    out_dir = tmp_path / "should_not_exist"
    with pytest.raises(ModelResourceError, match="UFACTORY_MUJOCO_MODELS"):
        export_model("gemini_305", out_dir)
    assert not out_dir.exists()

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.3"
    assert ufactory_mujoco.__version__ == "0.2.3"
    assert "## [0.2.3]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_p2_batch5_cli_examples_and_link_checker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """P2-29/31: ModelResourceError exits 1 cleanly and scripts/check_links.py CLI works."""
    import os
    import subprocess
    import sys

    from ufactory_mujoco.cli import main as cli_main

    filtered_root = _mirror_models_without_excluded(tmp_path / "models")
    monkeypatch.setattr(robots_mod, "MODELS_ROOT", filtered_root)
    monkeypatch.setattr(compose_mod, "MODELS_ROOT", filtered_root)

    rc_cli = cli_main(["export-model", "gemini_305", "--out-dir", str(tmp_path / "out_gemini")])
    assert rc_cli == 1
    assert "UFACTORY_MUJOCO_MODELS" in capsys.readouterr().err

    env = os.environ | {
        "UFACTORY_MUJOCO_MODELS": str(filtered_root),
        "PYTHONPATH": str(ROOT),
    }
    for rel in (
        "examples/simulation/01_load_and_view.py",
        "examples/simulation/02_joint_control.py",
        "examples/simulation/04_gripper_control.py",
        "examples/simulation/11_force_torque_sensor.py",
        "examples/simulation/12_linear_motor.py",
    ):
        res = subprocess.run(
            [sys.executable, str(ROOT / rel), "--model", "gemini_305", "--headless"],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert res.returncode == 1, f"{rel}: {res.stderr}"
        assert "Traceback" not in res.stderr
        assert "Error:" in res.stderr

    # P2-29: scripts/check_links.py supports --help and returns 0 on tracked Markdown files
    res_links_help = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_links.py"), "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_links_help.returncode == 0
    assert "--check-external" in res_links_help.stdout

    res_links_run = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_links.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_links_run.returncode == 0, res_links_run.stdout + res_links_run.stderr
    assert "0 problems" in res_links_run.stdout


@pytest.mark.skipif(
    not (ROOT / "dev" / "asset_tools").is_dir(),
    reason="dev/asset_tools is gitignored and absent in clean checkouts",
)
def test_p2_batch5_dev_asset_tools_symlink_and_deprecation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """P2-30: _mjcf_common.ensure_symlinks no longer shadows imported model_dir helper."""
    monkeypatch.syspath_prepend(str(ROOT / "dev" / "asset_tools"))
    import _mjcf_common
    import mesh_pipeline

    target_dir = tmp_path / "combo_dir"
    _mjcf_common.ensure_symlinks(target_dir, ("xarm6", "gripper_g2"))
    assert (target_dir / "assets" / "xarm6").is_symlink()
    assert (target_dir / "assets" / "gripper_g2").is_symlink()

    rc_fix_g2 = mesh_pipeline.main(["fix-g2"])
    assert rc_fix_g2 == 2
    assert "sync_g2_base.py" in capsys.readouterr().err
