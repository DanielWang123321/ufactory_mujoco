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
