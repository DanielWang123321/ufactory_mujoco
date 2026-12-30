#!/usr/bin/env python3
"""Standalone distribution check and wheel acceptance; CI runs this without source checkout.

Record the source reference before building:
    python scripts/accept_installed.py --record-reference build/reference.json
Check built sdist and wheel archives without extraction:
    python scripts/accept_installed.py --check-dist dist --reference build/reference.json --report build/dist.json
Then run from an empty directory with an ordinary core-only wheel install:
    python -I accept_installed.py --reference reference.json --out-dir reports
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_licenses():
    """License files of the source checkout; installs carry them in .dist-info/licenses."""
    import ufactory_mujoco

    root = Path(ufactory_mujoco.__file__).resolve().parents[1]
    files = {p.name: digest(p) for p in sorted((root / "licenses").iterdir()) if p.is_file()}
    files.update({name: digest(root / name) for name in ("LICENSE", "NOTICE")})
    return files


def _is_excluded_model_rel(rel_posix: str, excluded_cameras: tuple[str, ...]) -> bool:
    return any(rel_posix.startswith(f"cameras/{cam}/") for cam in excluded_cameras)


def resource_reference(*, licenses=False, include_excluded=False):
    import mujoco
    import numpy as np

    from ufactory_mujoco.compose import COMPOSED_MODELS, compose_model
    from ufactory_mujoco.config import list_task_presets, load_task_config
    from ufactory_mujoco.robots import ARMS, CONFIGS_ROOT, MODEL_ASSEMBLIES, MODELS_ROOT, WHEEL_EXCLUDED_CAMERAS

    if hasattr(mujoco, "mj_getCache") and hasattr(mujoco, "mj_setCacheCapacity"):
        override = os.environ.get("UFACTORY_MUJOCO_CACHE_MIB")
        if override:
            cache_mib = int(override)
            if cache_mib <= 0:
                raise ValueError(f"UFACTORY_MUJOCO_CACHE_MIB must be positive, got {override!r}")
        else:
            ver = tuple(int(part) for part in mujoco.__version__.split(".")[:2])
            cache_mib = 1536 if ver >= (4, 1) else 2560
        mujoco.mj_setCacheCapacity(mujoco.mj_getCache(), cache_mib * 1024 * 1024)

    result = {
        "models": {},
        "composed_models": {},
        "meshes": {},
        "configs": {},
        "config_hashes": {},
        "licenses": {},
        "excluded_cameras": list(WHEEL_EXCLUDED_CAMERAS),
    }
    for path in sorted(MODELS_ROOT.glob("*/*/*.xml")):
        rel = path.relative_to(MODELS_ROOT).as_posix()
        if not include_excluded and _is_excluded_model_rel(rel, WHEEL_EXCLUDED_CAMERAS):
            continue
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        result["models"][rel] = {
            "nq": model.nq, "nv": model.nv, "nu": model.nu, "sha256": digest(path),
            "mass_matrix": mass.tolist(),
        }
    for name in COMPOSED_MODELS:
        if not include_excluded and MODEL_ASSEMBLIES[name].camera in WHEEL_EXCLUDED_CAMERAS:
            continue
        model = compose_model(name, scene=True)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mass = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        result["composed_models"][name] = {
            "nq": model.nq, "nv": model.nv, "nu": model.nu,
            "mass_matrix": mass.tolist(),
        }
    result["meshes"] = {}
    for p in sorted(MODELS_ROOT.glob("*/*/assets/**/*")):
        if not p.is_file():
            continue
        rel = p.relative_to(MODELS_ROOT).as_posix()
        if include_excluded or not _is_excluded_model_rel(rel, WHEEL_EXCLUDED_CAMERAS):
            result["meshes"][rel] = digest(p)
    for path in sorted(CONFIGS_ROOT.rglob("*.yaml")):
        key = path.relative_to(CONFIGS_ROOT).as_posix()
        result["configs"][key] = digest(path)
    result["config_hashes"]["default.yaml"] = load_task_config().sha256
    for task, arms in sorted(list_task_presets().items()):
        for arm in arms:
            result["config_hashes"][f"{task}/{arm}"] = load_task_config(preset=(task, arm)).sha256
    # Every mesh a model references is loaded above, so a missing file fails the compile.
    assert all(f"robots/{arm}/scene.xml" in result["models"] for arm in ARMS), "Missing arm models"
    assert result["meshes"], "No meshes found"
    assert set(result["configs"]) == {"default.yaml", "dynamics_validation_pose.yaml", "joint_dynamics.yaml"}
    assert len(result["config_hashes"]) == 1 + sum(len(arms) for arms in list_task_presets().values())
    if licenses:
        result["licenses"] = source_licenses()
        assert {"LICENSE", "NOTICE"} <= set(result["licenses"])
    return result


def check_archive(path, reference):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            assert len({e.filename for e in entries}) == len(entries), "Duplicate ZIP members"
            assert not any(stat.S_ISLNK(e.external_attr >> 16) for e in entries), "Wheel contains symlink"
            files = {e.filename: archive.read(e) for e in entries if not e.is_dir()}
        entry_points = next((b for n, b in files.items() if n.endswith(".dist-info/entry_points.txt")), None)
        assert entry_points is not None, "Missing .dist-info/entry_points.txt"
        for script_name in (
            b"ufactory-mujoco",
            b"dynamics-sim-check",
            b"dynamics-sim-collision-check",
            b"dynamics-hardware-check",
            b"dynamics-report-compare",
        ):
            assert script_name in entry_points, f"Missing console entry point: {script_name.decode()}"
        license_files = {n.rsplit("/", 1)[1]: b for n, b in files.items() if ".dist-info/licenses/" in n}
    else:
        with tarfile.open(path, "r:gz") as archive:
            entries = archive.getmembers()
            assert all(e.isfile() or e.isdir() for e in entries), "sdist contains links or special files"
            files = {e.name.split("/", 1)[1]: archive.extractfile(e).read() for e in entries if e.isfile()}
        assert "pyproject.toml" in files, "Missing pyproject.toml in sdist"
        license_files = {n.rsplit("/", 1)[-1]: b for n, b in files.items()
                         if n in ("LICENSE", "NOTICE") or n.startswith("licenses/")}
    for name, sha in reference["licenses"].items():
        assert name in license_files and hashlib.sha256(license_files[name]).hexdigest() == sha, f"License {name}"
    data = {n.removeprefix("ufactory_mujoco/"): b for n, b in files.items()
            if n.startswith(("ufactory_mujoco/models/", "ufactory_mujoco/configs/"))}
    expected = {f"models/{name}" for group in ("models", "meshes") for name in reference[group]}
    expected |= {f"configs/{name}" for name in reference["configs"]}
    assert data.keys() == expected, f"Inventory mismatch: {set(data) ^ expected}"
    for group, prefix in (("meshes", "models"), ("configs", "configs")):
        for name, sha in reference[group].items():
            assert hashlib.sha256(data[f"{prefix}/{name}"]).hexdigest() == sha, f"Changed {prefix}/{name}"
    for name, baseline in reference["models"].items():
        assert hashlib.sha256(data[f"models/{name}"]).hexdigest() == baseline["sha256"], name
    assert "ufactory_mujoco/py.typed" in files, "Missing PEP 561 marker ufactory_mujoco/py.typed"
    excluded_cameras = tuple(reference.get("excluded_cameras", ("gemini_305", "zed_x_nano")))
    excluded_prefixes = tuple(f"ufactory_mujoco/models/cameras/{cam}/" for cam in excluded_cameras)
    for name in files:
        assert not name.startswith(excluded_prefixes), f"Excluded camera asset leaked into archive: {name}"
        parts = Path(name).parts
        assert not ({"dev", "build", "__pycache__", "logs", "weights"} & set(parts)), name
        assert not name.endswith((".pyc", ".zip", ".log", ".pt", ".pth")), name
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "resource_bytes": sum(map(len, data.values())),
        "models": len(reference["models"]),
        "composed_models": len(reference["composed_models"]),
        "meshes": len(reference["meshes"]),
        "configs": len(reference["configs"]),
        "licenses": len(reference["licenses"]),
    }


def check_distributions(dist_dir, reference_path, report_path):
    reference = strict_json(reference_path)
    archives = sorted(dist_dir.glob("*.whl")) + sorted(dist_dir.glob("*.tar.gz"))
    assert len(archives) == 2, "Expected one wheel and one sdist"
    result = {"success": False, "archives": []}
    try:
        for path in archives:
            result["archives"].append(check_archive(path, reference))
        result["success"] = True
        print(json.dumps(result, indent=2))
    finally:
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


def compare_resources(expected, actual):
    import numpy as np

    for key in ("meshes", "configs", "config_hashes"):
        assert actual[key] == expected[key], f"Resource mismatch: {key}"
    assert actual["models"].keys() == expected["models"].keys()
    for name, baseline in expected["models"].items():
        model = actual["models"][name]
        for key in ("nq", "nv", "nu", "sha256"):
            assert model[key] == baseline[key], f"{name}: {key} changed"
        np.testing.assert_allclose(model["mass_matrix"], baseline["mass_matrix"], atol=1e-12, rtol=1e-12,
                                   err_msg=f"{name}: mass matrix changed")
    assert actual["composed_models"].keys() == expected["composed_models"].keys()
    for name, baseline in expected["composed_models"].items():
        model = actual["composed_models"][name]
        for key in ("nq", "nv", "nu"):
            assert model[key] == baseline[key], f"composed:{name}: {key} changed"
        np.testing.assert_allclose(model["mass_matrix"], baseline["mass_matrix"], atol=1e-12, rtol=1e-12,
                                   err_msg=f"composed:{name}: mass matrix changed")


def strict_json(path):
    def invalid(value):
        raise AssertionError(f"Non-finite JSON: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def accept(args, summary):
    import numpy as np

    import ufactory_mujoco
    from ufactory_mujoco import MODELS_ROOT, resolve_arm_scene, resolve_model_path

    package = Path(ufactory_mujoco.__file__).resolve()
    assert package.is_relative_to(Path(sys.prefix).resolve()), f"Imported outside install: {package}"
    assert MODELS_ROOT == package.parent / "models", "Wheel must use bundled models"
    assert not any(p.is_symlink() for p in package.parent.rglob("*")), "Symlink in installed package"
    assert not os.environ.get("PYTHONPATH"), "Acceptance requires an unset PYTHONPATH"
    assert "UFACTORY_MUJOCO_MODELS" not in os.environ, "Acceptance must use bundled models"
    optional = ("trimesh", "coacd", "xarm", "scipy", "pinocchio")
    assert all(importlib.util.find_spec(name) is None for name in optional), "Optional dependency in core env"
    summary.update(python=sys.version, package=str(package), models_root=str(MODELS_ROOT))
    compare_resources(strict_json(args.reference), resource_reference())
    from ufactory_mujoco import (
        WHEEL_EXCLUDED_CAMERAS,
        ModelResourceError,
        available_models,
        compose_model,
        export_model,
        load_model,
    )

    installed_models = set(available_models())
    for cam in WHEEL_EXCLUDED_CAMERAS:
        assert not (MODELS_ROOT / "cameras" / cam).exists(), f"Excluded camera present in wheel: {cam}"
        for blocked_name in (cam, f"camera_stand_with_{cam}", f"xarm6_with_gripper_and_{cam}"):
            assert blocked_name not in installed_models, f"Excluded model in available_models(): {blocked_name}"
        for fn in (
            lambda c=cam: load_model(c),
            lambda c=cam: resolve_model_path(c),
            lambda c=cam: compose_model(f"xarm6_with_gripper_and_{c}"),
        ):
            try:
                fn()
            except ModelResourceError:
                pass
            else:
                raise AssertionError(f"Expected ModelResourceError for excluded camera {cam}")
        export_probe = args.out_dir.resolve() / f"excluded-export-{cam}"
        assert not export_probe.exists()
        try:
            export_model(cam, export_probe)
        except ModelResourceError:
            assert not export_probe.exists(), f"export_model left empty directory: {export_probe}"
        else:
            raise AssertionError(f"export_model must reject excluded camera {cam}")
    summary["resources"] = "pass"
    from ufactory_mujoco import SimRobot
    with SimRobot() as robot:
        assert robot.n_arm == 6, "SimRobot() must default to the bundled xArm6 scene"
    summary["sim_robot_default"] = "pass"
    with SimRobot(resolve_arm_scene("xarm6", "bio_gripper_g2", "scene")) as robot:
        assert robot.bio_g2_controller is not None
        robot.close_gripper()
        closed = robot.get_gripper_gap(measured=True)
        robot.open_gripper()
        opened = robot.get_gripper_gap(measured=True)
    assert abs(closed - 0.071) < 0.001 and abs(opened - 0.150) < 0.001, (closed, opened)
    with SimRobot(resolve_arm_scene("xarm6", "vacuum_gripper", "scene")) as robot:
        assert robot.gripper_kind == "vacuum" and not robot.has_gripper
    summary["end_effectors_0_1_3"] = "pass"
    with SimRobot(resolve_model_path("xarm6_with_ft_sensor_and_gripper")) as robot:
        assert robot.has_ft_sensor
        assert np.isfinite(robot.get_ft_sensor_reading().sampled).all()
    with SimRobot(resolve_model_path("xarm6_with_base_plate")) as robot:
        assert not robot.has_ft_sensor and robot.n_arm == 6
    summary["accessories_0_1_7"] = "pass"

    from ufactory_mujoco import RailSimulation, has_linear_motor
    try:
        SimRobot(resolve_model_path("xarm6_with_al0700"))
    except ValueError:
        pass
    else:
        raise AssertionError("SimRobot must reject AL0700 linear motor models")
    rail_sim = RailSimulation("xarm6_with_al0700")
    assert has_linear_motor(rail_sim.model)
    rail_report = rail_sim.move_to(100.0, speed_mm_s=500.0)
    assert rail_report["settled"] and rail_report["error_mm"] <= 0.1
    summary["linear_motor_al0700"] = "pass"

    saved_modes = [(package.parent, package.parent.stat().st_mode & 0o777)] + [
        (p, p.stat().st_mode & 0o777) for p in package.parent.rglob("*")
    ]
    for path, _mode in saved_modes[1:]:
        path.chmod(0o555 if path.is_dir() else 0o444)
    package.parent.chmod(0o555)

    try:
        _run_installed_command_checks(args, summary)
    finally:
        for path, mode in saved_modes:
            if path.is_dir():
                path.chmod(mode)
        for path, mode in saved_modes:
            if not path.is_dir() and path.exists():
                path.chmod(mode)


def _run_installed_command_checks(args, summary):
    import mujoco
    import yaml

    from ufactory_mujoco.config import get_task_preset

    out = args.out_dir.resolve()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("UFACTORY_MUJOCO_MODELS", None)

    def run(label, arguments, expected=0, *, overrides=None, no_steps=False, executable="ufactory-mujoco"):
        if no_steps:
            code = (
                "import runpy; from contextlib import ExitStack; from unittest.mock import patch; "
                "stack = ExitStack(); "
                "[stack.enter_context(patch(fn, side_effect=AssertionError('dry-run stepped physics'))) "
                "for fn in ('mujoco.mj_step', 'mujoco.mj_step1', 'mujoco.mj_step2')]; "
                "runpy.run_module('ufactory_mujoco', run_name='__main__')"
            )
            cmd = [sys.executable, "-I", "-c", code, *arguments]
        else:
            cmd = [str(Path(sys.executable).with_name(executable)), *arguments]
        result = subprocess.run(cmd, cwd=out, env=env | (overrides or {}),
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        (out / f"{label}.log").write_text(result.stdout, encoding="utf-8")
        summary["commands"].append({"name": label, "exit_code": result.returncode, "expected": expected})
        assert result.returncode == expected, f"{label}: exit {result.returncode}\n{result.stdout}"
        print(f"{label}: PASS", flush=True)
        return result

    check = subprocess.run([sys.executable, "-m", "pip", "check"], text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
    (out / "pip-check.log").write_text(check.stdout, encoding="utf-8")
    assert check.returncode == 0, check.stdout
    run("help", ["--help"])
    for cmd_name in ("pick-place", "box-pack", "dynamics", "export-model", "export-calibration", "kinematics-check",
                     "ft-sensor"):
        run(f"{cmd_name}-help", [cmd_name, "--help"])
    run("export-model-list", ["export-model", "--list"])
    run("export-model-ft", ["export-model", "xarm6_with_ft_sensor_and_gripper", "--out-dir", "exported-ft"])
    exported_m = mujoco.MjModel.from_xml_path(str(out / "exported-ft" / "scene.xml"))
    assert exported_m.nsensor == 2 and exported_m.nu == 7
    run("export-model-al0700", ["export-model", "xarm6_with_al0700", "--out-dir", "exported-al0700"])
    exported_rail = mujoco.MjModel.from_xml_path(str(out / "exported-al0700" / "scene.xml"))
    assert exported_rail.nu == 7 and mujoco.mj_name2id(exported_rail, mujoco.mjtObj.mjOBJ_JOINT, "al0700_slide") >= 0
    for task in ("pick-place", "box-pack"):
        for arm in ("lite6", "xarm5", "xarm6", "xarm7", "uf850"):
            for dry in (True, False):
                label = f"{task}-{arm}-{'dry' if dry else 'sim'}"
                arguments = [task, "--robot", arm, "--headless", "--report", f"{label}/report.json"]
                if dry:
                    arguments.append("--dry-run")
                run(label, arguments, no_steps=dry)
                report = strict_json(out / label / "report.json")
                assert report["ok"] and report["success"] and report["completed"]
                if not dry:
                    assert len(report["cycles"]) == 1
                    cycle = report["cycles"][0]
                    assert cycle["bilateral_contact"] and cycle["cube_lifted"]
                    assert cycle["home_drift_mm"] < 10
                    if task == "pick-place":
                        assert cycle["place_error_mm"] < 50
                    else:
                        assert cycle["cube_rested"] and cycle["in_box"] and cycle["bounds_margin_mm"] >= -1
    run("dynamics-all", ["dynamics", "--robot", "all", "--samples", "32", "--seed", "0",
                         "--headless", "--report", "dynamics/report.json"])
    dynamics = strict_json(out / "dynamics/report.json")
    assert dynamics["success"] and dynamics["completed"] and len(dynamics["robots"]) == 5
    assert all(r["success"] and r["motion"]["steps"] > 0 for r in dynamics["robots"])
    payload = next(r["payload"] for r in dynamics["robots"] if r["robot"] == "xarm6")
    assert payload["success"] and payload["max_baseline_error_nm"] <= 1e-6
    run("dynamics-sim-check-xarm6",
        ["--robot", "xarm6", "--random-count", "2", "--require-reference", "--report", "dyn-sim/xarm6.csv"],
        executable="dynamics-sim-check")
    assert (out / "dyn-sim/xarm6.csv").is_file() and (out / "dyn-sim/xarm6.jsonl").is_file()
    run("dynamics-hw-dry-lite6",
        ["--robot", "lite6", "--dry-run", "--require-reference", "--poses", "0,1,9"],
        executable="dynamics-hardware-check")
    assert list((out / "reports/dyn_ver_lite6").glob("*/*.csv")), "Missing default CWD dynamics report"
    run("dynamics-report-compare",
        ["dyn-sim/xarm6.jsonl", "dyn-sim/xarm6.jsonl"],
        executable="dynamics-report-compare")
    run("dynamics-sim-collision-check-help", ["--help"], executable="dynamics-sim-collision-check")
    # Representative negative CLI checks across installed console entrypoints (full matrix is in unit tests).
    run("pick-place-invalid-robot", ["pick-place", "--robot", "invalid", "--headless"], 2)
    run("pick-place-missing-config", ["pick-place", "--config", "missing.yaml", "--headless"], 2)
    run("pick-place-invalid-models", ["pick-place", "--headless", "--report", "pick-place-invalid-models.json"], 1,
        overrides={"UFACTORY_MUJOCO_MODELS": str(out / "missing-models")})
    failed = strict_json(out / "pick-place-invalid-models.json")
    assert not failed["success"]
    run("pick-place-empty-models", ["pick-place", "--headless"], 1,
        overrides={"UFACTORY_MUJOCO_MODELS": str(out)})
    run("pick-place-report-error", ["pick-place", "--headless", "--dry-run", "--report", str(out)], 1)
    for task, section, field in (("pick-place", "pick_place", "target_xy"),
                                 ("box-pack", "box_pack", "drop_xy")):
        preset_overrides = get_task_preset(section, "xarm6")
        preset_overrides.setdefault(section, {})[field] = [9.0, 9.0] if section == "pick_place" else [[9.0, 9.0]] * 3
        path = out / f"{task}-unreachable.yaml"
        path.write_text(yaml.safe_dump(preset_overrides), encoding="utf-8")
        run(f"{task}-trajectory-check-fail", [task, "--config", str(path), "--dry-run", "--headless",
                                       "--report", f"{task}-trajectory-check-fail.json"], 1, no_steps=True)
        report = strict_json(out / f"{task}-trajectory-check-fail.json")
        assert not report["ok"] and not report["success"]


def write_checksums(
    dist_dir: Path,
    *,
    pyproject_path: Path = Path("pyproject.toml"),
    expected_version: str | None = None,
) -> tuple[str, str, str]:
    """Verify dist/ holds exact wheel+sdist for pyproject.toml version and write SHA256SUMS.txt."""
    pkg_version = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]["version"]
    if expected_version is not None and pkg_version != expected_version:
        raise SystemExit(f"Tag version {expected_version!r} does not match pyproject.toml version {pkg_version!r}")
    whl_name = f"ufactory_mujoco-{pkg_version}-py3-none-any.whl"
    sdist_name = f"ufactory_mujoco-{pkg_version}.tar.gz"
    expected = sorted([whl_name, sdist_name])
    actual = sorted(
        p.name
        for p in dist_dir.iterdir()
        if p.is_file() and (p.name.endswith(".whl") or p.name.endswith(".tar.gz"))
    )
    if actual != expected:
        raise SystemExit(f"Unexpected dist archives: expected {expected}, found {actual}")
    lines = [f"{digest(dist_dir / name)}  {name}\n" for name in (whl_name, sdist_name)]
    (dist_dir / "SHA256SUMS.txt").write_text("".join(lines), encoding="utf-8")
    return pkg_version, whl_name, sdist_name


def prepare_release_notes(
    dist_dir: Path,
    *,
    tag: str,
    notes_path: Path,
    dist_report: Path | None = None,
    pyproject_path: Path = Path("pyproject.toml"),
    changelog_path: Path = Path("CHANGELOG.md"),
    repo: str | None = None,
) -> None:
    """Verify release tag parity, write SHA256SUMS.txt, and render GitHub Release notes."""
    if not tag.startswith("v"):
        raise SystemExit(f"Expected tag starting with 'v', got {tag!r}")
    version = tag[1:]
    _, whl_name, _ = write_checksums(dist_dir, pyproject_path=pyproject_path, expected_version=version)

    changelog = changelog_path.read_text(encoding="utf-8")
    heading_re = re.compile(rf"^## \[{re.escape(version)}\](?:\s*-.*)?$", re.MULTILINE)
    heading_match = heading_re.search(changelog)
    if heading_match is None:
        raise SystemExit(f"Missing CHANGELOG.md section for version {version!r}")
    body_start = changelog.find("\n", heading_match.end())
    body_start = len(changelog) if body_start == -1 else body_start + 1
    next_match = re.search(r"^## \[", changelog[body_start:], re.MULTILINE)
    section_body = (
        changelog[body_start : body_start + next_match.start()]
        if next_match is not None
        else changelog[body_start:]
    ).strip()

    sub_match = re.search(r"^###\s+", section_body, re.MULTILINE)
    if sub_match is not None:
        overview = section_body[: sub_match.start()].strip()
        subsections = section_body[sub_match.start() :].strip()
    else:
        overview = section_body
        subsections = ""

    whl_path = dist_dir / whl_name
    whl_bytes = whl_path.stat().st_size
    resource_bytes = None
    if dist_report is not None and dist_report.is_file():
        report = json.loads(dist_report.read_text(encoding="utf-8"))
        for archive in report.get("archives", []):
            if archive.get("file") == whl_name:
                whl_bytes = int(archive.get("bytes", whl_bytes))
                if "resource_bytes" in archive:
                    resource_bytes = int(archive["resource_bytes"])
                break
    if resource_bytes is None:
        with zipfile.ZipFile(whl_path) as zf:
            resource_bytes = sum(
                info.file_size
                for info in zf.infolist()
                if info.filename.startswith(("ufactory_mujoco/models/", "ufactory_mujoco/configs/"))
            )

    repo_slug = repo or os.environ.get("GITHUB_REPOSITORY", "DanielWang123321/ufactory_mujoco")
    changelog_url = f"https://github.com/{repo_slug}/blob/{tag}/CHANGELOG.md"
    intro = (
        f"{overview} See [CHANGELOG.md]({changelog_url})."
        if overview
        else f"See [CHANGELOG.md]({changelog_url}) for full release notes."
    )
    install_block = "\n".join(
        [
            "### Install",
            "",
            "```bash",
            f"pip install {whl_name}   # attached below; Python 3.12\u20133.14",
            (
                "ufactory-mujoco pick-place --robot xarm6              "
                "# opens the viewer; add --headless without a display"
            ),
            'python -c "import ufactory_mujoco; print(ufactory_mujoco.__version__)"',
            "```",
            "",
            (
                f"The wheel is a {whl_bytes / 1048576:.1f} MiB download "
                f"({resource_bytes / 1048576:.1f} MiB of bundled models, meshes, "
                "task configs and licenses once installed) "
                "and requires MuJoCo `>=4,<5`."
            ),
        ]
    )
    notes_parts = [intro, install_block]
    if subsections:
        notes_parts.append(subsections)
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text("\n\n".join(notes_parts) + "\n", encoding="utf-8")
    print(f"Prepared release notes ({notes_path}) and checksums for {tag}")


def _normalize_tag_ref(raw: str) -> str:
    return raw.removeprefix("refs/tags/")


def verify_release_meta(
    *,
    event_name: str,
    target_index: str,
    release_tag: str = "",
    input_ref: str = "",
    workflow_ref_name: str = "",
    workflow_ref_type: str = "",
    release_prerelease: bool = False,
    pyproject_path: Path = Path("pyproject.toml"),
    changelog_path: Path = Path("CHANGELOG.md"),
    repo_dir: Path | None = None,
    github_output: Path | None = None,
) -> dict[str, str]:
    """Verify release version/tag/HEAD parity and CHANGELOG heading; optionally append GITHUB_OUTPUT."""
    pkg_version = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]["version"]
    print(f"pyproject.toml version: {pkg_version}")

    input_ref = input_ref.strip()
    workflow_ref_name = workflow_ref_name.strip()
    workflow_ref_type = workflow_ref_type.strip()

    expected_tag = ""
    if event_name == "release":
        expected_tag = _normalize_tag_ref(release_tag.strip())
    elif input_ref:
        if not input_ref.startswith("refs/heads/"):
            candidate = _normalize_tag_ref(input_ref)
            if candidate.startswith("v"):
                expected_tag = candidate
    elif workflow_ref_type == "tag" and workflow_ref_name.startswith("v"):
        expected_tag = workflow_ref_name

    resolved_tag_commit = ""
    if target_index == "pypi":
        if event_name == "release" and release_prerelease:
            raise SystemExit(
                "Refusing PyPI publish for a GitHub prerelease; use workflow_dispatch with target=testpypi."
            )
        if re.search(r"[a-zA-Z]", pkg_version) is not None:
            raise SystemExit(
                f"Refusing PyPI publish for prerelease/dev version {pkg_version!r}; "
                "use workflow_dispatch with target=testpypi."
            )
        if not expected_tag.startswith("v"):
            raise SystemExit(
                "Publishing to PyPI requires an explicit 'v<version>' release tag ref "
                f"(input_ref={input_ref!r}, workflow_ref={workflow_ref_name!r}, ref_type={workflow_ref_type!r})"
            )
        cwd = str(repo_dir) if repo_dir is not None else None
        tag_commit = subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/{expected_tag}^{{commit}}"],
            capture_output=True,
            text=True,
            cwd=cwd,
        )
        if tag_commit.returncode != 0:
            raise SystemExit(
                f"Tag ref 'refs/tags/{expected_tag}' does not exist as a git tag: {tag_commit.stderr.strip()}"
            )
        head_commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD^{commit}"], text=True, cwd=cwd
        ).strip()
        resolved_tag_commit = tag_commit.stdout.strip()
        if resolved_tag_commit != head_commit:
            raise SystemExit(
                f"Tag {expected_tag!r} points to {resolved_tag_commit}, but checked-out HEAD is {head_commit}"
            )
        tag_version = expected_tag[1:]
        if pkg_version != tag_version:
            raise SystemExit(
                f"Tag version {tag_version!r} does not match pyproject.toml version {pkg_version!r}"
            )

    changelog = changelog_path.read_text(encoding="utf-8")
    heading_re = re.compile(rf"^## \[{re.escape(pkg_version)}\](?:\s*-.*)?$", re.MULTILINE)
    if heading_re.search(changelog) is None and target_index == "pypi":
        raise SystemExit(f"Missing CHANGELOG.md section for version {pkg_version!r}")

    meta = {
        "target_index": target_index,
        "expected_tag": expected_tag,
        "tag_commit": resolved_tag_commit,
        "pkg_version": pkg_version,
    }
    if github_output is not None:
        with github_output.open("a", encoding="utf-8") as fh:
            for key, value in meta.items():
                fh.write(f"{key}={value}\n")
    print("Version, tag commit, and CHANGELOG verification passed.")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-reference", type=Path)
    parser.add_argument("--check-dist", type=Path)
    parser.add_argument("--write-checksums", type=Path)
    parser.add_argument("--prepare-release-notes", type=Path)
    parser.add_argument("--verify-release-meta", action="store_true")
    parser.add_argument("--tag", type=str)
    parser.add_argument("--dist-report", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.verify_release_meta:
        gh_out = os.environ.get("GITHUB_OUTPUT")
        verify_release_meta(
            event_name=os.environ["EVENT_NAME"],
            target_index=os.environ["TARGET_INDEX"],
            release_tag=os.environ.get("RELEASE_TAG", ""),
            input_ref=os.environ.get("INPUT_REF", ""),
            workflow_ref_name=os.environ.get("GITHUB_REF_NAME", ""),
            workflow_ref_type=os.environ.get("GITHUB_REF_TYPE", ""),
            release_prerelease=os.environ.get("RELEASE_PRERELEASE", "").strip().lower() == "true",
            github_output=Path(gh_out) if gh_out else None,
        )
        return
    if args.record_reference:
        args.record_reference.parent.mkdir(parents=True, exist_ok=True)
        args.record_reference.write_text(json.dumps(resource_reference(licenses=True), allow_nan=False, indent=2)
                                         + "\n")
        print(f"Source reference: {args.record_reference}")
        return
    if args.prepare_release_notes:
        dist_dir = args.write_checksums or Path("dist")
        tag = args.tag or os.environ.get("GITHUB_REF_NAME", "")
        prepare_release_notes(dist_dir, tag=tag, notes_path=args.prepare_release_notes, dist_report=args.dist_report)
        return
    if args.write_checksums:
        write_checksums(args.write_checksums)
        print((args.write_checksums / "SHA256SUMS.txt").read_text(encoding="utf-8"), end="")
        return
    if args.check_dist:
        if args.reference is None:
            parser.error("--reference is required with --check-dist")
        check_distributions(args.check_dist, args.reference, args.report)
        return
    if args.reference is None:
        parser.error("--reference is required for installed acceptance")
    args.reference = args.reference.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"success": False, "commands": []}
    try:
        accept(args, summary)
        summary["success"] = True
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.out_dir / "acceptance.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
