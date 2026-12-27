"""Installed-task contracts: argument errors, reports, preflight and compatibility."""

import ast
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import pytest

from ufactory_mujoco import SimRobot
from ufactory_mujoco.cli import main
from ufactory_mujoco.config import get_task_preset, load_task_config
from ufactory_mujoco.preflight import PreflightReport
from ufactory_mujoco.tasks import box_pack, pick_place
from ufactory_mujoco.tasks._common import TASK_START, task_report

ROOT = Path(__file__).resolve().parents[1]


def exit_code(args):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        try:
            result = main(args)
        except SystemExit as exc:
            return exc.code
    return result


class CommandTests(unittest.TestCase):
    def test_help_and_unknown_commands(self):
        for args in (["--help"], ["pick-place", "--help"], ["box-pack", "--help"],
                     ["dynamics", "--help"], ["export-model", "--help"],
                     ["export-calibration", "--help"], ["kinematics-check", "--help"],
                     ["ft-sensor", "--help"]):
            with self.subTest(args=args):
                self.assertEqual(exit_code(args), 0)
        for args in ([], ["unknown"], ["pick-place", "--bogus"]):
            self.assertEqual(exit_code(args), 2)

    def test_invalid_arguments_rejected_before_robot_creation(self):
        cases = (["--robot", "unknown"], ["--executor", "unknown"], ["--cycles", "0"],
                 ["--cycles", "-1"], ["--cycles", "1.5"], ["--gripper", "unknown"],
                 ["--config", "missing.yaml"])
        for command, module in (("pick-place", pick_place), ("box-pack", box_pack)):
            with patch.object(module, "SimRobot") as robot:
                for args in cases:
                    with self.subTest(command=command, args=args):
                        self.assertEqual(exit_code([command, *args, "--headless"]), 2)
                robot.assert_not_called()
        for speed in ("0", "-1", "nan", "inf"):
            self.assertEqual(exit_code(["box-pack", "--speed", speed, "--headless"]), 2)
        self.assertEqual(exit_code(["box-pack", "--cycles", "4", "--headless"]), 2)
        # dynamics --robot all is invalid in hardware modes -> exit code 2
        for hw_mode in ("real-read-only", "sdk-sim", "real"):
            self.assertEqual(exit_code(["dynamics", "--robot", "all", "--mode", hw_mode]), 2)

    def test_config_and_robot_interaction_and_scene_mismatch_exit_code_2(self):
        import yaml

        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            minimal = Path(tmp) / "minimal.yaml"
            minimal.write_text("schema_version: 1\n", encoding="utf-8")
            bp_xarm6 = Path(tmp) / "bp_xarm6.yaml"
            bp_xarm6.write_text(yaml.safe_dump(get_task_preset("box_pack", "xarm6")), encoding="utf-8")
            pp_xarm6 = Path(tmp) / "pp_xarm6.yaml"
            pp_xarm6.write_text(yaml.safe_dump(get_task_preset("pick_place", "xarm6")), encoding="utf-8")
            # Without --robot, minimal overlay leaves scene='scene' -> ConfigError exit code 2
            self.assertEqual(exit_code(["pick-place", "--config", str(minimal), "--dry-run"]), 2)
            # Passing box_pack config to pick-place -> scene mismatch exit code 2
            self.assertEqual(
                exit_code(["pick-place", "--config", str(bp_xarm6), "--dry-run"]),
                2,
            )
            # Conflicting --robot vs YAML robot -> ConfigError exit code 2
            self.assertEqual(
                exit_code([
                    "pick-place", "--robot", "lite6",
                    "--config", str(pp_xarm6), "--dry-run",
                ]),
                2,
            )
            # Partial overlay + explicit --robot lite6 inherits lite6 preset and runs lite6 (fixes A4)
            rep_path = Path(tmp) / "lite6_rep.json"
            self.assertEqual(
                exit_code([
                    "pick-place", "--robot", "lite6", "--config", str(minimal),
                    "--dry-run", "--report", str(rep_path),
                ]),
                0,
            )
            self.assertEqual(json.loads(rep_path.read_text(encoding="utf-8"))["robot"], "lite6")

    def test_sim_tasks_start_from_the_shared_tcp_pose(self):
        for command, module, function in (("pick-place", pick_place, "run_pick_place"),
                                          ("box-pack", box_pack, "run_box_pack")):
            for mode in ([], ["--dry-run"]):
                with self.subTest(command=command, mode=mode), patch.object(module, "SimRobot") as robot, \
                        patch.object(module, function, return_value=[]):
                    exit_code([command, "--headless", *mode])
                    self.assertEqual(robot.call_args.kwargs["start"], TASK_START)

    def test_runtime_value_error_is_failure_not_argument_error(self):
        for command, module, function in (("pick-place", pick_place, "run_pick_place"),
                                          ("box-pack", box_pack, "run_box_pack")):
            with self.subTest(command=command), tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                path = Path(tmp) / "failure.json"
                with patch.object(module, "SimRobot"), patch.object(module, function,
                                                                     side_effect=ValueError("runtime failure")):
                    self.assertEqual(exit_code([command, "--headless", "--report", str(path)]), 1)
                self.assertFalse(json.loads(path.read_text())["success"])

    def test_invalid_model_override_reports_failure(self):
        command = "pick-place"
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            for model_dir in (Path(tmp) / "missing", Path(tmp)):
                report = Path(tmp) / f"{command}_{model_dir.name}.json"
                result = subprocess.run(
                    [sys.executable, "-m", "ufactory_mujoco", command, "--headless", "--report", str(report)],
                    cwd=ROOT, env=dict(os.environ, UFACTORY_MUJOCO_MODELS=str(model_dir)),
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertFalse(json.loads(report.read_text())["success"])

    @pytest.mark.slow
    def test_relative_nested_report_and_write_failure(self):
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_py}" if existing_py else str(ROOT)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            tmp_path = Path(tmp)
            for command in ("pick-place", "box-pack"):
                with self.subTest(command=command):
                    report = Path(command) / "nested/report.json"
                    ok = subprocess.run(
                        [sys.executable, "-m", "ufactory_mujoco", command, "--dry-run", "--report", str(report)],
                        cwd=tmp_path,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(ok.returncode, 0, ok.stderr)
                    self.assertTrue(json.loads((tmp_path / report).read_text())["success"])
                    bad = subprocess.run(
                        [sys.executable, "-m", "ufactory_mujoco", command, "--dry-run", "--report", command],
                        cwd=tmp_path,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(bad.returncode, 1, bad.stderr)

    def test_preflight_failure_report_matches_exit(self):
        config = load_task_config(preset=("pick_place", "xarm6"))
        config = replace(config, pick_place=replace(config.pick_place, target_xy=(9.0, 9.0)))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            report = Path(tmp) / "failed.json"
            with patch.object(pick_place, "_load", return_value=config), \
                    patch.object(mujoco, "mj_step", side_effect=AssertionError), \
                    patch.object(mujoco, "mj_step1", side_effect=AssertionError), \
                    patch.object(mujoco, "mj_step2", side_effect=AssertionError):
                self.assertEqual(exit_code(["pick-place", "--dry-run", "--report", str(report)]), 1)
            payload = json.loads(report.read_text())
            self.assertFalse(payload["ok"])
            self.assertFalse(payload["success"])
            self.assertTrue(any(p["status"] == "fail" for p in payload["phases"]))


class TaskPackagingTests(unittest.TestCase):
    @pytest.mark.slow
    def test_five_arm_dry_runs_never_step_physics(self):
        """Sample xarm6 and lite6 locally (all 5 arms are verified in scripts/accept_installed.py)."""
        with patch.object(mujoco, "mj_step", side_effect=AssertionError("dry-run stepped physics")), \
                patch.object(mujoco, "mj_step1", side_effect=AssertionError("dry-run stepped physics")), \
                patch.object(mujoco, "mj_step2", side_effect=AssertionError("dry-run stepped physics")), \
                redirect_stdout(io.StringIO()):
            for section, module in (("pick_place", pick_place), ("box_pack", box_pack)):
                for arm in ("xarm6", "lite6"):
                    with self.subTest(task=section, arm=arm):
                        config = load_task_config(preset=(section, arm))
                        with SimRobot(config.scene_path, start=TASK_START) as robot:
                            outcome = getattr(module, "run_" + section)(robot, config, dry_run=True)
                            self.assertEqual(robot.data.time, 0)
                            self.assertTrue(outcome.ok)

    def test_cycle_failure_and_incomplete_reports_cannot_pass(self):
        from ufactory_mujoco.tasks._common import cycle_succeeded, cycles_succeeded

        config = load_task_config()
        preflight = PreflightReport(True, [])
        good_pp = {
            "cube_lifted": True,
            "bilateral_contact": True,
            "home_drift_mm": 9.999,
            "place_error_mm": 49.999,
        }
        good_bp = {
            "cube_lifted": True,
            "bilateral_contact": True,
            "home_drift_mm": 9.999,
            "in_box": True,
        }
        self.assertTrue(cycle_succeeded(good_pp, "pick-place"))
        self.assertTrue(cycle_succeeded(good_pp, "pick_place"))
        self.assertTrue(cycle_succeeded(good_bp, "box-pack"))
        self.assertTrue(cycle_succeeded(good_bp, "box_pack"))
        self.assertTrue(task_report(preflight, config, False, 1, [good_pp], task="pick-place")["ok"])
        self.assertTrue(task_report(preflight, config, False, 1, [good_bp], task="box-pack")["ok"])

        for cycles in (
            None,
            [],
            [good_pp, good_pp],
            [good_pp | {"place_error_mm": 50.0}],
            [good_pp | {"home_drift_mm": 10.0}],
            [good_pp | {"bilateral_contact": False}],
            [good_pp | {"cube_lifted": False}],
            [good_pp | {"place_error_mm": float("nan")}],
            [good_pp | {"place_error_mm": float("inf")}],
            [good_pp | {"place_error_mm": True}],
            [good_pp | {"home_drift_mm": True}],
            [good_bp],  # box-pack dict with in_box=True but no place_error_mm fails pick-place
        ):
            self.assertFalse(cycles_succeeded(cycles, 1, "pick-place"))
            self.assertFalse(task_report(preflight, config, False, 1, cycles, task="pick-place")["ok"])

        for missing_key in tuple(good_pp):
            partial = {k: v for k, v in good_pp.items() if k != missing_key}
            self.assertFalse(cycle_succeeded(partial, "pick-place"))
            self.assertFalse(task_report(preflight, config, False, 1, [partial], task="pick-place")["ok"])

        for bad_bp in (
            good_bp | {"in_box": False},
            good_bp | {"in_box": 1},
            good_bp | {"home_drift_mm": 10.0},
            good_pp,  # pick-place dict with place_error_mm but no in_box fails box-pack
        ):
            self.assertFalse(cycle_succeeded(bad_bp, "box-pack"))
            self.assertFalse(task_report(preflight, config, False, 1, [bad_bp], task="box-pack")["ok"])

        for missing_key in tuple(good_bp):
            partial = {k: v for k, v in good_bp.items() if k != missing_key}
            self.assertFalse(cycle_succeeded(partial, "box-pack"))
            self.assertFalse(task_report(preflight, config, False, 1, [partial], task="box-pack")["ok"])

        with self.assertRaises(ValueError):
            cycle_succeeded(good_pp, "unknown-task")

    def test_legacy_imports_share_implementations(self):
        for old, new in (("05_pick_place", "pick_place"), ("08_dynamics", "dynamics"),
                         ("10_box_pack", "box_pack")):
            self.assertIs(importlib.import_module(f"examples.simulation.{old}"),
                          importlib.import_module(f"ufactory_mujoco.tasks.{new}"))

    def test_no_package_imports_examples(self):
        for path in (ROOT / "ufactory_mujoco").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith("examples"), str(path))
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(n.name.startswith("examples") for n in node.names), str(path))
                elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                    self.assertFalse(str(node.args[0].value).startswith("examples.simulation"), str(path))

    def test_dependencies_are_declared_only_in_pyproject(self):
        """pyproject.toml is the single dependency declaration; only the CI lock file remains."""
        import ufactory_mujoco

        self.assertEqual(sorted(p.name for p in ROOT.glob("requirements*.txt")),
                         ["requirements-lock.txt"])
        parsed = tomllib.loads((ROOT / "pyproject.toml").read_text())
        project = parsed["project"]
        self.assertEqual(set(project["optional-dependencies"]), {"test"})
        self.assertEqual(ufactory_mujoco.__version__, project["version"])
        self.assertEqual(parsed["tool"]["pytest"]["ini_options"]["pythonpath"], [".", "tests"])

    def test_examples_avoid_private_robot_attributes_and_run_outside_repo_cwd(self):
        for path in sorted((ROOT / "examples" / "simulation").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                    self.fail(f"{path.name}:{node.lineno} accesses private attribute .{node.attr}")

        script_06 = ROOT / "examples" / "simulation" / "06_trajectory_planning.py"
        with tempfile.TemporaryDirectory() as outside_cwd:
            res = subprocess.run(
                [sys.executable, str(script_06), "--headless"],
                cwd=outside_cwd,
                env=dict(os.environ, PYTHONPATH=str(ROOT)),
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("PASS!", res.stdout)


class SimRobotDefaultModelTests(unittest.TestCase):
    def test_default_model_follows_models_root(self):
        """SimRobot() loads from MODELS_ROOT (wheel data or UFACTORY_MUJOCO_MODELS), not the source tree."""
        with tempfile.TemporaryDirectory() as empty:
            env = dict(os.environ, UFACTORY_MUJOCO_MODELS=empty, PYTHONPATH=str(ROOT))
            result = subprocess.run(
                [sys.executable, "-c", "from ufactory_mujoco import SimRobot; SimRobot()"],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
            expected = str(Path(empty) / "robots" / "xarm6" / "scene.xml")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
