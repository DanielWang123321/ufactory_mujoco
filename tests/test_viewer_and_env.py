"""MuJoCo compatibility guards and passive viewer regressions."""

import inspect
import os
import re
import subprocess
import sys
import threading
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mujoco

from ufactory_mujoco import SimRobot
from ufactory_mujoco.viewer import PassiveViewer, _prepare_viewer, configure_backend

# ==========================================================================
# MuJoCo compatibility
# ==========================================================================

ROOT = Path(__file__).resolve().parent.parent

def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])

class MujocoCompatTests(unittest.TestCase):
    def test_installed_mujoco_is_inside_declared_range(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        spec = next(dep for dep in project["dependencies"] if re.match(r"mujoco\b", dep))
        lower = re.search(r">=\s*([\d.]+)", spec).group(1)
        upper = re.search(r"<\s*([\d.]+)", spec).group(1)
        installed = _version_tuple(mujoco.__version__)
        self.assertGreaterEqual(installed, _version_tuple(lower), f"MuJoCo {mujoco.__version__} is below {spec}")
        self.assertLess(installed, _version_tuple(upper), f"MuJoCo {mujoco.__version__} is above {spec}")

    def test_private_viewer_hooks_exist(self):
        # ufactory_mujoco.viewer owns the render thread through these two private entry points.
        import mujoco.viewer

        parameters = inspect.signature(mujoco.viewer._launch_internal).parameters
        self.assertLessEqual({"run_physics_thread", "handle_return"}, set(parameters))
        self.assertTrue(callable(mujoco.viewer._simulate.set_glfw_dlhandle))

    def test_static_mjcf_has_no_deprecated_4_2_attributes(self):
        xml_files = sorted((ROOT / "ufactory_mujoco" / "models").rglob("*.xml"))
        self.assertGreater(len(xml_files), 0)
        deprecated = (
            ("solmix", re.compile(r"\bsolmix\s*=")),
            ("sdf_initpoints", re.compile(r"\bsdf_initpoints\s*=")),
            ("flag ipc", re.compile(r"<flag\b[^>]*\bipc\s*=")),
        )
        for path in xml_files:
            text = path.read_text(encoding="utf-8")
            for label, pattern in deprecated:
                self.assertIsNone(pattern.search(text), f"{path}: deprecated MuJoCo 4.2 attribute {label!r}")

    def test_task_scene_uses_default_dual_noslip(self):
        from ufactory_mujoco.compose import _to_xml, task_scene_spec
        from ufactory_mujoco.config import load_task_config

        primal_bit = int(getattr(mujoco.mjtEnableBit, "mjENBL_PRIMALNOSLIP", 0))
        for task in ("pick_place", "box_pack"):
            with self.subTest(task=task):
                cfg = load_task_config(preset=(task, "xarm6"))
                spec = task_scene_spec("xarm6", task, getattr(cfg, task))
                self.assertEqual(spec.option.noslip_iterations, 3)
                if primal_bit:
                    self.assertEqual(spec.option.enableflags & primal_bit, 0)
                xml = _to_xml(spec)
                self.assertNotIn("primalnoslip", xml)

    def test_standalone_filament_import_does_not_load_studio(self):
        if _version_tuple(mujoco.__version__) < (4, 2):
            self.skipTest("Standalone mujoco.mjrf decoupling requires MuJoCo >= 4.2.0")
        res = subprocess.run(
            [sys.executable, "-c", "import sys, mujoco.mjrf; assert 'mujoco.studio' not in sys.modules"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

# ==========================================================================
# Viewer
# ==========================================================================

class ViewerTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux wheel selection")
    def test_wayland_desktop_loads_x11_before_mujoco(self):
        env = os.environ.copy()
        env.update(DISPLAY=":0", XDG_SESSION_TYPE="wayland")
        env.pop("PYGLFW_LIBRARY", None)
        env.pop("PYGLFW_LIBRARY_VARIANT", None)
        result = subprocess.run(
            [sys.executable, "-c",
             "from ufactory_mujoco import SimRobot; import glfw; "
             "print(glfw.get_version_string().decode())"],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("X11", result.stdout)
        self.assertNotIn("Wayland", result.stdout)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux wheel selection")
    def test_wayland_desktop_reloads_x11_even_if_mujoco_imported_first(self):
        env = os.environ.copy()
        env.update(DISPLAY=":0", XDG_SESSION_TYPE="wayland")
        env.pop("PYGLFW_LIBRARY", None)
        env.pop("PYGLFW_LIBRARY_VARIANT", None)
        result = subprocess.run(
            [sys.executable, "-c",
             "import mujoco; from ufactory_mujoco import SimRobot; import glfw; "
             "print(glfw.get_version_string().decode())"],
            cwd=ROOT, env=env, text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("X11", result.stdout)
        self.assertNotIn("Wayland", result.stdout)

    def test_backend_keeps_explicit_overrides(self):
        for override in ({"PYGLFW_LIBRARY_VARIANT": "wayland"},
                         {"PYGLFW_LIBRARY": "/custom/libglfw.so"}):
            env = {"DISPLAY": ":0", "XDG_SESSION_TYPE": "wayland", **override}
            with self.subTest(override=override), patch.dict(os.environ, env, clear=True):
                configure_backend()
                for key, value in override.items():
                    self.assertEqual(os.environ[key], value)
                if "PYGLFW_LIBRARY" in override:
                    self.assertNotIn("PYGLFW_LIBRARY_VARIANT", os.environ)

    def test_glfw_initialization_failure_has_actionable_error(self):
        with patch("glfw.init", return_value=0), patch(
            "glfw.get_error", return_value=(65550, b"X11: Failed to open display :0")
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to open display.*--headless"):
                _prepare_viewer()

    def test_render_startup_failure_reaches_caller(self):
        def fail(*args, **kwargs):
            raise RuntimeError("could not create window")

        with patch("ufactory_mujoco.viewer._prepare_viewer",
                   return_value=SimpleNamespace(_launch_internal=fail)):
            with self.assertRaisesRegex(RuntimeError, "startup failed: could not create window"):
                PassiveViewer(None, None)
        self.assertFalse(any(t.name == "xarm6-viewer" for t in threading.enumerate()))

    def test_close_waits_for_render_cleanup(self):
        exit_requested = threading.Event()
        cleanup_started = threading.Event()
        allow_cleanup = threading.Event()
        cleanup_finished = threading.Event()
        close_finished = threading.Event()
        handle = SimpleNamespace(close=exit_requested.set)

        def render(model, data, *, run_physics_thread, handle_return):
            handle_return.put(handle)
            if exit_requested.wait(2):
                cleanup_started.set()
                allow_cleanup.wait(2)
                cleanup_finished.set()

        with patch("ufactory_mujoco.viewer._prepare_viewer",
                   return_value=SimpleNamespace(_launch_internal=render)):
            viewer = PassiveViewer(None, None)

            def close():
                viewer.close()
                close_finished.set()

            closer = threading.Thread(target=close)
            closer.start()
            try:
                self.assertTrue(cleanup_started.wait(1))
                self.assertFalse(close_finished.is_set())
            finally:
                allow_cleanup.set()
                closer.join(2)
            self.assertTrue(cleanup_finished.is_set())
            self.assertTrue(close_finished.is_set())
            self.assertFalse(closer.is_alive())

    def test_robot_cleans_up_after_exception(self):
        close_calls = []
        viewer = SimpleNamespace(close=lambda: close_calls.append(True))
        with patch("ufactory_mujoco.sim_robot.PassiveViewer", return_value=viewer):
            with self.assertRaisesRegex(ValueError, "control failed"):
                with SimRobot(viewer=True) as robot:
                    raise ValueError("control failed")
        self.assertEqual(close_calls, [True])
        robot.close()
        self.assertEqual(close_calls, [True])

    def test_prepare_viewer_x11_hint_is_case_insensitive(self):
        mock_glfw = SimpleNamespace(
            PLATFORM=1,
            PLATFORM_X11=2,
            platform_supported=lambda _p: True,
            init_hint=MagicMock(),
            init=lambda: 1,
            get_error=lambda: (0, b""),
        )
        with patch.dict(os.environ, {"PYGLFW_LIBRARY_VARIANT": "X11"}, clear=False):
            with patch.dict(sys.modules, {"glfw": mock_glfw, "mujoco.viewer": SimpleNamespace()}):
                with patch("ufactory_mujoco.viewer.sys.platform", "linux"):
                    _prepare_viewer()
        mock_glfw.init_hint.assert_called_once_with(mock_glfw.PLATFORM, mock_glfw.PLATFORM_X11)

    def test_top_level_lazy_exports_and_import_isolation(self):
        import json

        import ufactory_mujoco

        self.assertEqual(
            set(ufactory_mujoco._LAZY_EXPORTS) | {"__version__"},
            set(ufactory_mujoco.__all__),
        )
        exported_dir = set(dir(ufactory_mujoco))
        self.assertTrue(set(ufactory_mujoco.__all__).issubset(exported_dir))

        for name in ufactory_mujoco.__all__:
            with self.subTest(symbol=name):
                val = getattr(ufactory_mujoco, name)
                ns: dict = {}
                exec(f"from ufactory_mujoco import {name}", ns)
                self.assertIs(ns[name], val)

        with self.assertRaises(AttributeError):
            _ = ufactory_mujoco.definitely_missing_top_level_symbol

        env = dict(os.environ, PYTHONPATH=str(ROOT), DISPLAY=":0")
        env.pop("PYGLFW_LIBRARY", None)
        env.pop("PYGLFW_LIBRARY_VARIANT", None)
        code = (
            "import json, os, sys, ufactory_mujoco; "
            "print(json.dumps({"
            "'version': ufactory_mujoco.__version__, "
            "'mujoco': 'mujoco' in sys.modules, "
            "'scipy': 'scipy' in sys.modules, "
            "'variant': os.environ.get('PYGLFW_LIBRARY_VARIANT')"
            "}))"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        info = json.loads(res.stdout.strip())
        self.assertEqual(info["version"], ufactory_mujoco.__version__)
        self.assertFalse(info["mujoco"])
        self.assertFalse(info["scipy"])
        if sys.platform.startswith("linux"):
            self.assertEqual(info["variant"], "x11")

if __name__ == "__main__":
    unittest.main()
