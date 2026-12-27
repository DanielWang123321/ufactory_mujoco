"""Project-local GLFW setup and deterministic passive-viewer shutdown."""

import os
import queue
import sys
import threading


def configure_backend() -> None:
    """Select the X11 wheel before importing MuJoCo/GLFW on Linux desktops."""
    if sys.platform.startswith("linux") and os.environ.get("DISPLAY"):
        if not os.environ.get("PYGLFW_LIBRARY"):
            os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
        if (os.environ.get("PYGLFW_LIBRARY_VARIANT", "").lower() == "x11"
                and "glfw" in sys.modules):
            import importlib

            import glfw
            import glfw.library

            if not glfw.platform_supported(glfw.PLATFORM_X11):
                importlib.reload(glfw.library)
                importlib.reload(glfw)
                viewer_mod = sys.modules.get("mujoco.viewer")
                if viewer_mod is not None and getattr(glfw, "_glfw", None) is not None:
                    viewer_mod._simulate.set_glfw_dlhandle(glfw._glfw._handle)


def configure_low_power_rendering(model) -> None:
    """Skip shadow/reflection passes without changing meshes or physics."""
    model.light_castshadow[:] = False
    model.mat_reflectance[:] = 0.0
    model.vis.quality.shadowsize = 1024


def _prepare_viewer():
    import glfw
    import mujoco.viewer

    if (sys.platform.startswith("linux")
            and os.environ.get("PYGLFW_LIBRARY_VARIANT", "").lower() == "x11"
            and glfw.platform_supported(glfw.PLATFORM_X11)):
        glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)
    # Check on the caller thread: upstream launch_passive otherwise waits
    # forever for a handle if GLFW initialization fails in its render thread.
    if not glfw.init():
        _, description = glfw.get_error()
        detail = description.decode(errors="replace") if description else "unknown error"
        raise RuntimeError(
            f"GLFW initialization failed: {detail}. "
            "Run from a desktop terminal; control examples also support --headless."
        )
    return mujoco.viewer


def launch(model, data) -> None:
    """Blocking viewer used by the model-inspection example."""
    _prepare_viewer().launch(model, data)


class PassiveViewer:
    """Own the render thread so close() waits before GLFW can be terminated."""

    def __init__(self, model, data):
        viewer = _prepare_viewer()
        self._thread = None
        if sys.platform == "darwin":
            self._handle = viewer.launch_passive(model, data)
            return

        # MuJoCo's public Handle exposes no join operation. Use the same
        # launcher as launch_passive, but retain ownership of its thread.
        results = queue.Queue()

        def render() -> None:
            try:
                viewer._launch_internal(
                    model, data, run_physics_thread=False, handle_return=results
                )
            except Exception as exc:
                results.put(exc)

        self._thread = threading.Thread(target=render, name="xarm6-viewer", daemon=True)
        self._thread.start()
        result = results.get()
        if isinstance(result, Exception):
            self._thread.join()
            raise RuntimeError(f"MuJoCo viewer startup failed: {result}") from result
        self._handle = result

    def is_running(self) -> bool:
        """Whether the viewer window is still open."""
        return self._handle.is_running()

    def sync(self) -> None:
        """Push the current simulation state to the viewer."""
        self._handle.sync()

    def close(self) -> None:
        """Close the viewer window and join its thread."""
        try:
            self._handle.close()
        finally:
            if self._thread is not None:
                self._thread.join()
