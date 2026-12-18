"""Assemble composite models from the atomic MJCF parts with MuJoCo's native ``MjSpec.attach``.

Every arm + end effector, F/T sensor, camera stand + camera and base plate combination, and
every pick-place / box-pack scene, is built in memory from the parts under ``models/`` and
the data in ``robots``. Each build is serialized once without recompiling via ``MjSpec.to_file()``;
in-memory loads, exported files and cached paths all come from that XML.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import contextlib
import dataclasses
import functools
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from . import robots
from .joint_dynamics import (
    DEFAULT_JOINT_DYNAMICS,
    JointDynamicsSelection,
    inject_joint_dynamics,
    inject_joint_dynamics_into_spec,
)
from .robots import (
    ARMS,
    BASE_PLATE_MOUNT,
    MODEL_CATEGORIES,
    MODELS_ROOT,
    PART_CATEGORY,
    RECIPES,
    TOOLS,
    WHEEL_EXCLUDED_CAMERAS,
    ConfigError,
    ModelResourceError,
    Recipe,
    model_dir,
)

COMPOSED_MODELS: tuple[str, ...] = tuple(RECIPES)
_INITIAL_MODELS_ROOT = MODELS_ROOT
_EMPTY_PREFIX = "Attaching a spec with an empty prefix"
_DEFAULT_SITE_RGBA = (0.5, 0.5, 0.5, 1.0)
_STUB = b"<mujoco><worldbody/></mujoco>"


def is_composed_model(name: str) -> bool:
    """Return True if ``name`` is a composite built at runtime."""
    return name in RECIPES


def _round(values) -> list[float]:
    """Values as 10 significant digits, the precision of the validated MJCF text."""
    return [float(f"{float(v):.10g}") for v in values]


def _quat_from_matrix(matrix) -> list[float]:
    x, y, z, w = Rotation.from_matrix(np.asarray(matrix, dtype=float)).as_quat()
    return _round((w, x, y, z))


def _on_mujoco_warning(message: str) -> None:
    if not message.startswith(_EMPTY_PREFIX):
        warnings.warn(f"MuJoCo: {message}", RuntimeWarning, stacklevel=2)


@contextlib.contextmanager
def _attaching():
    """Keep names unprefixed: drop only MuJoCo's empty-prefix notice (stderr and MUJOCO_LOG.TXT)."""
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(_on_mujoco_warning)
    try:
        yield
    finally:
        mujoco.set_mju_user_warning(previous)


def _load(path: Path, include: dict[str, bytes] | None = None) -> mujoco.MjSpec:
    """Load an MJCF file with mesh paths made absolute, so attached parts keep their assets."""
    if not path.is_file():
        raise FileNotFoundError(f"MJCF not found: {path}")
    spec = mujoco.MjSpec.from_file(str(path), include=include)
    meshdir = Path(spec.modelfiledir) / spec.meshdir
    for mesh in spec.meshes:
        if mesh.file and not os.path.isabs(mesh.file):
            mesh.file = str((meshdir / mesh.file).resolve())
    spec.meshdir = ""
    return spec


def _resolve_root(models_root: Path | None) -> Path:
    if models_root is not None:
        return Path(models_root)
    return MODELS_ROOT if MODELS_ROOT != _INITIAL_MODELS_ROOT else robots.MODELS_ROOT


def _missing_part_error(part_name: str, xml_path: Path) -> ModelResourceError:
    if part_name in WHEEL_EXCLUDED_CAMERAS:
        return ModelResourceError(
            f"Model '{part_name}' ({xml_path}) is not bundled in PyPI wheel/sdist distributions "
            "due to third-party CAD redistribution terms. Use a source checkout or set "
            "UFACTORY_MUJOCO_MODELS to a source ufactory_mujoco/models directory."
        )
    return ModelResourceError(f"Model part '{part_name}' XML does not exist: {xml_path}")


def _recipe_required_parts(recipe: Recipe) -> tuple[str, ...]:
    parts: list[str] = []
    if recipe.arm is not None:
        parts.append(recipe.arm)
    if recipe.base_plate:
        if recipe.arm not in BASE_PLATE_MOUNT:
            raise ConfigError(f"{recipe.arm} has no mounting base plate")
        parts.append(BASE_PLATE_MOUNT[recipe.arm][0])
    if recipe.linear_motor:
        parts.append("al0700")
    if recipe.ft_sensor:
        parts.append("ft_sensor")
    if recipe.tool is not None:
        adapter = TOOLS[recipe.tool].adapter
        if adapter:
            parts.append(adapter)
        parts.append(recipe.tool)
    if recipe.camera is not None:
        parts.extend(("camera_stand", recipe.camera))
    return tuple(parts)


def _part(name: str, root: Path) -> mujoco.MjSpec:
    xml_path = model_dir(name, root) / f"{name}.xml"
    if not xml_path.is_file():
        raise _missing_part_error(name, xml_path)
    return _load(xml_path)


def _env(name: str, root: Path) -> mujoco.MjSpec:
    """The part's ``scene.xml`` without the part: visual, statistic, lights, floor, cameras."""
    return _load(model_dir(name, root) / "scene.xml", include={f"{name}.xml": _STUB})


def _attach(parent: mujoco.MjSpec, child: mujoco.MjSpec, *, site_rgba=None, **where) -> None:
    """Attach ``child`` without its keyframes; same-named materials resolve to the parent's.

    ``site_rgba`` recolors the child's sites that use MuJoCo's default color, as parts placed
    on an arm take the arm's site style.
    """
    for key in list(child.keys):
        child.delete(key)
    if site_rgba is not None:
        for child_site in child.sites:
            if tuple(child_site.rgba) == _DEFAULT_SITE_RGBA:
                child_site.rgba = list(site_rgba)
    taken = {material.name for material in parent.materials}
    for material in list(child.materials):
        if material.name in taken:  # the parent's material of the same name wins
            child.delete(material)
    if child.option.timestep < parent.option.timestep:
        parent.option.timestep = child.option.timestep
    with _attaching():
        parent.attach(child, prefix="", **where)


def _mount(parent: mujoco.MjSpec, child: mujoco.MjSpec, root: str, *, site: str = "attachment_site",
           pos=(0, 0, 0), quat=None, site_rgba=None) -> None:
    """Attach ``child`` with body ``root`` placed at ``site``, which is then removed."""
    body = child.body(root)
    body.pos = list(pos)
    body.quat = list(quat) if quat is not None else [1, 0, 0, 0]
    anchor = parent.site(site)
    anchor.name = "_mount"
    _attach(parent, child, site=anchor, site_rgba=site_rgba)
    parent.delete(parent.site("_mount"))


def _open_key(part: mujoco.MjSpec) -> tuple[list[float], list[float]]:
    key = next((k for k in part.keys if k.name == "open"), None)
    return (list(key.qpos), list(key.ctrl)) if key is not None else ([], [])


def _mount_tool(spec: mujoco.MjSpec, tool_key: str, root: Path, *, site: str, flange: str, prev: str,
                site_style, pos=(0, 0, 0), quat=None) -> tuple[list[float], list[float]]:
    tool = TOOLS[tool_key]
    part = _part(tool_key, root)
    tail = _open_key(part)
    if tool.mesh_prefix:
        renamed = {mesh.name: tool.mesh_prefix + mesh.name for mesh in part.meshes}
        for mesh in part.meshes:
            mesh.name = renamed[mesh.name]
        for geom in part.geoms:
            if geom.meshname in renamed:
                geom.meshname = renamed[geom.meshname]
    if tool.actuator:
        part.actuators[0].name = tool.actuator
    if tool.drop_root_excludes:
        for exclude in list(part.excludes):
            if tool.root in (exclude.bodyname1, exclude.bodyname2):
                part.delete(exclude)
    _mount(spec, part, tool.root, site=site, pos=pos, quat=quat, site_rgba=site_style[1])
    if tool.tcp:
        tcp = spec.site(tool.tcp)
        tcp.name = "attachment_site"
    else:
        tcp = spec.body(tool.root).add_site(name="attachment_site", pos=list(spec.site("suction_site").pos))
    tcp.size, tcp.rgba, tcp.group = site_style
    names = {"{flange}": flange, "{prev}": prev, "{root}": tool.root}
    for body1, body2 in tool.excludes:
        spec.add_exclude(bodyname1=names.get(body1, body1), bodyname2=names.get(body2, body2))
    return tail


def _mount_camera(stand: mujoco.MjSpec, camera: str, root: Path) -> None:
    offset, clearance, rotation = robots.CAMERA_MOUNT[camera]
    part = _part(camera, root)
    target = np.array(robots.STAND_MOUNT_TARGET) + np.array([0.0, clearance, 0.0])
    body = part.body(f"{camera}_body")
    body.pos = _round(target - np.asarray(rotation, dtype=float) @ np.asarray(offset))
    body.quat = _quat_from_matrix(rotation)
    _attach(stand, part, frame=stand.body("camera_stand").add_frame())


KeySpec = tuple[str, list[float], list[float]]


def _build_robot(recipe: Recipe, name: str, root: Path) -> tuple[mujoco.MjSpec, dict[str, Any], list[KeySpec]]:
    """Model spec of ``recipe``, the scene adjustments it needs, and deferred keyframes."""
    scene: dict[str, Any] = {"env": recipe.arm or "camera_stand"}
    if recipe.arm is None:
        spec = _part("camera_stand", root)
        _mount_camera(spec, recipe.camera, root)
        spec.modelname = name
        return spec, scene, []

    arm = recipe.arm
    if recipe.linear_motor and recipe.base_plate:
        raise ValueError("linear_motor and base_plate cannot be combined")
    if recipe.linear_motor:
        if arm not in robots.RAIL_ARMS:
            raise ValueError(f"{arm!r} does not support linear_motor; expected one of {robots.RAIL_ARMS}")
        spec = _part("al0700", root)
        arm_part = _part(arm, root)
        arm_keys = [(k.name, list(k.qpos), list(k.ctrl)) for k in arm_part.keys]
        pos, quat = robots.AL0700_ARM_MOUNT
        link_base = arm_part.body("link_base")
        link_base.pos = _round(pos)
        link_base.quat = _round(quat)
        _attach(spec, arm_part, frame=spec.body("al0700_carriage").add_frame())
        spec.add_exclude(bodyname1="al0700_fixed", bodyname2="link_base")
        scene["env"] = "al0700"
        scene["statistic"] = robots.AL0700_STATISTIC
    elif recipe.base_plate:
        plate, pos, yaw = robots.BASE_PLATE_MOUNT[arm]
        spec = _part(plate, root)
        arm_part = _part(arm, root)
        # link_base stays at the world origin, the controller's base frame; the plate sits under
        # it at the inverse of the fitted link_base-on-plate pose.
        c, s = math.cos(yaw), math.sin(yaw)
        plate_body = spec.body("base_plate")
        plate_body.pos = _round((-(c * pos[0] + s * pos[1]), s * pos[0] - c * pos[1], -pos[2]))
        if yaw:
            plate_body.quat = _round((math.cos(yaw / 2.0), 0.0, 0.0, -math.sin(yaw / 2.0)))
        arm_keys = [(k.name, list(k.qpos), list(k.ctrl)) for k in arm_part.keys]
        _attach(spec, arm_part, frame=spec.worldbody.add_frame())
        scene["floor_z"] = _env(plate, root).geom("floor").pos[2]
    else:
        spec = _part(arm, root)
        arm_keys = [(k.name, list(k.qpos), list(k.ctrl)) for k in spec.keys]
    for key in list(spec.keys):
        spec.delete(key)
    spec.modelname = name

    anchor = spec.site("attachment_site")
    flange = anchor.parent.name
    prev = spec.body(flange).parent.name
    site_style = (list(anchor.size), list(anchor.rgba), anchor.group)
    tails: list[tuple[list[float], list[float]]] = []
    tool_site = "attachment_site"
    if recipe.ft_sensor:
        if arm not in robots.COMBO_READY:
            raise ValueError(f"ft_sensor is not supported on {arm!r}")
        _mount(spec, _part("ft_sensor", root), "ft_sensor_base", site_rgba=site_style[1])
        scene["headlight_specular"] = list(_env("ft_sensor", root).visual.headlight.specular)
    if recipe.tool is not None:
        tool_cfg = TOOLS[recipe.tool]
        if tool_cfg.adapter is not None:
            adapter_pos = (0, 0, robots.STAND_FLANGE_LIFT if recipe.camera is not None else 0.0)
            _mount(spec, _part(tool_cfg.adapter, root), tool_cfg.adapter, site=tool_site,
                   pos=adapter_pos, quat=None, site_rgba=site_style[1])
            spec.add_exclude(bodyname1=flange, bodyname2=tool_cfg.adapter)
            if recipe.ft_sensor:
                spec.add_exclude(bodyname1="ft_sensor_base", bodyname2=tool_cfg.adapter)
            if recipe.camera is not None:
                spec.add_exclude(bodyname1="camera_stand", bodyname2=tool_cfg.adapter)
            spec.body(tool_cfg.adapter).add_site(name="_adapter_tool_mount", pos=[0, 0, robots.ROBOTIQ_MOUNTING_LIFT])
            scene.setdefault("headlight_specular", list(_env(recipe.tool, root).visual.headlight.specular))
            tails.append(_mount_tool(spec, recipe.tool, root, site="_adapter_tool_mount", flange=tool_cfg.adapter,
                                     prev=flange, site_style=site_style, pos=(0, 0, 0), quat=None))
        else:
            pos, quat = (0, 0, 0), None
            if recipe.tool == "bio_gripper_g2":
                pos, quat = robots.BIO_GRIPPER_MOUNT[arm]
                scene.setdefault("headlight_specular", list(_env("bio_gripper_g2", root).visual.headlight.specular))
            else:
                if recipe.tool == "gripper_g2":
                    scene.setdefault("headlight_specular", list(_env("gripper_g2", root).visual.headlight.specular))
                if recipe.camera is not None:
                    pos = (0, 0, robots.STAND_FLANGE_LIFT)
            tails.append(_mount_tool(spec, recipe.tool, root, site=tool_site, flange=flange, prev=prev,
                                     site_style=site_style, pos=pos, quat=quat))
        if recipe.ft_sensor:
            spec.add_exclude(bodyname1="ft_sensor_base", bodyname2=tool_cfg.root)
    if recipe.camera is not None:
        scene.setdefault("headlight_specular", list(_env("camera_stand", root).visual.headlight.specular))
        if recipe.tool is None:
            spec.site("attachment_site").pos = [0, 0, robots.STAND_FLANGE_LIFT]
        stand = _part("camera_stand", root)
        stand.body("camera_stand").quat = list(robots.STAND_FLANGE_QUAT)
        _mount_camera(stand, recipe.camera, root)
        # The AI1500 skirt wraps the arm flange, so with the sensor the stand sits on its output face.
        stand_parent = "ft_sensor_output" if recipe.ft_sensor else flange
        _attach(spec, stand, frame=spec.body(stand_parent).add_frame(), site_rgba=site_style[1])
        if recipe.ft_sensor:
            spec.add_exclude(bodyname1="ft_sensor_base", bodyname2="camera_stand")
    if (recipe.tool is not None or recipe.camera is not None) and not recipe.linear_motor:
        scene["statistic"] = robots.COMBO_STATISTIC[arm]

    mounted = recipe.tool is not None or recipe.camera is not None or recipe.ft_sensor
    if mounted and arm in robots.COMBO_READY:
        ready = [float(v) for v in robots.COMBO_READY[arm]]
        zero = [0.0] * len(ready)
        arm_keys = [("home", zero, zero), ("ready", ready, ready)]
        if robots.needs_combo_init(recipe):
            arm_keys.append(("init", ready, ready))
    if mounted or recipe.linear_motor:
        qhead = [0.0] if recipe.linear_motor else []
        chead = [0.0] if recipe.linear_motor else []
        qtail = [v for qpos, _ in tails for v in qpos]
        ctail = [v for _, ctrl in tails for v in ctrl]
        pending_keys = [
            (key_name, qhead + qpos + qtail, chead + ctrl + ctail)
            for key_name, qpos, ctrl in arm_keys
        ]
    else:
        pending_keys = arm_keys
    return spec, scene, pending_keys


def _apply_keys(spec: mujoco.MjSpec, keys: list[KeySpec], qpos_tail: Sequence[float] = ()) -> None:
    """Add deferred keyframes after all ``attach()`` calls so ``to_file()`` needs no compile."""
    tail = list(qpos_tail)
    for key_name, qpos, ctrl in keys:
        spec.add_key(name=key_name, qpos=qpos + tail, ctrl=ctrl)


def _add_env(spec: mujoco.MjSpec, env: mujoco.MjSpec) -> None:
    """Attach ``env``'s world (lights, floor, cameras, props) and adopt its visual and statistic."""
    for group in ("global_", "quality", "headlight", "map", "scale", "rgba"):
        source, target = getattr(env.visual, group), getattr(spec.visual, group)
        for attr in dir(source):
            if not attr.startswith("_") and not callable(getattr(source, attr)):
                setattr(target, attr, getattr(source, attr))
    for attr in ("center", "extent", "meaninertia", "meanmass", "meansize"):
        setattr(spec.stat, attr, getattr(env.stat, attr))
    _attach(spec, env, frame=spec.worldbody.add_frame())


def _scene_env(scene: dict[str, Any], root: Path) -> mujoco.MjSpec:
    env = _env(scene["env"], root)
    if "statistic" in scene:
        center, extent = scene["statistic"]
        env.stat.center, env.stat.extent = list(center), extent
    if "headlight_specular" in scene:
        env.visual.headlight.specular = scene["headlight_specular"]
    if "floor_z" in scene:
        env.geom("floor").pos = [0, 0, scene["floor_z"]]
    return env


def _to_xml(spec: mujoco.MjSpec) -> str:
    # Write the authored values directly via to_file(), avoiding spec.to_xml()'s forced Compile().
    spec.compiler.savecompiled = False
    spec.compiler.savecanonical = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_EMPTY_PREFIX, category=UserWarning)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "model.xml"
            spec.to_file(str(out))
            return out.read_text(encoding="utf-8")


def _recipe_for(name: str | None, arm=None, base_plate=False, ft_sensor=False, gripper=None, camera=None,
                camera_stand=False, linear_motor=False) -> tuple[str, Recipe]:
    has_components = any((arm is not None, base_plate, ft_sensor, gripper is not None,
                          camera is not None, camera_stand, linear_motor))
    if name is not None:
        if has_components:
            raise ValueError("Specify either a model name or custom composition arguments, not both")
        recipe = RECIPES.get(name)
        if recipe is None:
            raise ValueError(f"Unknown model or recipe: {name!r}")
        return name, recipe
    if not has_components:
        raise ValueError("Specify either a model name or at least one component")
    if linear_motor and base_plate:
        raise ValueError("linear_motor and base_plate cannot be combined")
    if arm is None:
        if not (camera_stand and camera in robots.CAMERAS) or base_plate or ft_sensor or gripper or linear_motor:
            raise ValueError(
                f"Unsupported non-arm composition: camera_stand={camera_stand}, "
                f"camera={camera}, linear_motor={linear_motor}"
            )
    elif arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {tuple(ARMS)}")
    if arm is not None and camera_stand and camera is None:
        raise ValueError("camera_stand=True with arm requires specifying camera")
    if linear_motor and arm not in robots.RAIL_ARMS:
        raise ValueError(f"{arm!r} does not support linear_motor; expected one of {robots.RAIL_ARMS}")
    if camera is not None and camera not in robots.CAMERAS:
        raise ValueError(f"Unknown camera {camera!r}; expected one of {robots.CAMERAS}")
    if gripper is not None and gripper not in TOOLS:
        raise ValueError(f"Unsupported gripper for composition: {gripper!r}")
    if arm is not None and gripper is not None and gripper not in ARMS[arm].grippers:
        raise ValueError(f"{arm!r} does not support gripper {gripper!r}")
    if gripper == "bio_gripper_g2" and camera is not None:
        raise ValueError("camera_stand does not fit with 'bio_gripper_g2'")
    if ft_sensor and gripper is not None and gripper not in robots.FT_SENSOR_TOOLS:
        raise ValueError(f"ft_sensor composition does not support gripper {gripper!r}")
    parts = [p for p, on in (("al0700", linear_motor), ("base_plate", base_plate), ("ft_sensor", ft_sensor)) if on]
    parts += [p for p in (gripper, camera) if p]
    model_name = f"{arm or 'camera_stand'}_with_{'_and_'.join(parts)}" if parts else arm
    return model_name, Recipe(arm, gripper, ft_sensor, camera, base_plate, linear_motor)


@functools.lru_cache(maxsize=256)
def _composite_xml(name: str, recipe: Recipe, scene: bool, root: Path) -> str:
    spec, adjust, keys = _build_robot(recipe, name, root)
    if scene:
        spec.modelname = f"{name} scene"
        _add_env(spec, _scene_env(adjust, root))
    _apply_keys(spec, keys)
    return _to_xml(spec)


@functools.lru_cache(maxsize=64)
def _static_xml(name: str, scene: bool, root: Path) -> str:
    return _to_xml(_load(model_dir(name, root) / ("scene.xml" if scene else f"{name}.xml")))


def _is_component_set(value: Any) -> bool:
    return bool(value) if isinstance(value, bool) else (value is not None)


def _xml(name: str | None, scene: bool, models_root: Path | None, **components) -> str:
    root = _resolve_root(models_root)
    has_components = any(_is_component_set(v) for v in components.values())
    if name is not None and has_components:
        raise ValueError("Specify either a model name or custom composition arguments, not both")
    static = name if name is not None and name not in RECIPES else None
    if static is None and name is None:
        arm = components.get("arm")
        if arm in ARMS and not any(_is_component_set(v) for k, v in components.items() if k != "arm"):
            static = arm
        elif components.get("linear_motor") and not any(
            _is_component_set(v) for k, v in components.items() if k != "linear_motor"
        ):
            static = "al0700"
        elif components.get("camera_stand") and not any(
            _is_component_set(v) for k, v in components.items() if k != "camera_stand"
        ):
            static = "camera_stand"
    if static is not None:
        static_dir = model_dir(static, root)
        if (static_dir / f"{static}.xml").is_file() and (static_dir / "scene.xml").is_file():
            return _static_xml(static, scene, root)
        if static in PART_CATEGORY:
            target_file = static_dir / ("scene.xml" if scene else f"{static}.xml")
            raise _missing_part_error(static, target_file)
    model_name, recipe = _recipe_for(name, **components)
    return _composite_xml(model_name, recipe, scene, root)


def compose_spec(
    name: str | None = None,
    *,
    arm: str | None = None,
    base_plate: bool = False,
    ft_sensor: bool = False,
    gripper: str | None = None,
    camera: str | None = None,
    camera_stand: bool = False,
    linear_motor: bool = False,
    scene: bool = True,
    models_root: Path | None = None,
) -> mujoco.MjSpec:
    """Return an ``MjSpec`` for a named model (static or composite) or explicit components."""
    xml = _xml(name, scene, models_root, arm=arm, base_plate=base_plate, ft_sensor=ft_sensor,
               gripper=gripper, camera=camera, camera_stand=camera_stand, linear_motor=linear_motor)
    return mujoco.MjSpec.from_string(xml)


def compose_model(
    name: str | None = None,
    *,
    scene: bool = True,
    joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
    **components,
) -> mujoco.MjModel:
    """Compile ``compose_spec(name, ...)`` into an ``MjModel`` with the arm joint dynamics injected.

    ``joint_dynamics`` selects the profile and optional per-unit calibration
    (``ufactory_mujoco.joint_dynamics``); None keeps the MJCF joint values.
    """
    model = compose_spec(name, scene=scene, **components).compile()
    inject_joint_dynamics(model, joint_dynamics)
    return model


_TASK_XML_CACHE: OrderedDict[tuple[Any, ...], str] = OrderedDict()
_TASK_XML_LOCK = threading.RLock()


def _freeze_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, bytes, type(None))):
        return value
    if dataclasses.is_dataclass(value):
        return (type(value).__qualname__, tuple((f.name, _freeze_value(getattr(value, f.name)))
                for f in dataclasses.fields(value)))
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
    if isinstance(value, np.ndarray):
        return (value.shape, value.dtype.str, tuple(value.reshape(-1).tolist()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted(_freeze_value(item) for item in value))
    return value


def task_scene_spec(robot: str, task: str, params: Any, models_root: Path | None = None,
                    gripper: str | None = None, base_plate: bool = False) -> mujoco.MjSpec:
    """Pick-place or box-pack scene of ``robot`` with props placed from task ``params``.

    ``gripper`` defaults to the arm's task gripper (``robots.TASK_GRIPPERS``). ``base_plate`` mounts
    the arm on its base plate: the arm base stays at the origin, and the floor and the props sit
    one plate thickness lower.
    """
    root = _resolve_root(models_root)
    return mujoco.MjSpec.from_string(
        _task_xml(robot, task, params, root, gripper or robots.TASK_GRIPPERS[robot], base_plate))


def task_scene_path(robot: str, task: str, params: Any, models_root: Path | None = None,
                    gripper: str | None = None, tag: str | None = None, base_plate: bool = False) -> Path:
    """Export ``task_scene_spec(...)`` to the cache and return its path.

    ``tag`` names the file of props that differ from the preset (``scene_<task>_<tag>.xml``), so a
    custom layout never overwrites the preset scene another config may still load. A scene on
    the base plate ends in ``_base_plate.xml``.
    """
    root = _resolve_root(models_root)
    gripper = gripper or robots.TASK_GRIPPERS[robot]
    name = robots.combo_name(robot, gripper)
    stem = f"scene_{task}" if tag is None else f"scene_{task}_{tag}"
    filename = f"{stem}_base_plate.xml" if base_plate else f"{stem}.xml"
    return cached_xml_path(name, _task_xml(robot, task, params, root, gripper, base_plate), filename, root)


# MuJoCo's soft friction lets a held prop creep out of the fingers; the noslip pass stops it.
_TASK_NOSLIP_ITERATIONS = 3


def _build_task_xml(robot: str, task: str, params: Any, root: Path, gripper: str, base_plate: bool = False) -> str:
    name = robots.combo_name(robot, gripper)
    recipe = RECIPES[name]
    if base_plate:
        recipe = dataclasses.replace(recipe, base_plate=True)
    spec, adjust, keys = _build_robot(recipe, name, root)
    spec.modelname = f"{name} {task} scene"
    env = _env(robot, root)
    env.stat.center = list(robots.TASK_STATISTIC_CENTER[(robot, task)])
    env.stat.extent = robots.TASK_STATISTIC_EXTENT
    # The task heights count from the table: on the base plate, the floor and the props move
    # down by the plate thickness.
    table_z = adjust.get("floor_z", 0.0)
    if base_plate:
        env.geom("floor").pos = [0, 0, table_z]
    prop_qpos = _add_task_props(env.worldbody, robots.TASK_STANDS.get(robot, {}).get(task), task, params, table_z)
    _add_env(spec, env)
    _apply_keys(spec, keys, prop_qpos)
    spec.option.noslip_iterations = _TASK_NOSLIP_ITERATIONS
    return _to_xml(spec)


def _task_xml(robot: str, task: str, params: Any, root: Path, gripper: str, base_plate: bool = False) -> str:
    try:
        frozen = _freeze_value(params)
        hash(frozen)
    except TypeError:
        frozen = None
    if frozen is None:
        return _build_task_xml(robot, task, params, root, gripper, base_plate)
    cache_key = (robot, task, frozen, root, gripper, base_plate)
    with _TASK_XML_LOCK:
        cached = _TASK_XML_CACHE.get(cache_key)
        if cached is not None:
            _TASK_XML_CACHE.move_to_end(cache_key)
            return cached
    xml = _build_task_xml(robot, task, params, root, gripper, base_plate)
    with _TASK_XML_LOCK:
        _TASK_XML_CACHE[cache_key] = xml
        _TASK_XML_CACHE.move_to_end(cache_key)
        if len(_TASK_XML_CACHE) > 32:
            _TASK_XML_CACHE.popitem(last=False)
    return xml


_CUBE_RGBA = ((0.9, 0.1, 0.1, 1), (0.1, 0.8, 0.2, 1), (0.2, 0.4, 0.9, 1))
_PROP_FRICTION = (1, 1, 0.005)
_GRAY = (0.4, 0.4, 0.4, 1)
_BOX = mujoco.mjtGeom.mjGEOM_BOX


def _add_task_props(world, stand, task: str, p: Any, table_z: float = 0.0) -> list[float]:
    """Add the task props of ``p`` on the table at height ``table_z``; return free-joint qpos0."""
    lift = 2 * stand[2] if stand else 0.0
    cube_z = _round([p.cube_half_m + lift + table_z])[0]
    prop_qpos: list[float] = []

    def cube(name: str, xy, rgba) -> None:
        body = world.add_body(name=name, pos=[*xy, cube_z])
        body.add_freejoint(name=name)
        body.add_geom(name=f"{name}_geom", type=_BOX, size=[p.cube_half_m] * 3, mass=p.cube_mass_kg,
                      rgba=list(rgba), friction=list(_PROP_FRICTION))
        prop_qpos.extend((float(xy[0]), float(xy[1]), float(cube_z), 1.0, 0.0, 0.0, 0.0))

    def stand_at(name: str, xy) -> None:
        world.add_geom(name=name, type=_BOX, size=list(stand), pos=[*xy, _round([stand[2] + table_z])[0]],
                       rgba=list(_GRAY))

    if task == "pick_place":
        if stand:
            stand_at("pick_stand", p.cube_xy)
            stand_at("place_stand", p.target_xy)
        cube("cube", p.cube_xy, _CUBE_RGBA[0])
        world.add_geom(name="target_marker", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.02, 0, 0],
                       pos=[*p.target_xy, cube_z], rgba=[0.1, 0.9, 0.1, 1], contype=0, conaffinity=0)
        return prop_qpos
    if stand:
        for i, xy in enumerate(p.feed_xy):
            stand_at(f"feed_stand_{i}", xy)
    for i, xy in enumerate(p.feed_xy):
        cube(f"cube_{i}", xy, _CUBE_RGBA[i % len(_CUBE_RGBA)])
    hx, hy = p.box_inner_half_xy
    wall, floor, rim = p.box_wall_m, p.box_floor_m, p.box_rim_z_m
    wall_hz, wall_z = (rim - floor) / 2, floor + (rim - floor) / 2
    box = world.add_body(name="pack_box", pos=[*p.box_center_xy, table_z])
    walls = (
        ("box_floor", (hx + wall, hy + wall, floor / 2), (0, 0, floor / 2), (0.55, 0.4, 0.25, 1)),
        ("box_wall_px", (wall / 2, hy + wall, wall_hz), (hx + wall / 2, 0, wall_z), (0.6, 0.45, 0.3, 1)),
        ("box_wall_nx", (wall / 2, hy + wall, wall_hz), (-(hx + wall / 2), 0, wall_z), (0.6, 0.45, 0.3, 1)),
        ("box_wall_py", (hx, wall / 2, wall_hz), (0, hy + wall / 2, wall_z), (0.6, 0.45, 0.3, 1)),
        ("box_wall_ny", (hx, wall / 2, wall_hz), (0, -(hy + wall / 2), wall_z), (0.6, 0.45, 0.3, 1)),
    )
    for geom_name, size, pos, rgba in walls:
        box.add_geom(name=geom_name, type=_BOX, size=_round(size), pos=_round(pos), rgba=list(rgba),
                     friction=list(_PROP_FRICTION))
    return prop_qpos


# ----------------------------------------------------------------------------
# Names, paths and loading
# ----------------------------------------------------------------------------

def available_models(models_root: Path | None = None) -> list[str]:
    """Return sorted names of all loadable static and composite models."""
    root = _resolve_root(models_root)
    static: set[str] = set()
    if root.is_dir():
        for category in MODEL_CATEGORIES:
            cat_dir = root / category
            if cat_dir.is_dir():
                static.update(
                    d.name for d in cat_dir.iterdir()
                    if d.is_dir() and (d / "scene.xml").is_file() and (d / f"{d.name}.xml").is_file()
                )
    if not static:
        return []
    composed = {
        name for name, recipe in RECIPES.items()
        if all(part in static for part in _recipe_required_parts(recipe))
    }
    return sorted(static | composed)


def _atomic_write(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _cache_dir(root: Path) -> Path:
    uid = os.getuid() if hasattr(os, "getuid") else 0
    key = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:10]
    return Path(tempfile.gettempdir()) / f"ufactory_mujoco_composed_{uid}" / key


def cached_xml_path(name: str, xml: str, filename: str, root: Path | None = None) -> Path:
    """Write ``xml`` to the per-installation cache (same name overwrites) and return its path."""
    path = _cache_dir(_resolve_root(root)) / name / filename
    _atomic_write(path, xml)
    return path


def resolve_model_path(model_arg: str | Path, *, scene: bool = True) -> Path:
    """Resolve a model name or XML path to a loadable file; composites are exported to a cache."""
    path = Path(model_arg)
    if path.is_file():
        return path
    name = str(model_arg)
    root = _resolve_root(None)
    part_dir = model_dir(name, root)
    candidates = [part_dir / "scene.xml", part_dir / f"{name}.xml"]
    if not scene:
        candidates.reverse()
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    if is_composed_model(name):
        return cached_xml_path(name, _xml(name, scene, root), "scene.xml" if scene else f"{name}.xml", root=root)
    if name in PART_CATEGORY:
        raise _missing_part_error(name, candidates[0])
    raise FileNotFoundError(
        f"Model '{model_arg}' not found. Searched:\n  - {path}\n  - {candidates[0]}\n  - {candidates[1]}\n"
        f"Available models: {available_models(root)}"
    )


def load_spec(model: str | Path | mujoco.MjSpec, *, scene: bool = True) -> mujoco.MjSpec:
    """Resolve a model name, MJCF path, or ``MjSpec`` into a fresh editable ``MjSpec``."""
    if isinstance(model, mujoco.MjSpec):
        return model.copy()
    if isinstance(model, str) and is_composed_model(model) and not Path(model).is_file():
        return compose_spec(model, scene=scene)
    if isinstance(model, (str, Path)):
        return mujoco.MjSpec.from_file(str(resolve_model_path(model, scene=scene)))
    raise TypeError("scene must be a model name, MJCF path or text, MjSpec or MjModel")


def load_model(
    model: str | Path | mujoco.MjSpec | mujoco.MjModel,
    *,
    scene: bool = True,
    joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
) -> mujoco.MjModel:
    """Compile a model given by name, MJCF path, ``MjSpec`` or ``MjModel`` (returned as is).

    Names, paths and specs get the arm joint dynamics of ``joint_dynamics`` (default: the
    ``compensated`` profile) when the model name identifies a package arm; None keeps the MJCF
    joint values. An ``MjModel`` is never modified.
    """
    if isinstance(model, mujoco.MjModel):
        if joint_dynamics is not None and not joint_dynamics.is_default:
            raise ValueError(
                "joint_dynamics cannot be applied to a compiled MjModel; pass a model name, path or "
                "MjSpec, or call ufactory_mujoco.joint_dynamics.inject_joint_dynamics on the model"
            )
        return model
    if isinstance(model, str) and is_composed_model(model) and not Path(model).is_file():
        return compose_model(model, scene=scene, joint_dynamics=joint_dynamics)
    if isinstance(model, mujoco.MjSpec):
        compiled = model.compile()
    else:
        compiled = mujoco.MjModel.from_xml_path(str(resolve_model_path(model, scene=scene)))
    inject_joint_dynamics(compiled, joint_dynamics)
    return compiled


def initial_keyframe(model: mujoco.MjModel) -> int:
    """Keyframe a simulation starts from: ``init`` when the model has one, else keyframe 0, else -1.

    ``home`` (keyframe 0 of every arm model) is all-zero joints. Tool combinations whose tool
    would reach below the floor there add ``init``; -1 means the model's ``qpos0``.
    """
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "init")
    if key >= 0:
        return key
    return 0 if model.nkey else -1


def select_arm_scene(robot: str, gripper: str | None, scene: str) -> tuple[Path | None, str | None]:
    """Validate a (robot, gripper, scene) selection; return the static path or composite name."""
    if robot not in ARMS:
        raise ConfigError(f"unknown robot {robot!r}")
    if scene not in robots.SCENES:
        raise ConfigError(f"unknown scene {scene!r}")
    if gripper is not None and gripper not in ARMS[robot].grippers:
        raise ConfigError(f"{robot} does not support gripper {gripper}")
    root = _resolve_root(None)
    if scene == "obstacles":
        if robot != "xarm6" or gripper is not None:
            raise ConfigError(f"scene {scene!r} is only available for the bare xarm6")
        return _require_file(model_dir("xarm6", root) / "scene_obstacles.xml"), None
    if scene in robots.TASK_SCENES:
        if gripper is None or (scene, gripper) not in robots.TASK_GRIPPER_MODES:
            raise ConfigError(f"scene {scene!r} has no task scene for {robot} + {gripper}")
        _require_parts(robot, gripper, root)
        return None, robots.combo_name(robot, gripper)
    if gripper is None:
        return _require_file(model_dir(robot, root) / "scene.xml"), None
    name = robots.combo_name(robot, gripper)
    if name not in RECIPES:
        raise ConfigError(f"{robot} + {gripper} MJCF is not built yet")
    _require_parts(robot, gripper, root)
    return None, name


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise ModelResourceError(f"scene file does not exist: {path}")
    return path


def _require_parts(robot: str, gripper: str | None, root: Path | None = None) -> None:
    resolved = _resolve_root(root)
    recipe = RECIPES[robots.combo_name(robot, gripper)] if gripper else None
    parts = [robot]
    if recipe:
        adapter = TOOLS[recipe.tool].adapter if recipe.tool else None
        for p in (adapter, recipe.tool, "ft_sensor" if recipe.ft_sensor else None):
            if p:
                parts.append(p)
    for part in parts:
        part_dir = model_dir(part, resolved)
        _require_file(part_dir / "scene.xml")
        _require_file(part_dir / f"{part}.xml")


def export_model(
    name: str | None,
    out_dir: str | Path,
    *,
    arm: str | None = None,
    base_plate: bool = False,
    ft_sensor: bool = False,
    gripper: str | None = None,
    camera: str | None = None,
    camera_stand: bool = False,
    linear_motor: bool = False,
    copy_meshes: bool = False,
    models_root: Path | None = None,
    joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS,
) -> Path:
    """Write a standalone ``<name>.xml`` and ``scene.xml`` to ``out_dir``; return the scene path.

    Mesh paths are absolute unless ``copy_meshes`` copies them to ``out_dir/assets``. The arm
    joints carry the ``joint_dynamics`` values (default: the ``compensated`` profile); None
    keeps the MJCF joint values.
    """
    components = dict(arm=arm, base_plate=base_plate, ft_sensor=ft_sensor, gripper=gripper,
                      camera=camera, camera_stand=camera_stand, linear_motor=linear_motor)
    out = Path(out_dir).resolve()
    root = _resolve_root(models_root).resolve()
    scene_path = out / "scene.xml"
    specs: list[tuple[bool, mujoco.MjSpec]] = []
    for scene in (False, True):
        spec = mujoco.MjSpec.from_string(_xml(name, scene, models_root, **components))
        inject_joint_dynamics_into_spec(spec, joint_dynamics)
        specs.append((scene, spec))
    out.mkdir(parents=True, exist_ok=True)
    for scene, spec in specs:
        if copy_meshes:
            for mesh in spec.meshes:
                source = Path(mesh.file)
                # <root>/<category>/<part>/assets/<part>/<sub>/<file> -> assets/<part>/<sub>/<file>
                parts = source.relative_to(root).parts
                relative = Path(*parts[parts.index("assets") + 1 :])
                target = out / "assets" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(source, target)
                mesh.file = f"assets/{relative.as_posix()}"
            spec.modelfiledir = f"{out}{os.sep}"  # keep mesh paths relative to the exported directory
        stem = spec.modelname.removesuffix(" scene")
        _atomic_write(scene_path if scene else out / f"{stem}.xml", _to_xml(spec))
    return scene_path
