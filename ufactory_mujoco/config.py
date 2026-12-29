"""Strict task configuration: defaults, built-in presets, overlay, and a stable content hash."""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import mujoco
import yaml

from .compose import compose_spec, resolve_model_path, select_arm_scene, task_scene_path, task_scene_spec
from .robots import CONFIGS_ROOT, TASK_GRIPPER_MODES, TASK_SCENES
from .robots import ConfigError as ConfigError
from .robots import ModelResourceError as ModelResourceError

DEFAULT_CONFIG_PATH = CONFIGS_ROOT / "default.yaml"
EXECUTORS = ("servo_cartesian", "servo_j")
_HASH_FIELDS = ("schema_version", "robot", "gripper", "scene", "executor",
                "pick_place", "box_pack")


@dataclass(frozen=True)
class PickPlaceConfig:
    """Cube task geometry. Heights are flange heights above the table, before the TCP offset."""

    cube_xy: tuple[float, float]
    target_xy: tuple[float, float]
    cube_half_m: float
    cube_mass_kg: float
    grasp_gap_m: float
    approach_m: float
    lift_z_m: float
    flange_grasp_z_m: float
    cart_v_m_s: float
    cart_a_m_s2: float


@dataclass(frozen=True)
class BoxPackConfig:
    """Box-pack task geometry. Heights are flange heights above the table, before the TCP offset;
    ``box_rim_z_m`` is the rim height above the table."""

    feed_xy: tuple[tuple[float, float], ...]
    drop_xy: tuple[tuple[float, float], ...]
    cube_half_m: float
    cube_mass_kg: float
    grasp_gap_m: float
    box_center_xy: tuple[float, float]
    box_inner_half_xy: tuple[float, float]
    box_floor_m: float
    box_wall_m: float
    box_rim_z_m: float
    release_above_rim_m: float
    approach_m: float
    lift_z_m: float
    flange_grasp_z_m: float
    cart_v_m_s: float
    cart_a_m_s2: float
    speed_scale: float
    settle_timeout_s: float


@dataclass(frozen=True)
class TaskConfig:
    """Resolved task selection and scene configuration."""

    schema_version: int
    robot: str
    gripper: str | None
    scene: str
    executor: str
    pick_place: PickPlaceConfig
    box_pack: BoxPackConfig
    sha256: str
    sources: tuple[str, ...]
    base_plate: bool = False

    @functools.cached_property
    def scene_path(self) -> Path:
        """Loadable MJCF path of the selected scene; composite scenes are exported on first use."""
        return resolve_arm_scene(self.robot, self.gripper, self.scene, self._task_params(), self.base_plate)

    def scene_spec(self) -> mujoco.MjSpec:
        """In-memory ``MjSpec`` of the selected scene."""
        return arm_scene_spec(self.robot, self.gripper, self.scene, self._task_params(), self.base_plate)

    def _task_params(self) -> PickPlaceConfig | BoxPackConfig | None:
        """This config's own task geometry, so a ``--config`` file also moves the scene props."""
        return getattr(self, self.scene) if self.scene in TASK_SCENES else None


def _canonical_json_sha256(data: Any) -> str:
    """Hex SHA-256 of ``data`` as sorted-key, compact, ASCII-escaped JSON."""
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def config_sha256(payload: Mapping[str, Any]) -> str:
    """SHA-256 of canonical JSON. Callers pass only the hashed fields.

    ``base_plate`` counts only when true, so a config without the plate keeps its hash.
    """
    hashed = {key: payload[key] for key in _HASH_FIELDS}
    if payload.get("base_plate"):
        hashed["base_plate"] = True
    return _canonical_json_sha256(hashed)


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return raw


def _read_defaults_and_presets() -> tuple[dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    raw = _read_yaml(DEFAULT_CONFIG_PATH)
    presets = raw.pop("presets", {})
    if not isinstance(presets, dict):
        raise ConfigError(f"presets in {DEFAULT_CONFIG_PATH} must be a mapping")
    return raw, presets


def _lookup_preset_entry(
    presets: Mapping[str, Any], task: str, robot: str
) -> Mapping[str, Any]:
    task_map = presets.get(task)
    if not isinstance(task_map, dict) or robot not in task_map:
        raise ConfigError(f"unknown task preset: {task}/{robot}")
    entry = task_map[robot]
    if not isinstance(entry, dict):
        raise ConfigError(f"preset {task}/{robot} must be a mapping")
    return entry


def get_task_preset(task: str, robot: str) -> dict[str, Any]:
    """Return a copy of the built-in preset overlay for ``(task, robot)``."""
    _, presets = _read_defaults_and_presets()
    return _preset_overlay(task, robot, _lookup_preset_entry(presets, task, robot))


def _preset_overlay(task: str, robot: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    """A preset selects its robot (the key) and its task scene; the YAML holds the rest.

    ``grippers`` holds per-gripper task overlays and is applied by ``_gripper_overlay``.
    """
    return {"robot": robot, "scene": task, **{key: value for key, value in entry.items() if key != "grippers"}}


def _gripper_overlay(task: str, robot: str, entry: Mapping[str, Any], gripper: str | None) -> dict[str, Any] | None:
    """Task geometry overlay of ``gripper`` in a preset entry (``grippers: {<gripper>: {...}}``), if any."""
    grippers = entry.get("grippers", {})
    if not isinstance(grippers, Mapping):
        raise ConfigError(f"preset {task}/{robot} grippers must be a mapping")
    overlay = grippers.get(gripper) if gripper is not None else None
    if overlay is not None and not isinstance(overlay, Mapping):
        raise ConfigError(f"preset {task}/{robot}/{gripper} must be a mapping")
    if overlay is not None and set(overlay) - {task}:
        raise ConfigError(f"preset {task}/{robot}/{gripper} may only set {task}")
    return dict(overlay) if overlay is not None else None


def task_gripper_mode_error(task: str, robot: str, gripper: str | None, mode: str) -> str | None:
    """Why ``mode`` is not available for ``robot`` + ``gripper`` in ``task``, or ``None``."""
    modes = TASK_GRIPPER_MODES.get((task, gripper)) if gripper is not None else None
    if modes is None:
        return f"{task} has no task scene for {robot} + {gripper}"
    if mode not in modes:
        return (f"{task} with {gripper} supports --mode {', '.join(modes)}"
                + (" (no grasp physics in simulation)" if "sim" not in modes else ""))
    return None


def list_task_presets() -> dict[str, tuple[str, ...]]:
    """Return ``{task: (robot, ...)}`` for all built-in presets in ``configs/default.yaml``."""
    _, presets = _read_defaults_and_presets()
    return {
        str(task): tuple(sorted(robots.keys()))
        for task, robots in presets.items()
        if isinstance(robots, dict)
    }


def _merge_strict(base: dict[str, Any], overlay: Mapping[str, Any], *, path: str = "") -> None:
    for key, value in overlay.items():
        dotted = f"{path}.{key}" if path else str(key)
        if key not in base:
            raise ConfigError(f"unknown config field: {dotted}")
        original = base[key]
        if isinstance(original, dict):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{dotted} must be a mapping")
            _merge_strict(original, value, path=dotted)
        else:
            base[key] = value


def _as_float(value: Any, field: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{field} must be a number, not a boolean")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{field} must be a number") from exc


def _vec2(value: Any, field: str) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ConfigError(f"{field} must be an array of length 2")
    xy = (_as_float(value[0], f"{field}[0]"), _as_float(value[1], f"{field}[1]"))
    if not all(math.isfinite(item) for item in xy):
        raise ConfigError(f"{field} must contain finite numbers")
    return xy


def _positive_vec2(value: Any, field: str) -> tuple[float, float]:
    xy = _vec2(value, field)
    if xy[0] <= 0.0 or xy[1] <= 0.0:
        raise ConfigError(f"{field} entries must be positive numbers")
    return xy


def _positive(value: Any, field: str, *, allow_zero: bool = False) -> float:
    number = _as_float(value, field)
    if not math.isfinite(number) or (number < 0.0 if allow_zero else number <= 0.0):
        raise ConfigError(f"{field} must be a {'non-negative' if allow_zero else 'positive'} number")
    return number


def _require_pick_place(data: Mapping[str, Any]) -> PickPlaceConfig:
    if not isinstance(data, Mapping):
        raise ConfigError("pick_place must be a mapping")
    return PickPlaceConfig(
        cube_xy=_vec2(data["cube_xy"], "pick_place.cube_xy"),
        target_xy=_vec2(data["target_xy"], "pick_place.target_xy"),
        cube_half_m=_positive(data["cube_half_m"], "pick_place.cube_half_m"),
        cube_mass_kg=_positive(data["cube_mass_kg"], "pick_place.cube_mass_kg"),
        grasp_gap_m=_positive(data["grasp_gap_m"], "pick_place.grasp_gap_m", allow_zero=True),
        approach_m=_positive(data["approach_m"], "pick_place.approach_m"),
        lift_z_m=_positive(data["lift_z_m"], "pick_place.lift_z_m"),
        flange_grasp_z_m=_positive(data["flange_grasp_z_m"], "pick_place.flange_grasp_z_m"),
        cart_v_m_s=_positive(data["cart_v_m_s"], "pick_place.cart_v_m_s"),
        cart_a_m_s2=_positive(data["cart_a_m_s2"], "pick_place.cart_a_m_s2"),
    )


def _vec2_list(value: Any, field: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list | tuple) or len(value) == 0:
        raise ConfigError(f"{field} must be a non-empty array")
    return tuple(_vec2(item, f"{field}[{i}]") for i, item in enumerate(value))


def _require_box_pack(data: Mapping[str, Any]) -> BoxPackConfig:
    if not isinstance(data, Mapping):
        raise ConfigError("box_pack must be a mapping")
    feed_xy = _vec2_list(data["feed_xy"], "box_pack.feed_xy")
    drop_xy = _vec2_list(data["drop_xy"], "box_pack.drop_xy")
    if len(feed_xy) != len(drop_xy):
        raise ConfigError("box_pack.feed_xy and box_pack.drop_xy must have the same length")
    box_floor_m = _positive(data["box_floor_m"], "box_pack.box_floor_m")
    box_wall_m = _positive(data["box_wall_m"], "box_pack.box_wall_m")
    box_rim_z_m = _positive(data["box_rim_z_m"], "box_pack.box_rim_z_m")
    if box_rim_z_m <= box_floor_m:
        raise ConfigError("box_pack.box_rim_z_m must be greater than box_pack.box_floor_m")
    return BoxPackConfig(
        feed_xy=feed_xy,
        drop_xy=drop_xy,
        cube_half_m=_positive(data["cube_half_m"], "box_pack.cube_half_m"),
        cube_mass_kg=_positive(data["cube_mass_kg"], "box_pack.cube_mass_kg"),
        grasp_gap_m=_positive(data["grasp_gap_m"], "box_pack.grasp_gap_m", allow_zero=True),
        box_center_xy=_vec2(data["box_center_xy"], "box_pack.box_center_xy"),
        box_inner_half_xy=_positive_vec2(data["box_inner_half_xy"], "box_pack.box_inner_half_xy"),
        box_floor_m=box_floor_m,
        box_wall_m=box_wall_m,
        box_rim_z_m=box_rim_z_m,
        release_above_rim_m=_positive(data["release_above_rim_m"], "box_pack.release_above_rim_m"),
        approach_m=_positive(data["approach_m"], "box_pack.approach_m"),
        lift_z_m=_positive(data["lift_z_m"], "box_pack.lift_z_m"),
        flange_grasp_z_m=_positive(data["flange_grasp_z_m"], "box_pack.flange_grasp_z_m"),
        cart_v_m_s=_positive(data["cart_v_m_s"], "box_pack.cart_v_m_s"),
        cart_a_m_s2=_positive(data["cart_a_m_s2"], "box_pack.cart_a_m_s2"),
        speed_scale=_positive(data["speed_scale"], "box_pack.speed_scale"),
        settle_timeout_s=_positive(data["settle_timeout_s"], "box_pack.settle_timeout_s"),
    )


def load_task_config(
    overlay: str | Path | Sequence[str | Path] | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    preset: tuple[str, str] | str | None = None,
) -> TaskConfig:
    """Load ``configs/default.yaml`` and apply an optional built-in preset and strict overlays."""
    base, presets = _read_defaults_and_presets()
    sources = [str(DEFAULT_CONFIG_PATH)]
    layers: list[tuple[str | None, Mapping[str, Any]]] = []
    preset_key: tuple[str, str, Mapping[str, Any]] | None = None
    if preset is not None:
        if isinstance(preset, str):
            task, sep, robot = preset.partition("/")
            if not sep:
                raise ConfigError(f"invalid preset {preset!r}; expected 'task/robot'")
        else:
            task, robot = preset
        entry = _lookup_preset_entry(presets, task, robot)
        preset_key = (task, robot, entry)
        layers.append((f"preset:{task}/{robot}", _preset_overlay(task, robot, entry)))
    later: list[tuple[str | None, Mapping[str, Any]]] = []
    if overlay is not None:
        overlay_paths = [Path(overlay)] if isinstance(overlay, str | Path) else [Path(p) for p in overlay]
        later.extend((str(path), _read_yaml(path)) for path in overlay_paths)
    if overrides:
        later.append((None, overrides))
    if preset_key is not None:
        # The effective gripper (after overlays and overrides) selects the preset's gripper overlay.
        probe = copy.deepcopy(base)
        for _, layer in layers + later:
            _merge_strict(probe, layer)
        task, robot, entry = preset_key
        probe_gripper = probe["gripper"]
        if probe_gripper is not None and (not isinstance(probe_gripper, str) or not probe_gripper):
            raise ConfigError("gripper must be a non-empty string or null")
        gripper_layer = _gripper_overlay(task, robot, entry, probe_gripper)
        if gripper_layer is not None:
            layers.append((f"preset:{task}/{robot}/{probe['gripper']}", gripper_layer))
    for source, layer in layers + later:
        _merge_strict(base, layer)
        if source is not None:
            sources.append(source)
    schema_version = base["schema_version"]
    robot = base["robot"]
    gripper = base["gripper"]
    scene = base["scene"]
    executor = base["executor"]
    base_plate = base["base_plate"]
    if type(schema_version) is not int or schema_version != 1:
        raise ConfigError("schema_version must be 1")
    if type(base_plate) is not bool:
        raise ConfigError("base_plate must be true or false")
    if not isinstance(robot, str) or not robot:
        raise ConfigError("robot must be a non-empty string")
    if gripper is not None and (not isinstance(gripper, str) or not gripper):
        raise ConfigError("gripper must be a non-empty string or null")
    if not isinstance(scene, str) or not scene:
        raise ConfigError("scene must be a non-empty string")
    if executor not in EXECUTORS:
        raise ConfigError(f"unknown executor {executor!r}")
    pick_place = _require_pick_place(base["pick_place"])
    box_pack = _require_box_pack(base["box_pack"])
    select_arm_scene(robot, gripper, scene)
    _require_plate_scene(scene, base_plate)
    payload = {
        "schema_version": schema_version,
        "robot": robot,
        "gripper": gripper,
        "scene": scene,
        "executor": executor,
        "pick_place": asdict(pick_place),
        "box_pack": asdict(box_pack),
        "base_plate": base_plate,
    }
    return TaskConfig(
        schema_version, robot, gripper, scene, executor, pick_place, box_pack,
        config_sha256(payload), tuple(sources), base_plate,
    )


@functools.lru_cache(maxsize=None)
def _preset_task(task: str, robot: str, gripper: str | None = None) -> PickPlaceConfig | BoxPackConfig:
    """Task geometry of the built-in preset (and its ``gripper`` overlay), the default task scene props."""
    base, presets = _read_defaults_and_presets()
    entry = presets[task][robot]
    _merge_strict(base, _preset_overlay(task, robot, entry))
    gripper_layer = _gripper_overlay(task, robot, entry, gripper)
    if gripper_layer is not None:
        _merge_strict(base, gripper_layer)
    return _require_pick_place(base[task]) if task == "pick_place" else _require_box_pack(base[task])


def _require_plate_scene(scene: str, base_plate: bool) -> None:
    if base_plate and scene not in TASK_SCENES:
        raise ConfigError(f"base_plate applies to the task scenes {TASK_SCENES}, not scene {scene!r}")


def resolve_arm_scene(robot: str, gripper: str | None, scene: str,
                      params: PickPlaceConfig | BoxPackConfig | None = None, base_plate: bool = False) -> Path:
    """Return a loadable MJCF path; composite and task scenes are exported to a cache.

    A task scene places its props from ``params`` (a config's task section), else from the preset.
    ``base_plate`` mounts the arm of a task scene on its base plate (``compose.task_scene_spec``).
    """
    _require_plate_scene(scene, base_plate)
    path, name = select_arm_scene(robot, gripper, scene)
    if path is not None:
        return path
    if scene in TASK_SCENES:
        preset = _preset_task(scene, robot, gripper)
        if params is None or params == preset:
            return task_scene_path(robot, scene, preset, gripper=gripper, base_plate=base_plate)
        tag = _canonical_json_sha256(asdict(params))[:12]
        return task_scene_path(robot, scene, params, gripper=gripper, tag=tag, base_plate=base_plate)
    if name is None:
        raise ConfigError(f"no scene named {scene!r} for robot={robot!r}, gripper={gripper!r}")
    return resolve_model_path(name, scene=True)


def arm_scene_spec(robot: str, gripper: str | None, scene: str,
                   params: PickPlaceConfig | BoxPackConfig | None = None, base_plate: bool = False) -> mujoco.MjSpec:
    """Return the selected scene as an in-memory ``MjSpec``; task props as in :func:`resolve_arm_scene`."""
    _require_plate_scene(scene, base_plate)
    path, name = select_arm_scene(robot, gripper, scene)
    if path is not None:
        return mujoco.MjSpec.from_file(str(path))
    if scene in TASK_SCENES:
        props = params if params is not None else _preset_task(scene, robot, gripper)
        return task_scene_spec(robot, scene, props, gripper=gripper, base_plate=base_plate)
    return compose_spec(name, scene=True)
