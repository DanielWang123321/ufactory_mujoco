"""Canonical physical arm-joint / actuator / DOF mapping helpers for MuJoCo models and specs.

Ensures actuator declaration reordering in custom MJCFs cannot misassign per-joint
servo lag presets, C31 large/small joint coefficients, ``kt_output`` gains, or velocity IK.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from .grippers import GRIPPER_ACTUATOR_NAMES
from .robots import ARMS

_STANDARD_JOINT_RE = re.compile(r"^joint([1-9][0-9]*)$")


@dataclass(frozen=True)
class ArmJointMapping:
    """Physical-axis-ordered arm actuator, joint, qpos, and DOF index arrays."""

    act_ids: npt.NDArray[np.intp]
    jnt_ids: npt.NDArray[np.intp]
    qpos_ids: npt.NDArray[np.intp]
    dof_ids: npt.NDArray[np.intp]
    joint_names: tuple[str, ...]
    canonical_indices: tuple[int, ...] | None


def _canonical_arm_dof(robot_key: str | None) -> tuple[str, int] | None:
    if robot_key is None:
        return None
    cleaned = str(robot_key).strip().lower()
    if cleaned in ARMS:
        return cleaned, ARMS[cleaned].dof
    return None


def _parse_standard_joint_index(joint_name: str) -> int | None:
    match = _STANDARD_JOINT_RE.fullmatch(joint_name)
    if match is None:
        return None
    return int(match.group(1)) - 1


def resolve_spec_arm_actuator_names(spec: Any, *, robot_key: str | None = None) -> list[str]:
    """Return non-gripper joint-actuator names ordered by physical arm axis on an ``MjSpec``."""
    joint_order = {
        str(j.name): idx
        for idx, j in enumerate(spec.joints)
        if int(j.type) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    }
    by_joint: dict[str, str] = {}
    entries: list[tuple[str, str]] = []
    for act in spec.actuators:
        name = str(act.name)
        if name in GRIPPER_ACTUATOR_NAMES:
            continue
        if int(act.trntype) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        target_joint = str(getattr(act, "target", "") or "")
        if not target_joint or target_joint not in joint_order:
            continue
        if target_joint in by_joint:
            raise ValueError(
                f"ambiguous arm actuator mapping in MjSpec: joint {target_joint!r} is driven by "
                f"both {by_joint[target_joint]!r} and {name!r}"
            )
        by_joint[target_joint] = name
        entries.append((target_joint, name))

    if not entries:
        return []

    canon = _canonical_arm_dof(robot_key)
    if canon is not None:
        arm_key, expected_dof = canon
        expected_joints = [f"joint{i}" for i in range(1, expected_dof + 1)]
        missing = [j for j in expected_joints if j not in by_joint]
        extra = [j for j in by_joint if j not in expected_joints]
        if missing or extra:
            raise ValueError(
                f"arm model {arm_key!r} cannot be uniquely mapped to joint1..joint{expected_dof}: "
                f"missing={missing}, extra={extra}"
            )
        return [by_joint[j] for j in expected_joints]

    parsed = [_parse_standard_joint_index(j) for j, _ in entries]
    if all(idx is not None for idx in parsed):
        indices = [int(idx) for idx in parsed if idx is not None]
        if sorted(indices) == list(range(len(entries))):
            ordered = sorted(zip(indices, entries, strict=True), key=lambda pair: pair[0])
            return [act_name for _, (_, act_name) in ordered]

    entries.sort(key=lambda pair: joint_order[pair[0]])
    return [act_name for _, act_name in entries]


def resolve_model_arm_mapping(
    model: mujoco.MjModel,
    *,
    robot_key: str | None = None,
) -> tuple[ArmJointMapping, int | None, np.ndarray | None]:
    """Identify the optional gripper actuator and physical-axis-ordered arm joint mapping."""
    gripper_actuator_id: int | None = None
    gripper_ctrl_range: np.ndarray | None = None

    by_joint_id: dict[int, int] = {}
    entries: list[tuple[int, int, str, int, int]] = []

    for aid in range(int(model.nu)):
        act_name = model.actuator(aid).name
        if act_name in GRIPPER_ACTUATOR_NAMES and gripper_actuator_id is None:
            gripper_actuator_id = aid
            gripper_ctrl_range = model.actuator(aid).ctrlrange.copy()
            continue
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if int(model.jnt_type[jid]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            continue
        jname = model.joint(jid).name or f"joint_{jid}"
        if jid in by_joint_id:
            prev_aid = by_joint_id[jid]
            raise ValueError(
                f"ambiguous arm actuator mapping: joint {jname!r} (id={jid}) is driven by "
                f"both actuator {prev_aid} ({model.actuator(prev_aid).name!r}) and "
                f"actuator {aid} ({act_name!r})"
            )
        by_joint_id[jid] = aid
        entries.append((aid, jid, jname, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])))

    if not entries:
        empty = np.empty(0, dtype=np.intp)
        return ArmJointMapping(empty, empty, empty, empty, (), None), gripper_actuator_id, gripper_ctrl_range

    canon = _canonical_arm_dof(robot_key)
    canonical_indices: tuple[int, ...] | None = None
    if canon is not None:
        arm_key, expected_dof = canon
        by_name = {jname: item for item in entries for jname in (item[2],)}
        expected_joints = [f"joint{i}" for i in range(1, expected_dof + 1)]
        missing = [j for j in expected_joints if j not in by_name]
        extra = [j for j in by_name if j not in expected_joints]
        if missing or extra:
            raise ValueError(
                f"arm model {arm_key!r} cannot be uniquely mapped to joint1..joint{expected_dof}: "
                f"missing={missing}, extra={extra}"
            )
        ordered_entries = [by_name[j] for j in expected_joints]
        canonical_indices = tuple(range(expected_dof))
    else:
        parsed = [_parse_standard_joint_index(item[2]) for item in entries]
        if all(idx is not None for idx in parsed):
            indices = [int(idx) for idx in parsed if idx is not None]
            if sorted(indices) == list(range(len(entries))):
                ordered_entries = [
                    item for _, item in sorted(zip(indices, entries, strict=True), key=lambda pair: pair[0])
                ]
                canonical_indices = tuple(range(len(entries)))
            else:
                ordered_entries = sorted(entries, key=lambda item: item[3])
        else:
            ordered_entries = sorted(entries, key=lambda item: item[3])

    mapping = ArmJointMapping(
        act_ids=np.asarray([item[0] for item in ordered_entries], dtype=np.intp),
        jnt_ids=np.asarray([item[1] for item in ordered_entries], dtype=np.intp),
        qpos_ids=np.asarray([item[3] for item in ordered_entries], dtype=np.intp),
        dof_ids=np.asarray([item[4] for item in ordered_entries], dtype=np.intp),
        joint_names=tuple(item[2] for item in ordered_entries),
        canonical_indices=canonical_indices,
    )
    return mapping, gripper_actuator_id, gripper_ctrl_range


def resolve_actuator_physical_order(
    model: mujoco.MjModel,
    actuator_ids: Sequence[int],
    *,
    robot_key: str | None = None,
) -> tuple[int, ...] | None:
    """Map each joint actuator column in ``actuator_ids`` to its physical axis index ``0..dof-1``.

    Returns ``None`` when ``robot_key`` is not a known canonical arm and joints are not uniquely
    named ``joint1..jointN``; raises ``ValueError`` when a canonical arm or duplicate joints
    cannot be uniquely mapped.
    """
    seen_joints: dict[int, int] = {}
    jnames: list[str] = []
    for raw_aid in actuator_ids:
        aid = int(raw_aid)
        if not (0 <= aid < int(model.nu)):
            raise IndexError(f"Actuator id {aid} out of range [0, {model.nu})")
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        jname = model.joint(jid).name or f"joint_{jid}"
        if jid in seen_joints:
            raise ValueError(
                f"ambiguous actuator_ids: joint {jname!r} (id={jid}) is mapped by both "
                f"actuator {seen_joints[jid]} and actuator {aid}"
            )
        seen_joints[jid] = aid
        jnames.append(jname)

    if not jnames:
        return None

    canon = _canonical_arm_dof(robot_key)
    parsed = [_parse_standard_joint_index(name) for name in jnames]
    if canon is not None:
        arm_key, expected_dof = canon
        if len(jnames) != expected_dof:
            raise ValueError(
                f"canonical arm {arm_key!r} expects {expected_dof} joint actuators, got {len(jnames)} ({jnames})"
            )
        if any(idx is None for idx in parsed):
            raise ValueError(
                f"canonical arm {arm_key!r} requires joints named joint1..joint{expected_dof}, got {jnames}"
            )
        indices = tuple(int(idx) for idx in parsed if idx is not None)
        if sorted(indices) != list(range(expected_dof)):
            raise ValueError(
                f"canonical arm {arm_key!r} joints must form a unique permutation of joint1..joint{expected_dof}, "
                f"got {jnames}"
            )
        return indices

    if all(idx is not None for idx in parsed):
        indices = tuple(int(idx) for idx in parsed if idx is not None)
        if sorted(indices) == list(range(len(jnames))):
            return indices
    return None


__all__ = [
    "ArmJointMapping",
    "resolve_actuator_physical_order",
    "resolve_model_arm_mapping",
    "resolve_spec_arm_actuator_names",
]
