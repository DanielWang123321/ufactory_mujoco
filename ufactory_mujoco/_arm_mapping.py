"""Canonical physical arm-joint / actuator / DOF mapping helpers for MuJoCo models and specs.

Ensures actuator declaration reordering in custom MJCFs cannot misassign per-joint
servo lag presets, C31 large/small joint coefficients, ``kt_output`` gains, or velocity IK.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from .grippers import GRIPPER_ACTUATOR_NAMES
from .robots import ARMS

_STANDARD_JOINT_RE = re.compile(r"^joint([1-9][0-9]*)$")
_RAIL_ACTUATOR_NAMES: frozenset[str] = frozenset({"al0700_position"})
_RAIL_JOINT_NAMES: frozenset[str] = frozenset({"al0700_slide"})
_KNOWN_GRIPPER_JOINT_NAMES: frozenset[str] = frozenset(
    {
        "finger_joint1",
        "finger_joint2",
        "left_driver_joint",
        "left_finger_joint",
        "left_inner_knuckle_joint",
        "right_driver_joint",
        "right_finger_joint",
        "right_inner_knuckle_joint",
        "bio_gripper_g2_left_finger_joint",
        "bio_gripper_g2_right_finger_joint",
        "robotiq_2f_85_drive_joint",
        "robotiq_2f_85_left_finger_joint",
        "robotiq_2f_85_left_inner_knuckle_joint",
        "robotiq_2f_85_right_outer_knuckle_joint",
        "robotiq_2f_85_right_finger_joint",
        "robotiq_2f_85_right_inner_knuckle_joint",
        "robotiq_2f_140_drive_joint",
        "robotiq_2f_140_left_finger_joint",
        "robotiq_2f_140_left_inner_knuckle_joint",
        "robotiq_2f_140_right_outer_knuckle_joint",
        "robotiq_2f_140_right_finger_joint",
        "robotiq_2f_140_right_inner_knuckle_joint",
    }
)
_NON_ARM_ACTUATOR_NAMES: frozenset[str] = frozenset(GRIPPER_ACTUATOR_NAMES) | _RAIL_ACTUATOR_NAMES
_NON_ARM_JOINT_NAMES: frozenset[str] = _RAIL_JOINT_NAMES | _KNOWN_GRIPPER_JOINT_NAMES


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
    exclude_actuators: Collection[int] = (),
    strict_arm_only: bool = False,
) -> tuple[ArmJointMapping, int | None, np.ndarray | None]:
    """Identify the optional gripper actuator and physical-axis-ordered arm joint mapping."""
    gripper_actuator_id: int | None = None
    gripper_ctrl_range: np.ndarray | None = None
    excluded = frozenset(int(aid) for aid in exclude_actuators)

    by_joint_id: dict[int, int] = {}
    entries: list[tuple[int, int, str, int, int]] = []

    for aid in range(int(model.nu)):
        if aid in excluded:
            continue
        act_name = model.actuator(aid).name or ""
        if act_name in GRIPPER_ACTUATOR_NAMES:
            if gripper_actuator_id is None:
                gripper_actuator_id = aid
                gripper_ctrl_range = model.actuator(aid).ctrlrange.copy()
                continue
            if strict_arm_only:
                raise ValueError("Multiple gripper actuators are not supported")
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            if strict_arm_only:
                raise ValueError(f"Unsupported non-joint actuator: {act_name!r}")
            continue
        jid = int(model.actuator_trnid[aid, 0])
        if int(model.jnt_type[jid]) not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            if strict_arm_only:
                jname_bad = model.joint(jid).name or ""
                raise ValueError(f"Unexpected arm joint actuator target: {jname_bad!r}")
            continue
        raw_jname = model.joint(jid).name or ""
        if strict_arm_only and _parse_standard_joint_index(raw_jname) is None:
            raise ValueError(f"Unexpected arm joint actuator target: {raw_jname!r}")
        jname = raw_jname or f"joint_{jid}"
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


def resolve_joint_actuators(
    model: mujoco.MjModel,
    actuator_ids: Sequence[int],
    *,
    reject_duplicates: bool = False,
    require_1dof: bool = False,
) -> ArmJointMapping:
    """Resolve explicit joint-actuator IDs into ordered actuator/joint/qpos/DOF index arrays."""
    act_ids: list[int] = []
    jnt_ids: list[int] = []
    qpos_ids: list[int] = []
    dof_ids: list[int] = []
    joint_names: list[str] = []
    seen_aids: set[int] = set()
    seen_jids: set[int] = set()

    for raw_aid in actuator_ids:
        aid = int(raw_aid)
        if not (0 <= aid < int(model.nu)):
            raise IndexError(f"Actuator id {aid} out of range [0, {model.nu})")
        if reject_duplicates:
            if aid in seen_aids:
                raise ValueError(f"Duplicate actuator id {aid}")
            seen_aids.add(aid)
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            continue
        jid = int(model.actuator_trnid[aid, 0])
        jname = model.joint(jid).name or f"joint_{jid}"
        if require_1dof:
            jtype = int(model.jnt_type[jid])
            if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"Actuator {aid} targets non-1-DOF joint {jname!r} (type={jtype})")
        if reject_duplicates:
            if jid in seen_jids:
                raise ValueError(f"Multiple actuators target joint {jname!r} (joint id {jid})")
            seen_jids.add(jid)
        act_ids.append(aid)
        jnt_ids.append(jid)
        qpos_ids.append(int(model.jnt_qposadr[jid]))
        dof_ids.append(int(model.jnt_dofadr[jid]))
        joint_names.append(jname)

    return ArmJointMapping(
        act_ids=np.asarray(act_ids, dtype=np.intp),
        jnt_ids=np.asarray(jnt_ids, dtype=np.intp),
        qpos_ids=np.asarray(qpos_ids, dtype=np.intp),
        dof_ids=np.asarray(dof_ids, dtype=np.intp),
        joint_names=tuple(joint_names),
        canonical_indices=None,
    )


def joint_limits_for_ids(
    model: mujoco.MjModel,
    jnt_ids: Sequence[int] | npt.NDArray[np.intp],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return ``(q_lo, q_hi)`` arrays for ``jnt_ids`` with ``±inf`` for unlimited joints."""
    ids = np.asarray(jnt_ids, dtype=np.intp)
    q_lo = np.full(ids.size, -np.inf, dtype=np.float64)
    q_hi = np.full(ids.size, np.inf, dtype=np.float64)
    for idx, jid in enumerate(ids):
        if int(model.jnt_limited[jid]):
            q_lo[idx] = float(model.jnt_range[jid, 0])
            q_hi[idx] = float(model.jnt_range[jid, 1])
    return q_lo, q_hi


def detect_arm_joint_indices(
    model: mujoco.MjModel,
    *,
    robot_key: str | None = None,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Identify qpos and DOF indices of arm joints, excluding rails, grippers, and free objects."""
    single_dof = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    canon = _canonical_arm_dof(robot_key)
    if canon is not None:
        _, expected_dof = canon
        named_jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
            for i in range(expected_dof)
        ]
        if all(jid >= 0 and int(model.jnt_type[jid]) in single_dof for jid in named_jids):
            return (
                np.asarray([int(model.jnt_qposadr[j]) for j in named_jids], dtype=np.intp),
                np.asarray([int(model.jnt_dofadr[j]) for j in named_jids], dtype=np.intp),
            )

    excluded_jids: set[int] = set()
    for aid in range(int(model.nu)):
        if model.actuator(aid).name in _NON_ARM_ACTUATOR_NAMES:
            if int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                excluded_jids.add(int(model.actuator_trnid[aid, 0]))
    for jid in range(int(model.njnt)):
        if (model.joint(jid).name or "") in _NON_ARM_JOINT_NAMES:
            excluded_jids.add(jid)

    act_jids: list[int] = []
    seen_jids: set[int] = set()
    for aid in range(int(model.nu)):
        if model.actuator(aid).name in _NON_ARM_ACTUATOR_NAMES:
            continue
        if int(model.actuator_trntype[aid]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[aid, 0])
            if jid not in seen_jids and jid not in excluded_jids and int(model.jnt_type[jid]) in single_dof:
                seen_jids.add(jid)
                act_jids.append(jid)

    named_jids = []
    idx = 1
    while True:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{idx}")
        if jid < 0 or jid in excluded_jids or int(model.jnt_type[jid]) not in single_dof:
            break
        named_jids.append(jid)
        idx += 1

    if act_jids:
        if named_jids and set(named_jids) == set(act_jids):
            return (
                np.asarray([int(model.jnt_qposadr[j]) for j in named_jids], dtype=np.intp),
                np.asarray([int(model.jnt_dofadr[j]) for j in named_jids], dtype=np.intp),
            )
        act_jids.sort(key=lambda j: int(model.jnt_qposadr[j]))
        return (
            np.asarray([int(model.jnt_qposadr[j]) for j in act_jids], dtype=np.intp),
            np.asarray([int(model.jnt_dofadr[j]) for j in act_jids], dtype=np.intp),
        )

    non_gripper_jids = [
        jid
        for jid in range(int(model.njnt))
        if jid not in excluded_jids and int(model.jnt_type[jid]) in single_dof
    ]
    if named_jids and set(named_jids) == set(non_gripper_jids):
        return (
            np.asarray([int(model.jnt_qposadr[j]) for j in named_jids], dtype=np.intp),
            np.asarray([int(model.jnt_dofadr[j]) for j in named_jids], dtype=np.intp),
        )
    if non_gripper_jids:
        return (
            np.asarray([int(model.jnt_qposadr[j]) for j in non_gripper_jids], dtype=np.intp),
            np.asarray([int(model.jnt_dofadr[j]) for j in non_gripper_jids], dtype=np.intp),
        )

    return np.arange(int(model.nq), dtype=np.intp), np.arange(int(model.nv), dtype=np.intp)


__all__ = [
    "ArmJointMapping",
    "detect_arm_joint_indices",
    "joint_limits_for_ids",
    "resolve_actuator_physical_order",
    "resolve_joint_actuators",
    "resolve_model_arm_mapping",
    "resolve_spec_arm_actuator_names",
]
