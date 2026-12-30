"""Collision queries, RRT-Connect planning, shortcutting, and clearance optimization."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ._arm_mapping import joint_limits_for_ids, resolve_model_arm_mapping
from .compose import initial_keyframe, load_spec
from .grippers import GRIPPER_SPECS, identify_gripper
from .robots import TOOLS

# Candidate padding (m) added to the pairwise collision window so MuJoCo's broadphase/narrowphase
# never drops a pair right at the safety/query boundary before exact mj_geomDistance verification.
_CANDIDATE_PAD_M = 1e-4
# Default pairwise candidate window surplus (m) for conservative bisection in _edge_free.
_EDGE_CERT_SURPLUS_M = 0.025
# Minimum Cartesian motion upper bound (m) for recursive edge subdivision; unresolved segments
# below this threshold fail closed to avoid false negatives on near-grazing edges.
_MIN_EDGE_MOTION_M = 5e-5
_MAX_EDGE_DEPTH = 16


@dataclass(frozen=True)
class _AttachedBody:
    body_id: int
    qpos_adr: int
    parent_id: int
    rel_pos: np.ndarray
    rel_quat: np.ndarray
    saved_qpos: np.ndarray
    was_ignored_body: bool
    ignore_body_ids: frozenset[int]
    ignore_geom_ids: frozenset[int]


def _arm_joint_ids(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(jnt_ids, qpos_ids, dof_ids)`` sorted by arm qpos index."""
    mapping, _, _ = resolve_model_arm_mapping(model)
    if mapping.jnt_ids.size == 0:
        raise ValueError("model has no arm actuators driving joints")
    order = np.argsort(mapping.qpos_ids)
    jnt_ids = mapping.jnt_ids[order]
    qpos_ids = mapping.qpos_ids[order]
    if not np.array_equal(qpos_ids, np.arange(qpos_ids.size, dtype=np.intp)):
        raise ValueError("arm joint qpos entries are not the leading qpos block")
    dof_ids = np.asarray([int(model.jnt_dofadr[int(j)]) for j in jnt_ids], dtype=np.intp)
    return jnt_ids, qpos_ids, dof_ids


def arm_joint_limits(model: mujoco.MjModel) -> tuple[int, np.ndarray, np.ndarray]:
    """(n_arm_qpos, q_lo, q_hi) for the arm joints, mirroring SimRobot boundaries."""
    jnt_ids, qpos_ids, _ = _arm_joint_ids(model)
    lo, hi = joint_limits_for_ids(model, jnt_ids)
    return int(qpos_ids.size), lo, hi


def _spec_gripper_subtree_names(spec: mujoco.MjSpec) -> list[str]:
    """Body names in the mounted gripper subtree on an uncompiled ``MjSpec``."""
    bodies = list(spec.bodies)
    names = {b.name for b in bodies if b.name}
    gripper_name: str | None = None
    for gspec in GRIPPER_SPECS.values():
        if gspec.kind == "jaw" and gspec.left_body in names and gspec.right_body in names:
            gripper_name = gspec.name
            break
        if gspec.kind == "vacuum" and gspec.cup_body in names:
            gripper_name = gspec.name
            break
    if gripper_name is None or gripper_name not in TOOLS:
        return []
    root_name = TOOLS[gripper_name].root
    if root_name not in names:
        return []
    parent_map: dict[str, str] = {}
    for body in bodies:
        if body.name:
            parent = body.parent
            parent_map[body.name] = parent.name if parent is not None and parent.name else ""
    subtree: list[str] = []
    for name in sorted(names):
        cur = name
        while cur:
            if cur == root_name:
                subtree.append(name)
                break
            cur = parent_map.get(cur, "")
    return subtree


def _compile_collision_model(
    scene: str | Path | mujoco.MjSpec | mujoco.MjModel,
    *,
    ignore_pairs: Sequence[tuple[str, str]] = (),
    ignore_intra_gripper: bool = True,
) -> tuple[mujoco.MjModel, bool]:
    """Compile a private collision-only ``MjModel``; returns ``(model, native_excludes_applied)``."""
    if isinstance(scene, mujoco.MjModel):
        return copy.deepcopy(scene), False
    if isinstance(scene, str) and scene.lstrip().startswith("<"):
        spec = mujoco.MjSpec.from_string(scene)
    elif isinstance(scene, (mujoco.MjSpec, str, Path)):
        spec = load_spec(scene, scene=True)
    else:
        raise TypeError("scene must be a model name, MJCF path or text, MjSpec or MjModel")
    spec.discard_visual()

    body_names = {b.name for b in spec.bodies if b.name}
    existing = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}

    def _add_exclude(b1: str, b2: str) -> None:
        key = frozenset((b1, b2))
        if b1 != b2 and key not in existing:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
            existing.add(key)

    if ignore_intra_gripper:
        gripper_names = _spec_gripper_subtree_names(spec)
        for idx, b1 in enumerate(gripper_names):
            for b2 in gripper_names[idx + 1:]:
                _add_exclude(b1, b2)

    for pair in ignore_pairs:
        b1, b2 = pair
        if b1 not in body_names or b2 not in body_names:
            raise ValueError(f"unknown body in ignore_pairs: {pair}")
        _add_exclude(b1, b2)

    return spec.compile(), True


def _gripper_subtree_bodies(model: mujoco.MjModel) -> frozenset[int]:
    """Body IDs belonging to the mounted gripper tool subtree, if identifiable."""
    spec = identify_gripper(model)
    if spec is None or spec.name not in TOOLS:
        return frozenset()
    root_name = TOOLS[spec.name].root
    root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_name)
    if root_id <= 0:
        return frozenset()
    subtree = {root_id}
    for body_id in range(1, model.nbody):
        cur = body_id
        while cur > 0:
            if cur == root_id:
                subtree.add(body_id)
                break
            cur = int(model.body_parentid[cur])
    return frozenset(subtree)


def _try_mask_intra_gripper(model: mujoco.MjModel, gripper_bodies: frozenset[int]) -> bool:
    """Isolate intra-gripper pairs on a precompiled ``MjModel`` via an unused contype bit when safe."""
    if len(gripper_bodies) < 2:
        return True
    ct = model.geom_contype
    ca = model.geom_conaffinity
    active = (ct != 0) | (ca != 0)
    in_grip = np.asarray([int(model.geom_bodyid[g]) in gripper_bodies for g in range(model.ngeom)], dtype=bool)
    g_idx = np.flatnonzero(active & in_grip)
    if g_idx.size < 2:
        return True
    o_idx = np.flatnonzero(active & ~in_grip)
    used_bits = int(np.bitwise_or.reduce(ct[active] | ca[active]))
    free_bit = 0
    for bit in range(30, -1, -1):
        cand = 1 << bit
        if (used_bits & cand) == 0:
            free_bit = cand
            break
    if free_bit == 0:
        return False
    # Replacing gripper contype with free_bit keeps every gripper-vs-other interaction iff
    # every interacting non-gripper geom collides via (ct[o] & ca[g]) != 0.
    for g in g_idx:
        ca_g = int(ca[g])
        ct_g = int(ct[g])
        if (free_bit & ca_g) != 0:
            return False
        for o in o_idx:
            before = bool((int(ct[g]) & int(ca[o])) or (int(ct[o]) & ca_g))
            after = bool((free_bit & int(ca[o])) or (int(ct[o]) & ca_g))
            if before != after:
                return False
        if ct_g == 0 and ca_g == 0:
            continue
    model.geom_contype[g_idx] = free_bit
    return True


def _compute_joint_radii(
    model: mujoco.MjModel,
    arm_jnt_ids: np.ndarray,
    attached: Sequence[_AttachedBody] = (),
) -> np.ndarray:
    """Conservative upper bound (m/rad or m/m) on point displacement per arm joint unit motion."""
    n_arm = int(arm_jnt_ids.size)
    radii = np.zeros(n_arm, dtype=np.float64)
    body_to_arm: dict[int, list[int]] = {}
    arm_bodies: list[int] = []
    for idx, jid_np in enumerate(arm_jnt_ids):
        jid = int(jid_np)
        bid = int(model.jnt_bodyid[jid])
        body_to_arm.setdefault(bid, []).append(idx)
        arm_bodies.append(bid)

    # Local collision extent of each body in its own frame.
    body_extent = np.zeros(model.nbody, dtype=np.float64)
    for g in range(model.ngeom):
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        rbound = float(model.geom_rbound[g])
        if not np.isfinite(rbound) or rbound < 0.0:
            continue
        b = int(model.geom_bodyid[g])
        ext = float(np.linalg.norm(model.geom_pos[g])) + rbound
        if ext > body_extent[b]:
            body_extent[b] = ext

    # Fold any rigidly attached free-joint bodies into their parent body's extent.
    for item in attached:
        ext = float(np.linalg.norm(item.rel_pos)) + float(body_extent[item.body_id])
        if ext > body_extent[item.parent_id]:
            body_extent[item.parent_id] = ext

    # Non-arm slide travel upper bound per body so external finger/slide motion stays conservative.
    non_arm_slide = np.zeros(model.nbody, dtype=np.float64)
    arm_jnt_set = {int(j) for j in arm_jnt_ids}
    for j in range(model.njnt):
        if j in arm_jnt_set or int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        if bool(model.jnt_limited[j]):
            travel = float(max(abs(model.jnt_range[j, 0]), abs(model.jnt_range[j, 1])))
            b = int(model.jnt_bodyid[j])
            non_arm_slide[b] += travel

    for b in range(1, model.nbody):
        if body_extent[b] <= 0.0:
            continue
        dist = float(body_extent[b])
        cur = b
        while cur > 0:
            dist += float(non_arm_slide[cur])
            for arm_idx in body_to_arm.get(cur, ()):
                jid = int(arm_jnt_ids[arm_idx])
                jtype = int(model.jnt_type[jid])
                if jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
                    radii[arm_idx] = max(radii[arm_idx], 1.0)
                else:
                    anchor = float(np.linalg.norm(model.jnt_pos[jid]))
                    radii[arm_idx] = max(radii[arm_idx], dist + anchor)
            dist += float(np.linalg.norm(model.body_pos[cur]))
            cur = int(model.body_parentid[cur])

    # Single-chain arms have relative motion bounded by sum_j R_j |dq_j|; branched arms (e.g.
    # dual-arm trees) can move two subtrees oppositely, requiring a factor of 2.
    def _is_ancestor(anc: int, desc: int) -> bool:
        cur = desc
        while cur > 0:
            if cur == anc:
                return True
            cur = int(model.body_parentid[cur])
        return False

    single_chain = True
    for i in range(len(arm_bodies)):
        for k in range(i + 1, len(arm_bodies)):
            ba, bb = arm_bodies[i], arm_bodies[k]
            if ba != bb and not _is_ancestor(ba, bb) and not _is_ancestor(bb, ba):
                single_chain = False
                break
        if not single_chain:
            break

    if not single_chain:
        radii *= 2.0
    return radii


class CollisionChecker:
    """Arm-joint collision queries against a private copy of a scene model."""

    def __init__(self, scene: str | Path | mujoco.MjSpec | mujoco.MjModel, *, safety_margin: float = 0.0,
                 query_margin: float = 0.05, ignore_pairs=(), ignore_bodies=(),
                 ignore_intra_gripper: bool = True):
        if not np.isfinite(safety_margin) or safety_margin < 0:
            raise ValueError("safety_margin must be finite and non-negative")
        if not np.isfinite(query_margin) or query_margin < safety_margin or query_margin <= 0:
            raise ValueError("query_margin must be finite, positive and >= safety_margin")

        pair_list = [(str(b1), str(b2)) for b1, b2 in ignore_pairs]
        self.model, native_excludes = _compile_collision_model(
            scene,
            ignore_pairs=pair_list,
            ignore_intra_gripper=ignore_intra_gripper,
        )
        # Disable multiccd on the private planning model so multi-point face/edge clipping never
        # overwrites minimum penetration depth, and clear override so explicit margins govern.
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.model.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)

        self._orig_contype = self.model.geom_contype.copy()
        self._orig_conaffinity = self.model.geom_conaffinity.copy()
        self._const_data = mujoco.MjData(self.model)
        self.data = mujoco.MjData(self.model)
        key_id = initial_keyframe(self.model)
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
            mujoco.mj_forward(self.model, self.data)

        self.safety_margin = float(safety_margin)
        self.query_margin = float(query_margin)
        self._arm_jnt_ids, _, self._arm_dof_ids = _arm_joint_ids(self.model)
        self.n_arm_qpos, self.q_lo, self.q_hi = arm_joint_limits(self.model)

        self._ignore: set[frozenset[int]] = set()
        self._ignore_bodies: set[int] = set()
        self._intra_gripper_bodies: frozenset[int] = (
            _gripper_subtree_bodies(self.model) if ignore_intra_gripper else frozenset()
        )
        self._native_intra_gripper = native_excludes and ignore_intra_gripper
        if not native_excludes and ignore_intra_gripper and self._intra_gripper_bodies:
            self._native_intra_gripper = _try_mask_intra_gripper(
                self.model, self._intra_gripper_bodies
            )
            if self._native_intra_gripper:
                self._orig_contype = self.model.geom_contype.copy()
                self._orig_conaffinity = self.model.geom_conaffinity.copy()

        self._attached: list[_AttachedBody] = []
        self._attached_ignore_pairs: set[frozenset[int]] = set()
        self._attached_ignore_geoms: dict[int, frozenset[int]] = {}
        self._active_window: float = -1.0
        self._joint_radii: np.ndarray = np.zeros(self.n_arm_qpos, dtype=np.float64)
        self._body_pos_snapshot: np.ndarray = self.model.body_pos.copy()

        if not native_excludes and pair_list:
            self.add_ignore_pairs(pair_list)
        if ignore_bodies:
            self.add_ignore_bodies(ignore_bodies)

        # Install the initial query window and refresh derived body_margin / masks via mj_setConst.
        self._set_window(self.query_margin, force=True)
        self._refresh_joint_radii()

    def _refresh_const(self) -> None:
        mujoco.mj_setConst(self.model, self._const_data)

    def _refresh_joint_radii(self) -> None:
        self._body_pos_snapshot = self.model.body_pos.copy()
        self._joint_radii = _compute_joint_radii(self.model, self._arm_jnt_ids, self._attached)

    def _ensure_joint_radii(self) -> np.ndarray:
        if not np.array_equal(self.model.body_pos, self._body_pos_snapshot):
            self._refresh_joint_radii()
        return self._joint_radii

    def max_displacement(self, qa: np.ndarray, qb: np.ndarray) -> float:
        """Conservative upper bound (m) on relative Cartesian motion between ``qa`` and ``qb``."""
        radii = self._ensure_joint_radii()
        dq = np.abs(np.asarray(qb, dtype=np.float64) - np.asarray(qa, dtype=np.float64))
        return float(radii @ dq)

    def _set_window(self, window: float, *, force: bool = False) -> None:
        """Set the pairwise candidate detection window (m), splitting margin evenly across pairs."""
        target = float(window)
        if not force and target == self._active_window:
            return
        pair_window = target + _CANDIDATE_PAD_M
        half = 0.5 * pair_window
        active = (self.model.geom_contype != 0) | (self.model.geom_conaffinity != 0)
        self.model.geom_margin[:] = 0.0
        self.model.geom_gap[:] = 0.0
        self.model.geom_margin[active] = half
        if self.model.npair > 0:
            self.model.pair_margin[:] = pair_window
            self.model.pair_gap[:] = 0.0
        self._refresh_const()
        self._active_window = target

    def add_ignore_pairs(self, pairs) -> None:
        """Ignore contacts between each ``(body1, body2)`` pair."""
        for pair in pairs:
            b1, b2 = pair
            id1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b1)
            id2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b2)
            if id1 < 0 or id2 < 0:
                raise ValueError(f"unknown body in ignore_pairs: {pair}")
            self._ignore.add(frozenset((id1, id2)))

    def add_ignore_bodies(self, bodies) -> None:
        """Ignore all contacts involving any body name present in ``bodies`` (natively masked)."""
        changed = False
        for name in bodies:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id >= 0 and body_id not in self._ignore_bodies:
                self._ignore_bodies.add(body_id)
                mask = self.model.geom_bodyid == body_id
                if np.any(mask):
                    self.model.geom_contype[mask] = 0
                    self.model.geom_conaffinity[mask] = 0
                    self.model.geom_margin[mask] = 0.0
                    changed = True
        if changed:
            self._refresh_const()
            self._refresh_joint_radii()

    def body_relative_pose(
        self, q: np.ndarray, body_name: str, parent_body: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(rel_pos, rel_quat)`` of ``body_name`` in ``parent_body``'s frame at arm pose ``q``."""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        parent_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, parent_body)
        if body_id < 0:
            raise ValueError(f"unknown body {body_name!r}")
        if parent_id < 0:
            raise ValueError(f"unknown parent body {parent_body!r}")
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        if q_arr.shape != (self.n_arm_qpos,) or not np.all(np.isfinite(q_arr)):
            raise ValueError(f"q must be finite with shape ({self.n_arm_qpos},)")
        saved = self.data.qpos.copy()
        try:
            self.data.qpos[:self.n_arm_qpos] = q_arr
            mujoco.mj_kinematics(self.model, self.data)
            p_par = self.data.xpos[parent_id].copy()
            r_par = self.data.xmat[parent_id].reshape(3, 3).copy()
            p_bod = self.data.xpos[body_id].copy()
            r_bod = self.data.xmat[body_id].reshape(3, 3).copy()
            rel_pos = r_par.T @ (p_bod - p_par)
            rel_quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(rel_quat, np.ascontiguousarray((r_par.T @ r_bod).reshape(9)))
            return rel_pos, rel_quat
        finally:
            self.data.qpos[:] = saved
            mujoco.mj_kinematics(self.model, self.data)

    def _rebuild_attached_filters(self) -> None:
        pairs: set[frozenset[int]] = set()
        geoms: dict[int, frozenset[int]] = {}
        for item in self._attached:
            for other_bid in item.ignore_body_ids:
                pairs.add(frozenset((item.body_id, other_bid)))
            if item.ignore_geom_ids:
                geoms[item.body_id] = item.ignore_geom_ids
        self._attached_ignore_pairs = pairs
        self._attached_ignore_geoms = geoms

    @contextlib.contextmanager
    def attached_body(
        self,
        body_name: str,
        parent_body: str,
        rel_pos: np.ndarray,
        rel_quat: np.ndarray,
        *,
        ignore_bodies: Sequence[int | str] = (),
        ignore_geoms: Sequence[int | str] = (),
    ) -> Iterator[None]:
        """Temporarily attach free-joint ``body_name`` rigidly to ``parent_body`` for collision checks.

        Un-ignores ``body_name`` while active, propagates its free-joint pose from ``parent_body`` on
        every query, and restores its original ignore mask and ``qpos`` on exit.
        """
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        parent_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, parent_body)
        if body_id < 0:
            raise ValueError(f"unknown attached body {body_name!r}")
        if parent_id < 0:
            raise ValueError(f"unknown parent body {parent_body!r}")
        jnt_num = int(self.model.body_jntnum[body_id])
        jnt_adr = int(self.model.body_jntadr[body_id])
        if jnt_num != 1 or int(self.model.jnt_type[jnt_adr]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError(f"attached body {body_name!r} must have a single freejoint")
        qpos_adr = int(self.model.jnt_qposadr[jnt_adr])

        ign_bids: set[int] = set()
        for b in ignore_bodies:
            if isinstance(b, str):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b)
                if bid >= 0:
                    ign_bids.add(bid)
            else:
                ign_bids.add(int(b))
        ign_gids: set[int] = set()
        for g in ignore_geoms:
            if isinstance(g, str):
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                if gid >= 0:
                    ign_gids.add(gid)
            else:
                ign_gids.add(int(g))

        was_ignored = body_id in self._ignore_bodies
        saved_qpos = self.data.qpos[qpos_adr:qpos_adr + 7].copy()
        item = _AttachedBody(
            body_id=body_id,
            qpos_adr=qpos_adr,
            parent_id=parent_id,
            rel_pos=np.asarray(rel_pos, dtype=np.float64).reshape(3).copy(),
            rel_quat=np.asarray(rel_quat, dtype=np.float64).reshape(4).copy(),
            saved_qpos=saved_qpos,
            was_ignored_body=was_ignored,
            ignore_body_ids=frozenset(ign_bids),
            ignore_geom_ids=frozenset(ign_gids),
        )

        if was_ignored:
            self._ignore_bodies.discard(body_id)
        mask = self.model.geom_bodyid == body_id
        self.model.geom_contype[mask] = self._orig_contype[mask]
        self.model.geom_conaffinity[mask] = self._orig_conaffinity[mask]
        self._attached.append(item)
        self._rebuild_attached_filters()
        self._set_window(self._active_window, force=True)
        self._refresh_joint_radii()
        try:
            yield
        finally:
            self._attached.remove(item)
            self._rebuild_attached_filters()
            self.data.qpos[qpos_adr:qpos_adr + 7] = saved_qpos
            if was_ignored:
                self._ignore_bodies.add(body_id)
                self.model.geom_contype[mask] = 0
                self.model.geom_conaffinity[mask] = 0
                self.model.geom_margin[mask] = 0.0
            self._set_window(self._active_window, force=True)
            self._refresh_joint_radii()

    def _is_ignored_pair(self, g1: int, g2: int, b1: int, b2: int) -> bool:
        if self._ignore_bodies and (b1 in self._ignore_bodies or b2 in self._ignore_bodies):
            return True
        if self._ignore and frozenset((b1, b2)) in self._ignore:
            return True
        if (
            not self._native_intra_gripper
            and self._intra_gripper_bodies
            and b1 in self._intra_gripper_bodies
            and b2 in self._intra_gripper_bodies
        ):
            return True
        if self._attached_ignore_pairs and frozenset((b1, b2)) in self._attached_ignore_pairs:
            return True
        if self._attached_ignore_geoms:
            ign1 = self._attached_ignore_geoms.get(b1)
            if ign1 is not None and g2 in ign1:
                return True
            ign2 = self._attached_ignore_geoms.get(b2)
            if ign2 is not None and g1 in ign2:
                return True
        return False

    def _candidate_geom_pairs(self) -> list[tuple[int, int, int, int]]:
        """Unique non-ignored candidate ``(g1, g2, b1, b2)`` pairs from the last ``mj_collision``."""
        ncon = self.data.ncon
        if ncon == 0:
            return []
        geom_bodyid = self.model.geom_bodyid
        seen: set[tuple[int, int]] = set()
        out: list[tuple[int, int, int, int]] = []
        for i in range(ncon):
            c = self.data.contact[i]
            g1 = int(c.geom[0])
            g2 = int(c.geom[1])
            pair = (g1, g2) if g1 <= g2 else (g2, g1)
            if pair in seen:
                continue
            seen.add(pair)
            b1 = int(geom_bodyid[g1])
            b2 = int(geom_bodyid[g2])
            if self._is_ignored_pair(g1, g2, b1, b2):
                continue
            out.append((g1, g2, b1, b2))
        return out

    def _contacts(self, q: np.ndarray) -> list[tuple[int, int, float]]:
        """Exact filtered distances within ``query_margin`` at state q: ``(body1, body2, dist)``."""
        self._set_window(self.query_margin)
        self._set_q(q)
        pairs = self._candidate_geom_pairs()
        if not pairs:
            return []
        cutoff = self.query_margin
        out: list[tuple[int, int, float]] = []
        for g1, g2, b1, b2 in pairs:
            dist = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, cutoff, None))
            if dist < cutoff:
                out.append((b1, b2, dist))
        return out

    def _resolve_safety_margin(self, safety_margin: float | None) -> float:
        margin = self.safety_margin if safety_margin is None else float(safety_margin)
        if not np.isfinite(margin) or margin < 0.0 or margin > self.query_margin:
            raise ValueError(
                f"safety_margin must be finite and within [0, query_margin={self.query_margin}], got {margin}"
            )
        return margin

    def _set_q(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (self.n_arm_qpos,):
            raise ValueError(f"q must have shape ({self.n_arm_qpos},), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("q must be finite")
        self.data.qpos[:self.n_arm_qpos] = q
        mujoco.mj_kinematics(self.model, self.data)
        if self._attached:
            q_out = np.empty(4, dtype=np.float64)
            for item in self._attached:
                p_par = self.data.xpos[item.parent_id]
                r_par = self.data.xmat[item.parent_id].reshape(3, 3)
                q_par = self.data.xquat[item.parent_id]
                self.data.qpos[item.qpos_adr:item.qpos_adr + 3] = p_par + r_par @ item.rel_pos
                mujoco.mju_mulQuat(q_out, q_par, item.rel_quat)
                self.data.qpos[item.qpos_adr + 3:item.qpos_adr + 7] = q_out
            mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)

    def _clearance_within(
        self, q: np.ndarray, window: float, safety_margin: float
    ) -> tuple[bool, float]:
        """Single ``mj_collision`` at ``window`` returning ``(colliding, exact_dist_or_inf)``."""
        self._set_window(window)
        self._set_q(q)
        pairs = self._candidate_geom_pairs()
        if not pairs:
            return False, float("inf")
        min_dist = float("inf")
        for g1, g2, _, _ in pairs:
            dist = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, window, None))
            if dist < safety_margin:
                return True, dist
            if dist < window and dist < min_dist:
                min_dist = dist
        return False, min_dist

    def collision_and_distance(
        self, q: np.ndarray, *, safety_margin: float | None = None
    ) -> tuple[bool, float]:
        """Evaluate collision status and exact closest distance within ``query_margin``."""
        margin = self._resolve_safety_margin(safety_margin)
        self._set_window(self.query_margin)
        self._set_q(q)
        pairs = self._candidate_geom_pairs()
        if not pairs:
            return False, float("inf")
        cutoff = self.query_margin
        min_dist = float("inf")
        for g1, g2, _, _ in pairs:
            dist = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, cutoff, None))
            if dist < cutoff and dist < min_dist:
                min_dist = dist
        return min_dist < margin, min_dist

    def in_collision(self, q: np.ndarray, *, safety_margin: float | None = None) -> bool:
        """True when any non-ignored geom pair is closer than ``safety_margin`` (narrow-window early exit)."""
        margin = self._resolve_safety_margin(safety_margin)
        self._set_window(margin)
        self._set_q(q)
        ncon = self.data.ncon
        if ncon == 0:
            return False
        geom_bodyid = self.model.geom_bodyid
        seen: set[tuple[int, int]] = set()
        for i in range(ncon):
            c = self.data.contact[i]
            g1 = int(c.geom[0])
            g2 = int(c.geom[1])
            pair = (g1, g2) if g1 <= g2 else (g2, g1)
            if pair in seen:
                continue
            seen.add(pair)
            b1 = int(geom_bodyid[g1])
            b2 = int(geom_bodyid[g2])
            if self._is_ignored_pair(g1, g2, b1, b2):
                continue
            if float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, margin, None)) < margin:
                return True
        return False

    def min_distance(self, q: np.ndarray) -> float:
        """Exact closest contact distance (m); inf when nothing within ``query_margin``."""
        _, min_dist = self.collision_and_distance(q)
        return min_dist

    def closest_witnesses(
        self, q: np.ndarray, *, max_distance: float | None = None
    ) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
        """Sorted ``(dist, g1, g2, p1, p2)`` witnesses for non-ignored pairs closer than ``max_distance``."""
        cutoff = self.query_margin if max_distance is None else float(max_distance)
        if not np.isfinite(cutoff) or cutoff <= 0.0 or cutoff > self.query_margin:
            raise ValueError(f"max_distance must be in (0, query_margin={self.query_margin}], got {cutoff}")
        self._set_window(cutoff)
        self._set_q(q)
        pairs = self._candidate_geom_pairs()
        if not pairs:
            return []
        fromto = np.zeros(6, dtype=np.float64)
        witnesses: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
        for g1, g2, _, _ in pairs:
            dist = float(mujoco.mj_geomDistance(self.model, self.data, g1, g2, cutoff, fromto))
            if dist < cutoff:
                witnesses.append((dist, g1, g2, fromto[:3].copy(), fromto[3:].copy()))
        witnesses.sort(key=lambda item: item[0])
        return witnesses

    def clearance_gradient(
        self, q: np.ndarray, *, target_clearance: float | None = None
    ) -> tuple[float, np.ndarray]:
        """Return ``(min_dist, grad_q)`` pushing away from all pairs closer than ``target_clearance``."""
        cutoff = self.query_margin if target_clearance is None else min(float(target_clearance), self.query_margin)
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError(f"target_clearance must be finite and positive, got {target_clearance}")
        witnesses = self.closest_witnesses(q, max_distance=cutoff)
        grad = np.zeros(self.n_arm_qpos, dtype=np.float64)
        if not witnesses:
            return float("inf"), grad
        mujoco.mj_comPos(self.model, self.data)
        jacp1 = np.zeros((3, self.model.nv), dtype=np.float64)
        jacp2 = np.zeros((3, self.model.nv), dtype=np.float64)
        dof_ids = self._arm_dof_ids
        geom_bodyid = self.model.geom_bodyid
        attached_parent = {item.body_id: item.parent_id for item in self._attached}
        for dist, g1, g2, p1, p2 in witnesses:
            vec = p2 - p1
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-12:
                continue
            normal = (vec / norm) * (1.0 if dist >= 0.0 else -1.0)
            b1 = attached_parent.get(int(geom_bodyid[g1]), int(geom_bodyid[g1]))
            b2 = attached_parent.get(int(geom_bodyid[g2]), int(geom_bodyid[g2]))
            mujoco.mj_jac(self.model, self.data, jacp1, None, p1, b1)
            mujoco.mj_jac(self.model, self.data, jacp2, None, p2, b2)
            d_grad = normal @ (jacp2[:, dof_ids] - jacp1[:, dof_ids])
            weight = cutoff - dist
            grad += weight * d_grad
        return witnesses[0][0], grad


class PlanningError(RuntimeError):
    """No collision-free path found (or the endpoints are in collision)."""


def _bisect_interval(
    checker: CollisionChecker,
    q_prev: np.ndarray,
    d_prev: float,
    q_cur: np.ndarray,
    d_cur: float,
    margin: float,
    eval_fn,
) -> bool:
    disp = checker.max_displacement(q_prev, q_cur)
    if disp <= (d_prev - margin) + (d_cur - margin):
        return True
    stack: list[tuple[np.ndarray, float, np.ndarray, float, int]] = [
        (q_prev, d_prev, q_cur, d_cur, 0)
    ]
    while stack:
        q0, d0, q1, d1, depth = stack.pop()
        sub_disp = checker.max_displacement(q0, q1)
        if sub_disp <= (d0 - margin) + (d1 - margin):
            continue
        if sub_disp <= _MIN_EDGE_MOTION_M or depth >= _MAX_EDGE_DEPTH:
            return False
        qm = 0.5 * (q0 + q1)
        col_m, dm = eval_fn(qm)
        if col_m:
            return False
        stack.append((qm, dm, q1, d1, depth + 1))
        stack.append((q0, d0, qm, dm, depth + 1))
    return True


def _edge_free(checker: CollisionChecker, qa: np.ndarray, qb: np.ndarray,
               check_res: float, safety_margin: float | None) -> bool:
    """True when the straight joint segment ``qa->qb`` is certified collision-free.

    Respects ``check_res`` as a maximum angular interval and recursively bisects any interval
    whose conservative Cartesian motion bound exceeds the sum of endpoint clearances.
    """
    return _path_free(
        checker,
        (np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64)),
        check_res,
        safety_margin,
    )


def _path_free(
    checker: CollisionChecker,
    points: Sequence[np.ndarray] | np.ndarray,
    check_res: float,
    safety_margin: float | None,
) -> bool:
    """True when every segment of polyline ``points`` is certified collision-free.

    Reuses endpoint clearance across consecutive segments so shared waypoints are evaluated once.
    Checks coarse samples before adaptive bisection so colliding edges reject early.
    """
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    if not pts:
        return True
    margin = checker._resolve_safety_margin(safety_margin)
    window = min(checker.query_margin, margin + _EDGE_CERT_SURPLUS_M)

    def _eval(q: np.ndarray) -> tuple[bool, float]:
        colliding, dist = checker._clearance_within(q, window, margin)
        if colliding:
            return True, dist
        # Absence of contacts inside ``window`` certifies true clearance >= window.
        return False, window if not np.isfinite(dist) else dist

    # Build coarse polyline samples at <= check_res spacing; reject immediately on any collision.
    coarse_q: list[np.ndarray] = [pts[0]]
    for q_end in pts[1:]:
        q_start = coarse_q[-1]
        delta_q = q_end - q_start
        dist_q = float(np.linalg.norm(delta_q))
        if dist_q == 0.0:
            continue
        n = max(int(np.ceil(dist_q / check_res)), 1)
        if n == 1:
            coarse_q.append(q_end)
        else:
            ts = np.linspace(0.0, 1.0, n + 1)
            for idx in range(1, n):
                coarse_q.append(q_start + float(ts[idx]) * delta_q)
            coarse_q.append(q_end)

    # Evaluate coarse samples in midpoint-first order on single-segment edges? Keeping endpoints
    # + interior coarse scan rejects blocked edges before any fine bisection near grazing ends.
    coarse_d: list[float] = []
    for q in coarse_q:
        col, d = _eval(q)
        if col:
            return False
        coarse_d.append(d)

    for idx in range(len(coarse_q) - 1):
        if not _bisect_interval(
            checker, coarse_q[idx], coarse_d[idx], coarse_q[idx + 1], coarse_d[idx + 1], margin, _eval
        ):
            return False
    return True


def _trace(nodes: list[np.ndarray], parents: list[int], idx: int) -> list[np.ndarray]:
    """Waypoints from tree root to node ``idx``."""
    chain = []
    while idx != -1:
        chain.append(nodes[idx])
        idx = parents[idx]
    return chain[::-1]


def _validate_q(q: np.ndarray, checker: CollisionChecker, name: str) -> np.ndarray:
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape != (checker.n_arm_qpos,):
        raise ValueError(f"{name} must have shape ({checker.n_arm_qpos},), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError(f"{name} must be finite")
    if np.any(q < checker.q_lo - 1e-9) or np.any(q > checker.q_hi + 1e-9):
        raise ValueError(f"{name} violates joint limits")
    return q


def plan_collision_free(q_start, q_goal, *, checker: CollisionChecker,
                        max_iter: int = 2000, step: float = 0.1,
                        check_res: float | None = None, goal_bias: float = 0.1,
                        seed: int | None = None,
                        safety_margin: float | None = None) -> np.ndarray:
    """RRT-Connect waypoints (K, n_arm) from q_start to q_goal."""
    if step <= 0 or not np.isfinite(step):
        raise ValueError("step must be finite and positive")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    if not 0.0 <= goal_bias <= 1.0:
        raise ValueError("goal_bias must be in [0, 1]")
    check_res = step / 2.0 if check_res is None else float(check_res)
    if check_res <= 0 or not np.isfinite(check_res):
        raise ValueError("check_res must be finite and positive")

    q_start = _validate_q(q_start, checker, "q_start")
    q_goal = _validate_q(q_goal, checker, "q_goal")
    margin = checker._resolve_safety_margin(safety_margin)
    for name, q in (("start", q_start), ("goal", q_goal)):
        if checker.in_collision(q, safety_margin=margin):
            raise PlanningError(f"{name} state is in collision")

    if _edge_free(checker, q_start, q_goal, check_res, margin):
        return np.vstack([q_start, q_goal])

    rng = np.random.default_rng(seed)
    sample_lo = np.where(np.isfinite(checker.q_lo), checker.q_lo, np.minimum(q_start, q_goal) - np.pi)
    sample_hi = np.where(np.isfinite(checker.q_hi), checker.q_hi, np.maximum(q_start, q_goal) + np.pi)
    sample_hi = np.maximum(sample_hi, sample_lo)
    nodes_a, parents_a = [q_start], [-1]
    nodes_b, parents_b = [q_goal], [-1]

    def _extend(nodes, parents, q_target) -> int | None:
        diffs = np.asarray(nodes, dtype=float) - q_target
        i_near = int(np.argmin(np.einsum("ij,ij->i", diffs, diffs)))
        q_near = nodes[i_near]
        delta = q_target - q_near
        dist = float(np.linalg.norm(delta))
        q_new = q_target.copy() if dist <= step else q_near + step * delta / dist
        q_new = np.clip(q_new, checker.q_lo, checker.q_hi)
        if np.allclose(q_new, q_near):
            return None
        if not _edge_free(checker, q_near, q_new, check_res, margin):
            return None
        nodes.append(q_new)
        parents.append(i_near)
        return len(nodes) - 1

    def _connect(nodes, parents, q_target) -> int | None:
        while True:
            idx = _extend(nodes, parents, q_target)
            if idx is None:
                return None
            if np.linalg.norm(nodes[idx] - q_target) <= 1e-12:
                return idx

    forward = True
    for _ in range(max_iter):
        if forward:
            grow, grow_p, other, other_p = nodes_a, parents_a, nodes_b, parents_b
            q_bias = q_goal
        else:
            grow, grow_p, other, other_p = nodes_b, parents_b, nodes_a, parents_a
            q_bias = q_start
        q_rand = q_bias if rng.random() < goal_bias \
            else rng.uniform(sample_lo, sample_hi)

        idx_new = _extend(grow, grow_p, q_rand)
        if idx_new is not None:
            idx_link = _connect(other, other_p, grow[idx_new])
            if idx_link is not None:
                ia = idx_new if forward else idx_link
                ib = idx_link if forward else idx_new
                path_a = _trace(nodes_a, parents_a, ia)
                path_b = _trace(nodes_b, parents_b, ib)
                return np.array(path_a + path_b[::-1][1:])
        forward = not forward

    raise PlanningError(f"no collision-free path found within {max_iter} iterations")


def _edge_key(qa: np.ndarray, qb: np.ndarray) -> tuple[bytes, bytes]:
    ba, bb = qa.tobytes(), qb.tobytes()
    return (ba, bb) if ba <= bb else (bb, ba)


def shortcut_path(checker: CollisionChecker, waypoints, *, iterations: int = 200,
                  check_res: float = 0.05, seed: int | None = None,
                  safety_margin: float | None = None,
                  min_clearance: float | None = None) -> np.ndarray:
    """Random shortcutting: drop intermediate waypoints while segments stay free.

    Caches edge checks within a single call so unchanged endpoint pairs are never re-evaluated.
    When ``min_clearance`` is provided, shortcuts must also maintain at least that clearance.
    """
    if isinstance(check_res, bool):
        raise ValueError("check_res must be finite and positive")
    check_res = float(check_res)
    if check_res <= 0 or not np.isfinite(check_res):
        raise ValueError("check_res must be finite and positive")
    path = [_validate_q(w, checker, "waypoint") for w in np.asarray(waypoints, dtype=float)]
    if len(path) < 2:
        raise ValueError("need at least two waypoints")
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    margin = checker._resolve_safety_margin(safety_margin)
    if min_clearance is not None:
        eff_margin = max(margin, checker._resolve_safety_margin(min_clearance))
    else:
        eff_margin = margin
    rng = np.random.default_rng(seed)
    edge_cache: dict[tuple[bytes, bytes], bool] = {}

    def _all_pairs_failed() -> bool:
        n = len(path)
        for a in range(n - 2):
            for b in range(a + 2, n):
                if edge_cache.get(_edge_key(path[a], path[b])) is not False:
                    return False
        return True

    for _ in range(iterations):
        if len(path) <= 2 or _all_pairs_failed():
            break
        i, j = sorted(int(k) for k in rng.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        key = _edge_key(path[i], path[j])
        free = edge_cache.get(key)
        if free is None:
            free = _edge_free(checker, path[i], path[j], check_res, eff_margin)
            edge_cache[key] = free
        if free:
            path = path[:i + 1] + path[j:]
    return np.array(path)


def _segment_min_clearance(
    checker: CollisionChecker,
    qa: np.ndarray,
    qb: np.ndarray,
    *,
    sample_res: float,
    window: float,
) -> tuple[float, float, np.ndarray]:
    """Return ``(min_dist, t_min, q_min)`` sampled along ``qa->qb`` within ``window``."""
    dist_q = float(np.linalg.norm(qb - qa))
    n = max(int(np.ceil(dist_q / sample_res)), 2)
    best_d = float("inf")
    best_t = 0.5
    best_q = 0.5 * (qa + qb)
    for t in np.linspace(0.0, 1.0, n + 1):
        q = qa + float(t) * (qb - qa)
        _, d = checker._clearance_within(q, window, -float("inf"))
        if d < best_d:
            best_d = d
            best_t = float(t)
            best_q = q
    return best_d, best_t, best_q


def optimize_path_clearance(
    checker: CollisionChecker,
    waypoints,
    *,
    target_clearance: float = 0.02,
    iterations: int = 20,
    check_res: float = 0.02,
    safety_margin: float | None = None,
    max_step_rad: float = 0.08,
    max_waypoints: int = 32,
) -> np.ndarray:
    """Improve minimum obstacle clearance along a waypoint path using ``mj_geomDistance`` + ``mj_jac``.

    Fixes start and goal endpoints, subdivides edges whose interior drops below ``target_clearance``,
    and pushes interior waypoints along the analytic clearance gradient while keeping all incident
    edges certified collision-free under ``safety_margin``.
    """
    if isinstance(check_res, bool) or not np.isfinite(check_res) or check_res <= 0.0:
        raise ValueError("check_res must be finite and positive")
    if isinstance(target_clearance, bool) or not np.isfinite(target_clearance) or target_clearance <= 0.0:
        raise ValueError("target_clearance must be finite and positive")
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    if not np.isfinite(max_step_rad) or max_step_rad <= 0.0:
        raise ValueError("max_step_rad must be finite and positive")

    path = [_validate_q(w, checker, "waypoint") for w in np.asarray(waypoints, dtype=float)]
    if len(path) < 2:
        raise ValueError("need at least two waypoints")
    margin = checker._resolve_safety_margin(safety_margin)
    target = min(float(target_clearance), checker.query_margin)
    if target <= margin or iterations == 0:
        return np.array(path)

    sample_res = min(float(check_res), 0.02)

    # Insert movable interior waypoints where an edge dips closest to an obstacle.
    while len(path) < max_waypoints:
        worst_idx = -1
        worst_d = target
        worst_q: np.ndarray | None = None
        for idx in range(len(path) - 1):
            d_min, t_min, q_min = _segment_min_clearance(
                checker, path[idx], path[idx + 1], sample_res=sample_res, window=target
            )
            if d_min < worst_d and 0.05 < t_min < 0.95:
                d_a = checker._clearance_within(path[idx], target, -float("inf"))[1]
                d_b = checker._clearance_within(path[idx + 1], target, -float("inf"))[1]
                if d_min < min(d_a, d_b) - 1e-4:
                    worst_d = d_min
                    worst_idx = idx
                    worst_q = q_min
        if worst_idx < 0 or worst_q is None:
            break
        path.insert(worst_idx + 1, worst_q)

    if len(path) < 3:
        return np.array(path)

    for _ in range(iterations):
        improved_any = False
        for k in range(1, len(path) - 1):
            q_prev, q_cur, q_next = path[k - 1], path[k], path[k + 1]
            d_left, _, _ = _segment_min_clearance(
                checker, q_prev, q_cur, sample_res=sample_res, window=target
            )
            d_right, _, _ = _segment_min_clearance(
                checker, q_cur, q_next, sample_res=sample_res, window=target
            )
            cur_local = min(d_left, d_right)
            if cur_local >= target:
                continue

            _, grad = checker.clearance_gradient(q_cur, target_clearance=target)
            gnorm = float(np.linalg.norm(grad))
            if gnorm <= 1e-12:
                # If the tightest point lies on an incident edge rather than at q_cur itself,
                # evaluate gradient at the tightest sample to steer q_cur away.
                _, _, q_tight = _segment_min_clearance(
                    checker,
                    q_prev if d_left <= d_right else q_cur,
                    q_cur if d_left <= d_right else q_next,
                    sample_res=sample_res,
                    window=target,
                )
                _, grad = checker.clearance_gradient(q_tight, target_clearance=target)
                gnorm = float(np.linalg.norm(grad))
                if gnorm <= 1e-12:
                    continue

            direction = grad / gnorm
            smooth = 0.5 * (q_prev + q_next) - q_cur
            # Keep only the component of smoothing orthogonal/non-opposing to clearance increase.
            proj = float(smooth @ direction)
            tangent = smooth - proj * direction
            t_norm = float(np.linalg.norm(tangent))
            if t_norm > 1e-12:
                tangent *= min(0.25 * max_step_rad, 0.25 * t_norm) / t_norm

            accepted = False
            step = max_step_rad
            for _ in range(6):
                q_cand = np.clip(q_cur + step * direction + tangent * (step / max_step_rad),
                                 checker.q_lo, checker.q_hi)
                if np.allclose(q_cand, q_cur):
                    break
                if not _edge_free(checker, q_prev, q_cand, check_res, margin):
                    step *= 0.5
                    continue
                if not _edge_free(checker, q_cand, q_next, check_res, margin):
                    step *= 0.5
                    continue
                nl, _, _ = _segment_min_clearance(
                    checker, q_prev, q_cand, sample_res=sample_res, window=target
                )
                nr, _, _ = _segment_min_clearance(
                    checker, q_cand, q_next, sample_res=sample_res, window=target
                )
                new_local = min(nl, nr)
                if new_local > cur_local + 1e-5:
                    path[k] = q_cand
                    improved_any = True
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                continue
        if not improved_any:
            break

    return np.array(path)
