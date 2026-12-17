"""Rigid-body dynamics for UFACTORY arms (MuJoCo backend).

Pure-computation module, independent of the viewer and the real robot:

    dyn = ArmDynamics("models/robots/xarm6/xarm6.xml", payload=(3.0, [0, 0, 0.021]))
    M = dyn.mass_matrix(q)                # dense mass matrix M(q)
    g = dyn.gravity(q)                    # gravity term g(q)
    c = dyn.coriolis(q, qd)               # velocity-product term C(q,qd)qd
    tau = dyn.inverse_dynamics(q, qd, qdd)  # RNE inverse dynamics
    qdd = dyn.forward_dynamics(q, qd, tau)  # fixed gripper for arm-only torque
    tau_ff = dyn.feedforward_traj(q_traj, dt)  # torques along a trajectory

Conventions match the standard manipulator equation
    tau = M(q) qdd + C(q,qd) qd + g(q) - qfrc_passive(q,qd)
where inverse_dynamics / forward_dynamics return the *actuator* torque
(viscous damping is subtracted because it acts on the joints without motor
effort). Dry friction (frictionloss) is excluded from both — xArms
compensate friction in firmware — which keeps forward_dynamics the exact
inverse of inverse_dynamics. To compare with a hardware reading use
expected_torque: the controller's estimated torque already has the firmware
friction model removed (rigid body + armature), while motor current times
kt_output also contains damping and Coulomb friction. Arm joint armature,
damping and frictionloss come from the selected joint dynamics profile
(ufactory_mujoco.joint_dynamics), not from the MJCF files. The individual terms gravity()/coriolis() are
pure RNE terms. Arm-only velocity and acceleration inputs pad gripper DOFs
with zeros; a full position vector selects the gripper opening. Arm-only
torque inputs solve the arm mass-matrix block with gripper acceleration
fixed at zero. Full torque inputs solve all DOFs. The `full` flag controls
only the output dimensions. These calculations exclude equality-constraint
forces, including gripper closed-loop reactions.

Not thread-safe: each ArmDynamics owns one MjData and mutates it on every
call (same eval_data isolation pattern as SimRobot — keep it off the
render thread).
"""

from pathlib import Path

import mujoco
import numpy as np

from ..compose import compose_spec, load_model
from ..grippers import GRIPPER_ACTUATOR_NAMES
from ..robots import ARMS
from ..joint_dynamics import (
    DEFAULT_JOINT_DYNAMICS,
    TORQUE_SOURCE_CURRENT,
    TORQUE_SOURCE_ESTIMATED,
    JointDynamicsSelection,
    JointDynamicsValues,
    arm_for_model_name,
    inject_joint_dynamics,
    measured_torque_model,
    model_name,
)


def attach_payload(model_path: str | Path | mujoco.MjSpec, mass: float, com,
                   site: str = "attachment_site", *,
                   joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS) -> mujoco.MjModel:
    """Load an arm model (MJCF path, model name or ``MjSpec``) with a point-mass payload at a site.

    mass is finite and nonnegative (kg); com contains three finite coordinates
    in meters relative to the specified site's origin and axes. Convert xArm
    tcp_load COM from mm before calling. A zero mass returns the base model.
    The payload has zero rotational inertia about its own COM. The arm joints
    get ``joint_dynamics`` (default ``compensated``; None keeps MJCF values).
    """
    model = _attach_payload(model_path, mass, com, site)
    inject_joint_dynamics(model, joint_dynamics)
    return model


def _attach_payload(model_path: str | Path | mujoco.MjSpec, mass: float, com, site: str) -> mujoco.MjModel:
    mass = float(mass)
    if not np.isfinite(mass) or mass < 0:
        raise ValueError("payload mass must be finite and nonnegative (kg)")
    com = np.asarray(com, dtype=float)
    if com.shape != (3,) or not np.all(np.isfinite(com)):
        raise ValueError("payload COM must contain three finite coordinates (m)")

    if isinstance(model_path, mujoco.MjSpec):
        spec = model_path.copy()
    elif Path(model_path).is_file():
        spec = mujoco.MjSpec.from_file(str(Path(model_path).resolve()))
    else:
        spec = compose_spec(str(model_path))
    site_spec = spec.site(site)
    if site_spec is None:
        raise ValueError(f'site "{site}" not found in {model_path}')
    if mass == 0:
        return spec.compile()

    # Compilation resolves frames and alternative orientation attributes, but
    # also edits the spec. Probe a copy, retaining the site's original parent
    # even when the source enables static-body fusion.
    probe = spec.copy()
    probe.compiler.fusestatic = False
    base = probe.compile()
    site_id = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_SITE, site)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, base.site_quat[site_id])
    position = base.site_pos[site_id] + rotation.reshape(3, 3) @ com
    site_spec.parent.add_body(name="tcp_payload", pos=position, mass=mass,
                              ipos=[0, 0, 0], inertia=[0, 0, 0],
                              explicitinertial=True)
    return spec.compile()


def _detect_arm_indices(model: mujoco.MjModel, robot: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Identify qpos and dof indices of the arm joints, excluding rails, grippers and free objects."""
    single_dof = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    if robot is not None and robot in ARMS:
        expected_dof = ARMS[robot].dof
        named_jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i + 1}")
            for i in range(expected_dof)
        ]
        if all(jid >= 0 and int(model.jnt_type[jid]) in single_dof for jid in named_jids):
            return (
                np.array([int(model.jnt_qposadr[j]) for j in named_jids], dtype=int),
                np.array([int(model.jnt_dofadr[j]) for j in named_jids], dtype=int),
            )

    gripper_jids: set[int] = set()
    first_gripper_act: int | None = None
    for i in range(model.nu):
        if model.actuator(i).name in GRIPPER_ACTUATOR_NAMES:
            if first_gripper_act is None:
                first_gripper_act = i
            if int(model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                gripper_jids.add(int(model.actuator_trnid[i, 0]))

    named_jids = []
    idx = 1
    while True:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{idx}")
        if jid < 0 or jid in gripper_jids or int(model.jnt_type[jid]) not in single_dof:
            break
        named_jids.append(jid)
        idx += 1
    if named_jids:
        return (
            np.array([int(model.jnt_qposadr[j]) for j in named_jids], dtype=int),
            np.array([int(model.jnt_dofadr[j]) for j in named_jids], dtype=int),
        )

    act_limit = first_gripper_act if first_gripper_act is not None else model.nu
    act_jids: list[int] = []
    seen_jids: set[int] = set()
    for i in range(act_limit):
        if int(model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            jid = int(model.actuator_trnid[i, 0])
            if jid not in seen_jids and jid not in gripper_jids and int(model.jnt_type[jid]) in single_dof:
                seen_jids.add(jid)
                act_jids.append(jid)
    if act_jids:
        act_jids.sort(key=lambda j: int(model.jnt_dofadr[j]))
        return (
            np.array([int(model.jnt_qposadr[j]) for j in act_jids], dtype=int),
            np.array([int(model.jnt_dofadr[j]) for j in act_jids], dtype=int),
        )

    return np.arange(model.nq, dtype=int), np.arange(model.nv, dtype=int)


def _trajectory_dq_nv(model: mujoco.MjModel, q: np.ndarray, dt: float, order: int) -> np.ndarray:
    """Finite-difference tangent velocity ``qd`` of shape ``(N, nv)`` for ``(N, nq)`` configurations."""
    n_steps = q.shape[0]
    qd = np.zeros((n_steps, model.nv), dtype=float)
    if n_steps == 2:
        mujoco.mj_differentiatePos(model, qd[0], dt, q[0], q[1])
        qd[1] = qd[0]
        return qd
    for i in range(1, n_steps - 1):
        mujoco.mj_differentiatePos(model, qd[i], 2.0 * dt, q[i - 1], q[i + 1])
    if order == 1:
        mujoco.mj_differentiatePos(model, qd[0], dt, q[0], q[1])
        mujoco.mj_differentiatePos(model, qd[-1], dt, q[-2], q[-1])
        return qd
    d1 = np.empty(model.nv, dtype=float)
    d2 = np.empty(model.nv, dtype=float)
    mujoco.mj_differentiatePos(model, d1, dt, q[0], q[1])
    mujoco.mj_differentiatePos(model, d2, 2.0 * dt, q[0], q[2])
    qd[0] = 2.0 * d1 - d2
    mujoco.mj_differentiatePos(model, d1, dt, q[-2], q[-1])
    mujoco.mj_differentiatePos(model, d2, 2.0 * dt, q[-3], q[-1])
    qd[-1] = 2.0 * d1 - d2
    return qd


class ArmDynamics:
    """Rigid-body dynamics for arms, optionally with a fixed-opening gripper."""

    def __init__(self, model: str | Path | mujoco.MjSpec | mujoco.MjModel,
                 payload: tuple[float, list] | None = None,
                 site: str = "attachment_site", *,
                 joint_dynamics: JointDynamicsSelection | None = DEFAULT_JOINT_DYNAMICS):
        if isinstance(model, mujoco.MjModel):
            if payload is not None:
                raise ValueError("payload injection requires an MJCF path, model name or MjSpec, not an MjModel")
            self.model = load_model(model, joint_dynamics=joint_dynamics)  # validates; never modifies
        elif payload is not None:
            mass, com = payload
            self.model = attach_payload(model, mass, com, site=site, joint_dynamics=joint_dynamics)
        else:
            self.model = load_model(model, joint_dynamics=joint_dynamics)
        self.data = mujoco.MjData(self.model)
        self.nv = self.model.nv
        #: package arm key from the model name (None for unknown models)
        self.robot = arm_for_model_name(model_name(self.model))
        self._arm_qpos_idx, self._arm_dof_idx = _detect_arm_indices(self.model, self.robot)
        self._arm_dof_ix = np.ix_(self._arm_dof_idx, self._arm_dof_idx)
        arm_mask = np.zeros(self.nv, dtype=bool)
        arm_mask[self._arm_dof_idx] = True
        self._non_arm_dof_mask = ~arm_mask
        self.n_arm = int(self._arm_dof_idx.size)
        # Keep non-arm 1-DOF joints zero-padded (matches gripper docs/tests), while free/ball joints
        # keep valid unit-quaternion configurations from qpos0.
        self._qpos_pad_base = np.zeros(self.model.nq, dtype=float)
        for j in range(self.model.njnt):
            jtype = int(self.model.jnt_type[j])
            adr = int(self.model.jnt_qposadr[j])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                self._qpos_pad_base[adr:adr + 7] = self.model.qpos0[adr:adr + 7]
            elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
                self._qpos_pad_base[adr:adr + 4] = self.model.qpos0[adr:adr + 4]
        #: the selection applied to the arm joints, None when the model's own values are used
        injected = joint_dynamics is not None and not isinstance(model, mujoco.MjModel) and self.robot is not None
        self.joint_dynamics = joint_dynamics if injected else None

    # -- internal state helpers ---------------------------------------------
    def _validate_vector(self, v: np.ndarray, full_len: int) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if v.ndim != 1:
            raise ValueError("expected a one-dimensional joint vector")
        if not np.all(np.isfinite(v)):
            raise ValueError("joint vector must contain only finite values")
        if v.size not in (full_len, self.n_arm):
            raise ValueError(f"expected {full_len} (full) or {self.n_arm} (arm) elements, got {v.shape[0]}")
        return v

    def _full_qpos(self, q) -> np.ndarray:
        """Pad an arm-only position vector to full ``nq``."""
        v = self._validate_vector(q, self.model.nq)
        if v.size == self.model.nq:
            return v
        out = self._qpos_pad_base.copy()
        out[self._arm_qpos_idx] = v
        return out

    def _full_dof(self, v) -> np.ndarray:
        """Pad an arm-only velocity/acceleration/torque vector to full ``nv`` (non-arm DOFs zero)."""
        arr = self._validate_vector(v, self.nv)
        if arr.size == self.nv:
            return arr
        out = np.zeros(self.nv, dtype=float)
        out[self._arm_dof_idx] = arr
        return out

    def _set(self, q, qd=None, qdd=None) -> None:
        self.data.qpos[:] = self._full_qpos(q)
        self.data.qvel[:] = self._full_dof(qd) if qd is not None else 0.0
        self.data.qacc[:] = self._full_dof(qdd) if qdd is not None else 0.0
        self.data.qfrc_applied[:] = 0.0
        self.data.ctrl[:] = 0.0

    def _slice(self, out: np.ndarray, full: bool) -> np.ndarray:
        return out if full else out[self._arm_dof_idx]

    # -- dynamics terms -------------------------------------------------------
    def mass_matrix(self, q, full: bool = False) -> np.ndarray:
        """Dense symmetric positive-definite mass matrix M(q), shape (n_arm, n_arm) or (nv, nv).

        Evaluates composite rigid-body inertia via ``mj_crb`` and unpacks the
        dense matrix with ``mj_fullM``.
        """
        self._set(q)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)
        M = np.zeros((self.nv, self.nv))
        mujoco.mj_fullM(self.model, self.data, M)
        return M if full else M[self._arm_dof_ix]

    def _bias(self, q, qd) -> np.ndarray:
        """qfrc_bias = C(q,qd)qd + g(q) (passive forces excluded)."""
        self._set(q, qd)
        mujoco.mj_forward(self.model, self.data)
        return self.data.qfrc_bias.copy()

    def gravity(self, q, full: bool = False) -> np.ndarray:
        """Gravity term g(q): bias force at zero velocity."""
        return self._slice(self._bias(q, np.zeros(self.nv)), full)

    def coriolis(self, q, qd, full: bool = False) -> np.ndarray:
        """Velocity-product term C(q,qd)qd = qfrc_bias - g(q)."""
        qd_full = self._full_dof(qd)
        return self._slice(self._bias(q, qd_full) - self._bias(q, np.zeros(self.nv)), full)

    # -- inverse / forward dynamics -------------------------------------------
    def _passive(self, q, qd) -> np.ndarray:
        """qfrc_passive at (q, qd), including damping but not frictionloss."""
        self._set(q, qd)
        mujoco.mj_forward(self.model, self.data)
        return self.data.qfrc_passive.copy()

    def inverse_dynamics(self, q, qd, qdd, full: bool = False) -> np.ndarray:
        """Actuator torque for a desired motion:
        tau = M(q) qdd + C(q,qd) qd + g(q) - qfrc_passive(q,qd)
        i.e. the torque the motors must generate; viscous damping assists
        (passive is subtracted). Dry friction (frictionloss) is excluded —
        xArms compensate friction in firmware, and excluding it keeps
        forward_dynamics the exact inverse. Nonzero non-arm acceleration
        requires full=True so the necessary actuator torques are returned."""
        qdd_full = self._full_dof(qdd)
        if not full and np.any(qdd_full[self._non_arm_dof_mask] != 0):
            raise ValueError("nonzero non-arm acceleration requires full=True")
        M = self.mass_matrix(q, full=True)
        qd_full = self._full_dof(qd)
        bias = self._bias(q, qd_full)
        passive = self._passive(q, qd_full)
        tau = M @ qdd_full + bias - passive
        return self._slice(tau, full)

    def expected_torque(self, q, qd, qdd, *, source: str = TORQUE_SOURCE_ESTIMATED,
                        values: JointDynamicsValues | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Arm torque ``(center, half_band)`` that a hardware reading should match.

        ``source="estimated"`` (controller estimated joint torque, firmware friction removed):
        M(q) qdd + C(q,qd) qd + g(q) with armature in M and no passive terms; band 0.
        ``source="current"`` (motor current times ``joint_dynamics.kt_output``): additionally
        damping * qd and frictionloss * sign(qd) on moving joints, and a +-frictionloss band on
        joints at standstill. ``values`` defaults to the ``raw`` profile, with the per-unit
        calibration this model was built with. Non-arm joints are held at zero acceleration.
        """
        qdd_full = self._full_dof(qdd)
        if np.any(qdd_full[self._non_arm_dof_mask] != 0):
            raise ValueError("expected_torque holds non-arm joints at zero acceleration")
        qd_full = self._full_dof(qd)
        M = self.mass_matrix(q, full=True)
        rigid = (M @ qdd_full + self._bias(q, qd_full))[self._arm_dof_idx]
        if source == TORQUE_SOURCE_CURRENT and values is None:
            if self.robot is None:
                raise ValueError("unknown arm model: pass values= for the current torque source")
            values = (self.joint_dynamics or DEFAULT_JOINT_DYNAMICS).physical_values(self.robot)
        return measured_torque_model(rigid, qd_full[self._arm_dof_idx], source=source, values=values)

    def forward_dynamics(self, q, qd, tau, full: bool = False) -> np.ndarray:
        """Solve M qdd = tau - bias + passive.

        Arm-only tau holds non-arm acceleration at zero and solves M_aa.
        Full tau solves the whole rigid-body system without constraint forces.
        full controls the returned dimensions, not which system is solved.
        """
        tau_arr = self._validate_vector(tau, self.nv)
        M = self.mass_matrix(q, full=True)
        qd_full = self._full_dof(qd)
        bias = self._bias(q, qd_full)
        passive = self._passive(q, qd_full)
        if tau_arr.size == self.nv:
            qdd = np.linalg.solve(M, tau_arr - bias + passive)
        else:
            qdd = np.zeros(self.nv)
            idx = self._arm_dof_idx
            qdd[idx] = np.linalg.solve(M[self._arm_dof_ix], tau_arr - bias[idx] + passive[idx])
        return self._slice(qdd, full)

    def feedforward_traj(self, q_traj, dt: float, full: bool = False) -> np.ndarray:
        """Inverse-dynamics torques along a joint trajectory.

        q_traj: (N, n_arm) or (N, nq) positions; velocities/accelerations are
        obtained by central differences (second-order for N >= 3, first-order for N == 2).
        Constant columns have zero derivatives. Moving non-arm joints with nonzero
        acceleration require full=True. Returns (N, n_arm), or (N, nv) when full=True.
        """
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and strictly positive, got {dt!r}")
        q = np.asarray(q_traj, dtype=float)
        if q.ndim != 2 or q.shape[0] < 2 or q.shape[1] not in (self.n_arm, self.model.nq):
            raise ValueError(
                f"q_traj must have shape (N >= 2, {self.n_arm}) or (N >= 2, {self.model.nq}), got {q.shape}"
            )
        if not np.all(np.isfinite(q)):
            raise ValueError("q_traj must contain only finite values")
        order = 2 if q.shape[0] >= 3 else 1
        if q.shape[1] == self.model.nq and self.model.nq != self.nv:
            qd = _trajectory_dq_nv(self.model, q, dt, order)
            qdd = np.gradient(qd, dt, axis=0, edge_order=order)
            still = np.all(qd == 0.0, axis=0)
            qdd[:, still] = 0.0
        else:
            qd = np.gradient(q, dt, axis=0, edge_order=order)
            qdd = np.gradient(qd, dt, axis=0, edge_order=order)
            stationary = np.all(q == q[0], axis=0)
            qd[:, stationary] = qdd[:, stationary] = 0.0
        tau = np.empty((len(q), self.nv if full else self.n_arm))
        for i in range(len(q)):
            tau[i] = self.inverse_dynamics(q[i], qd[i], qdd[i], full=full)
        return tau
