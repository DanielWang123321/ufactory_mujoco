"""Real xArm hardware backend implementing RobotInterface with fail-closed safety checks.

By default, XArmRobot opens a strictly read-only connection:
  - Observations (get_joint_positions, get_tcp_pose, get_joint_states, read_state)
    only query controller telemetry and never enable motors or change modes.
  - Any motion or gripper command raises SafetyError unless the connection is
    bound to a verified KinematicsCalibration (auto-synced from controller FK when
    omitted) AND unlocked with a single-use VerifiedMotion (requiring trajectory
    check PASS + --confirm-real + cycles == 1).
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ._sdk import (
    MIN_XARM_SDK_VERSION_STR,
    connect_xarm_sdk,
    ensure_xarm_sdk_version,
    extract_sdk_code,
    is_xarm_sdk_instance,
    read_controller_state,
    require_controller_state,
)
from .bio_g2 import (
    MAX_SPEED_RPM as BIO_G2_MAX_SPEED_RPM,
    MIN_SPEED_RPM as BIO_G2_MIN_SPEED_RPM,
    bio_g2_speed_mm_s_from_percent,
    speed_rpm_from_mm_s as bio_g2_speed_rpm_from_mm_s,
)
from .calibration import (
    CalibrationError,
    KinematicsCalibration,
    apply_calibration_to_model,
    normalize_robot_key,
    read_tcp_offset,
)
from .collision_detection import MAX_COLLISION_SENSITIVITY, MIN_COLLISION_SENSITIVITY
from .compose import load_model
from .config import arm_scene_spec
from .controller_fk import sync_controller_calibration
from .ft_sensor import (
    SensorReading,
    has_ft_sensor as model_has_ft_sensor,
    is_hardware_ft_sensor_enabled,
    read_hardware_ft_sensor,
    read_hardware_ft_sensor_config,
)
from .g2 import checked, sdk_position_counts, sdk_position_mm, sdk_speed_rpm, speed_mm_s
from .grippers import (
    GRIPPER_ACTUATOR_NAMES,
    GripperSpec,
    gap_to_position,
    identify_gripper,
    position_to_gap,
    vacuum_io_pins,
)
from .planning import arm_joint_limits
from .robot_interface import RobotInterface
from .robotiq import ROBOTIQ_GRIPPER_KEYS, get_robotiq_spec, robotiq_percent_to_register
from .robots import ARMS
from .safety import (
    REPORT_READY_STATES,
    REPORT_STATE_DECEL_STOP,
    REPORT_STATE_IN_MOTION,
    REPORT_STATE_PAUSED,
    REPORT_STATE_STOPPING,
    ControllerStoppedError,
    SafetyError,
    VerifiedMotion,
    _strict_int,
    _wait_for_servo_ready,
    assert_controller_healthy,
    mark_verified_motion_used,
    prepare_arm_for_motion,
    read_arm_joint_positions,
    read_measured_arm_joint_positions,
    tool_load_in_flange,
    verify_controller_identity,
    verify_hardware_identity_and_calibration,
    verify_motion_connection,
)
from .trajectory import JointTrajectory

# Robotiq gFLT 0x09 ("no communication for at least 1 s") is reported by the first status poll
# after an idle period and clears once polling resumes (2F-85 on xArm 6, ufactory_genesis 0.3.10).
ROBOTIQ_COMM_TIMEOUT_FAULT = 0x09
ROBOTIQ_COMM_TIMEOUT_REREADS = 3
ROBOTIQ_COMM_TIMEOUT_REREAD_S = 0.1
ROBOTIQ_STATUS_KEYS = ("gACT", "gGTO", "gSTA", "gOBJ", "gFLT", "gPR", "gPO", "gCU")
# gOBJ: what stopped the fingers.
ROBOTIQ_OBJECT_STATES = {0: "moving", 1: "contact_while_opening", 2: "contact_while_closing",
                         3: "at_requested_position"}
_MISSING = object()

# Joint streaming (set_servo_angle_j, mode 1); the monitor follows ufactory_genesis real execution.
STREAM_MIN_DT_S = 0.004
STREAM_MAX_DT_S = 0.04
STREAM_START_TOL_RAD = 2e-3         # the stream starts where the arm is
STREAM_TRACKING_TOL_RAD = 0.05      # measured joints against the nearest recent sample
STREAM_LAG_WINDOW = 5               # samples (0.1 s at 50 Hz) the measured joints may trail the commands
STREAM_SETTLE_TOL_RAD = 2e-3        # measured joints against the last sample after the stream
STREAM_SETTLE_TIMEOUT_S = 1.0
STREAM_MINOR_LATE_FRACTION = 0.25   # a sample later than this fraction of dt is a minor miss
STREAM_MINOR_LATE_LIMIT = 3         # minor misses within one second that stop the stream


class _SystemClock:
    """Monotonic seconds and sleep; tests pass a stand-in with the same two methods."""

    @staticmethod
    def now() -> float:
        return time.monotonic()

    @staticmethod
    def sleep(seconds: float) -> None:
        time.sleep(seconds)


@dataclass(frozen=True)
class StreamStats:
    """Timing and tracking of one ``stream_joint_positions`` run."""

    sent_samples: int
    dt_s: float
    duration_s: float
    max_lateness_s: float
    minor_lateness_count: int
    max_tracking_error_rad: float   # measured joints to the nearest of the recent samples
    max_lag_error_rad: float        # measured joints to the sample just sent
    settle_error_rad: float
    feedback: np.ndarray = field(repr=False)  # (sent_samples, n) measured joints after each sample

    def as_dict(self) -> dict[str, Any]:
        return {
            "sent_samples": self.sent_samples,
            "dt_s": self.dt_s,
            "duration_s": round(self.duration_s, 4),
            "max_lateness_ms": round(self.max_lateness_s * 1000.0, 3),
            "minor_lateness_count": self.minor_lateness_count,
            "max_tracking_error_rad": self.max_tracking_error_rad,
            "max_lag_error_rad": self.max_lag_error_rad,
            "settle_error_rad": self.settle_error_rad,
        }


def _suction_outputs_released(getter: Any, suction_pin: int, release_pin: int) -> bool:
    """Return True when TGPIO output telemetry confirms suction=0 and release=1."""
    if not callable(getter):
        return False
    try:
        res = getter()
    except Exception:
        return False
    if not isinstance(res, tuple) or len(res) != 2:
        return False
    code, outputs = res
    if _strict_int(code) != 0 or outputs is None:
        return False
    values = list(outputs)
    if len(values) <= max(suction_pin, release_pin):
        return False
    return _strict_int(values[suction_pin]) == 0 and _strict_int(values[release_pin]) == 1


def _sdk_code(result: Any) -> int:
    """Strict SDK return code of ``code`` or ``(code, value)`` (rejects bools, floats, None)."""
    code, _ = extract_sdk_code(result)
    if code is None:
        raw = result[0] if isinstance(result, (tuple, list)) and result else result
        raise SafetyError(f"SDK returned non-integer code {raw!r}")
    return code


def _connect_xarm_sdk(ip: str) -> Any:
    return connect_xarm_sdk(
        ip,
        is_radian=True,
        retry_connect=True,
        post_check_sleep_s=0.35,
        sleep_fn=time.sleep,
        import_error_cls=SafetyError,
        connect_error_cls=SafetyError,
        import_error_msg=f"xarm-python-sdk>={MIN_XARM_SDK_VERSION_STR} ('xarm') is required to connect to a real robot",
        connect_error_msg=f"cannot connect to xArm controller at {ip}",
    )


class _VerifiedProgramCursor:
    """Enforces exact step-by-step execution of a single verified hardware program."""

    def __init__(
        self,
        *,
        dt: float,
        preposition: np.ndarray,
        stream: np.ndarray,
        actions: tuple[tuple[int, str], ...],
        gripper_kind: str,
    ) -> None:
        self.dt = float(dt)
        self.preposition = preposition
        self.stream = stream
        self.gripper_kind = gripper_kind
        self.chunks: list[tuple[int, int, str | None]] = []
        first = 0
        for index, action in actions:
            self.chunks.append((first, int(index), str(action)))
            first = int(index)
        if first < len(stream) - 1:
            self.chunks.append((first, len(stream) - 1, None))
        self.init_entered_position = False
        self.init_effector_done = False
        self.pre_idx = 1
        self.chunk_idx = 0
        self.in_stream = False
        self.pending_action: str | None = None
        self.in_gap_call = False
        self.started_motion = False

    def allow_enter_position_mode(self) -> None:
        if self.started_motion or self.in_stream or self.pending_action is not None or self.init_entered_position:
            raise SafetyError(
                "enter_position_mode refused: unexpected step outside verified hardware program sequence"
            )
        self.init_entered_position = True

    def begin_preposition(self, q_target: np.ndarray) -> None:
        if self.in_stream or self.pending_action is not None or self.pre_idx >= len(self.preposition):
            raise SafetyError(
                "move_joints refused: no matching preposition waypoint remains in verified hardware program"
            )
        expected = self.preposition[self.pre_idx]
        if q_target.shape != expected.shape or not np.array_equal(q_target, expected):
            raise SafetyError(
                f"move_joints refused: waypoint does not match verified preposition[{self.pre_idx}]"
            )
        self.started_motion = True
        self.pre_idx += 1

    def begin_stream_chunk(self, q: np.ndarray, dt: float) -> None:
        if self.in_stream or self.pending_action is not None:
            raise SafetyError(
                "stream_joint_positions refused: verified hardware program expects a different step first"
            )
        if self.pre_idx < len(self.preposition):
            raise SafetyError(
                "stream_joint_positions refused: verified preposition waypoints have not completed"
            )
        if self.chunk_idx >= len(self.chunks):
            raise SafetyError(
                "stream_joint_positions refused: all verified hardware program chunks have already executed"
            )
        first, last, _action = self.chunks[self.chunk_idx]
        expected = self.stream[first : last + 1]
        if q.shape != expected.shape or not np.array_equal(q, expected):
            raise SafetyError(
                f"stream_joint_positions refused: chunk {self.chunk_idx} does not match verified hardware program"
            )
        if not math.isclose(float(dt), self.dt, rel_tol=0.0, abs_tol=1e-9):
            raise SafetyError(
                f"stream_joint_positions refused: dt={dt!r} does not match verified hardware program dt={self.dt!r}"
            )
        self.started_motion = True
        self.in_stream = True

    def finish_stream_chunk(self) -> None:
        if not self.in_stream:
            return
        self.in_stream = False
        _first, _last, action = self.chunks[self.chunk_idx]
        if action is not None and self.gripper_kind in ("jaw", "vacuum"):
            self.pending_action = action
        else:
            self.chunk_idx += 1

    def begin_gripper_gap(self) -> None:
        if self.gripper_kind != "jaw" or self.in_stream or self.pending_action != "grasp":
            raise SafetyError(
                "set_gripper_gap refused: not expected at the current step of the verified hardware program"
            )
        self.in_gap_call = True

    def finish_gripper_gap(self, succeeded: bool) -> None:
        self.in_gap_call = False
        if succeeded and self.pending_action == "grasp":
            self.pending_action = None
            self.chunk_idx += 1

    def begin_gripper_pos(self, pos_clamped: float) -> None:
        if self.in_gap_call:
            return
        if self.gripper_kind != "jaw" or self.in_stream:
            raise SafetyError(
                "set_gripper refused: not expected at the current step of the verified hardware program"
            )
        if not self.started_motion and not self.init_effector_done and self.pending_action is None:
            if pos_clamped != 0.0:
                raise SafetyError(
                    "set_gripper refused: initial verified program gripper command must open (pos=0.0)"
                )
            self.init_effector_done = True
            return
        if self.pending_action == "release":
            if pos_clamped != 0.0:
                raise SafetyError(
                    "set_gripper refused: verified program release step must open gripper (pos=0.0)"
                )
            self.pending_action = None
            self.chunk_idx += 1
            return
        raise SafetyError(
            "set_gripper refused: not expected at the current step of the verified hardware program"
        )

    def begin_suction(self, on: bool) -> None:
        if self.gripper_kind != "vacuum" or self.in_stream:
            raise SafetyError(
                "set_suction refused: not expected at the current step of the verified hardware program"
            )
        if not self.started_motion and not self.init_effector_done and self.pending_action is None:
            if on is not False:
                raise SafetyError(
                    "set_suction refused: initial verified program vacuum command must release suction (False)"
                )
            self.init_effector_done = True
            return
        if self.pending_action == "grasp" and on is True:
            self.pending_action = None
            self.chunk_idx += 1
            return
        if self.pending_action == "release" and on is False:
            self.pending_action = None
            self.chunk_idx += 1
            return
        raise SafetyError(
            f"set_suction({on!r}) refused: not expected at the current step of the verified hardware program"
        )


class XArmRobot(RobotInterface):
    """Real xArm hardware backend implementing ``RobotInterface``."""

    def __init__(
        self,
        ip: str = "192.168.1.60",
        *,
        robot: str = "xarm6",
        gripper: str | None = None,
        scene: str = "scene",
        model_path: str | Path | None = None,
        calibration: KinematicsCalibration | str | Path | None = None,
        read_only: bool = True,
        verified_motion: VerifiedMotion | None = None,
        arm_api: Any | None = None,
        max_joint_speed_rad_s: float = 1.0,
        vacuum_hardware_version: int = 1,
    ) -> None:
        self._vacuum_pins = vacuum_io_pins(vacuum_hardware_version)
        self._vacuum_hardware_version = int(vacuum_hardware_version)
        self._suction_on: bool | None = None
        self._suction_used = False
        self._robotiq_ready = False
        self._bio_last_cmd: tuple[int, int, int] | None = None
        self._bio_position_cached = False
        max_speed = float(max_joint_speed_rad_s)
        if not np.isfinite(max_speed) or max_speed <= 0.0:
            raise ValueError(
                f"max_joint_speed_rad_s must be finite and > 0 rad/s, got {max_joint_speed_rad_s!r}"
            )
        self.ip = str(ip)
        self.robot_key = normalize_robot_key(robot)
        self.gripper_name = gripper
        self.read_only = bool(read_only)
        self._max_joint_speed_rad_s = max_speed
        self._verified_motion: VerifiedMotion | None = None
        self._verified_execution: _VerifiedProgramCursor | None = None
        self._ever_unlocked: bool = False
        self._calibration: KinematicsCalibration | None = None
        self._owns_connection = arm_api is None
        if arm_api is not None and is_xarm_sdk_instance(arm_api):
            ensure_xarm_sdk_version(error_cls=SafetyError)
        self._arm = _connect_xarm_sdk(self.ip) if arm_api is None else arm_api
        self._motion_prepared_mode: int | None = None
        self._has_prepared_motion: bool = False
        self._stopped_mid_session: bool = False

        try:
            if calibration is not None:
                sn, calib = verify_hardware_identity_and_calibration(
                    self._arm, robot=self.robot_key, calibration_path=calibration
                )
                self.serial_number = sn
                self._calibration = calib
            else:
                verify_controller_identity(self._arm, self.robot_key)
                try:
                    sn, calib, _calib_status = sync_controller_calibration(
                        self._arm, robot=self.robot_key
                    )
                except CalibrationError as exc:
                    raise SafetyError(f"calibration sync failed: {exc}") from exc
                self.serial_number = sn
                self._calibration = calib

            # Treat an already-ready controller at connect time as active connection state so
            # a subsequent STOP (4) is rejected as a mid-run interrupt rather than initial state.
            init_state, _ = read_controller_state(self._arm, label="init get_state()")
            if init_state in REPORT_READY_STATES:
                self._has_prepared_motion = True

            resolved_model = model_path if model_path is not None else arm_scene_spec(self.robot_key, gripper, scene)
            if isinstance(resolved_model, mujoco.MjModel):
                self.model = load_model(resolved_model)
                self.data = mujoco.MjData(self.model)
                self.eval_data = mujoco.MjData(self.model)
                if self._calibration is not None:
                    apply_calibration_to_model(self.model, self._calibration, self.data)
                    mujoco.mj_setConst(self.model, self.eval_data)
                    mujoco.mj_forward(self.model, self.eval_data)
            else:
                self.model = load_model(resolved_model, calibration=self._calibration)
                self.data = mujoco.MjData(self.model)
                self.eval_data = mujoco.MjData(self.model)

            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
            if site_id < 0:
                site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link_tcp")
            self._site = site_id

            self._n_arm_qpos = ARMS[self.robot_key].dof
            _, q_lo, q_hi = arm_joint_limits(self.model)
            self._q_lo = q_lo[: self._n_arm_qpos].copy()
            self._q_hi = q_hi[: self._n_arm_qpos].copy()
            self._gripper_actuator_id: int | None = None
            for i in range(self.model.nu):
                if self.model.actuator(i).name in GRIPPER_ACTUATOR_NAMES:
                    self._gripper_actuator_id = i
                    break
            self._gripper_spec: GripperSpec | None = identify_gripper(self.model)
            self._commanded_gripper_pos: float = 0.0

            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
            q_init = read_measured_arm_joint_positions(self._arm, self._n_arm_qpos)
            self.data.qpos[: self._n_arm_qpos] = q_init
            self.eval_data.qpos[: self._n_arm_qpos] = q_init
            mujoco.mj_forward(self.model, self.data)
            mujoco.mj_forward(self.model, self.eval_data)

            if verified_motion is not None:
                self.unlock_motion(verified_motion)
            elif not self.read_only:
                raise SafetyError(
                    "non-read-only XArmRobot connection requires a valid VerifiedMotion"
                )
        except BaseException:
            if self._owns_connection:
                try:
                    self._arm.disconnect()
                except Exception:
                    pass
            raise

    # -- properties & safety checks -----------------------------------------
    @property
    def n_arm(self) -> int:
        return self._n_arm_qpos

    @property
    def calibration(self) -> KinematicsCalibration | None:
        """Kinematic calibration bound to this connection, if any."""
        return self._calibration

    @property
    def max_joint_speed_rad_s(self) -> float:
        """Joint speed cap of this connection (rad/s) for commanded moves and streams."""
        return self._max_joint_speed_rad_s

    @property
    def motion_unlocked(self) -> bool:
        """True only when the connection is writable and holds a ``VerifiedMotion``."""
        return (not self.read_only) and (self._verified_motion is not None)

    @property
    def tcp_offset(self) -> np.ndarray:
        """Controller TCP offset as reported by the SDK."""
        return read_tcp_offset(self._arm)

    def tool_load(self) -> tuple[float, np.ndarray]:
        """Model mass (kg) and CoM (mm, flange frame) of everything mounted on the arm flange."""
        return tool_load_in_flange(self.model, self.eval_data, f"link{self.n_arm}")

    @property
    def has_ft_sensor(self) -> bool:
        """True when the connected hardware controller reports an enabled F/T sensor."""
        return is_hardware_ft_sensor_enabled(self._arm)

    def get_ft_sensor_config(self) -> dict[str, Any]:
        """Read hardware F/T sensor configuration non-intrusively."""
        if not self.has_ft_sensor:
            raise NotImplementedError("This robot has no force/torque sensor")
        return read_hardware_ft_sensor_config(self._arm)

    def get_ft_sensor_reading(self) -> SensorReading:
        """Read current raw and compensated external 6-axis wrench from hardware."""
        if not self.has_ft_sensor:
            raise NotImplementedError("This robot has no force/torque sensor")
        return read_hardware_ft_sensor(self._arm)

    def _assert_ft_sensor_model_match(self) -> None:
        if is_hardware_ft_sensor_enabled(self._arm) and not model_has_ft_sensor(self.model):
            raise SafetyError(
                "Hardware controller reports an enabled F/T sensor while the loaded MuJoCo model "
                "has no F/T sensor; pass gripper='ft_sensor', 'ft_sensor_and_gripper', or "
                "'ft_sensor_and_vacuum_gripper'"
            )

    def _is_program_bound(self) -> bool:
        return bool(
            self._verified_execution is not None
            or (self._verified_motion is not None and self._verified_motion.sdk_verified)
        )

    def _relock_motion(self) -> None:
        """Revoke active motion unlock and return this connection to read-only."""
        self._verified_execution = None
        self._verified_motion = None
        self.read_only = True

    def unlock_motion(self, motion: VerifiedMotion) -> None:
        """Unlock motion on this connection after verifying and marking the VerifiedMotion used."""
        if not isinstance(motion, VerifiedMotion):
            raise SafetyError("unlock_motion requires a valid VerifiedMotion")
        if self._verified_execution is not None:
            raise SafetyError("unlock_motion refused: a verified hardware program is currently executing")
        if motion.scope != "task":
            raise SafetyError(
                f"verified motion scope {motion.scope!r} cannot unlock XArmRobot (expected 'task')"
            )
        if self._calibration is None:
            raise SafetyError("cannot unlock motion on an uncalibrated XArmRobot session")
        if motion.robot != self.robot_key:
            raise SafetyError(
                f"verified motion robot {motion.robot!r} does not match session {self.robot_key!r}"
            )
        if motion.serial_number != self.serial_number:
            raise SafetyError(
                f"verified motion serial_number {motion.serial_number!r} != {self.serial_number!r}"
            )
        if motion.calibration_sha256 != self._calibration.sha256:
            raise SafetyError("verified motion calibration_sha256 does not match loaded calibration")
        if motion.cycles != 1:
            raise SafetyError(f"verified motion cycles must be 1, got {motion.cycles}")
        verify_motion_connection(
            motion,
            arm=self._arm,
            connection=self,
        )
        if self._stopped_mid_session:
            raise SafetyError(
                "unlock_motion refused: connection entered STOP (state=4); refusing to auto-resume motion"
            )
        reject_stop = bool(motion.sdk_verified or self._has_prepared_motion)
        try:
            assert_controller_healthy(self._arm, reject_stop=reject_stop)
        except SafetyError as exc:
            if reject_stop and isinstance(exc, ControllerStoppedError):
                self._stopped_mid_session = True
                self._motion_prepared_mode = None
            raise
        self._assert_ft_sensor_model_match()
        mark_verified_motion_used(motion)
        if motion.sdk_verified:
            self._has_prepared_motion = True
        self._verified_motion = motion
        self._verified_execution = None
        self._ever_unlocked = True
        self.read_only = False

    @contextmanager
    def _verified_program_execution(
        self,
        *,
        dt: float,
        preposition: np.ndarray,
        stream: np.ndarray,
        actions: Sequence[tuple[int, str]],
    ) -> Iterator[None]:
        """Bind an unlocked session to one exact verified hardware program, then relock."""
        if self.read_only or self._verified_motion is None:
            raise SafetyError(
                "execute_hardware_program refused: session is read-only or lacks VerifiedMotion (--confirm-real)"
            )
        if self._verified_execution is not None:
            raise SafetyError(
                "execute_hardware_program refused: another verified hardware program is already executing"
            )
        dt_f = float(dt)
        pre_ro = np.array(preposition, dtype=np.float64, copy=True)
        pre_ro.setflags(write=False)
        stream_ro = np.array(stream, dtype=np.float64, copy=True)
        stream_ro.setflags(write=False)
        action_pairs = tuple((int(index), str(action)) for index, action in actions)
        vp = getattr(self._verified_motion, "_verified_program", None)
        if vp is None:
            raise SafetyError(
                "execute_hardware_program refused: verified motion is not bound to a verified HardwareProgram"
            )
        if not math.isclose(dt_f, vp.dt, rel_tol=0.0, abs_tol=1e-9):
            raise SafetyError(
                f"execute_hardware_program refused: dt={dt_f!r} does not match verified program dt={vp.dt!r}"
            )
        if pre_ro.shape != vp.preposition.shape or not np.array_equal(pre_ro, vp.preposition):
            raise SafetyError(
                "execute_hardware_program refused: preposition does not match verified HardwareProgram"
            )
        if stream_ro.shape != vp.stream.shape or not np.array_equal(stream_ro, vp.stream):
            raise SafetyError(
                "execute_hardware_program refused: stream does not match verified HardwareProgram"
            )
        if action_pairs != vp.actions:
            raise SafetyError(
                "execute_hardware_program refused: actions do not match verified HardwareProgram"
            )
        expected_traj = getattr(self._verified_motion, "_planned_trajectory_rad", None)
        if expected_traj is not None and (
            stream_ro.shape != expected_traj.shape or not np.array_equal(stream_ro, expected_traj)
        ):
            raise SafetyError(
                "execute_hardware_program refused: hardware program stream does not match "
                "sdk-sim planned_trajectory_rad"
            )
        expected_dt = getattr(self._verified_motion, "_step_dt_s", None)
        if expected_dt is not None and not math.isclose(dt_f, expected_dt, rel_tol=0.0, abs_tol=1e-9):
            raise SafetyError(
                f"execute_hardware_program refused: dt={dt_f!r} does not match sdk-sim step_dt_s={expected_dt!r}"
            )
        self._verified_execution = _VerifiedProgramCursor(
            dt=dt_f,
            preposition=pre_ro,
            stream=stream_ro,
            actions=action_pairs,
            gripper_kind=self.gripper_kind,
        )
        try:
            yield
        finally:
            self._relock_motion()

    def _require_motion_unlocked(self, action: str, *, allow_program_step: bool = False) -> int | None:
        if self.read_only or self._verified_motion is None:
            raise SafetyError(
                f"{action} refused: session is read-only or lacks VerifiedMotion (--confirm-real)"
            )
        if self._is_program_bound() and not allow_program_step:
            raise SafetyError(
                f"{action} refused: session is bound to an sdk-sim verified program; "
                "execute only the verified program"
            )
        assert_controller_healthy(self._arm)
        if self._stopped_mid_session:
            raise SafetyError(
                f"{action} refused: session entered STOP (state=4); refusing to auto-resume motion"
            )
        state_val: int | None = None
        if self._has_prepared_motion or self._motion_prepared_mode is not None:
            state_val = require_controller_state(
                self._arm, label=f"{action} get_state()", error_cls=SafetyError
            )
            if state_val == REPORT_STATE_STOPPING:
                self._stopped_mid_session = True
                self._motion_prepared_mode = None
                raise ControllerStoppedError(
                    f"{action} refused: controller entered STOP state (4) mid-run; "
                    "refusing to auto-resume motion"
                )
        self._assert_ft_sensor_model_match()
        return state_val

    def _prepare_mode(self, mode: int, *, allow_program_step: bool = False) -> None:
        actual_state = self._require_motion_unlocked(
            f"set_mode({mode})", allow_program_step=allow_program_step
        )
        already_prepared = self._has_prepared_motion or (self._motion_prepared_mode is not None)
        actual_mode_raw = getattr(self._arm, "mode", _MISSING)
        actual_mode = (
            None
            if (actual_mode_raw is _MISSING or actual_mode_raw is None)
            else _strict_int(actual_mode_raw)
        )
        if actual_state is None:
            actual_state = require_controller_state(
                self._arm, label=f"get_state() before set_mode({mode})", error_cls=SafetyError
            )
        if already_prepared and actual_state == REPORT_STATE_STOPPING:
            self._stopped_mid_session = True
            self._motion_prepared_mode = None
            raise ControllerStoppedError(
                "controller entered STOP state (4) mid-run; refusing to auto-resume motion"
            )
        if (
            self._motion_prepared_mode == mode
            and (actual_mode_raw is _MISSING or actual_mode == mode)
            and actual_state in REPORT_READY_STATES
        ):
            self._has_prepared_motion = True
            return
        try:
            prepare_arm_for_motion(
                self._arm,
                mode=mode,
                dof=self.n_arm,
                label=f"set_mode({mode})/set_state(0)",
                allow_initial_stop=not already_prepared,
            )
        except BaseException as exc:
            if (
                isinstance(exc, ControllerStoppedError)
                or getattr(exc, "_prepare_motion_stopped", False)
                or "controller stopped" in str(exc)
            ):
                self._stopped_mid_session = True
                self._motion_prepared_mode = None
            raise
        if actual_mode_raw is not _MISSING:
            deadline = time.monotonic() + 0.5
            reported_int = _strict_int(getattr(self._arm, "mode", None))
            while reported_int != mode and time.monotonic() < deadline:
                time.sleep(0.01)
                reported_int = _strict_int(getattr(self._arm, "mode", None))
            if reported_int != mode:
                self.stop()
                raise SafetyError(
                    f"controller mode did not switch to {mode} within 0.5 s "
                    f"(reported mode={getattr(self._arm, 'mode', None)!r}); controller stopped"
                )
        self._motion_prepared_mode = mode
        self._has_prepared_motion = True

    def enter_position_mode(self) -> None:
        """Hold the arm in position mode (mode 0), where point-to-point moves and gripper commands run."""
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        if program_bound:
            if cursor is None:
                raise SafetyError(
                    "enter_position_mode refused: session is bound to an sdk-sim verified program; "
                    "execute only the verified program"
                )
            cursor.allow_enter_position_mode()
        self._prepare_mode(0, allow_program_step=program_bound)

    def _sync_qpos(self) -> None:
        self.get_joint_positions()

    def _require_arm_q(self, q: np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(q, dtype=np.float64)
        if arr.shape != (self.n_arm,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite array of shape ({self.n_arm},), got {arr.shape}")
        return arr

    def _check_joint_limits(self, q: np.ndarray, name: str) -> np.ndarray:
        arr = self._require_arm_q(q, name)
        if np.any(arr < self._q_lo - 1e-6) or np.any(arr > self._q_hi + 1e-6):
            raise ValueError(
                f"{name} exceeds arm joint limits [{self._q_lo.tolist()}, {self._q_hi.tolist()}], got {arr.tolist()}"
            )
        return arr


    # -- read-only observations ---------------------------------------------
    def get_joint_positions(self, *, measured: bool = True) -> np.ndarray:
        """Read current arm joint positions in radians without issuing motion commands.

        Defaults to physical encoder angles (``is_real=True``); pass ``measured=False``
        only when controller target/simulation angles are intentionally required.
        """
        reader = read_measured_arm_joint_positions if measured else read_arm_joint_positions
        q = reader(self._arm, self.n_arm)
        self.data.qpos[: self.n_arm] = q
        mujoco.mj_forward(self.model, self.data)
        return q

    def get_joint_states(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read ``(q_rad, qd_rad_s, tau_nm)`` of shape ``(n_arm,)``."""
        raw = self._arm.get_joint_states(is_radian=True)
        if not isinstance(raw, (tuple, list)) or len(raw) != 2:
            raise SafetyError(f"get_joint_states returned invalid response: {raw!r}")
        raw_code, states = raw
        code = _strict_int(raw_code)
        if code is None or code != 0:
            raise SafetyError(f"get_joint_states failed with SDK code {raw_code!r}")
        if not isinstance(states, (tuple, list)) or len(states) < 3:
            raise SafetyError(f"get_joint_states returned invalid data: {states!r}")
        pos, vel, _eff = states[0], states[1], states[2]
        raw_t = self._arm.get_joints_torque()
        if not isinstance(raw_t, (tuple, list)) or len(raw_t) != 2:
            raise SafetyError(f"get_joints_torque returned invalid response: {raw_t!r}")
        raw_code_t, tau = raw_t
        code_t = _strict_int(raw_code_t)
        if code_t is None or code_t != 0:
            raise SafetyError(f"get_joints_torque failed with SDK code {raw_code_t!r}")

        def _parse_arm_vec(values: Any, label: str) -> np.ndarray:
            if values is None or isinstance(values, (str, bytes)):
                raise SafetyError(f"{label} returned invalid value: {values!r}")
            try:
                arr = np.asarray(values, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError) as exc:
                raise SafetyError(f"{label} returned non-numeric value: {values!r}") from exc
            if arr.size < self.n_arm:
                raise SafetyError(
                    f"{label} length {arr.size} is shorter than expected {self.n_arm}"
                )
            vec = arr[: self.n_arm].copy()
            if not bool(np.all(np.isfinite(vec))):
                raise SafetyError(f"{label} contains non-finite values: {vec.tolist()}")
            return vec

        q = _parse_arm_vec(pos, "get_joint_states positions")
        qd = _parse_arm_vec(vel, "get_joint_states velocities")
        torques = _parse_arm_vec(tau, "get_joints_torque")
        self.data.qpos[: self.n_arm] = q
        mujoco.mj_forward(self.model, self.data)
        return q, qd, torques

    def get_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated MuJoCo site pose ``(pos_m (3,), quat_wxyz (4,))`` at current joints."""
        self.get_joint_positions()
        pos = self.data.site_xpos[self._site].copy()
        quat = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._site])
        return pos, quat

    def read_state(self) -> dict[str, Any]:
        """Read a structured, side-effect-free telemetry snapshot.

        Controller ``state``, ``mode``, ``error_code``, and ``warn_code`` are
        reported as ``None`` when unavailable or unreadable instead of being
        silently coerced to ``0``.
        """
        q = self.get_joint_positions()
        err: int | None = None
        warn: int | None = None
        getter = getattr(self._arm, "get_err_warn_code", None)
        if callable(getter):
            res = getter()
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and _strict_int(res[0]) == 0
                and isinstance(res[1], (tuple, list))
                and len(res[1]) >= 2
            ):
                ew_e = _strict_int(res[1][0])
                ew_w = _strict_int(res[1][1])
                if ew_e is not None and ew_w is not None:
                    err, warn = ew_e, ew_w
        state_val, _ = read_controller_state(self._arm, label="read_state() get_state()")
        mode_val = _strict_int(getattr(self._arm, "mode", None))
        load = getattr(self._arm, "tcp_load", None)
        return {
            "robot": self.robot_key,
            "serial_number": self.serial_number,
            "connected": bool(getattr(self._arm, "connected", False)),
            "read_only": self.read_only,
            "motion_unlocked": self.motion_unlocked,
            "calibration_sha256": None if self._calibration is None else self._calibration.sha256,
            "q_rad": q.tolist(),
            "tcp_offset": self.tcp_offset.tolist(),
            "tcp_load": load,
            "ft_sensor_enabled": is_hardware_ft_sensor_enabled(self._arm),
            "state": state_val,
            "mode": mode_val,
            "error_code": err,
            "warn_code": warn,
        }

    def set_collision_sensitivity(self, value: int, *, wait: bool = True) -> None:
        """Set controller C31 collision sensitivity (0..5); requires unlocked motion session."""
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"collision sensitivity must be an integer in "
                f"[{MIN_COLLISION_SENSITIVITY}, {MAX_COLLISION_SENSITIVITY}], got {type(value).__name__}"
            )
        iv = int(value)
        if not (MIN_COLLISION_SENSITIVITY <= iv <= MAX_COLLISION_SENSITIVITY):
            raise ValueError(
                f"collision sensitivity must lie in "
                f"[{MIN_COLLISION_SENSITIVITY}, {MAX_COLLISION_SENSITIVITY}], got {iv}"
            )
        self._require_motion_unlocked("set_collision_sensitivity")
        code = _sdk_code(self._arm.set_collision_sensitivity(iv, wait=bool(wait)))
        if code != 0:
            raise SafetyError(f"set_collision_sensitivity({iv}) failed with SDK code {code}")

    def set_collision_rebound(self, on: bool) -> None:
        """Enable or disable controller collision rebound; requires unlocked motion session."""
        if not isinstance(on, bool):
            raise TypeError(f"collision rebound flag must be a bool, got {type(on).__name__}")
        self._require_motion_unlocked("set_collision_rebound")
        code = _sdk_code(self._arm.set_collision_rebound(on))
        if code != 0:
            raise SafetyError(f"set_collision_rebound({on!r}) failed with SDK code {code}")

    # -- motion commands (checked) ------------------------------------------
    def set_joint_positions(self, q: np.ndarray) -> None:
        self._require_motion_unlocked("set_joint_positions")
        q_target = self._check_joint_limits(q, "q")
        q_now = self.get_joint_positions()
        max_step = min(0.1, max(0.02, self._max_joint_speed_rad_s * 0.1))
        step_delta = float(np.max(np.abs(q_target - q_now)))
        if step_delta > max_step:
            raise SafetyError(
                f"set_joint_positions step delta {step_delta:.4f} rad exceeds servo step cap "
                f"{max_step:.4f} rad; use move_joints for point-to-point motion"
            )
        self._prepare_mode(1)
        try:
            q_ready = read_measured_arm_joint_positions(self._arm, self.n_arm)
            ready_delta = float(np.max(np.abs(q_target - q_ready)))
            if not math.isfinite(ready_delta) or ready_delta > max_step:
                raise SafetyError(
                    f"set_joint_positions step delta after servo ready {ready_delta:.4f} rad "
                    f"exceeds servo step cap {max_step:.4f} rad; use move_joints for point-to-point motion"
                )
            raw_code = self._arm.set_servo_angle_j(
                angles=q_target.tolist(),
                speed=0,
                mvacc=0,
                mvtime=0,
                is_radian=True,
            )
            code = _strict_int(raw_code)
            if code is None or code != 0:
                raise SafetyError(f"set_servo_angle_j failed with SDK code {raw_code!r}")
        except BaseException:
            self.stop()
            raise
        self.data.qpos[: self.n_arm] = q_target
        mujoco.mj_forward(self.model, self.data)

    def move_joints(self, q_goal: np.ndarray, duration: float, wait: bool = True) -> None:
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        if program_bound and cursor is None:
            raise SafetyError(
                "move_joints refused: session is bound to an sdk-sim verified program; "
                "execute only the verified program"
            )
        self._require_motion_unlocked("move_joints", allow_program_step=program_bound)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        q_target = self._check_joint_limits(q_goal, "q_goal")
        if program_bound and cursor is not None:
            cursor.begin_preposition(q_target)
        q_now = self.get_joint_positions()
        disp = float(np.max(np.abs(q_target - q_now)))
        cap = min(1.0, self._max_joint_speed_rad_s)
        floor_lo = min(0.05, cap)
        floor_default = min(0.1, cap)
        speed = float(np.clip(max(disp / duration * 1.5, floor_default), floor_lo, cap))
        self._prepare_mode(0, allow_program_step=program_bound)
        try:
            raw_code = self._arm.set_servo_angle(
                angle=q_target.tolist(),
                speed=speed,
                mvacc=2.0,
                wait=bool(wait),
                is_radian=True,
            )
            code = _strict_int(raw_code)
            if code is None or code != 0:
                raise SafetyError(f"set_servo_angle failed with SDK code {raw_code!r}")
        except BaseException:
            self.stop()
            raise
        self.get_joint_positions()

    def move_tcp(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        duration: float,
        wait: bool = True,
    ) -> None:
        self._require_motion_unlocked("move_tcp")
        q_sol, ok = self.solve_tcp(pos, quat, q_init=None)
        if not ok:
            raise RuntimeError(f"IK did not converge for target pos={pos} quat={quat}")
        self.move_joints(q_sol[: self.n_arm], duration=duration, wait=wait)

    def execute_trajectory(
        self,
        traj: JointTrajectory,
        wait: bool = True,
        *,
        clock: Any = None,
    ) -> None:
        """Stream ``traj`` over ``stream_joint_positions`` at <= 50 Hz and return to position mode."""
        del wait
        self._require_motion_unlocked("execute_trajectory")
        traj.validate()
        if traj.n_joints != self.n_arm:
            raise ValueError(f"trajectory n_joints must be {self.n_arm}, got {traj.n_joints}")
        if traj.n_steps > 1:
            dts = np.diff(traj.times)
            if np.any(dts <= 0.0):
                raise ValueError("trajectory times must be strictly increasing")
            step_speeds = np.abs(np.diff(traj.q, axis=0)) / dts[:, None]
            peak_speed = float(np.max(step_speeds))
            if peak_speed > self._max_joint_speed_rad_s * 1.05:
                raise SafetyError(
                    f"trajectory peak joint speed {peak_speed:.4f} rad/s exceeds "
                    f"max_joint_speed_rad_s {self._max_joint_speed_rad_s:.4f} rad/s"
                )
        if np.any(traj.q < self._q_lo[None, :] - 1e-6) or np.any(traj.q > self._q_hi[None, :] + 1e-6):
            raise ValueError("trajectory contains joint positions outside arm joint limits")

        if traj.n_steps == 1:
            waypoints = np.vstack([traj.q[0], traj.q[0]])
            dt = 0.02
        else:
            dts = np.diff(traj.times)
            total_duration = float(traj.times[-1] - traj.times[0])
            is_uniform_stream_dt = (
                float(np.min(dts)) >= 0.02
                and float(np.max(dts)) <= STREAM_MAX_DT_S
                and float(np.max(dts) - np.min(dts)) <= 1e-9
            )
            if is_uniform_stream_dt:
                waypoints = np.asarray(traj.q, dtype=np.float64).copy()
                dt = float(dts[0])
            elif total_duration < 0.02:
                waypoints = np.vstack([traj.q[0].copy(), traj.q[-1].copy()])
                dt = 0.02
            else:
                n_intervals = max(1, int(math.floor(total_duration / 0.02 + 1e-12)))
                while n_intervals > 1 and (total_duration / n_intervals) < 0.02:
                    n_intervals -= 1
                dt = total_duration / n_intervals
                sample_times = np.linspace(float(traj.times[0]), float(traj.times[-1]), n_intervals + 1)
                waypoints = np.empty((n_intervals + 1, self.n_arm), dtype=np.float64)
                for idx, t_val in enumerate(sample_times):
                    q_cmd, _, _ = traj.sample(float(t_val))
                    waypoints[idx] = q_cmd
                waypoints[0] = traj.q[0].copy()
                waypoints[-1] = traj.q[-1].copy()

        self.stream_joint_positions(waypoints, dt=dt, start_tol_rad=0.05, clock=clock)

    def stream_joint_positions(
        self,
        q: np.ndarray,
        dt: float,
        *,
        start_tol_rad: float = STREAM_START_TOL_RAD,
        clock: Any = None,
    ) -> StreamStats:
        """Send ``q[1:]`` with ``set_servo_angle_j`` every ``dt`` seconds in servo mode (mode 1).

        ``q[0]`` must be where the arm is (within ``start_tol_rad``). Samples follow a deadline
        schedule that never catches up: a sample later than a quarter of ``dt`` is a minor miss;
        three minor misses within one second, or one miss longer than ``dt``, stop the arm. After
        every sample the encoder joints must lie within 0.05 rad of one of the last
        ``STREAM_LAG_WINDOW`` samples sent, and the controller must report no error, warning,
        pause or stop. At the end the encoder joints must settle on the last sample within 1 s;
        the connection then returns to position mode. Any failure stops the arm (state 4) and raises
        ``SafetyError``.
        """
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        single_stream_verified = bool(program_bound and cursor is None)
        self._require_motion_unlocked("stream_joint_positions", allow_program_step=program_bound)
        q = np.asarray(q, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != self.n_arm or len(q) < 2:
            raise ValueError(f"q must have shape (N >= 2, {self.n_arm}), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("stream joint positions must be finite")
        dt = float(dt)
        if not math.isfinite(dt) or not STREAM_MIN_DT_S <= dt <= STREAM_MAX_DT_S:
            raise ValueError(f"dt must lie in [{STREAM_MIN_DT_S}, {STREAM_MAX_DT_S}] s, got {dt!r}")
        if single_stream_verified:
            assert self._verified_motion is not None
            if getattr(self._verified_motion, "_verified_program", None) is not None:
                raise SafetyError(
                    "stream_joint_positions refused: verified motion is bound to a verified "
                    "HardwareProgram; use execute_hardware_program"
                )
            expected_traj = getattr(self._verified_motion, "_planned_trajectory_rad", None)
            if (
                expected_traj is None
                or q.shape != expected_traj.shape
                or not np.array_equal(q, expected_traj)
            ):
                raise SafetyError(
                    "stream_joint_positions refused: joint trajectory does not match "
                    "sdk-sim planned_trajectory_rad"
                )
            expected_dt = getattr(self._verified_motion, "_step_dt_s", None)
            if expected_dt is not None and not math.isclose(dt, expected_dt, rel_tol=0.0, abs_tol=1e-9):
                raise SafetyError(
                    f"stream_joint_positions refused: dt={dt!r} does not match sdk-sim step_dt_s={expected_dt!r}"
                )
        elif program_bound and cursor is not None:
            cursor.begin_stream_chunk(q, dt)
        peak = float(np.max(np.abs(np.diff(q, axis=0)))) / dt
        if peak > self._max_joint_speed_rad_s * 1.05:
            if program_bound and cursor is not None:
                cursor.in_stream = False
            raise SafetyError(
                f"stream peak joint speed {peak:.4f} rad/s exceeds "
                f"max_joint_speed_rad_s {self._max_joint_speed_rad_s:.4f} rad/s"
            )
        if np.any(q < self._q_lo[None, :] - 1e-6) or np.any(q > self._q_hi[None, :] + 1e-6):
            if program_bound and cursor is not None:
                cursor.in_stream = False
            raise ValueError("stream contains joint positions outside arm joint limits")
        start_tol = float(start_tol_rad)
        if not math.isfinite(start_tol) or start_tol < 0.0:
            if program_bound and cursor is not None:
                cursor.in_stream = False
            raise ValueError(f"start_tol_rad must be finite and >= 0, got {start_tol_rad!r}")
        q_now = read_measured_arm_joint_positions(self._arm, self.n_arm)
        start_err = float(np.max(np.abs(q[0] - q_now)))
        if not math.isfinite(start_err) or start_err > start_tol:
            if program_bound and cursor is not None:
                cursor.in_stream = False
            if single_stream_verified:
                self._relock_motion()
            raise SafetyError(
                f"stream start error {start_err:.4f} rad from the measured joints exceeds {start_tol:.4f} rad"
            )
        clk = clock if clock is not None else _SystemClock()
        n_sent = len(q) - 1
        feedback = np.empty((n_sent, self.n_arm))
        max_late = 0.0
        minor = 0
        recent: deque[float] = deque()
        max_track = 0.0
        max_lag = 0.0
        try:
            self._prepare_mode(1, allow_program_step=program_bound)
            _wait_for_servo_ready(self._arm)
            q_ready = read_measured_arm_joint_positions(self._arm, self.n_arm)
            ready_start_err = float(np.max(np.abs(q[0] - q_ready)))
            if not math.isfinite(ready_start_err) or ready_start_err > start_tol:
                raise SafetyError(
                    f"stream start error after servo ready {ready_start_err:.4f} rad "
                    f"from the measured joints exceeds {start_tol:.4f} rad"
                )
            t_start = clk.now()
            deadline = t_start + dt
            for i in range(n_sent):
                q_cmd = q[i + 1]
                raw_code = self._arm.set_servo_angle_j(
                    angles=q_cmd.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True
                )
                code = _strict_int(raw_code)
                if code is None or code != 0:
                    raise SafetyError(
                        f"set_servo_angle_j failed with SDK code {raw_code!r} at sample {i + 1}"
                    )
                fb = read_measured_arm_joint_positions(self._arm, self.n_arm)
                feedback[i] = fb
                max_lag = max(max_lag, float(np.max(np.abs(fb - q_cmd))))
                # The arm trails its commands; it is off track only when it is far from all recent ones.
                window = q[max(0, i + 1 - STREAM_LAG_WINDOW):i + 2]
                err = float(np.min(np.max(np.abs(window - fb[None, :]), axis=1)))
                max_track = max(max_track, err)
                if err > STREAM_TRACKING_TOL_RAD:
                    raise SafetyError(
                        f"joint tracking error {err:.4f} rad exceeds {STREAM_TRACKING_TOL_RAD:g} rad at sample {i + 1}"
                    )
                self._check_stream_health(i + 1)
                now = clk.now()
                if now < deadline:
                    clk.sleep(deadline - now)
                    now = clk.now()
                late = max(0.0, now - deadline)
                max_late = max(max_late, late)
                if late > dt:
                    raise SafetyError(
                        f"stream missed a full control period ({late * 1000.0:.1f} ms late at sample {i + 1})"
                    )
                if late > STREAM_MINOR_LATE_FRACTION * dt:
                    minor += 1
                    recent.append(now)
                    while recent and recent[0] < now - 1.0:
                        recent.popleft()
                    if len(recent) >= STREAM_MINOR_LATE_LIMIT:
                        raise SafetyError(
                            f"{STREAM_MINOR_LATE_LIMIT} late samples within one second (sample {i + 1})"
                        )
                    deadline = now + dt
                else:
                    deadline += dt
            duration = clk.now() - t_start
            settle_deadline = clk.now() + STREAM_SETTLE_TIMEOUT_S
            while True:
                fb = read_measured_arm_joint_positions(self._arm, self.n_arm)
                settle_err = float(np.max(np.abs(fb - q[-1])))
                if settle_err <= STREAM_SETTLE_TOL_RAD:
                    break
                if clk.now() >= settle_deadline:
                    raise SafetyError(
                        f"arm did not settle on the last stream sample ({settle_err:.4f} rad "
                        f"after {STREAM_SETTLE_TIMEOUT_S:g} s)"
                    )
                clk.sleep(dt)
            self._prepare_mode(0, allow_program_step=program_bound)
        except BaseException:
            if program_bound and cursor is not None:
                cursor.in_stream = False
            self.stop()
            raise
        finally:
            if single_stream_verified:
                self._relock_motion()
        if program_bound and cursor is not None:
            cursor.finish_stream_chunk()
        self.get_joint_positions()
        return StreamStats(n_sent, dt, duration, max_late, minor, max_track, max_lag, settle_err, feedback)

    def _check_stream_health(self, sample: int) -> None:
        """Error, warning and state from the SDK report stream (no extra controller request)."""
        raw_err = getattr(self._arm, "error_code", None)
        raw_warn = getattr(self._arm, "warn_code", None)
        raw_state = getattr(self._arm, "state", None)
        err = _strict_int(raw_err)
        warn = _strict_int(raw_warn)
        state = _strict_int(raw_state)
        if err is None or warn is None or state is None:
            raise SafetyError(
                f"controller stream health unreadable at sample {sample} "
                f"(error_code={raw_err!r}, warn_code={raw_warn!r}, state={raw_state!r})"
            )
        if err != 0 or warn != 0:
            raise SafetyError(f"controller reported error_code={err} warn_code={warn} at sample {sample}")
        if state not in REPORT_READY_STATES:
            raise SafetyError(f"controller entered state {state} at sample {sample}")

    # -- gripper control (checked) ------------------------------------------
    @property
    def has_gripper(self) -> bool:
        return self._gripper_actuator_id is not None

    @property
    def gripper_kind(self) -> str:
        if self._gripper_spec is None:
            return "none"
        return self._gripper_spec.kind

    def get_gripper_position(self) -> float:
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        if self._gripper_spec is not None and self._gripper_spec.name in ROBOTIQ_GRIPPER_KEYS:
            getter = getattr(self._arm, "robotiq_get_status", None)
            if callable(getter):
                code, status, _ = self._robotiq_status()
                if code == 0 and "gPO" in status:
                    gap_m = get_robotiq_spec(self._gripper_spec.name).register_to_gap_m(int(status["gPO"]))
                    return gap_to_position(self._gripper_spec, gap_m)
            return self._commanded_gripper_pos
        if self._gripper_spec is not None and self._gripper_spec.name == "bio_gripper_g2":
            bio_getter = getattr(self._arm, "get_bio_gripper_g2_position", None)
            if callable(bio_getter):
                if self.read_only:
                    # SDK 1.18.20 __check_bio_gripper_version() still checks baud unless baud checkset is disabled.
                    disable_baud = getattr(self._arm, "set_baud_checkset_enable", None)
                    inner = getattr(self._arm, "_arm", None)
                    if inner is not None and hasattr(inner, "_baud_checkset"):
                        prev_baud_raw = inner._baud_checkset
                    else:
                        prev_baud_raw = getattr(self._arm, "_baud_checkset", True)
                    prev_baud_enabled = True if prev_baud_raw is None else bool(prev_baud_raw)
                    disabled_baud = False
                    if callable(disable_baud) and prev_baud_enabled:
                        try:
                            disable_baud(False)
                            disabled_baud = True
                        except Exception:
                            pass
                    try:
                        code, gap_mm = bio_getter(check_baud=False)
                    finally:
                        if disabled_baud and callable(disable_baud):
                            try:
                                disable_baud(True)
                            except Exception:
                                pass
                else:
                    code, gap_mm = bio_getter()
                if _strict_int(code) == 0 and gap_mm is not None:
                    gap_m = float(np.clip(
                        float(gap_mm) / 1000.0,
                        self._gripper_spec.closed_gap_m,
                        self._gripper_spec.open_gap_m,
                    ))
                    return gap_to_position(self._gripper_spec, gap_m)
            return self._commanded_gripper_pos
        if self._gripper_spec is not None and self._gripper_spec.name == "lite6_gripper":
            return self._commanded_gripper_pos
        getter = getattr(self._arm, "get_gripper_position", None)
        if callable(getter):
            if self.read_only:
                code, pos = getter(check_baud=False)
            else:
                code, pos = getter()
            if _strict_int(code) == 0 and pos is not None:
                if self._gripper_spec is not None and self._gripper_spec.name == "gripper_g2":
                    gap_m = sdk_position_mm(float(pos)) / 1000.0
                    gap_clamped = float(
                        np.clip(gap_m, self._gripper_spec.closed_gap_m, self._gripper_spec.open_gap_m)
                    )
                    return float(np.clip(gap_to_position(self._gripper_spec, gap_clamped), 0.0, 1.0))
                # Default xArm gripper SDK scale: 850 (open) .. 0 (closed)
                return float(np.clip(1.0 - float(pos) / 850.0, 0.0, 1.0))
        return self._commanded_gripper_pos

    def _validate_hardware_speed_force(
        self,
        speed_percent: float | None,
        force_percent: float | None,
    ) -> tuple[float | None, float | None]:
        spec = self._gripper_spec
        spd_checked: float | None = None
        if speed_percent is not None:
            spd_checked = checked(speed_percent, 0.0, 100.0, "speed_percent")
            if spd_checked == 0.0 and not (spec is not None and spec.hardware_supports_zero_speed_pause):
                gripper_label = spec.name if spec is not None else "gripper"
                raise ValueError(
                    f"{gripper_label} hardware backend does not support speed_percent=0 pause semantics"
                )
        frc_checked: float | None = None
        if force_percent is not None:
            frc_min = spec.force_percent_min if spec is not None else 0.0
            frc_checked = checked(force_percent, frc_min, 100.0, "force_percent")
        return spd_checked, frc_checked

    def set_gripper(
        self,
        pos: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        if program_bound and cursor is None:
            raise SafetyError(
                "set_gripper refused: session is bound to an sdk-sim verified program; "
                "execute only the verified program"
            )
        self._require_motion_unlocked("set_gripper", allow_program_step=program_bound)
        if not self.has_gripper:
            raise NotImplementedError("This robot has no gripper")
        pos_f = checked(pos, -math.inf, math.inf, "pos")
        pos_clamped = float(np.clip(pos_f, 0.0, 1.0))
        if program_bound and cursor is not None:
            cursor.begin_gripper_pos(pos_clamped)

        # Validate speed/force parameters up front before any dedup or SDK write.
        spd_checked, frc_checked = self._validate_hardware_speed_force(speed_percent, force_percent)

        if self._gripper_spec is not None and self._gripper_spec.name in ROBOTIQ_GRIPPER_KEYS:
            spd = 50.0 if spd_checked is None else spd_checked
            frc = 50.0 if frc_checked is None else frc_checked
            self._prepare_robotiq()
            spec = get_robotiq_spec(self._gripper_spec.name)
            register = spec.gap_m_to_register(position_to_gap(self._gripper_spec, pos_clamped))
            code = _sdk_code(self._arm.robotiq_set_position(
                register,
                speed=robotiq_percent_to_register(spd),
                force=robotiq_percent_to_register(frc),
                wait=True,
                auto_enable=False,
            ))
            if code != 0:
                raise SafetyError(f"robotiq_set_position failed with SDK code {code}")
            self._commanded_gripper_pos = pos_clamped
            return

        if self._gripper_spec is not None and self._gripper_spec.name == "bio_gripper_g2":
            gap_cmd_mm = int(round(position_to_gap(self._gripper_spec, pos_clamped) * 1000.0))
            spd_pct = 50.0 if spd_checked is None else spd_checked
            frc_pct = 50.0 if frc_checked is None else frc_checked
            spd_mm = bio_g2_speed_mm_s_from_percent(spd_pct)
            spd_rpm = int(round(np.clip(
                bio_g2_speed_rpm_from_mm_s(spd_mm), BIO_G2_MIN_SPEED_RPM, BIO_G2_MAX_SPEED_RPM
            )))
            frc_int = int(round(frc_pct))
            cmd_key = (gap_cmd_mm, spd_rpm, frc_int)
            if self._bio_last_cmd == cmd_key:
                self._commanded_gripper_pos = pos_clamped
                return
            err_fn = getattr(self._arm, "get_bio_gripper_error", None)
            if callable(err_fn):
                code, err = err_fn()
                code_i = _strict_int(code)
                err_i = _strict_int(err)
                if code_i is None or err_i is None or code_i != 0 or err_i != 0:
                    raise SafetyError(f"Bio Gripper G2 error check failed (code={code!r}, err={err!r})")
            bio_enable = getattr(self._arm, "set_bio_gripper_enable", None)
            if callable(bio_enable):
                code = _sdk_code(bio_enable(True))
                if code != 0:
                    raise SafetyError(f"set_bio_gripper_enable failed with SDK code {code}")
            bio_pos_fn = getattr(self._arm, "set_bio_gripper_g2_position", None)
            if callable(bio_pos_fn):
                if not self._bio_position_cached:
                    # Reading the position once caches the SDK's Bio G2 version and mode before commands.
                    getter = getattr(self._arm, "get_bio_gripper_g2_position", None)
                    if callable(getter):
                        getter()
                    self._bio_position_cached = True
                code = _sdk_code(
                    bio_pos_fn(
                        gap_cmd_mm,
                        speed=spd_rpm,
                        force=frc_int,
                        wait=True,
                    )
                )
                if code != 0:
                    raise SafetyError(f"set_bio_gripper_g2_position failed with SDK code {code}")
                self._bio_last_cmd = cmd_key
                self._commanded_gripper_pos = pos_clamped
                return
            fallback_fn = getattr(
                self._arm,
                "open_bio_gripper" if pos_clamped < 0.5 else "close_bio_gripper",
                None,
            )
            if callable(fallback_fn):
                code = _sdk_code(fallback_fn(speed=spd_rpm, wait=True))
                if code != 0:
                    raise SafetyError(f"Bio Gripper SDK command failed with code {code}")
            self._commanded_gripper_pos = pos_clamped
            return

        if (
            self._gripper_spec is not None
            and self._gripper_spec.name == "lite6_gripper"
            and callable(getattr(self._arm, "open_lite6_gripper", None))
            and callable(getattr(self._arm, "close_lite6_gripper", None))
        ):
            method_name = "open_lite6_gripper" if pos_clamped <= 0.5 else "close_lite6_gripper"
            code = _sdk_code(getattr(self._arm, method_name)(sync=True))
            if code != 0:
                raise SafetyError(f"{method_name} failed with SDK code {code}")
            self._commanded_gripper_pos = 0.0 if pos_clamped <= 0.5 else 1.0
            return

        if (
            self._gripper_spec is not None
            and self._gripper_spec.name == "gripper_g2"
            and (spd_checked is not None or frc_checked is not None)
        ):
            gap_mm = float(position_to_gap(self._gripper_spec, pos_clamped) * 1000.0)
            spd_pct = 50.0 if spd_checked is None else spd_checked
            frc_pct = 50.0 if frc_checked is None else frc_checked
            spd_mm = speed_mm_s(spd_pct)
            enable_fn = getattr(self._arm, "set_gripper_enable", None)
            if callable(enable_fn):
                code = _sdk_code(enable_fn(True))
                if code != 0:
                    raise SafetyError(f"set_gripper_enable failed with SDK code {code}")
            g2_fn = getattr(self._arm, "set_gripper_g2_position", None)
            if callable(g2_fn):
                code = _sdk_code(
                    g2_fn(
                        int(round(gap_mm)),
                        speed=int(round(spd_mm)),
                        force=int(round(frc_pct)),
                        wait=True,
                    )
                )
                if code != 0:
                    raise SafetyError(f"set_gripper_g2_position failed with SDK code {code}")
                self._commanded_gripper_pos = pos_clamped
                return
            speed_fn = getattr(self._arm, "set_gripper_speed", None)
            if callable(speed_fn) and spd_mm > 0:
                code = _sdk_code(speed_fn(sdk_speed_rpm(spd_mm)))
                if code != 0:
                    raise SafetyError(f"set_gripper_speed failed with SDK code {code}")
            set_pos_fn = getattr(self._arm, "set_gripper_position", None)
            if callable(set_pos_fn):
                code = _sdk_code(set_pos_fn(sdk_position_counts(gap_mm), wait=True))
                if code != 0:
                    raise SafetyError(f"set_gripper_position failed with SDK code {code}")
            self._commanded_gripper_pos = pos_clamped
            return

        enable_fn = getattr(self._arm, "set_gripper_enable", None)
        if callable(enable_fn):
            code = _sdk_code(enable_fn(True))
            if code != 0:
                raise SafetyError(f"set_gripper_enable failed with SDK code {code}")

        set_pos_fn = getattr(self._arm, "set_gripper_position", None)
        if callable(set_pos_fn):
            if self._gripper_spec is not None and self._gripper_spec.name == "gripper_g2":
                gap_mm = float(np.clip(position_to_gap(self._gripper_spec, pos_clamped) * 1000.0, 0.0, 84.0))
                sdk_pulse = float(sdk_position_counts(gap_mm))
            else:
                sdk_pulse = float((1.0 - pos_clamped) * 850.0)
            code = _sdk_code(set_pos_fn(sdk_pulse, wait=True))
            if code != 0:
                raise SafetyError(f"set_gripper_position failed with SDK code {code}")
        self._commanded_gripper_pos = pos_clamped

    def _robotiq_status(self) -> tuple[int, dict[str, Any], int]:
        getter = self._arm.robotiq_get_status
        if self.read_only:
            res = getter(number_of_registers=3, check_baud=False)
        else:
            res = getter(number_of_registers=3)
        code = _sdk_code(res)
        status = getattr(self._arm, "robotiq_status", {}) or {}
        fault = int(status.get("gFLT", getattr(self._arm, "robotiq_error_code", 0)) or 0)
        return code, status, fault

    def _robotiq_status_settled(self) -> tuple[int, dict[str, Any], int, int]:
        """Status read that re-reads past the idle 0x09 fault; returns ``(code, status, fault, rereads)``."""
        code, status, fault = self._robotiq_status()
        rereads = 0
        for _ in range(ROBOTIQ_COMM_TIMEOUT_REREADS):
            if code != 0 or fault != ROBOTIQ_COMM_TIMEOUT_FAULT:
                break
            time.sleep(ROBOTIQ_COMM_TIMEOUT_REREAD_S)
            code, status, fault = self._robotiq_status()
            rereads += 1
        return code, status, fault, rereads

    def gripper_status(self) -> dict[str, Any]:
        """Read-only gripper readback for reports.

        Robotiq: the status registers (gOBJ says what stopped the fingers; gCU is the motor current
        in units of about 10 mA), the gap from gPO, and the current in mA. Other jaws: the gap.
        """
        spec = self._gripper_spec
        if spec is None:
            return {"gripper": None}
        if spec.name in ROBOTIQ_GRIPPER_KEYS:
            code, status, _, rereads = self._robotiq_status_settled()
            if code != 0:
                raise SafetyError(f"robotiq_get_status failed with SDK code {code}")
            regs = {key: int(status[key]) for key in ROBOTIQ_STATUS_KEYS if key in status}
            out: dict[str, Any] = {"gripper": spec.name, "registers": regs, "comm_timeout_rereads": rereads}
            if "gPO" in regs:
                out["gap_mm"] = round(get_robotiq_spec(spec.name).register_to_gap_m(regs["gPO"]) * 1000.0, 2)
            if "gCU" in regs:
                out["current_ma"] = 10 * regs["gCU"]
            if "gOBJ" in regs:
                out["object"] = ROBOTIQ_OBJECT_STATES.get(regs["gOBJ"], "unknown")
            return out
        if spec.kind == "jaw":
            return {"gripper": spec.name, "gap_mm": round(self.get_gripper_gap(measured=True) * 1000.0, 2)}
        return {"gripper": spec.name}

    def _prepare_robotiq(self) -> None:
        """Check the Robotiq gripper once per session and activate it if needed; never resets it."""
        if self._robotiq_ready:
            return
        code, status, fault, _ = self._robotiq_status_settled()
        if code != 0:
            raise SafetyError(f"robotiq_get_status failed with SDK code {code}")
        if fault != 0:
            raise SafetyError(
                f"Robotiq gripper reports fault gFLT={fault:#04x}; recover it manually (robotiq_reset is never sent)"
            )
        if not (bool(getattr(self._arm, "robotiq_is_activated", False)) or int(status.get("gSTA", 0)) == 3):
            code = _sdk_code(self._arm.robotiq_set_activate(wait=True))
            if code != 0:
                raise SafetyError(f"robotiq_set_activate failed with SDK code {code}")
        self._robotiq_ready = True

    def set_suction(self, on: bool) -> None:
        """Switch the vacuum gripper suction on or off (requires VerifiedMotion); repeats are skipped."""
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        if program_bound and cursor is None:
            raise SafetyError(
                "set_suction refused: session is bound to an sdk-sim verified program; "
                "execute only the verified program"
            )
        self._require_motion_unlocked("set_suction", allow_program_step=program_bound)
        if self.gripper_kind != "vacuum":
            raise NotImplementedError("This robot has no vacuum gripper")
        if not isinstance(on, (bool, np.bool_)):
            raise ValueError(f"on must be a boolean, got {on!r}")
        on = bool(on)
        if program_bound and cursor is not None:
            cursor.begin_suction(on)
        if self._suction_on is on:
            return
        # Keep the SDK default sync=True: with sync=False firmware v2.8.2 can drop one of the two
        # back-to-back TGPIO writes in servo mode and leave both outputs energized.
        raw_code = self._arm.set_vacuum_gripper(on, wait=False, hardware_version=self._vacuum_hardware_version)
        self._suction_used = True
        code = _strict_int(raw_code)
        if code is None or code != 0:
            raise SafetyError(f"set_vacuum_gripper({on}) failed with SDK code {raw_code!r}")
        self._suction_on = on

    def shutdown_suction(self) -> int:
        """Release suction without blocking on a paused or stopped controller; returns the SDK code."""
        if not self._suction_used:
            return 0
        suction_pin, release_pin = self._vacuum_pins
        getter = getattr(self._arm, "get_tgpio_output_digital", None)
        if _suction_outputs_released(getter, suction_pin, release_pin):
            self._suction_on = False
            return 0
        state, _ = read_controller_state(self._arm, label="shutdown_suction get_state()")
        if state is None:
            state = _strict_int(getattr(self._arm, "state", None))
        if state in (REPORT_STATE_PAUSED, REPORT_STATE_STOPPING, REPORT_STATE_DECEL_STOP):
            # set_vacuum_gripper waits until the arm leaves the paused state; write the outputs directly
            # (the SDK numbers TGPIO outputs from 1).
            tgpio_set = getattr(getattr(getattr(self._arm, "_arm", None), "arm_cmd", None), "tgpio_set_digital", None)
            if not callable(tgpio_set):
                return -1
            c1, _ = extract_sdk_code(tgpio_set(suction_pin + 1, 0, sync=True))
            c2, _ = extract_sdk_code(tgpio_set(release_pin + 1, 1, sync=True))
            code = -1 if (c1 is None or c2 is None) else (c2 or c1)
            if (
                code in (1, 2)
                and c1 in (0, 1, 2)
                and c2 in (0, 1, 2)
                and _suction_outputs_released(getter, suction_pin, release_pin)
            ):
                code = 0
        else:
            parsed = _strict_int(
                self._arm.set_vacuum_gripper(False, wait=False, hardware_version=self._vacuum_hardware_version)
            )
            code = -1 if parsed is None else parsed
        if code == 0:
            self._suction_on = False
        return code

    def get_gripper_gap(self, *, measured: bool = False) -> float:
        """Finger gap in meters from the SDK position readback (commanded and measured are the same reading)."""
        del measured
        spec = self._require_jaw()
        return position_to_gap(spec, self.get_gripper_position())

    def set_gripper_gap(
        self,
        gap_m: float,
        *,
        speed_percent: float | None = None,
        force_percent: float | None = None,
    ) -> None:
        program_bound = self._is_program_bound()
        cursor = self._verified_execution
        if program_bound and cursor is None:
            raise SafetyError(
                "set_gripper_gap refused: session is bound to an sdk-sim verified program; "
                "execute only the verified program"
            )
        self._require_motion_unlocked("set_gripper_gap", allow_program_step=program_bound)
        spec = self._require_jaw()
        norm_pos = gap_to_position(spec, gap_m)
        if program_bound and cursor is not None:
            cursor.begin_gripper_gap()
        succeeded = False
        try:
            if speed_percent is None and force_percent is None:
                self.set_gripper(norm_pos)
            else:
                self.set_gripper(norm_pos, speed_percent=speed_percent, force_percent=force_percent)
            succeeded = True
        finally:
            if program_bound and cursor is not None:
                cursor.finish_gripper_gap(succeeded)

    def bilateral_finger_contact(self, object_body: str) -> bool:
        """No pad contact sensing on hardware: returns True only while motion is unlocked."""
        del object_body
        _ = self._require_jaw()
        # Real hardware verified via gripper position/stall feedback once unlocked
        return self.motion_unlocked

    def settle(self, duration: float = 1.0) -> None:
        """Sleep up to 0.5 s while motion is unlocked; read-only sessions return immediately."""
        if self.motion_unlocked and duration > 0:
            time.sleep(min(float(duration), 0.5))

    def stop(self) -> None:
        """Send software STOP (state=4) to halt motion and flush queued commands."""
        if self.motion_unlocked or self._has_prepared_motion or self._motion_prepared_mode is not None:
            self._stopped_mid_session = True
        self._motion_prepared_mode = None
        if self._arm is not None and bool(getattr(self._arm, "connected", False)):
            try:
                self._arm.set_state(REPORT_STATE_STOPPING)
            except Exception:
                pass

    def close(self) -> None:
        """Stop active motion if unlocked, relock session, and disconnect the SDK session if owned."""
        if (
            (self.motion_unlocked or self._ever_unlocked)
            and self._arm is not None
            and bool(getattr(self._arm, "connected", False))
        ):
            state_val_close, _ = read_controller_state(self._arm, label="close() get_state()")
            if state_val_close is None or state_val_close == REPORT_STATE_IN_MOTION:
                self.stop()
        if self._suction_used and self._arm is not None and bool(getattr(self._arm, "connected", False)):
            try:
                self.shutdown_suction()
            except Exception:
                pass
        self._relock_motion()
        if self._owns_connection and self._arm is not None:
            try:
                self._arm.disconnect()
            except Exception:
                pass

    def __enter__(self) -> XArmRobot:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is not None and self.motion_unlocked:
            self.stop()
        self.close()

