"""Unit tests for the converged gripper capability registry and SimGripperProtocol."""

from __future__ import annotations

import mujoco
import pytest

import ufactory_mujoco
from ufactory_mujoco import (
    GRIPPER_SPECS,
    GripperActuationKind,
    SimGripperProtocol,
    SimRobot,
    create_sim_gripper,
    get_gripper_spec,
    list_grippers,
    model_dir,
    resolve_model_path,
)
from ufactory_mujoco.gripper_protocol import (
    BioG2SimGripper,
    DirectActuatorSimGripper,
    FourBarSimGripper,
    VacuumSimGripper,
)
from ufactory_mujoco.grippers import GRIPPER_ACTUATOR_NAMES
from ufactory_mujoco.robots import MODEL_CATEGORIES, TASK_GRIPPER_MODES, TOOLS


def test_gripper_registry_matches_robots_catalog_and_task_modes():
    assert tuple(sorted(GRIPPER_SPECS)) == MODEL_CATEGORIES["end_effectors"]
    assert set(GRIPPER_SPECS) == set(TOOLS)
    with pytest.raises(TypeError):
        GRIPPER_SPECS["custom"] = GRIPPER_SPECS["gripper_g2"]  # type: ignore[index]

    # Actuator names registered on specs cover the exact global allowlist.
    spec_actuators = {name for spec in GRIPPER_SPECS.values() for name in spec.actuator_names}
    assert spec_actuators == set(GRIPPER_ACTUATOR_NAMES)

    # Task sim modes agree with supports_grasp_sim (bio_gripper_g2 & vacuum stay non-sim).
    for (task_name, gripper_name), modes in TASK_GRIPPER_MODES.items():
        spec = get_gripper_spec(gripper_name)
        assert ("sim" in modes) is spec.supports_grasp_sim, f"{task_name}/{gripper_name}"
    assert get_gripper_spec("bio_gripper_g2").supports_grasp_sim is False
    assert get_gripper_spec("vacuum_gripper").supports_grasp_sim is False
    assert get_gripper_spec("lite6_vacuum_gripper").supports_grasp_sim is False


def test_get_and_list_grippers_filtering():
    assert list_grippers() == MODEL_CATEGORIES["end_effectors"]
    assert list_grippers(kind="jaw") == (
        "bio_gripper_g2",
        "gripper_g2",
        "lite6_gripper",
        "robotiq_2f_140",
        "robotiq_2f_85",
    )
    assert list_grippers(kind="vacuum") == ("lite6_vacuum_gripper", "vacuum_gripper")
    assert list_grippers(actuation_kind=GripperActuationKind.LINKAGE_SERVO) == (
        "gripper_g2",
        "robotiq_2f_140",
        "robotiq_2f_85",
    )
    assert list_grippers(actuation_kind="lead_screw_parallel") == ("bio_gripper_g2",)
    assert list_grippers(actuation_kind=GripperActuationKind.PNEUMATIC_BINARY) == ("lite6_gripper",)
    assert list_grippers(actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION) == (
        "lite6_vacuum_gripper",
        "vacuum_gripper",
    )

    for name, spec in GRIPPER_SPECS.items():
        assert get_gripper_spec(name) is spec
        assert spec.supports_gap_control is (spec.kind == "jaw")

    with pytest.raises(ValueError, match="unknown gripper"):
        get_gripper_spec("not_a_gripper")
    with pytest.raises(ValueError, match="kind must be"):
        list_grippers(kind="invalid")
    with pytest.raises(ValueError, match="actuation_kind must be"):
        list_grippers(actuation_kind="invalid")


@pytest.mark.parametrize(
    ("model_name", "expected_cls", "expected_actuation", "has_actuator"),
    [
        ("xarm6_with_gripper", FourBarSimGripper, GripperActuationKind.LINKAGE_SERVO, True),
        ("xarm6_with_robotiq_2f_85", FourBarSimGripper, GripperActuationKind.LINKAGE_SERVO, True),
        ("xarm6_with_robotiq_2f_140", FourBarSimGripper, GripperActuationKind.LINKAGE_SERVO, True),
        ("xarm6_with_bio_gripper", BioG2SimGripper, GripperActuationKind.LEAD_SCREW_PARALLEL, True),
        ("lite6_with_gripper", DirectActuatorSimGripper, GripperActuationKind.PNEUMATIC_BINARY, True),
        ("xarm6_with_vacuum_gripper", VacuumSimGripper, GripperActuationKind.PNEUMATIC_SUCTION, False),
        ("lite6_with_vacuum_gripper", VacuumSimGripper, GripperActuationKind.PNEUMATIC_SUCTION, False),
    ],
)
def test_sim_robot_attaches_protocol_backend_for_all_end_effectors(
    model_name: str,
    expected_cls: type,
    expected_actuation: GripperActuationKind,
    has_actuator: bool,
):
    with SimRobot(resolve_model_path(model_name), viewer=False) as robot:
        backend = robot.sim_gripper
        assert backend is not None
        assert isinstance(backend, expected_cls)
        assert isinstance(backend, SimGripperProtocol)
        assert robot.gripper_spec is backend.spec
        assert backend.spec.actuation_kind is expected_actuation
        assert backend.has_actuator is has_actuator
        assert robot.has_gripper is has_actuator

        # Step once via protocol and confirm wait_duration is finite positive.
        assert backend.wait_duration() >= 0.5
        if has_actuator:
            robot.step()
            if backend.spec.has_calibrated_sim_servo:
                assert robot.gripper_control_output is backend.last_output
                assert backend.last_output is not None
            else:
                assert robot.gripper_control_output is None
        else:
            assert backend.step(robot.model.opt.timestep) is None
            with pytest.raises(NotImplementedError):
                backend.get_position()
            with pytest.raises(NotImplementedError):
                backend.set_position(0.5)
            with pytest.raises(NotImplementedError):
                backend.get_gap()
            with pytest.raises(NotImplementedError):
                backend.set_gap(0.02)


def test_bare_arm_has_no_sim_gripper_and_exports_available():
    with SimRobot(model_dir("xarm6") / "scene.xml", viewer=False) as robot:
        assert robot.sim_gripper is None
        assert robot.gripper_spec is None
        assert robot.g2_controller is None
        assert robot.bio_g2_controller is None
        assert robot.robotiq_controller is None
        assert robot.gripper_control_output is None

    for name in (
        "GripperActuationKind",
        "GRIPPER_SPECS",
        "get_gripper_spec",
        "list_grippers",
        "SimGripperProtocol",
        "create_sim_gripper",
    ):
        assert name in ufactory_mujoco.__all__
        assert hasattr(ufactory_mujoco, name)


def test_create_sim_gripper_fallback_and_anonymous_actuator():
    xml = """<mujoco model="custom_jaw">
      <worldbody>
        <body name="base">
          <body name="jaw">
            <joint name="j_jaw" type="slide" axis="1 0 0" range="0 0.02"/>
            <geom type="box" size="0.01 0.01 0.01"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="gripper" joint="j_jaw" kp="100" ctrlrange="0 0.02"/>
      </actuator>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    # No spec -> None.
    assert create_sim_gripper(m, d, None, actuator_id=0) is None

    # Calibrated 4-bar spec whose drive joint is missing falls back to direct actuator.
    fallback = create_sim_gripper(
        m, d, get_gripper_spec("gripper_g2"), actuator_id=0, open_ctrl=0.0, close_ctrl=0.02
    )
    assert isinstance(fallback, DirectActuatorSimGripper)
    assert isinstance(fallback, SimGripperProtocol)

    # SimRobot with an unrecognized gripper actuator still works via direct ctrl fallback.
    with SimRobot(m, viewer=False) as robot:
        assert robot.has_gripper is True
        assert robot.gripper_spec is None
        assert robot.sim_gripper is None
        robot.set_gripper(0.5)
        assert robot.get_gripper_position() == pytest.approx(0.5)
        with pytest.raises(ValueError, match="speed_percent=0"):
            robot.set_gripper(0.5, speed_percent=0.0)
