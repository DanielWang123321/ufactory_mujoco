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


def test_n01_sim_gripper_enforces_c31_collision_latch_across_backends() -> None:
    """N01: robot.sim_gripper.set_gap / set_position obey the same C31 latch interlock as SimRobot."""
    import numpy as np

    from ufactory_mujoco import CollisionMonitorError

    assemblies = (
        "xarm6_with_gripper",
        "xarm6_with_bio_gripper",
        "xarm6_with_robotiq_2f_85",
        "lite6_with_gripper",
    )
    for model_name in assemblies:
        with SimRobot(model_name, collision_sensitivity=5, collision_rebound=False, viewer=False) as robot:
            sg = robot.sim_gripper
            assert sg is not None and sg.has_actuator
            robot.open_gripper(wait=False)
            robot.settle(0.05)

            # Force C31 latch on joint1.
            body_id = robot.model.body("link1").id
            robot.data.xfrc_applied[body_id, 5] = -25.0
            target = robot.get_joint_positions()
            target[0] -= 0.4
            with pytest.raises(CollisionMonitorError):
                robot.move_joints(target, duration=1.0)
            assert robot.collision_monitor.is_latched
            robot.data.xfrc_applied[:] = 0.0

            aid = robot.gripper_actuator_id
            assert aid is not None
            saved_ctrl = float(robot.data.ctrl[aid])
            saved_forcerange = robot.model.actuator_forcerange[aid].copy()
            saved_gap = sg.get_gap(measured=False)
            saved_pos = sg.get_position()

            with pytest.raises(CollisionMonitorError):
                sg.set_gap(sg.spec.closed_gap_m + 0.005, speed_percent=50.0, force_percent=40.0)
            with pytest.raises(CollisionMonitorError):
                sg.set_position(0.8, speed_percent=50.0, force_percent=40.0)

            assert float(robot.data.ctrl[aid]) == pytest.approx(saved_ctrl)
            np.testing.assert_allclose(robot.model.actuator_forcerange[aid], saved_forcerange)
            assert sg.get_gap(measured=False) == pytest.approx(saved_gap)
            assert sg.get_position() == pytest.approx(saved_pos)

            before_measured = sg.get_gap(measured=True)
            robot.clean_collision_error()
            robot.settle(0.1)
            assert abs(sg.get_gap(measured=True) - before_measured) < 0.003


def test_c31_pauses_preexisting_gripper_travel_and_resumes_on_new_command() -> None:
    """Boundary 1 (Plan A): C31 pauses in-flight calibrated jaw travel while holding grip; new command resumes."""
    from ufactory_mujoco import CollisionMonitorError

    for model_name in ("xarm6_with_gripper", "xarm6_with_bio_gripper"):
        with SimRobot(model_name, collision_sensitivity=5, collision_rebound=True, viewer=False) as robot:
            sg = robot.sim_gripper
            assert sg is not None
            robot.open_gripper(wait=True)
            open_gap = robot.get_gripper_gap(measured=True)
            close_target = sg.spec.closed_gap_m + 0.005
            robot.set_gripper_gap(close_target, speed_percent=20.0)

            body_id = robot.model.body("link1").id
            robot.data.xfrc_applied[body_id, 5] = -25.0
            q_goal = robot.get_joint_positions()
            q_goal[0] -= 0.4
            with pytest.raises(CollisionMonitorError):
                robot.move_joints(q_goal, duration=1.0)
            robot.data.xfrc_applied[:] = 0.0

            gap_at_latch = robot.get_gripper_gap(measured=True)
            assert gap_at_latch > close_target + 0.01
            robot.clean_collision_error()
            robot.settle(0.2)
            # Without a new gripper command, paused jaw stays near latch position (does not keep closing).
            gap_after_clear = robot.get_gripper_gap(measured=True)
            assert abs(gap_after_clear - gap_at_latch) < 0.003

            # Explicit new command after clearing error resumes motion cleanly.
            robot.set_gripper_gap(close_target)
            robot.settle(0.25)
            assert robot.get_gripper_gap(measured=True) < gap_after_clear - 0.005
            assert open_gap > gap_after_clear


def test_factory_default_lite6_span_actuator_validation_and_atomic_speed_resume() -> None:
    """09, 10, 11: Default Lite6 endpoints match SimRobot; invalid actuator_id fails; rejected command is atomic."""
    import numpy as np

    # 09: create_sim_gripper without open_ctrl/close_ctrl derives spec endpoints and rejects zero span overrides.
    with SimRobot(resolve_model_path("lite6_with_gripper"), viewer=False) as robot:
        m, d = robot.model, robot.data
        aid = m.actuator("finger_actuator").id
        factory_gripper = create_sim_gripper(m, d, get_gripper_spec("lite6_gripper"), actuator_id=aid)
        assert factory_gripper is not None
        for pos, expected_ctrl, expected_gap in ((0.0, 0.0089, 0.038), (1.0, 0.0, 0.020)):
            factory_gripper.set_position(pos)
            assert float(d.ctrl[aid]) == pytest.approx(expected_ctrl)
            assert factory_gripper.get_position() == pytest.approx(pos)
            assert factory_gripper.get_gap() == pytest.approx(expected_gap)
        with pytest.raises(ValueError, match="non-zero control span"):
            create_sim_gripper(
                m, d, get_gripper_spec("lite6_gripper"), actuator_id=aid, open_ctrl=0.0, close_ctrl=0.0
            )
        with pytest.raises(ValueError, match="both be specified or both omitted"):
            create_sim_gripper(m, d, get_gripper_spec("lite6_gripper"), actuator_id=aid, open_ctrl=0.0089)

    # 10 & 11: Binding to an unrelated arm actuator fails with zero mutation; failed command preserves speed cache.
    for composed_name, spec_name in (
        ("xarm6_with_gripper", "gripper_g2"),
        ("xarm6_with_bio_gripper", "bio_gripper_g2"),
        ("lite6_with_gripper", "lite6_gripper"),
    ):
        with SimRobot(resolve_model_path(composed_name), viewer=False) as robot:
            m, d = robot.model, robot.data
            before_limited = m.actuator_ctrllimited.copy()
            before_forcerange = m.actuator_forcerange.copy()
            before_ctrl = d.ctrl.copy()
            for bad_id in (-1, 0, m.nu):
                with pytest.raises(ValueError):
                    create_sim_gripper(m, d, get_gripper_spec(spec_name), actuator_id=bad_id)
            with pytest.raises(TypeError):
                create_sim_gripper(m, d, get_gripper_spec(spec_name), actuator_id=True)  # type: ignore[arg-type]
            np.testing.assert_array_equal(m.actuator_ctrllimited, before_limited)
            np.testing.assert_allclose(m.actuator_forcerange, before_forcerange)
            np.testing.assert_allclose(d.ctrl, before_ctrl)

            sg = robot.sim_gripper
            assert sg is not None
            if sg.spec.sim_supports_zero_speed_pause:
                mid_gap = 0.5 * (sg.spec.open_gap_m + sg.spec.closed_gap_m)
                sg.set_gap(mid_gap, speed_percent=20.0)
                sg.set_gap(mid_gap, speed_percent=0.0)
                with pytest.raises(ValueError, match="force_percent"):
                    sg.set_gap(mid_gap, speed_percent=80.0, force_percent=0.0)
                sg.set_gap(mid_gap)
                resumed = (
                    float(sg.controller.speed_percent)
                    if isinstance(sg, BioG2SimGripper)
                    else float(sg.controller.speed_percent[0])
                )
                assert resumed == pytest.approx(20.0)


def test_custom_mjcf_arm_axis_mapping_is_invariant_to_gripper_actuator_order() -> None:
    """12 & S2: SimRobot, ArmDynamics, and trajectory agree across actuator orders and mixed joint names."""
    from ufactory_mujoco._arm_mapping import detect_arm_joint_indices
    from ufactory_mujoco.dynamics.arm import ArmDynamics
    from ufactory_mujoco.joint_dynamics import arm_for_model_name, model_name

    def _arm_qpos_columns(model: mujoco.MjModel):
        return detect_arm_joint_indices(model, robot_key=arm_for_model_name(model_name(model)))[0]

    for order in ("abg", "agb", "gab", "gba", "bag", "bga"):
        bodies = "".join(f'<body><joint name="{j}"/><geom type="sphere" size="0.1"/></body>' for j in "abg")
        acts = "".join(f'<position name="{j if j != "g" else "gripper"}" joint="{j}"/>' for j in order)
        xml = f'<mujoco model="custom"><worldbody>{bodies}</worldbody><actuator>{acts}</actuator></mujoco>'
        m = mujoco.MjModel.from_xml_string(xml)
        with SimRobot(m, viewer=False) as robot:
            assert robot.n_arm == 2
            assert ArmDynamics(m).n_arm == 2
            assert _arm_qpos_columns(m).tolist() == [0, 1]

    for joints in (
        ("joint1", "wrist", "jaw"),
        ("shoulder", "wrist", "jaw"),
        ("joint1", "joint3", "jaw"),
        ("joint2", "joint1", "jaw"),
    ):
        bodies = "".join(f'<body><joint name="{j}"/><geom type="sphere" size="0.1"/></body>' for j in joints)
        acts = "".join(
            f'<position name="{name}" joint="{joint}"/>'
            for name, joint in zip(("a", "b", "gripper"), joints, strict=True)
        )
        m = mujoco.MjModel.from_xml_string(
            f'<mujoco model="custom"><worldbody>{bodies}</worldbody><actuator>{acts}</actuator></mujoco>'
        )
        with SimRobot(m, viewer=False) as robot:
            expected_cols = [1, 0] if joints[:2] == ("joint2", "joint1") else [0, 1]
            assert robot.n_arm == 2
            assert ArmDynamics(m).n_arm == 2
            assert _arm_qpos_columns(m).tolist() == expected_cols

    # Actuator-free mixed-name model keeps all 1-DOF non-gripper joints aligned.
    no_act_xml = (
        '<mujoco model="custom_free"><worldbody>'
        '<body><joint name="joint1"/><geom type="sphere" size="0.1"/></body>'
        '<body><joint name="wrist"/><geom type="sphere" size="0.1"/></body>'
        "</worldbody></mujoco>"
    )
    m_no_act = mujoco.MjModel.from_xml_string(no_act_xml)
    assert ArmDynamics(m_no_act).n_arm == 2
    assert _arm_qpos_columns(m_no_act).tolist() == [0, 1]


def test_s1_create_sim_gripper_rejects_spec_conflicts_without_mutation() -> None:
    """S1: Binding a mismatched gripper spec on an identified model raises ValueError with zero mutation."""
    import numpy as np

    conflicts = (
        ("xarm6_with_bio_gripper", "lite6_gripper", "finger_actuator"),
        ("lite6_with_gripper", "bio_gripper_g2", "finger_actuator"),
        ("xarm6_with_gripper", "vacuum_gripper", None),
    )
    for composed_name, bad_spec, act_name in conflicts:
        with SimRobot(resolve_model_path(composed_name), viewer=False) as robot:
            m, d = robot.model, robot.data
            before_limited = m.actuator_ctrllimited.copy()
            before_forcerange = m.actuator_forcerange.copy()
            before_ctrl = d.ctrl.copy()
            aid = m.actuator(act_name).id if act_name is not None else None
            with pytest.raises(ValueError, match="conflicts with requested spec"):
                create_sim_gripper(m, d, get_gripper_spec(bad_spec), actuator_id=aid)
            np.testing.assert_array_equal(m.actuator_ctrllimited, before_limited)
            np.testing.assert_allclose(m.actuator_forcerange, before_forcerange)
            np.testing.assert_allclose(d.ctrl, before_ctrl)


def test_p2_1_detect_arm_joint_indices_excludes_rail_and_passive_gripper_joints() -> None:
    """P2-1: detect_arm_joint_indices(robot_key=None) excludes AL0700 rail and passive finger joints."""
    import mujoco

    from ufactory_mujoco._arm_mapping import detect_arm_joint_indices
    from ufactory_mujoco.compose import load_model

    m_rail = load_model("xarm6_with_al0700")
    qpos_ids, dof_ids = detect_arm_joint_indices(m_rail, robot_key=None)
    assert qpos_ids.tolist() == [1, 2, 3, 4, 5, 6]
    assert dof_ids.tolist() == [1, 2, 3, 4, 5, 6]

    passive_xml = """
    <mujoco model="custom_passive">
      <worldbody>
        <body name="b1"><joint name="joint1" type="hinge" axis="0 0 1"/><geom type="sphere" size="0.1"/>
          <body name="b2"><joint name="joint2" type="hinge" axis="0 1 0"/><geom type="sphere" size="0.1"/>
            <body name="f1">
              <joint name="finger_joint1" type="slide" axis="1 0 0"/>
              <geom type="box" size="0.01 0.01 0.01" mass="0.1"/>
            </body>
            <body name="f2">
              <joint name="finger_joint2" type="slide" axis="1 0 0"/>
              <geom type="box" size="0.01 0.01 0.01" mass="0.1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="finger_actuator" joint="finger_joint1"/>
      </actuator>
    </mujoco>
    """
    m_passive = mujoco.MjModel.from_xml_string(passive_xml)
    p_qpos, p_dof = detect_arm_joint_indices(m_passive, robot_key=None)
    assert p_qpos.tolist() == [0, 1]
    assert p_dof.tolist() == [0, 1]
