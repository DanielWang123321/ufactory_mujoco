"""Tests for the 8 public mounting base-plate models and 5 arm-on-plate assemblies (no gmsh)."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import pytest
from _helpers import body_inertia_tensor, read_binary_stl, read_msh

from ufactory_mujoco import model_dir, resolve_model_path

PLATES: dict[str, dict] = {
    "xarm": {"thickness_mm": 8.0, "extent_mm": (136.0, 185.0), "collision_count": 2, "solid_xy_mm": (0.0, 75.0)},
    "uf850": {"thickness_mm": 10.0, "extent_mm": (190.0, 260.0), "collision_count": 1, "solid_xy_mm": (0.0, 105.0)},
    "lite6": {"thickness_mm": 5.0, "extent_mm": (130.0, 190.0), "collision_count": 1, "solid_xy_mm": (0.0, 70.0)},
}

_XARM_PLATE_FIT = ("xarm", (-0.00012433, -0.00038722, -0.00001016), 0.000002356)
ARM_ASSEMBLY: dict[str, tuple[str, tuple[float, float, float], float]] = {
    "xarm5": _XARM_PLATE_FIT,
    "xarm6": _XARM_PLATE_FIT,
    "xarm7": _XARM_PLATE_FIT,
    "uf850": ("uf850", (-0.00001021, 0.00000350, 0.00000420), 0.0),
    "lite6": ("lite6", (0.00298920, 0.00001614, 0.0), 0.000000298),
}

EXPECTED_PLATE_INERTIALS: dict[str, tuple[float, tuple[float, float, float], tuple[float, ...]]] = {
    "xarm": (
        0.3554330342,
        (0.005152769601, 8.383892666e-06, -0.004002269367),
        (0.00122851631, 0.000632058027, 0.001856787105, 1.680453887e-07, -1.531076171e-09, 6.984660691e-12),
    ),
    "uf850": (
        1.056,
        (-5.112679085e-08, -1.296273053e-07, -0.005000003168),
        (0.007494367693, 0.003785981885, 0.0112627498, 2.827268798e-09, 8.907087421e-11, -2.155216145e-11),
    ),
    "lite6": (
        0.2431144384,
        (-1.337875423e-09, -4.98910057e-09, -0.002500000446),
        (0.0009285150389, 0.0004114629089, 0.001338964964, -3.469964159e-12, -1.052637941e-12, 3.218466868e-12),
    ),
}


def _expected_openings_xy_mm(plate: str) -> list[tuple[float, float]]:
    if plate == "xarm":
        pts = [(0.0, 0.0)]
        pts += [(55.0 * math.cos(math.radians(a)), 55.0 * math.sin(math.radians(a))) for a in range(0, 360, 30)]
        pts += [(x, y) for x in (-37.5, 37.5) for y in (-83.0, 83.0)]
        pts += [(53.601, -58.945), (53.601, 58.945), (-51.253, -58.863), (-51.253, 58.743)]
        return pts
    if plate == "uf850":
        pts = [(0.0, 0.0)]
        pts += [(x, y) for x in (-60.104076, 60.104076) for y in (-60.104076, 60.104076)]
        pts += [(x, y) for x in (-70.0, 70.0) for y in (-115.0, 115.0)]
        pts += [(x, y) for x in (-80.0, 80.0) for y in (-85.0, 85.0)]
        return pts
    return (
        [(0.0, 0.0)]
        + [(x, y) for x in (-57.0, 57.0) for y in (-57.0, 57.0)]
        + [(x, y) for x in (-50.0, 50.0) for y in (-80.0, 80.0)]
    )


def _point_on_top_surface(triangles_mm: np.ndarray, point: tuple[float, float]) -> bool:
    top = triangles_mm[np.all(np.abs(triangles_mm[:, :, 2]) < 0.0001, axis=1), :, :2]
    a, b, c = top[:, 0], top[:, 1], top[:, 2]
    v0, v1, v2 = c - a, b - a, np.asarray(point, dtype=float) - a

    def cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    denom = cross(v0, v1)
    valid = np.abs(denom) > 1e-12
    u = np.divide(cross(v2, v1), denom, out=np.full_like(denom, -1.0), where=valid)
    v = np.divide(cross(v0, v2), denom, out=np.full_like(denom, -1.0), where=valid)
    return bool(np.any(valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)))


@pytest.mark.parametrize("plate", tuple(PLATES))
def test_stl_dimensions_surfaces_and_openings(plate):
    """Verify binary visual MSH / collision STLs, envelope dimensions, z=0 top face, and open holes."""
    cfg = PLATES[plate]
    asset_root = model_dir(f"{plate}_base_plate") / "assets" / f"{plate}_base_plate"
    vis_v, _, vis_f = read_msh(asset_root / "visual" / "visual.msh", max_triangles=200_000)
    vis_triangles_mm = vis_v[vis_f] * 1000.0
    col_paths = sorted((asset_root / "collision").glob("collision_*.stl"))
    assert len(col_paths) == cfg["collision_count"]

    extents_mm = np.ptp(vis_triangles_mm.reshape(-1, 3), axis=0)
    expected_extents = (*cfg["extent_mm"], cfg["thickness_mm"])
    np.testing.assert_allclose(extents_mm, expected_extents, atol=0.02, rtol=0)
    assert extents_mm[1] > extents_mm[0]
    assert float(vis_triangles_mm[:, :, 2].max()) == pytest.approx(0.0, abs=1e-5)
    assert float(vis_triangles_mm[:, :, 2].min()) == pytest.approx(-cfg["thickness_mm"], abs=1e-5)
    if plate == "xarm":
        assert float(vis_triangles_mm[:, :, 0].min()) == pytest.approx(-63.0, abs=0.05)
        assert float(vis_triangles_mm[:, :, 0].max()) == pytest.approx(73.0, abs=0.05)
        assert _point_on_top_surface(vis_triangles_mm, (68.0, 0.0))
        assert not _point_on_top_surface(vis_triangles_mm, (68.0, 80.0))
        assert not _point_on_top_surface(vis_triangles_mm, (68.0, -80.0))

    for xy in _expected_openings_xy_mm(plate):
        assert not _point_on_top_surface(vis_triangles_mm, xy), (plate, xy)
    assert _point_on_top_surface(vis_triangles_mm, cfg["solid_xy_mm"])

    col_pts_mm = np.concatenate(
        [read_binary_stl(p, max_triangles=200_000).reshape(-1, 3) * 1000.0 for p in col_paths], axis=0
    )
    assert float(col_pts_mm[:, 2].max()) == pytest.approx(0.0, abs=1e-5)
    assert float(col_pts_mm[:, 2].min()) == pytest.approx(-cfg["thickness_mm"], abs=1e-5)
    np.testing.assert_allclose(np.ptp(col_pts_mm, axis=0), expected_extents, atol=0.05, rtol=0)


@pytest.mark.parametrize("name", [f"{p}_base_plate" for p in PLATES])
def test_mjcf_authoring_groups_and_floor_alignment(name):
    """Verify the standalone plate's named geoms/site and floor plane at z = -thickness.

    Arm-on-plate scenes are checked in ``test_arm_on_base_plate_preserves_robot_dynamics_origin_and_authoring``;
    mesh paths and geom groups of every model are checked in test_all_models.py.
    """
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path(name)))
    data = mujoco.MjData(model)
    if model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    plate = name.removesuffix("_base_plate")
    _assert_plate_authoring_and_floor(model, data, plate)


def _assert_plate_authoring_and_floor(model: mujoco.MjModel, data: mujoco.MjData, plate: str) -> None:
    thickness_m = PLATES[plate]["thickness_mm"] / 1000.0
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert floor_id >= 0
    assert float(data.geom_xpos[floor_id, 2]) == pytest.approx(-thickness_m, abs=1e-6)

    mount_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_mount")
    assert mount_site >= 0 and int(model.site_group[mount_site]) == 4
    vis_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_plate_visual")
    assert vis_geom >= 0 and int(model.geom_group[vis_geom]) == 2
    assert int(model.geom_contype[vis_geom]) == 0 and int(model.geom_conaffinity[vis_geom]) == 0
    col_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_plate_collision_00")
    assert col_geom >= 0 and int(model.geom_group[col_geom]) == 3


def test_standalone_plates_relocatable_across_cwd():
    """Verify all 3 standalone base plate packages load from another CWD after copying."""
    with tempfile.TemporaryDirectory(prefix="plate_reloc_") as tmp:
        tmp_path = Path(tmp)
        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir()
        xml_paths: list[str] = []
        for plate in PLATES:
            model_name = f"{plate}_base_plate"
            plate_dir = model_dir(model_name)
            copied = tmp_path / "copied" / model_name
            shutil.copytree(plate_dir, copied)
            xml_paths.extend([str(plate_dir / f"{model_name}.xml"), str(copied / f"{model_name}.xml")])
        code = (
            "import mujoco, sys\n"
            "for p in sys.argv[1:]:\n"
            "    m = mujoco.MjModel.from_xml_path(p)\n"
            "    assert m.nmesh > 0 and m.ngeom >= 2, p\n"
        )
        subprocess.run([sys.executable, "-c", code, *xml_paths], cwd=other_cwd, check=True)


@pytest.mark.parametrize(
    ("plate", "where"),
    [(p, w) for p in PLATES for w in ("solid", "central_hole", "mounting_hole")]
    + [
        ("xarm", "tongue_center"),
        ("xarm", "tongue_edge"),
        ("xarm", "tongue_seam"),
        ("xarm", "tongue_seam_overlap"),
    ],
)
def test_sphere_lands_on_solid_and_filled_holes(plate, where):
    """Drop-sphere collision probes verify solid surface, filled holes, and xArm tongue/seam."""
    mount = {"xarm": (0.055, 0.0), "uf850": (0.060104076, 0.060104076), "lite6": (0.057, 0.057)}[plate]
    sx, sy = PLATES[plate]["solid_xy_mm"]
    locations = {
        "solid": (sx / 1000.0, sy / 1000.0),
        "central_hole": (0.0, 0.0),
        "mounting_hole": mount,
        "tongue_center": (0.067, 0.0),
        "tongue_edge": (0.070, 0.060),
        "tongue_seam": (0.063, 0.0),
        "tongue_seam_overlap": (0.062874, 0.0),
    }
    x, y = locations[where]
    radius = 0.004 if where in ("solid", "central_hole") else 0.001

    spec = mujoco.MjSpec.from_file(str(model_dir(f"{plate}_base_plate") / f"{plate}_base_plate.xml"))
    if radius == 0.001:
        spec.option.timestep = 0.0005
    ball = spec.worldbody.add_body(name="ball", pos=[x, y, 0.01 if radius == 0.001 else 0.08])
    ball.add_freejoint()
    ball.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0.0, 0.0], mass=0.02)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(round(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert float(data.qpos[2]) == pytest.approx(radius, abs=0.0001)
    if where == "tongue_seam":
        # Vertical wall of collision_00 at x=0.063 imparts a small lateral roll while z stays supported.
        assert abs(float(data.qvel[2])) < 0.001
        assert float(np.linalg.norm(data.qvel[:2])) < 0.01
        assert 0.062 <= float(data.qpos[0]) <= 0.073
    else:
        assert float(np.linalg.norm(data.qvel[:3])) < 0.001
    contacts = [
        (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2),
        )
        for c in data.contact[: data.ncon]
    ]
    assert any(
        "ball_geom" in pair and any(n and n.startswith("base_plate_collision") for n in pair)
        for pair in contacts
    )


def _upstream_base_vertices_mm(arm: str) -> np.ndarray:
    msh = "link_base_white.msh" if arm == "lite6" else "link_base.msh"
    mesh_arm = "xarm6" if arm in ("xarm5", "xarm7") else arm
    path = model_dir(mesh_arm) / "assets" / mesh_arm / "visual" / msh
    return read_msh(path)[0] * 1000.0


def _nominal_robot_holes_mm(arm: str) -> tuple[np.ndarray, np.ndarray, float]:
    if arm.startswith("xarm"):
        centers = np.array(
            [
                [55.0, 0.0],
                [27.5, 47.631397],
                [-27.5, 47.631397],
                [27.5, -47.631397],
                [-27.5, -47.631397],
            ]
        )
        return centers, np.zeros(2), 2.75
    if arm == "uf850":
        return (
            np.array([[x, y] for x in (-60.104076, 60.104076) for y in (-60.104076, 60.104076)]),
            np.zeros(2),
            4.25,
        )
    return np.array([[x, y] for x in (-57.0, 57.0) for y in (-57.0, 57.0)]), np.array([-3.0, 0.0]), 2.6


def _fit_circle_soft_l1(
    samples: np.ndarray,
    guess: np.ndarray,
    radius: float,
    *,
    f_scale: float = 0.03,
    max_iter: int = 50,
) -> np.ndarray:
    """Robust 2D circle fit minimizing soft_l1 loss via damped IRLS Gauss-Newton."""
    p = np.array([float(guess[0]), float(guess[1]), float(radius)], dtype=np.float64)
    eye = 1e-12 * np.eye(3, dtype=np.float64)
    for _ in range(max_iter):
        diff = samples - p[:2]
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-12)
        res = dist - p[2]
        w = 1.0 / np.sqrt(1.0 + (res / f_scale) ** 2)
        jac = np.column_stack([-diff / dist[:, None], -np.ones(len(samples), dtype=np.float64)])
        step = np.linalg.solve((jac.T * w) @ jac + eye, -((jac.T * w) @ res))
        p += step
        if float(np.linalg.norm(step)) < 1e-12:
            break
    return p


@pytest.mark.parametrize("arm", tuple(ARM_ASSEMBLY))
def test_fitted_robot_mounting_holes_and_z0_plane(arm):
    """Verify upstream link_base holes align within <0.01 mm and lowest visual plane sits at z=0."""
    vertices = _upstream_base_vertices_mm(arm)
    lowest_z = float(vertices[:, 2].min())
    bottom = vertices[np.abs(vertices[:, 2] - lowest_z) < 0.001, :2]
    centers, shift, radius = _nominal_robot_holes_mm(arm)
    _, position, yaw = ARM_ASSEMBLY[arm]
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    assert lowest_z + position[2] * 1000.0 == pytest.approx(0.0, abs=1e-5)
    if arm == "lite6":
        assert lowest_z == pytest.approx(0.0, abs=1e-5)
        assert position[2] == 0.0

    for nominal in centers:
        guess = nominal + shift
        candidates = bottom[np.abs(np.linalg.norm(bottom - guess, axis=1) - radius) < 1.0]
        assert len(candidates) > 50
        fit = _fit_circle_soft_l1(candidates, guess, radius)
        transformed = rot @ fit[:2] + np.asarray(position[:2]) * 1000.0
        assert transformed == pytest.approx(nominal, abs=0.01)


@pytest.mark.parametrize("arm", tuple(ARM_ASSEMBLY))
def test_arm_on_base_plate_preserves_robot_dynamics_origin_and_authoring(arm):
    """Verify arm+base_plate compiles once per arm cleanly: joints/keyframes, mount fit, dynamics invariance,
    origin preservation, authoring groups, floor alignment, and 500-step stability."""
    plate, position, yaw = ARM_ASSEMBLY[arm]
    plate_mass = EXPECTED_PLATE_INERTIALS[plate][0]
    reference = mujoco.MjModel.from_xml_path(str(resolve_model_path(arm, scene=True)))
    model = mujoco.MjModel.from_xml_path(str(resolve_model_path(f"{arm}_with_base_plate", scene=True)))

    assert (model.nq, model.nv, model.njnt, model.nu, model.nkey) == (
        reference.nq,
        reference.nv,
        reference.njnt,
        reference.nu,
        reference.nkey,
    )
    np.testing.assert_allclose(model.qpos0, reference.qpos0)
    np.testing.assert_allclose(model.jnt_axis, reference.jnt_axis)
    np.testing.assert_allclose(model.jnt_range, reference.jnt_range)
    np.testing.assert_allclose(model.key_qpos, reference.key_qpos)
    np.testing.assert_allclose(model.key_ctrl, reference.key_ctrl)
    assert float(np.sum(model.body_mass)) == pytest.approx(float(np.sum(reference.body_mass)) + plate_mass, abs=1e-9)

    ref_data, data = mujoco.MjData(reference), mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    _assert_plate_authoring_and_floor(model, data, plate)
    assert data.ncon == 0
    link_base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_base")
    plate_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate")
    assert link_base_id >= 0 and plate_id >= 0
    assert float(data.xmat[link_base_id].reshape(3, 3)[:, 0][0]) > 0.999

    plate_geoms = [
        i
        for i in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("base_plate_collision")
    ]
    base_geoms = [
        i
        for i in range(model.ngeom)
        if int(model.geom_group[i]) == 3
        and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])) or "") == "link_base"
    ]
    assert plate_geoms and base_geoms
    nearest = min(mujoco.mj_geomDistance(model, data, a, b, 0.1, None) for a in plate_geoms for b in base_geoms)
    assert -0.0001 < nearest < 0.0001

    # Fixed-base dynamics invariance and link_base-at-origin FK equivalence across configurations.
    for q in (np.zeros(model.nq), np.linspace(-0.6, 0.6, model.nq)):
        ref_data.qpos[:] = q
        data.qpos[:] = q
        mujoco.mj_forward(reference, ref_data)
        mujoco.mj_forward(model, data)
        ref_m = np.empty((reference.nv, reference.nv))
        plate_m = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(reference, ref_data, ref_m)
        mujoco.mj_fullM(model, data, plate_m)
        np.testing.assert_allclose(plate_m, ref_m, atol=1e-12, rtol=0)
        np.testing.assert_allclose(data.qfrc_bias, ref_data.qfrc_bias, atol=1e-12, rtol=0)
        np.testing.assert_allclose(data.xpos[link_base_id], 0.0, atol=1e-15)
        np.testing.assert_allclose(data.xquat[link_base_id], [1.0, 0.0, 0.0, 0.0], atol=1e-15)
        for body in range(1, reference.nbody):
            bname = mujoco.mj_id2name(reference, mujoco.mjtObj.mjOBJ_BODY, body)
            np.testing.assert_allclose(data.body(bname).xpos, ref_data.xpos[body], atol=1e-12, rtol=0)
            np.testing.assert_allclose(data.body(bname).xmat, ref_data.xmat[body], atol=1e-12, rtol=0)

    plate_rot = data.xmat[plate_id].reshape(3, 3)
    np.testing.assert_allclose(plate_rot.T @ (data.xpos[link_base_id] - data.xpos[plate_id]), position, atol=1e-9)
    rel = plate_rot.T @ data.xmat[link_base_id].reshape(3, 3)
    assert math.atan2(rel[1, 0], rel[0, 0]) == pytest.approx(yaw, abs=1e-9)

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert float(np.max(np.abs(data.qvel))) < 0.1
    assert data.ncon == 0


@pytest.mark.parametrize("plate", tuple(PLATES))
def test_base_plate_inertials(plate):
    """Verify explicit mass, CoM, and positive-definite inertia tensor on each base plate."""
    exp_mass, exp_com, fi = EXPECTED_PLATE_INERTIALS[plate]
    ixx, iyy, izz, ixy, ixz, iyz = fi
    expected_tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)

    model = mujoco.MjModel.from_xml_path(str(model_dir(f"{plate}_base_plate") / f"{plate}_base_plate.xml"))
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_plate")
    assert bid >= 0
    assert float(model.body_mass[bid]) == pytest.approx(exp_mass, abs=1e-12)
    np.testing.assert_allclose(model.body_ipos[bid], exp_com, atol=1e-12, rtol=0)

    tensor = body_inertia_tensor(model, bid)
    np.testing.assert_allclose(tensor, expected_tensor, atol=1e-12, rtol=0)
    eig = np.linalg.eigvalsh(tensor)
    assert eig.min() > 0.0 and eig[0] + eig[1] > eig[2]
