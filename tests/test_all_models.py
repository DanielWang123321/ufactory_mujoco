"""Unit tests verifying all generated MJCF models can load, step, and parse in MuJoCo."""

import re
import unittest
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from ufactory_mujoco import (
    MODEL_CATEGORIES,
    MODELS_ROOT,
    available_models,
    model_dir,
    resolve_arm_scene,
    resolve_model_path,
)
from ufactory_mujoco.compose import COMPOSED_MODELS, compose_model, compose_spec, initial_keyframe, is_composed_model
from ufactory_mujoco.robots import MODEL_ASSEMBLIES, TASK_GRIPPERS, needs_combo_init

ALL_MODELS = [
    "xarm6",
    "xarm7",
    "xarm5",
    "uf850",
    "lite6",
    "gripper_g2",
    "bio_gripper_g2",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "robotiq_mounting",
    "lite6_gripper",
    "lite6_vacuum_gripper",
    "vacuum_gripper",
    "xarm6_with_gripper",
    "xarm5_with_gripper",
    "xarm7_with_gripper",
    "uf850_with_gripper",
    "xarm5_with_bio_gripper",
    "xarm6_with_bio_gripper",
    "xarm7_with_bio_gripper",
    "uf850_with_bio_gripper",
    "xarm5_with_robotiq_2f_85",
    "xarm6_with_robotiq_2f_85",
    "xarm7_with_robotiq_2f_85",
    "uf850_with_robotiq_2f_85",
    "xarm5_with_robotiq_2f_140",
    "xarm6_with_robotiq_2f_140",
    "xarm7_with_robotiq_2f_140",
    "uf850_with_robotiq_2f_140",
    "xarm5_with_vacuum_gripper",
    "xarm6_with_vacuum_gripper",
    "xarm7_with_vacuum_gripper",
    "uf850_with_vacuum_gripper",
    "lite6_with_gripper",
    "lite6_with_vacuum_gripper",
    "lite6_with_d435",
    "lite6_with_gripper_and_d435",
    "d405",
    "d435",
    "gemini_305",
    "zed_x_nano",
    "camera_stand",
    "camera_stand_with_d405",
    "camera_stand_with_d435",
    "camera_stand_with_gemini_305",
    "camera_stand_with_zed_x_nano",
    "xarm6_with_gripper_and_d405",
    "xarm6_with_gripper_and_d435",
    "xarm6_with_gripper_and_gemini_305",
    "xarm6_with_gripper_and_zed_x_nano",
    "xarm6_with_robotiq_2f_85_and_d435",
    "xarm6_with_robotiq_2f_140_and_d435",
    "xarm5_with_d435",
    "xarm6_with_d435",
    "xarm7_with_d435",
    "uf850_with_d435",
    "xarm5_with_gripper_and_d435",
    "xarm7_with_gripper_and_d435",
    "uf850_with_gripper_and_d435",
    "ft_sensor",
    "xarm5_with_ft_sensor",
    "xarm6_with_ft_sensor",
    "xarm7_with_ft_sensor",
    "uf850_with_ft_sensor",
    "xarm5_with_ft_sensor_and_gripper",
    "xarm6_with_ft_sensor_and_gripper",
    "xarm7_with_ft_sensor_and_gripper",
    "uf850_with_ft_sensor_and_gripper",
    "xarm5_with_ft_sensor_and_vacuum_gripper",
    "xarm6_with_ft_sensor_and_vacuum_gripper",
    "xarm7_with_ft_sensor_and_vacuum_gripper",
    "uf850_with_ft_sensor_and_vacuum_gripper",
    "xarm_base_plate",
    "uf850_base_plate",
    "lite6_base_plate",
    "xarm5_with_base_plate",
    "xarm6_with_base_plate",
    "xarm7_with_base_plate",
    "uf850_with_base_plate",
    "lite6_with_base_plate",
    "al0700",
    "xarm5_with_al0700",
    "xarm6_with_al0700",
    "xarm7_with_al0700",
]


# Ready poses checked on each model's scene.
LITE6_STUDIO_READY_Q = np.deg2rad([0, 9.9, 31.8, 0, 21.9, 0])
LITE6_READY_MODELS = (
    "lite6",
    "lite6_with_gripper",
    "lite6_with_vacuum_gripper",
    "lite6_with_d435",
    "lite6_with_gripper_and_d435",
)
G2_READY_MODELS = ("xarm5_with_gripper", "xarm6_with_gripper", "xarm7_with_gripper", "uf850_with_gripper")
READY_LAST_LINK = {
    f"{arm}_with_{suffix}": last_link
    for arm, last_link in {"xarm5": "link5", "xarm6": "link6", "xarm7": "link7", "uf850": "link6"}.items()
    for suffix in (
        "gripper",
        "bio_gripper",
        "robotiq_2f_85",
        "robotiq_2f_140",
        "vacuum_gripper",
        "d435",
        "gripper_and_d435",
        "ft_sensor",
        "ft_sensor_and_gripper",
        "ft_sensor_and_vacuum_gripper",
    )
}
# xArm 5 and xArm 7 reuse the xArm 6 meshes: xarm5 sets meshdir="../xarm6/assets" and
# xarm7 names files under ../../xarm6, so they are exempt from the mesh path rules.
SHARED_XARM6_MESHES = frozenset({"xarm5", "xarm7"})


class AllModelsLoadingTest(unittest.TestCase):
    def test_models_directory_categories_match_registry(self):
        """MODELS_ROOT uses the 5 categorized subdirectories matching MODEL_CATEGORIES."""
        top_dirs = sorted(p.name for p in MODELS_ROOT.iterdir() if p.is_dir())
        top_files = {p.name for p in MODELS_ROOT.iterdir() if not p.is_dir()}
        self.assertEqual(top_dirs, sorted(MODEL_CATEGORIES))
        self.assertLessEqual(top_files, {"README.md", "README_zh.md"})
        for category, expected_names in MODEL_CATEGORIES.items():
            cat_dir = MODELS_ROOT / category
            self.assertTrue(cat_dir.is_dir(), f"Missing category directory: {category}")
            self.assertTrue(all(p.is_dir() for p in cat_dir.iterdir()), f"Non-directory inside {category}/")
            self.assertEqual(sorted(p.name for p in cat_dir.iterdir()), sorted(expected_names))

    @pytest.mark.slow
    def test_all_models_exist(self):
        """The model list is the single snapshot of available models; every name resolves."""
        self.assertEqual(sorted(available_models()), sorted(ALL_MODELS))
        self.assertEqual(set(COMPOSED_MODELS), {n for n in ALL_MODELS if not model_dir(n).is_dir()})
        for name in ALL_MODELS:
            if is_composed_model(name):
                scene_xml = resolve_model_path(name, scene=True)
                primary_xml = resolve_model_path(name, scene=False)
            else:
                part_dir = model_dir(name)
                self.assertTrue(part_dir.is_dir(), f"Model directory {name} does not exist")
                scene_xml = part_dir / "scene.xml"
                primary_xml = part_dir / f"{name}.xml"
            self.assertTrue(scene_xml.is_file(), f"{name}/scene.xml not found")
            self.assertTrue(primary_xml.is_file(), f"{name}/{name}.xml not found")
        # task scenes across all 5 arm+gripper pairs (pick_place, box_pack) and xarm6 obstacles
        for arm, gripper in TASK_GRIPPERS.items():
            for task in ("pick_place", "box_pack"):
                path = resolve_arm_scene(arm, gripper, task)
                self.assertEqual(path.name, f"scene_{task}.xml")
                self.assertTrue(path.is_file(), f"{arm} {task} scene not found")
        self.assertTrue((model_dir("xarm6") / "scene_obstacles.xml").is_file())

    def test_resolve_model_path_support(self):
        """Verify resolve_model_path and in-memory compose_model work across all models."""
        for name in ALL_MODELS:
            path = resolve_model_path(name)
            self.assertTrue(path.is_file(), f"Could not resolve model {name}")
            self.assertEqual(path.name, "scene.xml")
        m_mem = compose_model("xarm6_with_ft_sensor_and_gripper", scene=True)
        self.assertEqual(m_mem.nsensor, 2)

        # Nonexistent model should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            resolve_model_path("non_existent_robot_123")

    def test_scene_headlight_and_part_materials_xml(self):
        """Compile-free XML check of scene headlight speculars and part PBR materials / geom bindings."""

        def _floats(text: str) -> list[float]:
            return [float(tok) for tok in text.split()]

        def _xml_materials(root: ET.Element) -> dict[str, dict[str, object]]:
            mats: dict[str, dict[str, object]] = {}
            for el in root.findall("./asset/material"):
                name = el.get("name")
                if name:
                    mats[name] = {
                        k: _floats(v) if k == "rgba" else float(v)
                        for k, v in el.attrib.items()
                        if k != "name"
                    }
            return mats

        def _default_groups(root: ET.Element) -> dict[str, str]:
            groups: dict[str, str] = {}

            def _walk(node: ET.Element, inherited: str | None) -> None:
                geom_el = node.find("geom")
                grp = geom_el.get("group") if geom_el is not None and geom_el.get("group") is not None else inherited
                cls = node.get("class")
                if cls and grp is not None:
                    groups[cls] = grp
                for child in node.findall("default"):
                    _walk(child, grp)

            for top in root.findall("./default"):
                _walk(top, None)
            return groups

        def _body_visual_materials(root: ET.Element, body_name: str) -> dict[str, str]:
            groups = _default_groups(root)
            body = root.find(f".//body[@name='{body_name}']")
            self.assertIsNotNone(body, body_name)
            bindings: dict[str, str] = {}
            for g in body.findall("geom"):
                grp = g.get("group") or groups.get(g.get("class", ""))
                if grp == "2" and g.get("mesh"):
                    bindings[g.get("mesh")] = g.get("material", "")
            return bindings

        # 1. Headlight specular values in static and composed scenes (without MjModel compilation).
        for model_name, expected_spec in (
            ("xarm6", [0.0, 0.0, 0.0]),
            ("lite6", [0.0, 0.0, 0.0]),
            ("vacuum_gripper", [0.0, 0.0, 0.0]),
            ("gripper_g2", [0.35, 0.35, 0.38]),
            ("xarm5_with_gripper", [0.35, 0.35, 0.38]),
            ("xarm6_with_gripper", [0.35, 0.35, 0.38]),
            ("bio_gripper_g2", [0.35, 0.35, 0.38]),
            ("xarm6_with_bio_gripper", [0.35, 0.35, 0.38]),
            ("robotiq_mounting", [0.35, 0.35, 0.38]),
            ("robotiq_2f_85", [0.35, 0.35, 0.38]),
            ("robotiq_2f_140", [0.35, 0.35, 0.38]),
            ("xarm_base_plate", [0.35, 0.35, 0.38]),
            ("uf850_base_plate", [0.35, 0.35, 0.38]),
            ("lite6_base_plate", [0.35, 0.35, 0.38]),
            ("camera_stand", [0.35, 0.35, 0.38]),
            ("d405", [0.35, 0.35, 0.38]),
            ("d435", [0.35, 0.35, 0.38]),
            ("gemini_305", [0.35, 0.35, 0.38]),
            ("zed_x_nano", [0.35, 0.35, 0.38]),
            ("camera_stand_with_d435", [0.35, 0.35, 0.38]),
            ("xarm6_with_d435", [0.35, 0.35, 0.38]),
            ("lite6_with_d435", [0.35, 0.35, 0.38]),
            ("lite6_with_gripper_and_d435", [0.35, 0.35, 0.38]),
            ("al0700", [0.35, 0.35, 0.38]),
            ("ft_sensor", [0.55, 0.57, 0.60]),
            ("xarm6_with_ft_sensor_and_gripper", [0.55, 0.57, 0.60]),
        ):
            with self.subTest(headlight=model_name):
                root = ET.parse(resolve_model_path(model_name, scene=True)).getroot()
                hl = root.find("./visual/headlight")
                self.assertIsNotNone(hl, model_name)
                np.testing.assert_allclose(_floats(hl.get("specular", "")), expected_spec, atol=1e-6)

        ft_cam_xml = compose_spec(
            arm="xarm6", ft_sensor=True, gripper="gripper_g2", camera="d435", scene=True
        ).to_xml()
        ft_cam_hl = ET.fromstring(ft_cam_xml).find("./visual/headlight")
        self.assertIsNotNone(ft_cam_hl)
        np.testing.assert_allclose(_floats(ft_cam_hl.get("specular", "")), [0.55, 0.57, 0.60], atol=1e-6)

        # 2. Frosted anodized aluminum reference on Gripper G2, plus G2 base & silicone bindings.
        g2_root = ET.parse(model_dir("gripper_g2") / "gripper_g2.xml").getroot()
        g2_mats = _xml_materials(g2_root)
        g2_alu = g2_mats["g2_anodized_aluminum"]
        np.testing.assert_allclose(g2_alu["rgba"], [0.60, 0.62, 0.64, 1.0], atol=1e-6)
        for key, expected in (
            ("specular", 0.72),
            ("shininess", 0.16),
            ("reflectance", 0.03),
            ("metallic", 0.8),
            ("roughness", 0.64),
        ):
            self.assertAlmostEqual(float(g2_alu[key]), expected, places=6, msg=key)

        g2_ab = g2_mats["g2_anodized_black"]
        np.testing.assert_allclose(g2_ab["rgba"], [0.12, 0.12, 0.125, 1.0], atol=1e-6)
        for key, expected in (
            ("specular", 0.50),
            ("shininess", 0.18),
            ("reflectance", 0.02),
            ("metallic", 0.8),
            ("roughness", 0.62),
        ):
            self.assertAlmostEqual(float(g2_ab[key]), expected, places=6, msg=key)

        g2_sil = g2_mats["g2_silicone"]
        np.testing.assert_allclose(g2_sil["rgba"], [0.92, 0.92, 0.90, 0.75], atol=1e-6)
        for key, expected in (("specular", 0.45), ("shininess", 0.55), ("metallic", 0.0), ("roughness", 0.30)):
            self.assertAlmostEqual(float(g2_sil[key]), expected, places=6, msg=key)

        self.assertEqual(
            _body_visual_materials(g2_root, "xarm_gripper_base_link"),
            {
                "base_white_vis": "white",
                "base_silver_vis": "g2_anodized_aluminum",
                "base_black_vis": "black",
                "base_anodized_black_vis": "g2_anodized_black",
            },
        )
        for side in ("left", "right"):
            self.assertEqual(
                _body_visual_materials(g2_root, f"{side}_finger"),
                {f"{side}_finger_black_vis": "black", f"{side}_finger_silicone_vis": "g2_silicone"},
            )
        composed_g2_root = ET.parse(resolve_model_path("xarm6_with_ft_sensor_and_gripper", scene=True)).getroot()
        self.assertEqual(
            _body_visual_materials(composed_g2_root, "left_finger"),
            {"g2_left_finger_black_vis": "black", "g2_left_finger_silicone_vis": "g2_silicone"},
        )

        # 3. Shared frosted anodized aluminum across Bio G2, base plates, stand, Robotiq adapter, cameras.
        def _assert_same_material(actual: dict[str, object], ref: dict[str, object], msg: str) -> None:
            for attr in ("rgba", "specular", "shininess", "reflectance", "metallic", "roughness"):
                np.testing.assert_allclose(actual[attr], ref[attr], atol=1e-6, err_msg=f"{msg}:{attr}")

        bio_root = ET.parse(model_dir("bio_gripper_g2") / "bio_gripper_g2.xml").getroot()
        bio_mats = _xml_materials(bio_root)
        _assert_same_material(bio_mats["bio_g2_anodized_aluminum"], g2_alu, "bio_g2")
        self.assertEqual(
            _body_visual_materials(bio_root, "bio_gripper_g2_base_link"),
            {"base_white_vis": "white", "base_silver_vis": "bio_g2_anodized_aluminum"},
        )
        for side in ("left", "right"):
            self.assertEqual(
                _body_visual_materials(bio_root, f"bio_gripper_g2_{side}_finger"),
                {f"{side}_finger_vis": "bio_g2_anodized_aluminum"},
            )

        for model_name, mat_name in (
            ("xarm_base_plate", "xarm_plate_material"),
            ("uf850_base_plate", "uf850_plate_material"),
            ("lite6_base_plate", "lite6_plate_material"),
            ("robotiq_mounting", "robotiq_mounting_aluminum"),
            ("camera_stand", "stand_anodized_aluminum"),
            ("d405", "d405_anodized_aluminum"),
            ("d435", "d435_anodized_aluminum"),
            ("gemini_305", "gemini_305_anodized_aluminum"),
        ):
            with self.subTest(aluminum=model_name):
                mats = _xml_materials(ET.parse(model_dir(model_name) / f"{model_name}.xml").getroot())
                _assert_same_material(mats[mat_name], g2_alu, model_name)

        zed_mats = _xml_materials(ET.parse(model_dir("zed_x_nano") / "zed_x_nano.xml").getroot())
        np.testing.assert_allclose(zed_mats["zed_x_nano_anodized_aluminum"]["rgba"], [0.15, 0.16, 0.17, 1.0], atol=1e-6)
        for cam in ("d405", "d435", "gemini_305", "zed_x_nano"):
            cam_mats = _xml_materials(ET.parse(model_dir(cam) / f"{cam}.xml").getroot())
            np.testing.assert_allclose(cam_mats[f"{cam}_optical_glass"]["rgba"], [0.025, 0.03, 0.035, 1.0], atol=1e-6)

        # 4. AI1500 F/T sensor stainless steel adapter ring vs matte output housing.
        ft_mats = _xml_materials(ET.parse(model_dir("ft_sensor") / "ft_sensor.xml").getroot())
        ring = ft_mats["ft_sensor_part_02_mat"]
        output = ft_mats["ft_sensor_part_01_mat"]
        self.assertTrue(ring["rgba"][0] < ring["rgba"][1] < ring["rgba"][2] < 0.85)
        self.assertGreaterEqual(float(ring["specular"]), 0.95)
        self.assertGreaterEqual(float(ring["metallic"]), 0.9)
        self.assertTrue(0.0 <= float(ring["roughness"]) <= 0.2)
        self.assertLessEqual(float(output["specular"]), 0.4)

    @pytest.mark.slow
    def test_every_model_compiles_steps_and_starts_from_its_keyframes(self):
        """Every model, scene and task scene compiles and runs forward without warnings, then steps 100 times.

        Each scene compiles once. On it, the authoring rules hold, every keyframe steps cleanly,
        home and init follow the start rules, and the ready poses listed above hold.
        """
        self.assertLessEqual(
            {*LITE6_READY_MODELS, *G2_READY_MODELS, *READY_LAST_LINK, *SHARED_XARM6_MESHES}, set(ALL_MODELS)
        )
        for name in ALL_MODELS:
            primary_xml = resolve_model_path(name, scene=False)
            scene_xml = resolve_model_path(name, scene=True)
            xmls = [primary_xml, scene_xml]
            if (model_dir(name) / "scene_obstacles.xml").is_file():
                xmls.append(model_dir(name) / "scene_obstacles.xml")
            arm = name.removesuffix("_with_gripper")
            if TASK_GRIPPERS.get(arm) and name == f"{arm}_with_gripper":
                xmls += [resolve_arm_scene(arm, TASK_GRIPPERS[arm], task) for task in ("pick_place", "box_pack")]
            for xml_file in xmls:
                m = None
                with self.subTest(model=name, xml=xml_file.name):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        m = mujoco.MjModel.from_xml_path(str(xml_file))
                    self._check_forward_and_step(m, caught, xml_file)
                if xml_file == scene_xml and m is not None:
                    self._check_authoring(name, primary_xml, m)
                    self._check_keyframes(name, m)
                    self._check_home_and_init(name, m)
                    self._check_ready_pose(name, m)

    def _check_authoring(self, name, primary_xml, m):
        """Meshes load from the model's own assets folder; visual geoms (group 2) never collide and
        every other geom but the floor is a collision geom (group 3)."""
        with self.subTest(model=name, check="authoring"):
            if name not in SHARED_XARM6_MESHES:
                root = ET.parse(primary_xml).getroot()
                if not is_composed_model(name):
                    compiler = root.find("compiler")
                    self.assertIsNotNone(compiler)
                    self.assertEqual(compiler.get("meshdir"), "assets", f"{name}.xml must declare meshdir='assets'")
                for mesh_el in root.findall("./asset/mesh"):
                    file_attr = mesh_el.get("file", "")
                    self.assertFalse(file_attr.startswith(".."), f"{name}: cross-folder mesh path {file_attr}")
            for g in range(m.ngeom):
                geom = m.geom(g).name or str(g)
                if geom == "floor":
                    continue
                group = int(m.geom_group[g])
                self.assertIn(group, (2, 3), f"{name}: geom {geom} in group {group}")
                if group == 2:
                    self.assertEqual((int(m.geom_contype[g]), int(m.geom_conaffinity[g])), (0, 0),
                                     f"{name}: visual geom {geom} collides")

    def _check_forward_and_step(self, m, caught, xml_file):
        d = mujoco.MjData(m)
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        issues = [str(w.message) for w in caught] + [
            f"{mujoco.mjtWarning(i).name}x{d.warning[i].number}"
            for i in range(len(d.warning)) if d.warning[i].number
        ]
        self.assertEqual(issues, [], f"warnings for {xml_file}")
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)

        # Simulate 100 steps
        for _ in range(100):
            mujoco.mj_step(m, d)

        self.assertFalse(np.isnan(d.qpos).any(), f"NaN in qpos for {xml_file}")
        self.assertFalse(np.isinf(d.qpos).any(), f"Inf in qpos for {xml_file}")
        self.assertFalse(np.isnan(d.qvel).any(), f"NaN in qvel for {xml_file}")
        self.assertFalse(np.isinf(d.qvel).any(), f"Inf in qvel for {xml_file}")

    def _check_keyframes(self, name, m):
        """Every keyframe resets and steps 20 times without NaN."""
        d = mujoco.MjData(m)
        for key_id in range(m.nkey):
            key_name = m.key(key_id).name
            with self.subTest(model=name, keyframe=key_name):
                mujoco.mj_resetDataKeyframe(m, d, key_id)
                mujoco.mj_forward(m, d)
                for _ in range(20):
                    mujoco.mj_step(m, d)
                self.assertFalse(np.isnan(d.qpos).any(), f"NaN in qpos at keyframe {key_name}")

    def _check_home_and_init(self, name, m):
        """Every arm model's home is all-zero joints; floor-reaching combos add init (= ready)."""
        arm = [int(m.jnt_qposadr[j]) for j in range(m.njnt)
               if re.fullmatch(r"joint\d+", m.joint(j).name or "")]
        if not arm:
            return
        with self.subTest(model=name, check="home and init"):
            home = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
            self.assertEqual(home, 0, "home must be keyframe 0")
            np.testing.assert_array_equal(m.key(home).qpos[arm], np.zeros(len(arm)))
            arm_acts = [
                a
                for a in range(m.nu)
                if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                and re.fullmatch(r"joint\d+", m.joint(int(m.actuator_trnid[a, 0])).name or "")
            ]
            np.testing.assert_array_equal(m.key(home).ctrl[arm_acts], np.zeros(len(arm_acts)))
            rail_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "al0700_slide")
            if rail_jnt >= 0:
                rail_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "al0700_position")
                self.assertEqual(float(m.key(home).qpos[int(m.jnt_qposadr[rail_jnt])]), 0.0)
                self.assertEqual(float(m.key(home).ctrl[rail_act]), 0.0)
            assembly = MODEL_ASSEMBLIES.get(name)
            init = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "init")
            self.assertEqual(init >= 0, needs_combo_init(assembly))
            if init < 0:
                self.assertEqual(initial_keyframe(m), 0)
                return
            self.assertEqual(initial_keyframe(m), init)
            ready = m.key("ready")
            np.testing.assert_array_equal(m.key(init).qpos, ready.qpos)
            np.testing.assert_array_equal(m.key(init).ctrl, ready.ctrl)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, init)
            mujoco.mj_forward(m, d)
            self.assertEqual(d.ncon, 0, f"{name} must start contact-free")

    def _check_ready_pose(self, name, m):
        """Lite 6 ready matches Studio angles and the 200 mm flange pose; xArm 5/6/7 and UF850
        combination ready poses point downward, with the G2 TCP at (300, 0, 300) mm."""
        if name not in {*LITE6_READY_MODELS, *G2_READY_MODELS, *READY_LAST_LINK}:
            return
        with self.subTest(model=name, check="ready pose"):
            d = mujoco.MjData(m)
            ready_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready")
            self.assertGreaterEqual(ready_id, 0)
            mujoco.mj_resetDataKeyframe(m, d, ready_id)
            mujoco.mj_forward(m, d)
            if name in LITE6_READY_MODELS:
                np.testing.assert_allclose(d.qpos[:6], LITE6_STUDIO_READY_Q, atol=1e-10)
                np.testing.assert_allclose(d.ctrl[:6], LITE6_STUDIO_READY_Q, atol=1e-10)
                # Tool TCP offsets differ; the shared flange pose is the Studio reference.
                np.testing.assert_allclose(d.body("link6").xpos, [0.2, 0, 0.2], atol=0.001)
                np.testing.assert_allclose(
                    d.body("link6").xmat.reshape(3, 3), np.diag([1, -1, -1]), atol=1e-5,
                )
            if name in G2_READY_MODELS:
                site = d.site("attachment_site")
                np.testing.assert_allclose(site.xpos, [0.3, 0.0, 0.3], atol=1e-5)
                np.testing.assert_allclose(site.xmat.reshape(3, 3), np.diag([1, -1, -1]), atol=2e-5)
            if name in READY_LAST_LINK:
                np.testing.assert_allclose(
                    d.body(READY_LAST_LINK[name]).xmat.reshape(3, 3), np.diag([1, -1, -1]), atol=2e-5,
                )

    @pytest.mark.slow
    def test_standalone_remaining_grippers_flange_up_and_mounted_combos_unchanged(self):
        """Standalone vacuum and Lite6 grippers flip flange up (+Z) without altering mounted combos."""
        standalone = (
            ("vacuum_gripper", "xarm_vacuum_gripper_link", 0.20, "suction_site", 0.126),
            ("lite6_gripper", "uflite_gripper_link", 0.18, "link_tcp", 0.0836),
            ("lite6_vacuum_gripper", "uflite_vacuum_gripper_link", 0.17, "suction_site", 0.061),
        )
        for name, root_body, base_z, site_name, tcp_z in standalone:
            for scene in (False, True):
                with self.subTest(model=name, scene=scene):
                    m = mujoco.MjModel.from_xml_path(str(resolve_model_path(name, scene=scene)))
                    d = mujoco.MjData(m)
                    mujoco.mj_forward(m, d)
                    base_pos = d.body(root_body).xpos
                    base_mat = d.body(root_body).xmat.reshape(3, 3)
                    site_pos = d.site(site_name).xpos
                    np.testing.assert_allclose(base_pos, [0.0, 0.0, base_z], atol=1e-12)
                    np.testing.assert_allclose(base_mat, np.diag([1.0, -1.0, -1.0]), atol=1e-12)
                    np.testing.assert_allclose(site_pos, [0.0, 0.0, base_z - tcp_z], atol=1e-12)
                    self.assertLess(site_pos[2], base_pos[2])
                    self.assertEqual(d.ncon, 0)

        combos = (
            ("xarm5_with_vacuum_gripper", "link5", "xarm_vacuum_gripper_link", 0.126),
            ("xarm6_with_vacuum_gripper", "link6", "xarm_vacuum_gripper_link", 0.126),
            ("xarm7_with_vacuum_gripper", "link7", "xarm_vacuum_gripper_link", 0.126),
            ("uf850_with_vacuum_gripper", "link6", "xarm_vacuum_gripper_link", 0.126),
            ("xarm6_with_ft_sensor_and_vacuum_gripper", "ft_sensor_output", "xarm_vacuum_gripper_link", 0.126),
            ("lite6_with_gripper", "link6", "uflite_gripper_link", 0.0836),
            ("lite6_with_vacuum_gripper", "link6", "uflite_vacuum_gripper_link", 0.061),
        )
        for name, parent_body, tool_body, tcp_z in combos:
            with self.subTest(combo=name):
                m = compose_model(name, scene=True)
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
                parent = d.body(parent_body)
                parent_pos = parent.xpos
                parent_rot = parent.xmat.reshape(3, 3)
                tool = d.body(tool_body)
                np.testing.assert_allclose(parent_rot.T @ (tool.xpos - parent_pos), [0.0, 0.0, 0.0], atol=1e-12)
                np.testing.assert_allclose(parent_rot.T @ tool.xmat.reshape(3, 3), np.eye(3), atol=1e-12)
                tcp_in_parent = parent_rot.T @ (d.site("attachment_site").xpos - parent_pos)
                np.testing.assert_allclose(tcp_in_parent, [0.0, 0.0, tcp_z], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
