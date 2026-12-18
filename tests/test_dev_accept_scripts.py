"""Tests for shared headless smoke entrypoint and hardened dev acceptance scripts."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent
HAS_DEV_ACCEPT = (ROOT / "dev" / "accept.sh").is_file() and (ROOT / "dev" / "accept_golden.sh").is_file()


def _create_fake_conda_envs(root: Path, env_name: str = "py314", *, report_marker: str = "ok") -> Path:
    """Create a tiny fake conda env whose ``python`` satisfies env probe and writes fake golden reports."""
    bin_dir = root / env_name / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_path = bin_dir / "python"
    real_py = shutil.which("python3") or "/usr/bin/python3"
    py_path.write_text(
        f"""#!{real_py}
import json
from pathlib import Path
import sys

args = sys.argv[1:]
if len(args) >= 2 and args[0] == "-c" and "mujoco.__version__" in args[1]:
    print("3.14.0 4.1.0 2.0.0")
    sys.exit(0)
if len(args) >= 2 and args[0] == "-m" and args[1] == "ufactory_mujoco":
    if "--report" in args:
        report_idx = args.index("--report")
        out_path = Path(args[report_idx + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd_args = [a for i, a in enumerate(args[2:]) if a != "--report" and (i == 0 or args[2 + i - 1] != "--report")]
        out_path.write_text(
            json.dumps({{"marker": {report_marker!r}, "cmd": cmd_args}}) + "\\n",
            encoding="utf-8",
        )
    sys.exit(0)
# Run inline stdin heredocs or scripts as normal python3 (for verify_golden_reports).
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = ["python", *args[1:]]
    exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
if args and args[0] == "-c":
    exec(compile(args[1], "<string>", "exec"), {{"__name__": "__main__"}})
    sys.exit(0)
raise SystemExit(f"unexpected fake python invocation: {{args!r}}")
""",
        encoding="utf-8",
    )
    py_path.chmod(0o755)
    return root


def _accept_env(tmp_path: Path, conda_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["ACCEPT_OUTPUT_ROOT"] = str(tmp_path / "accept")
    if conda_dir is not None:
        env["CONDA_ENVS_DIR"] = str(conda_dir)
    return env


def test_shared_smoke_script_and_ci_wiring() -> None:
    """scripts/smoke_examples.sh exists, is valid bash, and CI invokes it directly."""
    smoke = ROOT / "scripts" / "smoke_examples.sh"
    assert smoke.is_file()
    res = subprocess.run(["bash", "-n", str(smoke)], cwd=ROOT, text=True, capture_output=True, timeout=15)
    assert res.returncode == 0, res.stderr

    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "bash scripts/smoke_examples.sh" in ci_text


@pytest.mark.skipif(not HAS_DEV_ACCEPT, reason="dev/ is gitignored and absent in clean checkouts")
def test_accept_scripts_syntax_and_no_ci_scraping_or_rm_rf() -> None:
    """Verify dev/accept.sh and dev/accept_golden.sh bash syntax and remove brittle anti-patterns."""
    for rel in ("dev/accept.sh", "dev/accept_golden.sh"):
        res = subprocess.run(["bash", "-n", str(ROOT / rel)], cwd=ROOT, text=True, capture_output=True, timeout=15)
        assert res.returncode == 0, f"{rel}: {res.stderr}"

    accept_text = (ROOT / "dev" / "accept.sh").read_text(encoding="utf-8")
    golden_text = (ROOT / "dev" / "accept_golden.sh").read_text(encoding="utf-8")
    assert "scripts/smoke_examples.sh" in accept_text
    assert ".github/workflows/ci.yml" not in accept_text
    assert not re.search(r"\bpython3\b", accept_text)
    assert 'rm -rf "$O"' not in accept_text
    assert 'rm -rf "$O"' not in golden_text
    assert "/opt/conda_envs" not in golden_text or 'CONDA_ENVS_DIR="${CONDA_ENVS_DIR:-/opt/conda_envs}"' in golden_text


@pytest.mark.skipif(not HAS_DEV_ACCEPT, reason="dev/ is gitignored and absent in clean checkouts")
@pytest.mark.parametrize("bad_label", ["../escape", "a/b", ".", "..", "bad label", "x$y", ""])
def test_accept_and_golden_reject_invalid_labels(tmp_path: Path, bad_label: str) -> None:
    env = _accept_env(tmp_path)
    for cmd in (
        ["bash", str(ROOT / "dev" / "accept.sh"), bad_label],
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "record", bad_label],
    ):
        res = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, timeout=15)
        assert res.returncode == 2, f"{cmd}: expected exit 2, got {res.returncode} stderr={res.stderr!r}"


@pytest.mark.skipif(not HAS_DEV_ACCEPT, reason="dev/ is gitignored and absent in clean checkouts")
def test_accept_and_golden_refuse_existing_and_symlinked_output_dirs(tmp_path: Path) -> None:
    env = _accept_env(tmp_path)
    accept_root = tmp_path / "accept"
    existing = accept_root / "run1"
    existing.mkdir(parents=True)
    sentinel = existing / "keep.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")

    # Existing output dir is refused without touching historical contents.
    res1 = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept.sh"), "run1"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res1.returncode == 2
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"

    res2 = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "record", "run1"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res2.returncode == 2
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"

    # Symlinked output path is also refused.
    outside = tmp_path / "outside"
    outside.mkdir()
    sym_out = accept_root / "symrun"
    sym_out.symlink_to(outside, target_is_directory=True)
    res3 = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept.sh"), "symrun"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res3.returncode == 2


@pytest.mark.skipif(not HAS_DEV_ACCEPT, reason="dev/ is gitignored and absent in clean checkouts")
def test_golden_mode_cli_and_baseline_isolation_checks(tmp_path: Path) -> None:
    env = _accept_env(tmp_path)
    accept_root = tmp_path / "accept"
    accept_root.mkdir(parents=True)

    # Missing mode, unknown mode, wrong arity.
    for args in (
        [],
        ["invalid", "run1"],
        ["record"],
        ["record", "run1", "extra"],
        ["compare", "run1"],
        ["compare", "run1", "base", "extra"],
    ):
        res = subprocess.run(
            ["bash", str(ROOT / "dev" / "accept_golden.sh"), *args],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=15,
        )
        assert res.returncode == 2, f"args={args}: got {res.returncode} stderr={res.stderr!r}"

    # Symlink baseline, missing baseline, missing golden-py314, output==baseline, containment.
    fake_base = tmp_path / "base_missing_subdir"
    fake_base.mkdir()
    res_sub = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "c1", str(fake_base)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_sub.returncode == 2
    assert not (accept_root / "c1").exists()

    sym_base = tmp_path / "sym_base"
    sym_base.symlink_to(fake_base, target_is_directory=True)
    res_sym = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "c2", str(sym_base)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_sym.returncode == 2

    # Output inside baseline or baseline inside output.
    base_with_env = tmp_path / "base_container"
    (base_with_env / "golden-py314").mkdir(parents=True)
    nested_env = os.environ.copy()
    nested_env["ACCEPT_OUTPUT_ROOT"] = str(base_with_env)
    res_in = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cand", str(base_with_env)],
        cwd=ROOT,
        env=nested_env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_in.returncode == 2

    parent_base = accept_root / "cand_parent" / "sub_base"
    (parent_base / "golden-py314").mkdir(parents=True)
    res_parent = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cand_parent", str(parent_base)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert res_parent.returncode == 2


@pytest.mark.skipif(not HAS_DEV_ACCEPT, reason="dev/ is gitignored and absent in clean checkouts")
def test_golden_record_and_compare_strict_validation(tmp_path: Path) -> None:
    conda_dir = _create_fake_conda_envs(tmp_path / "conda_ok", "py314", report_marker="v1")
    env = _accept_env(tmp_path, conda_dir)

    # 1. Record 30 reports -> PASS
    res_rec = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "record", "base_v1"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_rec.returncode == 0, res_rec.stdout + res_rec.stderr
    base_dir = tmp_path / "accept" / "base_v1"
    assert len(list((base_dir / "golden-py314").glob("*.json"))) == 30

    # 2. Compare identical -> PASS
    res_cmp_ok = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cmp_ok", str(base_dir)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_cmp_ok.returncode == 0, res_cmp_ok.stdout + res_cmp_ok.stderr

    # 3. Missing 1 JSON in baseline -> FAIL and logs missing file
    bad_missing = tmp_path / "base_missing_one"
    shutil.copytree(base_dir, bad_missing)
    (bad_missing / "golden-py314" / "pp_default.xarm6.json").unlink()
    res_missing = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cmp_missing", str(bad_missing)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_missing.returncode != 0
    diff_log_missing = (tmp_path / "accept" / "cmp_missing" / "golden_diff.log").read_text(encoding="utf-8")
    assert "MISSING py314 baseline/pp_default.xarm6.json" in diff_log_missing

    # 4. Corrupt/empty JSON in baseline -> FAIL
    bad_corrupt = tmp_path / "base_corrupt"
    shutil.copytree(base_dir, bad_corrupt)
    (bad_corrupt / "golden-py314" / "bp_c3.lite6.json").write_text("{not-json", encoding="utf-8")
    res_corrupt = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cmp_corrupt", str(bad_corrupt)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_corrupt.returncode != 0
    diff_log_corrupt = (tmp_path / "accept" / "cmp_corrupt" / "golden_diff.log").read_text(encoding="utf-8")
    assert "CORRUPT py314 baseline/bp_c3.lite6.json" in diff_log_corrupt

    # 5. 1-byte content diff -> FAIL and records DIFF
    conda_diff = _create_fake_conda_envs(tmp_path / "conda_diff", "py314", report_marker="v2")
    env_diff = _accept_env(tmp_path, conda_diff)
    res_byte_diff = subprocess.run(
        ["bash", str(ROOT / "dev" / "accept_golden.sh"), "compare", "cmp_diff", str(base_dir)],
        cwd=ROOT,
        env=env_diff,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert res_byte_diff.returncode != 0
    diff_log_bytes = (tmp_path / "accept" / "cmp_diff" / "golden_diff.log").read_text(encoding="utf-8")
    assert "DIFF py314 pp_default.lite6.json" in diff_log_bytes


HAS_DEV_DYN = (ROOT / "dev" / "dyn" / "build_candidate_models.py").is_file() and (
    ROOT / "dev" / "dyn" / "evaluate_dataset_ab.py"
).is_file()


def _import_dev_dyn_module(module_name: str):
    import importlib.util

    path = ROOT / "dev" / "dyn" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"_dev_dyn_{module_name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not HAS_DEV_DYN, reason="dev/dyn is gitignored and absent in clean checkouts")
def test_dyn_candidate_models_meshdir_resolution_and_zero_warning_load(tmp_path: Path) -> None:
    """S2: build_candidate_models resolves shared xarm5 meshdir and rejects missing meshes."""
    import xml.etree.ElementTree as ET

    bcm = _import_dev_dyn_module("build_candidate_models")

    xarm5_src = ROOT / "ufactory_mujoco" / "models" / "robots" / "xarm5" / "xarm5.xml"
    root = ET.parse(xarm5_src).getroot()
    resolved = bcm._resolve_and_verify_meshdir(root, xarm5_src)
    assert resolved == (ROOT / "ufactory_mujoco" / "models" / "robots" / "xarm6" / "assets").resolve()

    broken_xml = tmp_path / "broken_xarm5.xml"
    root.find("compiler").set("meshdir", "nonexistent_assets")
    ET.ElementTree(root).write(broken_xml, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="meshdir"):
        bcm._resolve_and_verify_meshdir(ET.parse(broken_xml).getroot(), broken_xml)

    # Even with an empty existing dir, missing mesh files are caught before writing.
    empty_dir = tmp_path / "empty_assets"
    empty_dir.mkdir()
    root.find("compiler").set("meshdir", "empty_assets")
    ET.ElementTree(root).write(broken_xml, encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="referenced mesh file\\(s\\) missing"):
        bcm._resolve_and_verify_meshdir(ET.parse(broken_xml).getroot(), broken_xml)

    # All 3 regenerated dev/dyn candidate models and scenes load with zero warnings.
    for arm in ("xarm5", "xarm6", "xarm7"):
        cand_xml = ROOT / "dev" / "dyn" / "models" / arm / f"{arm}_uj_2403.xml"
        cand_scene = ROOT / "dev" / "dyn" / "models" / arm / "scene_uj_2403.xml"
        if cand_xml.is_file():
            bcm._load_xml_without_warnings(cand_xml)
            bcm._load_xml_without_warnings(cand_scene)


@pytest.mark.skipif(not HAS_DEV_DYN, reason="dev/dyn is gitignored and absent in clean checkouts")
def test_evaluate_dataset_ab_refuses_identical_inertials_and_requires_baseline(tmp_path: Path) -> None:
    """S2: evaluate_dataset_ab refuses identical A/B inertials and requires --baseline-models-root."""
    ev = _import_dev_dyn_module("evaluate_dataset_ab")

    pub_x6 = ROOT / "ufactory_mujoco" / "models" / "robots" / "xarm6" / "xarm6.xml"
    cand_x6 = ROOT / "dev" / "dyn" / "models" / "xarm6" / "xarm6_uj_2403.xml"
    if cand_x6.is_file():
        with pytest.raises(ValueError, match="identical link1..6 inertials"):
            ev.validate_ab_model_pair("xarm6", 6, pub_x6, cand_x6)

    # CLI requires --baseline-models-root.
    with pytest.raises(SystemExit) as exc:
        ev.main(["--dataset-root", str(tmp_path)])
    assert exc.value.code == 2

