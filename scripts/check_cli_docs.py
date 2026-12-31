"""Verify CLI entrypoints, subcommands, and documented flags match live argparse definitions (D-auto)."""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CONTROLLED_CLI_DOCS = (
    "README.md",
    "README_zh.md",
    "ufactory_mujoco/README.md",
    "ufactory_mujoco/README_zh.md",
    "ufactory_mujoco/dynamics/README.md",
    "ufactory_mujoco/dynamics/README_zh.md",
    "examples/simulation/README.md",
    "examples/simulation/README_zh.md",
)

# Retired flags that must never appear in active fenced-code CLI examples.
RETIRED_CLI_SNIPPETS: tuple[tuple[str, str], ...] = (
    (
        "--nominal-urdf",
        "removed in 0.3.0; offline simulation uses nominal MJCF and hardware auto-syncs from controller FK",
    ),
    (
        "--no-calibration",
        "removed; offline simulation defaults to nominal MJCF and hardware auto-syncs from controller FK",
    ),
    (
        "--nominal-model",
        "removed; offline simulation defaults to nominal MJCF and hardware auto-syncs from controller FK",
    ),
    ("--force-kinematics", "removed; unsupported SN batches are strictly rejected"),
    ("--kinematics-suffix", "removed; calibrations use full SN filenames (<robot>_kinematics_<SN>.yaml)"),
    ("--kinematics-yaml-dir", "removed; calibrations use only the project calibrations/ directory"),
    ("--source register8", "removed in 0.3.0; online export uses --source fk"),
    ("--urdf-path", "removed after dropping Pinocchio backend"),
    ("--reference-backend pinocchio", "removed after dropping Pinocchio backend"),
    ("--dynamics-profile", "replaced by --joint-friction"),
)


class _ParserCaptured(BaseException):
    def __init__(self, parser: argparse.ArgumentParser) -> None:
        self.parser = parser


def _capture_parser(fn, argv: list[str]) -> argparse.ArgumentParser:
    def _intercept(self, args=None, namespace=None):
        del args, namespace
        raise _ParserCaptured(self)

    with patch.object(argparse.ArgumentParser, "parse_args", _intercept):
        try:
            fn(argv)
        except _ParserCaptured as cap:
            return cap.parser
    raise RuntimeError(f"Failed to capture ArgumentParser from {fn!r} with {argv!r}")


def _option_flags(parser: argparse.ArgumentParser) -> set[str]:
    flags: set[str] = set()
    for action in parser._actions:
        for opt in action.option_strings:
            flags.add(opt)
    return flags


def _collect_live_cli_specs() -> dict[str, set[str]]:
    """Introspect live ArgumentParsers for every CLI command and return ``{command: set(flags)}``."""
    from ufactory_mujoco import cli as root_cli
    from ufactory_mujoco.dynamics import cli as dyn_cli
    from ufactory_mujoco.ft_control import main as ft_main
    from ufactory_mujoco.kinematics_validation import main as kin_main
    from ufactory_mujoco.tasks import box_pack, dynamics as task_dynamics, pick_place

    specs: dict[str, set[str]] = {}
    specs["ufactory-mujoco"] = set(root_cli._ALL_COMMANDS)
    specs["ufactory-mujoco export-model"] = _option_flags(_capture_parser(root_cli._export_model_cli, []))
    specs["ufactory-mujoco pick-place"] = _option_flags(_capture_parser(pick_place.main, []))
    specs["ufactory-mujoco box-pack"] = _option_flags(_capture_parser(box_pack.main, []))
    specs["ufactory-mujoco dynamics"] = _option_flags(_capture_parser(task_dynamics.main, []))
    specs["ufactory-mujoco kinematics-check"] = _option_flags(_capture_parser(kin_main, []))
    specs["ufactory-mujoco export-calibration"] = _option_flags(
        _capture_parser(dyn_cli.cli_export_calibration, ["192.0.2.1"])
    )

    # ft-sensor declares subcommands via a positional 'command' argument with choices.
    ft_parser = _capture_parser(ft_main, [])
    ft_flags = _option_flags(ft_parser)
    for action in ft_parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub_name, sub_parser in action.choices.items():
                specs[f"ufactory-mujoco ft-sensor {sub_name}"] = ft_flags | _option_flags(sub_parser)
        elif action.dest == "command" and action.choices:
            for sub_name in action.choices:
                specs[f"ufactory-mujoco ft-sensor {sub_name}"] = ft_flags
    specs["ufactory-mujoco ft-sensor"] = ft_flags

    # Standalone dynamics-* scripts and python -m ufactory_mujoco.dynamics subcommands.
    dyn_map = {
        "dynamics-sim-check": dyn_cli.cli_sim_check,
        "dynamics-sim-collision-check": dyn_cli.cli_sim_collision_check,
        "dynamics-hardware-check": dyn_cli.cli_hardware_check,
        "dynamics-report-compare": dyn_cli.cli_report_compare,
    }
    for script_name, handler in dyn_map.items():
        flags = _option_flags(_capture_parser(handler, []))
        specs[script_name] = flags
        sub = script_name.removeprefix("dynamics-")
        specs[f"python -m ufactory_mujoco.dynamics {sub}"] = flags
    specs["python -m ufactory_mujoco.dynamics export-calibration"] = specs["ufactory-mujoco export-calibration"]
    return specs


def _iter_fenced_code_commands(md_text: str) -> list[tuple[int, str]]:
    """Extract logical shell command lines (joining trailing ``\\`` continuations) inside fenced code blocks."""
    lines = md_text.splitlines()
    in_fence = False
    buf = ""
    start_line = 0
    out: list[tuple[int, str]] = []
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if stripped.startswith("```"):
            if buf:
                out.append((start_line, buf.strip()))
                buf = ""
            in_fence = not in_fence
            continue
        if not in_fence:
            continue
        if not stripped or stripped.startswith("#"):
            if buf:
                out.append((start_line, buf.strip()))
                buf = ""
            continue
        if not buf:
            start_line = idx
        if stripped.endswith("\\"):
            buf += " " + stripped[:-1].strip()
        else:
            buf += " " + stripped
            out.append((start_line, buf.strip()))
            buf = ""
    if buf:
        out.append((start_line, buf.strip()))
    return out


def _strip_inline_comment(cmd: str) -> str:
    # Remove trailing shell comments (`  # ...`) without breaking URLs or quoted strings.
    parts = re.split(r"\s+#\s+", cmd, maxsplit=1)
    return parts[0].strip()


def _check_pyproject_scripts() -> list[str]:
    problems: list[str] = []
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data.get("project", {}).get("scripts", {})
    for name, target in scripts.items():
        mod_name, sep, attr = target.partition(":")
        if not sep:
            problems.append(f"pyproject.toml script {name!r} missing ':func' target: {target!r}")
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            problems.append(f"pyproject.toml script {name!r} failed to import {mod_name!r}: {exc}")
            continue
        if not callable(getattr(mod, attr, None)):
            problems.append(f"pyproject.toml script {name!r} target {target!r} is not callable")
    return problems


def check_cli_docs(root: Path = ROOT) -> list[str]:
    """Validate pyproject scripts and CLI usage snippets in controlled Markdown docs."""
    problems = _check_pyproject_scripts()
    specs = _collect_live_cli_specs()
    valid_subcommands = specs["ufactory-mujoco"]

    # Every ufactory-mujoco subcommand must be documented in both package READMEs.
    for readme_rel in ("ufactory_mujoco/README.md", "ufactory_mujoco/README_zh.md"):
        text = (root / readme_rel).read_text(encoding="utf-8")
        for sub in sorted(valid_subcommands):
            if f"`{sub}`" not in text and f"ufactory-mujoco {sub}" not in text:
                problems.append(f"{readme_rel}: undocumented ufactory-mujoco subcommand {sub!r}")

    for rel in CONTROLLED_CLI_DOCS:
        text = (root / rel).read_text(encoding="utf-8")
        for lineno, raw_cmd in _iter_fenced_code_commands(text):
            cmd = _strip_inline_comment(raw_cmd)
            for retired, reason in RETIRED_CLI_SNIPPETS:
                if retired in cmd:
                    problems.append(f"{rel}:{lineno}: retired CLI snippet {retired!r} ({reason})")
            try:
                tokens = shlex.split(cmd)
            except ValueError:
                continue
            if not tokens:
                continue
            # Strip leading ENV=VAL assignments.
            while tokens and re.match(r"^[A-Z_][A-Z0-9_]*=", tokens[0]):
                tokens.pop(0)
            if not tokens:
                continue

            key: str | None = None
            arg_start = 0
            if tokens[0] == "ufactory-mujoco" and len(tokens) >= 2:
                sub = tokens[1]
                if sub in ("-h", "--help"):
                    continue
                if sub not in valid_subcommands:
                    problems.append(f"{rel}:{lineno}: unknown ufactory-mujoco subcommand {sub!r}")
                    continue
                if sub == "ft-sensor" and len(tokens) >= 3 and not tokens[2].startswith("-"):
                    cand = f"ufactory-mujoco ft-sensor {tokens[2]}"
                    if cand in specs:
                        key, arg_start = cand, 3
                    else:
                        problems.append(f"{rel}:{lineno}: unknown ft-sensor subcommand {tokens[2]!r}")
                        continue
                else:
                    key, arg_start = f"ufactory-mujoco {sub}", 2
            elif (
                len(tokens) >= 4
                and tokens[0] in ("python", "python3")
                and tokens[1] == "-m"
                and tokens[2] == "ufactory_mujoco"
            ):
                sub = tokens[3]
                if sub in ("-h", "--help"):
                    continue
                if sub not in valid_subcommands:
                    problems.append(f"{rel}:{lineno}: unknown ufactory_mujoco subcommand {sub!r}")
                    continue
                key, arg_start = f"ufactory-mujoco {sub}", 4
            elif (
                len(tokens) >= 4
                and tokens[0] in ("python", "python3")
                and tokens[1] == "-m"
                and tokens[2] == "ufactory_mujoco.dynamics"
            ):
                sub = tokens[3]
                if sub in ("-h", "--help"):
                    continue
                cand = f"python -m ufactory_mujoco.dynamics {sub}"
                if cand not in specs:
                    problems.append(f"{rel}:{lineno}: unknown ufactory_mujoco.dynamics subcommand {sub!r}")
                    continue
                key, arg_start = cand, 4
            elif tokens[0] in specs and tokens[0].startswith("dynamics-"):
                key, arg_start = tokens[0], 1
            else:
                continue

            allowed_flags = specs[key]
            for tok in tokens[arg_start:]:
                if tok.startswith("--"):
                    flag = tok.split("=", 1)[0]
                    if flag not in allowed_flags:
                        problems.append(f"{rel}:{lineno}: unknown flag {flag!r} for `{key}`")

    return problems


def main() -> int:
    problems = check_cli_docs()
    for msg in problems:
        print(f"CLI-DOC ERROR: {msg}")
    print(f"checked {len(CONTROLLED_CLI_DOCS)} CLI docs + pyproject scripts, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
