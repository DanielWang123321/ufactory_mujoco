"""Pure-AST static architecture, forbidden-import, layering, and cycle checker.

Uses only the Python standard library (``ast``) so it runs identically across
Python 3.12–3.14 without importing ``mujoco`` or any optional dependency.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "ufactory_mujoco"
PKG_DIR = ROOT / PKG_NAME

# Heavy ML/RL/alternate-simulator libraries forbidden inside the core package.
FORBIDDEN_TOP_LEVEL_IMPORTS: frozenset[str] = frozenset(
    {
        "genesis",
        "gym",
        "gymnasium",
        "isaacgym",
        "isaaclab",
        "jax",
        "flax",
        "omni",
        "rsl_rl",
        "sb3_contrib",
        "stable_baselines3",
        "torch",
        "torchvision",
        "warp",
    }
)

# Explicit layer ranks inside ufactory_mujoco: lower-rank modules must not import
# higher-rank modules at top level (documented local-dispatch cycles are checked separately).
LAYER_RANKS: dict[str, int] = {
    # Layer 0: pure data leaf (imports ZERO internal ufactory_mujoco modules)
    "ufactory_mujoco.robots": 0,
    # Layer 1: low-level math, specs, sensor/monitor/gripper physics primitives
    "ufactory_mujoco._gripper_math": 1,
    "ufactory_mujoco._rotations": 1,
    "ufactory_mujoco._sdk": 1,
    "ufactory_mujoco.viewer": 1,
    "ufactory_mujoco.collision_detection": 1,
    "ufactory_mujoco.servo_lag": 1,
    "ufactory_mujoco.torque_monitor": 1,
    "ufactory_mujoco.g2": 1,
    "ufactory_mujoco.bio_g2": 1,
    "ufactory_mujoco.robotiq": 1,
    "ufactory_mujoco.joint_dynamics": 1,
    # Layer 2: composed gripper protocols, kinematics, planning, calibration, stepping
    "ufactory_mujoco._arm_mapping": 2,
    "ufactory_mujoco.grippers": 2,
    "ufactory_mujoco.gripper_protocol": 2,
    "ufactory_mujoco.kinematics": 2,
    "ufactory_mujoco.planning": 2,
    "ufactory_mujoco.trajectory": 2,
    "ufactory_mujoco._sim_step": 2,
    "ufactory_mujoco.calibration": 2,
    "ufactory_mujoco.compose": 2,
    "ufactory_mujoco.config": 2,
    # Layer 3: interfaces, safety gates, hardware/dynamics orchestration
    "ufactory_mujoco.collision_monitor": 3,
    "ufactory_mujoco.robot_interface": 3,
    "ufactory_mujoco.safety": 3,
    "ufactory_mujoco.controller_fk": 3,
    "ufactory_mujoco.ft_sensor": 3,
    "ufactory_mujoco.preflight": 3,
    "ufactory_mujoco.ft_control": 3,
    "ufactory_mujoco.linear_motor": 3,
    "ufactory_mujoco.dynamics": 3,
    "ufactory_mujoco.dynamics.arm": 3,
    "ufactory_mujoco.dynamics.profiles": 3,
    "ufactory_mujoco.dynamics.rt30000": 3,
    "ufactory_mujoco.dynamics.motion": 3,
    "ufactory_mujoco.dynamics.backends": 3,
    "ufactory_mujoco.dynamics.report": 3,
    "ufactory_mujoco.dynamics.plotting": 3,
    "ufactory_mujoco.dynamics.analysis": 3,
    "ufactory_mujoco.dynamics._session_helpers": 3,
    "ufactory_mujoco.dynamics.session": 3,
    "ufactory_mujoco.dynamics._cli_args": 3,
    "ufactory_mujoco.dynamics._cli_format": 3,
    "ufactory_mujoco.dynamics.cli": 3,
    "ufactory_mujoco.dynamics.__main__": 3,
    # Layer 4: concrete robot backends
    "ufactory_mujoco.sim_robot": 4,
    "ufactory_mujoco.xarm_robot": 4,
    # Layer 5: task runners & CLI entrypoints
    "ufactory_mujoco.tasks": 5,
    "ufactory_mujoco.tasks._common": 5,
    "ufactory_mujoco.tasks.hardware": 5,
    "ufactory_mujoco.tasks.pick_place": 5,
    "ufactory_mujoco.tasks.box_pack": 5,
    "ufactory_mujoco.tasks.dynamics": 5,
    "ufactory_mujoco.kinematics_validation": 5,
    "ufactory_mujoco.cli": 5,
    "ufactory_mujoco.__main__": 5,
    "ufactory_mujoco": 5,
}

# Only these two historical lazy-dispatch local edges are permitted in local-import SCCs.
ALLOWED_LOCAL_CYCLE_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("ufactory_mujoco.calibration", "ufactory_mujoco.controller_fk"),
        ("ufactory_mujoco.dynamics.report", "ufactory_mujoco.dynamics.plotting"),
    }
)


def _discover_modules(pkg_dir: Path) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for path in sorted(pkg_dir.rglob("*.py")):
        rel = path.relative_to(pkg_dir.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = path
    return modules


def _resolve_relative(cur_mod: str, is_pkg: bool, level: int, module: str | None) -> str | None:
    if level == 0:
        return module
    parts = cur_mod.split(".")
    base = parts if is_pkg else parts[:-1]
    if level > len(base):
        return None
    prefix = base[: len(base) - (level - 1)]
    return ".".join(prefix + module.split(".")) if module else ".".join(prefix)


def _normalize_internal(name: str | None, modules: dict[str, Path]) -> str | None:
    while name:
        if name in modules:
            return name
        if "." not in name:
            return None
        name = name.rsplit(".", 1)[0]
    return None


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _find_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph[v]):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                sccs.append(sorted(scc))

    for v in sorted(graph):
        if v not in indices:
            strongconnect(v)
    return sccs


def check_architecture(pkg_dir: Path = PKG_DIR) -> list[str]:
    """Run all pure-AST architecture checks; return a list of human-readable violation strings."""
    modules = _discover_modules(pkg_dir)
    top_edges: dict[str, set[str]] = {m: set() for m in modules}
    all_edges: dict[str, set[str]] = {m: set() for m in modules}
    problems: list[str] = []

    for mod, path in modules.items():
        if mod not in LAYER_RANKS:
            problems.append(f"unclassified module {mod} ({path.relative_to(ROOT)}): add it to LAYER_RANKS")
        is_pkg = path.name == "__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def walk(
            node: ast.AST,
            *,
            in_func: bool = False,
            in_tc: bool = False,
            _mod: str = mod,
            _is_pkg: bool = is_pkg,
        ) -> None:
            if isinstance(node, ast.If):
                tc_here = _is_type_checking_guard(node)
                for child in node.body:
                    walk(child, in_func=in_func, in_tc=in_tc or tc_here)
                for child in node.orelse:
                    walk(child, in_func=in_func, in_tc=in_tc)
                return
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.iter_child_nodes(node):
                    walk(child, in_func=True, in_tc=in_tc)
                return
            if not in_tc:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top_pkg = alias.name.split(".", 1)[0]
                        if top_pkg in FORBIDDEN_TOP_LEVEL_IMPORTS:
                            problems.append(
                                f"forbidden import {alias.name!r} in {_mod}:{node.lineno}"
                            )
                        target = _normalize_internal(alias.name, modules)
                        if target and target != _mod:
                            all_edges[_mod].add(target)
                            if not in_func:
                                top_edges[_mod].add(target)
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        top_pkg = node.module.split(".", 1)[0]
                        if top_pkg in FORBIDDEN_TOP_LEVEL_IMPORTS:
                            problems.append(
                                f"forbidden import from {node.module!r} in {_mod}:{node.lineno}"
                            )
                    base = _resolve_relative(_mod, _is_pkg, node.level, node.module)
                    if base:
                        for alias in node.names:
                            target = _normalize_internal(f"{base}.{alias.name}", modules) or _normalize_internal(
                                base, modules
                            )
                            if target and target != _mod:
                                all_edges[_mod].add(target)
                                if not in_func:
                                    top_edges[_mod].add(target)
            for child in ast.iter_child_nodes(node):
                walk(child, in_func=in_func, in_tc=in_tc)

        walk(tree)

    # 1. robots.py must remain a pure zero-internal-import leaf.
    robots_deps = sorted(all_edges.get("ufactory_mujoco.robots", set()))
    if robots_deps:
        problems.append(f"leaf module ufactory_mujoco.robots must not import internal modules: {robots_deps}")

    # 2. Zero top-level import cycles.
    for scc in _find_sccs(top_edges):
        problems.append(f"top-level import cycle detected: {' <-> '.join(scc)}")

    # 3. Layered DAG check on top-level imports (and disallow lower -> higher even locally unless allowlisted).
    for src, targets in sorted(all_edges.items()):
        src_rank = LAYER_RANKS.get(src)
        if src_rank is None:
            continue
        for dst in sorted(targets):
            dst_rank = LAYER_RANKS.get(dst)
            if dst_rank is None:
                continue
            if dst_rank > src_rank:
                is_local = dst not in top_edges[src]
                if is_local and (src, dst) in ALLOWED_LOCAL_CYCLE_EDGES:
                    continue
                kind = "local" if is_local else "top-level"
                problems.append(
                    f"layer violation ({kind}): {src} (L{src_rank}) -> {dst} (L{dst_rank})"
                )

    # 4. No new local import cycles beyond ALLOWED_LOCAL_CYCLE_EDGES.
    reduced_graph = {
        src: {dst for dst in dsts if (src, dst) not in ALLOWED_LOCAL_CYCLE_EDGES}
        for src, dsts in all_edges.items()
    }
    for scc in _find_sccs(reduced_graph):
        problems.append(f"unexpected runtime import cycle (outside allowlist): {' <-> '.join(scc)}")

    return problems


def main() -> int:
    problems = check_architecture()
    for msg in problems:
        print(f"ARCH ERROR: {msg}")
    count = len(_discover_modules(PKG_DIR))
    print(f"checked {count} package modules, {len(problems)} architecture problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
