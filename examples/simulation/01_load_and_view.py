#!/usr/bin/env python3
"""Example 01: load the xArm 6 scene and open the interactive viewer.

By default the model opens at its initial keyframe: ``init`` on xArm 5/6/7 tool combinations,
``home`` (all-zero joints) elsewhere. ``--pose home`` on those combinations shows the zero pose,
where the tool reaches below the floor.

Usage:
    python examples/simulation/01_load_and_view.py
    python examples/simulation/01_load_and_view.py --pose ready
    python examples/simulation/01_load_and_view.py --model lite6
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import mujoco

from ufactory_mujoco import ModelResourceError, load_model, resolve_model_path
from ufactory_mujoco.compose import initial_keyframe
from ufactory_mujoco.viewer import launch


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a robot scene in MuJoCo.")
    parser.add_argument(
        "--model",
        default="xarm6",
        help="Robot name (e.g. 'xarm6') or path to a scene/model XML (default: xarm6)",
    )
    parser.add_argument(
        "--pose",
        choices=["home", "ready", "init"],
        default=None,
        help="initial keyframe (default: the model's init keyframe, else home)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="load the model and print its summary without opening the viewer",
    )
    args = parser.parse_args()

    try:
        model_path = resolve_model_path(args.model)
        model = load_model(model_path)  # arm joints get the default compensated joint dynamics
    except ModelResourceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    data = mujoco.MjData(model)
    if args.pose is None:
        key = initial_keyframe(model)
    else:  # models without that keyframe load at qpos0
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.pose)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    pose = model.key(key).name if key >= 0 else "qpos0"

    print(f"model: {model_path.name} ({args.model})  nq={model.nq} nu={model.nu} nbody={model.nbody}")
    print("joints:", [f"{model.joint(i).name} [{lo:+.3f},{hi:+.3f}]"
                      for i, (lo, hi) in zip(range(model.njnt), model.jnt_range, strict=True)])
    print("keyframes:", [model.key(i).name for i in range(model.nkey)])
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    if site_id >= 0:
        print(f"TCP {pose}:", data.site(site_id).xpos)
    if args.headless:
        return
    print("viewer controls: mouse orbit/pan, Tab panel, Space pause. Close window to exit.")

    launch(model, data)


if __name__ == "__main__":
    main()
