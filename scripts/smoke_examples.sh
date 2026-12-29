#!/usr/bin/env bash
# Headless example smoke checks invoked by CI (.github/workflows/ci.yml) and local release checks.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python}"

"$PYTHON" examples/simulation/03_cartesian_ik.py --headless
for m in xarm6 lite6_with_gripper xarm5_with_vacuum_gripper xarm7_with_d435 \
         uf850_with_gripper_and_d435 xarm6_with_ft_sensor_and_gripper xarm6_with_base_plate; do
  "$PYTHON" examples/simulation/02_joint_control.py --headless --model "$m"
done
for m in xarm6_with_gripper xarm6_with_bio_gripper lite6_with_gripper gripper_g2 \
         xarm6_with_ft_sensor_and_gripper; do
  "$PYTHON" examples/simulation/04_gripper_control.py --headless --model "$m"
done
# models without a jaw actuator (or linear motor models) must exit with code 2
for m in vacuum_gripper xarm6_with_al0700; do
  rc=0; "$PYTHON" examples/simulation/04_gripper_control.py --headless --model "$m" || rc=$?
  [ "$rc" -eq 2 ] || { echo "04_gripper_control --model $m: expected exit 2, got $rc" >&2; exit 1; }
done
echo "SMOKE PASS"
