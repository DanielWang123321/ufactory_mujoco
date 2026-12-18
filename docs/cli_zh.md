[English](cli.md) | [中文](cli_zh.md) · [README](../README_zh.md)

# 命令行任务

```bash
ufactory-mujoco pick-place --robot xarm6
ufactory-mujoco box-pack --robot lite6 --cycles 3
ufactory-mujoco dynamics --robot all --headless --report reports/dynamics.json
ufactory-mujoco export-model xarm6_with_ft_sensor_and_gripper --out-dir exported/xarm6_ft_g2
ufactory-mujoco export-calibration <ROBOT_IP> --output-dir calibrations
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP> --calibration calibrations/xarm6_kinematics_<SN后6位>.yaml
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP> --no-calibration
ufactory-mujoco ft-sensor status --robot xarm6 --ip <ROBOT_IP>
```

- `export-calibration` 按控制器自身的正运动学识别单机关节原点（只读，约 140 次 FK 查询，机械臂不动），在 100 个留出姿态上校验（1 mm / 0.5°），并写出 `calibrations/<arm>_kinematics_<后缀>.yaml`（`calibrations/` 目录已被 `.gitignore` 忽略且不随仓库/发行包分发；文件后缀默认取序列号后 6 位，可用 `--suffix` 覆盖；YAML 内容记录完整序列号）。`--source register8` 改为复制 502 端口寄存器块，该数据在 xArm 5、UF850 与 Lite 6 上有误。只读检查（`kinematics-check`、`dynamics --mode real-read-only`）以及 `dynamics-sim-check` / `dynamics-hardware-check` 支持传入 `--no-calibration`（兼容别名 `--nominal-model`）跳过单机标定、直接使用标准未标定 MJCF 模型。
- `ft-sensor` 读取并控制真机 AI1500：`status` 只读；`enable`、`disable`、`zero` 无需 `--confirm-real` 即会写入控制器状态；会让机械臂运动的 `identify-load`、`admittance-test`、`force-test` 须加 `--confirm-real`（不经过单机运动学标定与 `sdk-sim` 重放）。导纳和力控的控制回路在控制器里运行，仅 `disable`、`admittance-test` 与 `force-test` 在结束时切回传感器 mode 0（`enable`、`zero` 与 `identify-load` 保持当前模式）。`force-test --fz` 是机械臂沿工具 Z 向外施加的力：默认 −2 N 时，工具在空中会向法兰方向后退；取正值时，工具会压向前方的表面。
- 各类真机入口（`XArmRobot`、`RealRobotSession`、`ft-sensor`、`export-calibration`、`kinematics-check`）均校验控制器机型（`device_type`）；`pick-place` / `box-pack` / `dynamics` 的 `real` 与 `sdk-sim` 任务还会比对控制器 TCP 偏移与所选工具（10 mm / 2°；`real` 不符即拒绝，`sdk-sim` 只告警），`dynamics-hardware-check` 校验裸臂 TCP-Z 偏移（未传 `--clear-tcp-offset` 时），`ft-sensor` 不校验 TCP 偏移。
- `--dynamics-profile {compensated,raw}` 与 `--dynamics-calibration <YAML>` 选择机械臂关节动力学，适用于 `pick-place` / `box-pack` 仿真、`export-model`、`dynamics-hardware-check` 与 `dynamics-sim-check`（`dynamics-sim-collision-check`、`dynamics-report-compare` 与 `ufactory-mujoco dynamics` 不接收这两个参数；见[模型说明](models_zh.md#模型说明)）。`dynamics-sim-collision-check` 只在控制器内部仿真模式下执行而不移动物理机械臂，须传 `--confirm-controller-sim`（`--confirm-real` 专用于物理真机运动命令），且不修改工具和动力学配置（不改 `tcp_offset`、`tcp_load`、`gravity_direction` 与 `report_tau_or_i`，仍会按需切换控制器仿真模式、自碰撞开关与就绪/停机状态；传入 `--clear-tcp-offset` 返回退出码 `2`，并在退出回读发现设置被改写或报错时快速失败）；`dynamics-hardware-check` 在首点预检失败时立即中止并在 `return_home()` 不安全时失败，而 `ufactory-mujoco dynamics` 仿真验证另外要求 `torque_overload_steps == 0`。`dynamics-hardware-check --torque-source current` 改用电机电流 × `kt_output` 代替控制器估计力矩比对，静止时只计 ±frictionloss 区间之外的部分；报告保留实测力矩，并逐关节给出区间、区间占比和区间外力矩；`dynamics-report-compare` 拒绝比较力矩来源不同的报告。真机运行 `--torque-source current` 期间还会只读录制 30000 端口 250 Hz 流（可用 `--save-rt30000` 保存原始 `.npz`），并在控制台与 JSONL 中输出只作信息展示的运动段检查（逐关节刚体 / +阻尼 / 完整模型 RMS、库仑幅值与 `frictionloss` 之比及正负向模型偏差）。
- `python -m ufactory_mujoco <命令>` 与之等价；示例 `05`、`08`、`10` 运行的是同一份代码。
- `pick-place`、`box-pack` 与 `dynamics` 会打开视窗，加 `--headless` 则不开视窗运行（如 `ufactory-mujoco pick-place --robot xarm6 --headless`）。
- `命令 --help` 列出参数。
- 仅 `pick-place`（`05`）与 `box-pack`（`10`）的 `--dry-run` 只做预检、不步进物理；`dynamics`（`08`）无 `--dry-run` 选项，`dynamics-hardware-check --dry-run` 仍会执行 MuJoCo PD 持位仿真但不连接真机。
- 退出码：`0` 成功；`1` 运行、预检、安全门、模型资源缺失（`UFACTORY_MUJOCO_MODELS`）或报告失败；`2` 参数或配置非法（含任务与场景类型不匹配）。
- `--report` 路径相对当前目录，自动创建父目录。
- 真机模式（`--mode sdk-sim` / `real`，`dynamics` 另有 `real-read-only`）需要 `--ip`（或 `XARM_IP`）和匹配的 `--calibration` 标定文件（`dynamics --mode real-read-only` 与 `kinematics-check` 也可传 `--no-calibration` / `--nominal-model` 改用标准未标定模型；`pick-place`、`box-pack` 及 `dynamics` 的 `sdk-sim` / `real` 模式仍必须提供 `--calibration`）。标定查找顺序：`--calibration`（`--kinematics-yaml`）→ `--kinematics-suffix` → 环境变量 `XARM_KINEMATICS_SUFFIX` → 按所连控制器序列号后 6 位自动匹配（传入 `--ip` 时）。`real` 还需 `--confirm-real`；`sdk-sim` 与 `real` 只运行一个周期。
- `sdk-sim` 与 `real` 模式下，`pick-place` 和 `box-pack` 的 TCP 走直线（`dynamics` 运行预设关节轨迹）：`sdk-sim` 先重放 50 Hz `set_servo_angle_j` 关节流（任务模式前有一段点到点起始部署）后即返回并记录 `executor: servo_j`、`hardware_program` 与 `sdk_sim`；`real` 在重放通过后将同一条已验证序列下发到真机，并追加记录 `hardware_execution`、`gripper_status` 与 `object_detected` / `object_held_until_release`（`dynamics --mode real` 报告含 `sdk_sim` 与 `real_motion.stream`）。
- `--base-plate`（配置 `base_plate: true`）让 `pick-place` / `box-pack` 的机械臂装在 UFACTORY 安装底板上（xArm 5/6/7：8 mm，UF850：10 mm，Lite 6：5 mm）。臂座仍在原点，即控制器的基座坐标系；地面和物体下移一个板厚，任务高度（`flange_grasp_z_m`、`lift_z_m`、`box_rim_z_m`、释放高度）也一起下移，因为它们都从桌面算起。只在装了底板时使用：没装底板时，模型桌面会低于真实桌面。`sdk-sim` 和 `real` 开始时打印该设置和桌面高度，报告记录 `base_plate` 与 `table_z_mm`；`sim` 和 `dry-run` 的报告只在开底板时记录。

| 环境变量 | 作用 |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | 使用指定的模型目录，替代包内或仓库中的模型 |
| `XARM_IP` | 真机模式的默认控制器 IP |
| `XARM_KINEMATICS_SUFFIX` | 未传 `--calibration` 与 `--kinematics-suffix` 时的默认标定文件名后缀 |
| `MUJOCO_GL` | Linux OpenGL 后端（`egl`、`osmesa`）；`--headless` 不需要 |

## 任务夹爪

xArm 5/6/7 与 UF850 可用 `--gripper` 换任务夹爪：`robotiq_2f_85`、`robotiq_2f_140`（pick-place 与 box-pack，全部模式）；`bio_gripper_g2`、`vacuum_gripper`（仅 pick-place 的 `--mode dry-run`/`sdk-sim`/`real`，空抓，不模拟抓取物理；吸盘用 `--vacuum-hardware-version 1|2`）。真机接受机械臂能装的全部任务夹爪，每次运行都要通过单机标定、控制器 TCP、预检与程序检查，以及 real 前的 sdk-sim 回放。已在真机上跑过的组合见[真机任务运行](validation_zh.md#真机任务运行)。
