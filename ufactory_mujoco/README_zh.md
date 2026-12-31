[English](README.md) | [中文](README_zh.md) · [README](../README_zh.md)

# `ufactory_mujoco` 核心包

提供 MuJoCo 仿真、运动学、动力学、轨迹规划、脚本化操作任务以及带安全检查的 xArm 真机执行接口。

## 目录与模块

| 路径 | 内容 |
| :--- | :--- |
| [models/](models/README_zh.md) | 原子级 MJCF 部件（`robots/`、`end_effectors/`、`cameras/`、`mounts/`、`accessories/`）、运行时 `MjSpec.attach` 装配与部件限制 |
| [dynamics/](dynamics/README_zh.md) | 运行时关节动力学注入（`joint_dynamics.yaml`）、`dynamics-*` 验证命令与真机力矩验证记录 |
| `tasks/` | 脚本化 `pick-place`、`box-pack` 与 `dynamics` 任务运行器（`_common.py`，与 `examples/simulation/{pick_place,box_pack,dynamics}.py` 共用） |
| `configs/` | 任务预设（`default.yaml`）、验证姿态（`dynamics_validation_pose.yaml`）与关节动力学参数（`joint_dynamics.yaml`） |
| 核心模块 | `SimRobot`（`sim_robot.py`）、`XArmRobot`（`xarm_robot.py`）、`RobotInterface`（`robot_interface.py`）、`compose.py`、`calibration.py`、`kinematics.py`、`planning.py`、`trajectory.py`、`trajectory_check.py`、`grippers.py`、`gripper_protocol.py`、`joint_dynamics.py`、`safety.py`、`ft_sensor.py`、`ft_control.py`、`linear_motor.py`、`torque_monitor.py`、`collision_detection.py`、`collision_monitor.py`、`servo_lag.py` |

## 命令行

`ufactory-mujoco <命令>`（等价于 `python -m ufactory_mujoco <命令>`）提供统一命令行入口，`命令 --help` 可查看全部参数。分工上，`ufactory-mujoco dynamics` 用于自包含 MuJoCo 动力学自检及单轨迹 `real-read-only` / `sdk-sim` / `real` 校验；独立的 `dynamics-*` 套件（`dynamics-sim-check`、`dynamics-sim-collision-check`、`dynamics-hardware-check`、`dynamics-report-compare`）用于 20 姿态静态力矩、控制器内部仿真自碰撞与 30000 端口电机电流对账，详见 [dynamics/README_zh.md](dynamics/README_zh.md)。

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

- **任务命令（`pick-place`、`box-pack`、`dynamics`）**：与 `examples/simulation/` 中的 `pick_place.py`、`dynamics.py`、`box_pack.py` 运行同一份代码。默认打开 3D 视窗，加 `--headless` 可无视窗运行。`--report <文件>` 路径相对当前目录并自动创建父目录。仅 `pick-place`（`pick_place.py`）与 `box-pack`（`box_pack.py`）支持 `--dry-run`（只做轨迹检查、不步进物理）；`dynamics`（`dynamics.py`）无 `--dry-run` 选项，且其仿真检查强制要求 `torque_overload_steps == 0`。
- **关节动力学配置**：`--joint-friction {compensated,coulomb}`、`--dynamics-calibration <YAML|auto>` 与 `--dynamics-calibration-dir <目录>` 适用于 `pick-place` / `box-pack`（`sim` 与 `dry-run`）、`dynamics`（`sim`）及 `export-model`（`auto` 需已知序列号：任务须同时传 `--calibration <运动学YAML>`，或用于 `dynamics-{sim,hardware}-check`；`export-model` 仅接受显式路径或纯文件名；默认不隐式加载，可由 `XARM_DYNAMICS_CALIBRATION` / `XARM_DYNAMICS_CALIBRATION_DIR` 显式指定，硬件模式 `sdk-sim` / `real` / `real-read-only` 拒绝传入；详见[运行时监测与伺服滞后](#运行时监测与伺服滞后)与 [dynamics/README_zh.md](dynamics/README_zh.md#运行时关节动力学注入)）。
- **C31 碰撞检测（仅仿真）**：`pick-place`、`box-pack` 与 `dynamics` 仅在 `--mode sim` 下接收 `--collision-sensitivity {0..5}`（`sim` 默认 `0` 关闭）与 `--collision-rebound`；在非 `sim` 模式（`dry-run`、`sdk-sim`、`real`、`real-read-only`）显式传入任一参数（含 `--collision-sensitivity 0`）直接报退出码 `2`（详见[运行时监测与伺服滞后](#运行时监测与伺服滞后)）。触发 C31 中断时仍保留含 `error_code: 31` 与 `collision_event` 的完整 JSON 报告。
- **`export-model`**：为命名模型或自定义组合（`--arm`、`--linear-motor`、`--base-plate`、`--ft-sensor`、`--gripper`、`--camera`、`--camera-stand`）导出独立 MJCF 与 `scene.xml`；`--list` 列出全部模型名。默认省略 `<compiler meshdir>` 并写入本机绝对网格文件路径，跨机器复制需加 `--copy-meshes`。
- **`export-calibration` 与 `kinematics-check`**：`export-calibration` 按控制器自身的正运动学识别单机关节原点（`--source fk`，只读，约 140 次 FK 查询，机械臂不动），在 100 个留出姿态上校验（1 mm / 0.5°），并写出 `calibrations/<arm>_kinematics_<后缀>.yaml`（`calibrations/` 已被 `.gitignore` 忽略且不随仓库/发行包分发；后缀默认取序列号后 6 位，可用 `--suffix` 覆盖，YAML 内保存完整序列号；在线 502 端口 `register8` 导出已在 0.3.0 下线，因该数据在 xArm 5、UF850 与 Lite 6 上有误）。只读检查（`kinematics-check`、`dynamics --mode real-read-only`）也支持传入 `--no-calibration`（兼容别名 `--nominal-model`）改用标准未标定 MJCF 模型。
- **`ft-sensor`**：读取并控制真机 AI1500：`status` 只读；`enable`、`disable`、`zero` 无需 `--confirm-real` 即会写入控制器状态；会让机械臂运动的 `identify-load`、`admittance-test`、`force-test` 须加 `--confirm-real`（不经过单机运动学标定与 `sdk-sim` 重放）。导纳和力控的控制回路在控制器里运行，仅 `disable`、`admittance-test` 与 `force-test` 在结束时切回传感器 mode 0（`enable`、`zero` 与 `identify-load` 保持当前模式）。`force-test --fz` 是机械臂沿工具 Z 向外施加的力：默认 −2 N 时工具在空中向法兰方向后退，正值时压向前方表面。

## 任务夹爪

在 `xarm5`、`xarm6`、`xarm7` 与 `uf850` 上，任务默认配 `gripper_g2`（`lite6` 配 `lite6_gripper`）。可用 `--gripper` 切换其他任务夹爪：

| 夹爪 | 支持的任务与模式 | 说明 |
| :--- | :--- | :--- |
| `robotiq_2f_85`、`robotiq_2f_140` | `pick-place` 与 `box-pack`，全部模式 | 支持完整夹爪驱动与抓取物理 |
| `bio_gripper_g2`、`vacuum_gripper` | 仅 `pick-place` 的 `--mode dry-run` / `sdk-sim` / `real` | 任务中为空抓（Bio G2 最小闭合间距 71 mm > 30 mm 方块，其标定丝杠伺服已在 `SimRobot` / `gripper_control.py` 中支持）；吸盘可用 `--vacuum-hardware-version 1\|2` |

真机接受机械臂能装的全部任务夹爪；每次运行都须通过单机标定、控制器 TCP 校验、轨迹检查与程序检查，以及 `real` 前的 `sdk-sim` 回放。已实测的真机组合见[真机任务运行](#真机任务运行)。

## 安装底板

`--base-plate`（配置 `base_plate: true`）让 `pick-place` / `box-pack` 的机械臂装在 UFACTORY 安装底板上（`xarm5`/`xarm6`/`xarm7`：8 mm，`uf850`：10 mm，`lite6`：5 mm）。臂座保持在原点（控制器基座坐标系），地面、道具以及从桌面算起的任务高度（`flange_grasp_z_m`、`lift_z_m`、`box_rim_z_m`、释放高度）一同下移一个板厚。仅在物理装有底板时启用，否则模型桌面会低于真实桌面。`sdk-sim` 与 `real` 开始时打印该设置与桌面高度并在报告记录 `base_plate` 和 `table_z_mm`；`sim` 与 `dry-run` 仅在开启底板时记录。

## 真机模式与安全检查

| 命令入口 | 机型校验（`device_type`） | 标定查找规则 | 控制器 TCP 偏移校验 | 运动确认门 |
| :--- | :--- | :--- | :--- | :--- |
| `pick-place`、`box-pack`（`--mode sdk-sim` / `real`） | 校验 | 必须显式传 `--calibration`（不读 `XARM_KINEMATICS_SUFFIX` 或自动匹配 SN） | 比对所选工具（10 mm / 2°）：`real` 不符拒绝，`sdk-sim` 告警 | `real` 须 `--confirm-real` |
| `ufactory-mujoco dynamics`（`--mode real-read-only` / `sdk-sim` / `real`） | 校验 | 显式传 `--calibration`（`real-read-only` 也可传 `--no-calibration` / `--nominal-model`；不做环境变量/SN 自动匹配） | 传入 `--gripper` 时比对所选工具（10 mm / 2°）：`real` 不符拒绝，`sdk-sim` 告警；未传 `--gripper` 时若控制器报工具或已启用力矩传感器则拒绝 | `real` 须 `--confirm-real` |
| `kinematics-check` | 校验 | 显式传 `--calibration` 或 `--no-calibration`（`--nominal-model`） | 不校验 | 无（只读） |
| `ft-sensor` | 校验 | 无需 | 不校验 | 运动子命令须 `--confirm-real` |
| `dynamics-*-check` | 校验 | `--kinematics-yaml` → `--kinematics-suffix` → `XARM_KINEMATICS_SUFFIX` → SN 后 6 位自动匹配（或 `--no-calibration`） | `dynamics-hardware-check` 只读校验正装裸臂配置（`tcp_offset=0`、`world_offset=0`、`tcp_load=0`、`gravity_direction=[0, 0, -1]`、F/T 关闭、非仿真模式；不改写控制器设置） | `--confirm-real`（`hardware-check`）/ `--confirm-controller-sim`（`sim-collision-check`） |

- 真机模式（`--mode sdk-sim` / `real`，`dynamics` 另有 `real-read-only`）需传入 `--ip`（或设置 `XARM_IP`）。`sdk-sim` 与 `real` 每次只运行一个周期。
- 在 `sdk-sim` 与 `real` 模式下，`pick-place` 与 `box-pack` 的 TCP 走直线（`dynamics` 运行预设关节轨迹）：`sdk-sim` 重放 50 Hz `set_servo_angle_j` 关节流（任务前有一段点到点起始部署）后即返回，记录 `executor: servo_j`、`hardware_program` 与 `sdk_sim`；`real` 在重放通过后下发同一已验证序列到真机，并追加记录 `hardware_execution`、`gripper_status` 与 `object_detected` / `object_held_until_release`（`dynamics --mode real` 记录 `sdk_sim` 与 `real_motion.stream`）。

## 真机任务运行

- 已在真机上跑过的组合：xArm 6 的 Gripper G2 `pick-place`/`box-pack`（固件 v2.8.0）与 Robotiq 2F-85 `pick-place`（v2.8.2），xArm 7 的 Bio Gripper G2 `pick-place` 与 Gripper G2 `box-pack`（v2.8.2），以及 xArm 5 的吸盘 `pick-place`（v2.8.2，吸盘硬件版本 1，4 次单周期空抓，现场确认吸放切换）。
- **报告可复现性**：任务报告在 MuJoCo 4.0.0 与 4.0.1 下逐字节一致；其他 MuJoCo 版本可能使结果在数值上不同（例如 4.1.0 与 4.2.0 之间，刚体质量矩阵、无接触 RNEA 及原语盒指垫夹爪任务保持逐位一致，而网格凸包指垫 `gripper_g2` 任务报告会因 MuJoCo 4.2.0 凸包碰撞修复产生亚毫米级数值变化；由于轨迹检查以零安全裕量（`dist < 0`）判定碰撞，网格接触距离的亚毫米变化可能使临界姿态在 4.1.0 与 4.2.0 之间翻转碰撞与轨迹检查结果）。

## 跨后端语义（RobotInterface）

- `SimRobot.move_tcp` 执行笛卡尔直线与 SLERP 插值，而 `XArmRobot.move_tcp` 求解目标位姿 IK 后走关节空间运动（`XArmRobot.move_joints` 受 `max_joint_speed_rad_s` 限速约束，`SimRobot` 运动方法中如 `robot.move_tcp(..., wait=False)` 仅跳过末尾 `settle`）；需跨仿真与真机严格走同一空间直线时请统一调用 `plan_cartesian_trajectory` + `execute_trajectory`。
- 仅在仿真（`SimRobot`）中，Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 传入 `speed_percent=0` 会暂停夹爪运动并维持接触预紧，后续省略 `speed_percent` 的指令自动恢复上一次正速度；真机（`XArmRobot`）及未标定仿真夹爪（`lite6_gripper`、`vacuum_gripper`）显式拒绝 `speed_percent=0`。
- `SimRobot` 显式拒绝 AL0700 直线滑轨模型（抛出 `ValueError`），请改用 `RailSimulation` / `RailController`（`linear_motor.py`）。

## 运行时监测与伺服滞后

- **力矩过载监测**：`SimRobot` 与 `RailSimulation` 通过 `ArmTorqueMonitor` 运行时监测臂关节合外力矩（显式偏置前馈 `tau_ff`（步进时临时写入 `data.qfrc_applied`，步后还原）+ 反馈力矩 `data.actuator_force`）与 `forcerange` 上限的比值（默认 `overload_mode="warn"`，每次连续过载仅触发一次 `TorqueOverloadWarning`；亦支持 `"raise"` / `"ignore"` 与 `torque_overload_summary()`），`tasks/dynamics.py` 强制要求 `torque_overload_steps == 0`。
- **C31 电流/动力学碰撞检测**：`collision_detection.py`（单臂 `CurrentCollisionDetector` 与批量向量化 `BatchedCurrentCollisionDetector`）及 `collision_monitor.py`（`ArmCollisionMonitor`、`ArmCollisionMonitorConfig`）对齐 UFACTORY 固件 C31 逻辑（`error_code=31`、灵敏度 `0..5`、大小关节缩放、`0.01 rad/s` 反馈速度门控及单次锁存回弹）。`SimRobot` 与 `RailSimulation` 默认 `collision_sensitivity=0`（零开销）；启用 `1..5` 时在独立无接触/限位/等式约束的 `mj_inverse` 模型副本上比对合驱动力矩 `tau_drive = tau_ff + tau_fb` 与步前理论逆动力学。
- **伺服滞后层**：`servo_lag.py` 提供纯 NumPy、可开关的指令到编码器滞后模型（`off`、`delay_lpf` 小数步纯延迟 + 一阶低通 + 可选 PD 速度前导补偿，以及基于 MuJoCo 原生 `actuator.delay`/`nsample`/`interp` 的 `mujoco_delay`），内置五款机械臂的真机辨识预设（`SERVO_LAG_PRESETS`）。`SimRobot` 默认关闭（`servo_lag=None`，零运行时开销）；与 C31 碰撞监测联用时，保持/回弹会同步重置滞后状态，避免清错后回放碰撞前旧指令。

## 环境变量与退出码

| 环境变量 | 作用 |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | 使用指定的模型目录，替代包内或仓库中的模型 |
| `XARM_IP` | 真机模式的默认控制器 IP |
| `XARM_KINEMATICS_SUFFIX` | 未传 `--kinematics-yaml` 与 `--kinematics-suffix` 时供 `dynamics-*-check` 使用的默认标定文件名后缀 |
| `XARM_DYNAMICS_CALIBRATION` | 未传 `--dynamics-calibration` 时显式指定的单机动力学标定路径或文件名（`auto` 仅限具备已知 SN 来源的命令；未设置时绝不隐式加载） |
| `XARM_DYNAMICS_CALIBRATION_DIR` | 解析 `--dynamics-calibration auto` 或纯文件名时的默认检索目录（优先于 `./calibrations`） |
| `MUJOCO_GL` | Linux OpenGL 后端（`egl`、`osmesa`）；`--headless` 不需要 |

退出码：`0` 成功；`1` 运行、轨迹检查、安全检查、模型资源缺失（`UFACTORY_MUJOCO_MODELS`）或报告失败；`2` 参数或配置非法（含任务与场景类型不匹配）。
