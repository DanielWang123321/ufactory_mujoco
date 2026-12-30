[English](README.md) | [中文](README_zh.md) · [核心包](../README_zh.md) · [README](../../README_zh.md)

# 动力学与力矩验证

提供刚体动力学计算（`ArmDynamics`）、运行时关节动力学注入（`joint_dynamics.py`）、对齐 Schema v4 的力矩校验命令行工具（`dynamics-*`）以及真机力矩验证记录。

## 运行时关节动力学注入

机械臂关节的 armature、damping 与 frictionloss 在运行时由 `ufactory_mujoco/configs/joint_dynamics.yaml` 注入（数值与 `ufactory_genesis` `07b6d83` 相同，由实测电机电流按官方 `kt_output` = 电机 kt × 减速比辨识）：

- **`compensated`（默认）**：取物理 armature 与 damping，frictionloss 为 0，因为控制器伺服补偿了干摩擦。
- **`raw`**：在 `compensated` 基础上叠加物理库仑 frictionloss。
- **单机标定 YAML**（schema v1，即 `ufactory_genesis` 格式，绑定机型与完整序列号）：覆盖 armature 与 damping，frictionloss 仅在 `raw` 下覆盖。默认**绝不隐式加载**——仅在显式传入 `--dynamics-calibration <路径|文件名|auto>` 或设置 `XARM_DYNAMICS_CALIBRATION` 时启用；其中纯文件名与 `auto` 依次检索 `--dynamics-calibration-dir` → `XARM_DYNAMICS_CALIBRATION_DIR` → `./calibrations` → `<repo>/calibrations`（匹配 `dynamics_calibration_<SN>.yaml`、`<arm>_dynamics_<SN>.yaml` 或 `<arm>_dynamics_<SN后6位>.yaml`），并按机型与已知 SN 严格校验（`auto` 需 `dynamics-{sim,hardware}-check` 的 `--ip`/运动学标定，或 `pick-place`/`box-pack`/`dynamics` 仿真搭配 `--calibration <运动学YAML>`；离线 `export-model` 仅接受显式路径或文件名）。
- **注入范围**：`load_model`、`compose_model`、`SimRobot`、`ArmDynamics`、`RailSimulation`、`dynamics-*` 验证命令、`pick-place`/`box-pack`/`dynamics` 仿真与 `export-model` 均会自动注入；随包 MJCF 文件中的关节值是旧版基线，请经由本包加载或使用 `export-model` 导出以应用所选 profile。
- **真机力矩口径**：控制器估计力矩不含固件摩擦（刚体 + armature，`ArmDynamics.expected_torque(..., source="estimated")`；静止时即固件重力模型输出，含所设负载），电机电流 × `kt_output` 还包含阻尼与库仑摩擦（`source="current"`）。
- **40 s 激励回放**：用 `ufactory_genesis` 记录的 xArm 5、xArm 6、xArm 7、UF850 各一台 40 s 激励数据在 MuJoCo 中回放，`raw` 预测电机电流比旧版 MJCF 值好 40–63%，`compensated` 则没有改善。

## 动力学验证命令

下列独立的 `dynamics-*` 命令用于对齐 `ufactory_genesis` Schema v4 的 20 姿态静态力矩、控制器内部仿真自碰撞与 30000 端口电机电流验证；若需自包含 MuJoCo 动力学自检或单轨迹 `sdk-sim` / `real` 任务验证，请使用 `ufactory-mujoco dynamics`（见[核心包命令行](../README_zh.md#命令行)）。

| 命令 | 用途 | 动力学参数 | 标定与安全语义 |
| :--- | :--- | :--- | :--- |
| `dynamics-sim-check` | MuJoCo 同模型自检（`mujoco-rnea`） | `--dynamics-profile`、`--dynamics-calibration`、`--dynamics-calibration-dir` | 纯仿真，支持 `--no-calibration`（`--nominal-model`） |
| `dynamics-sim-collision-check` | 控制器内部仿真自碰撞检查（不动实体关节） | 不接收 | 须传 `--confirm-controller-sim`；不写工具/动力学配置（不改 `tcp_offset`、`tcp_load`、`gravity_direction`、`report_tau_or_i`，传 `--clear-tcp-offset` 返回退出码 `2`）；按需切换仿真模式、自碰撞与就绪/停机；退出回读发现设置被改写或报错即失败 |
| `dynamics-hardware-check` | 真机 20 姿态力矩验证（关节速度硬限制 `<= 40 °/s`） | `--dynamics-profile`、`--dynamics-calibration`、`--dynamics-calibration-dir` | 只读预检正装裸臂配置（`is_simulation_robot=False`、F/T 未启用、`tcp_load` 质量与质心为 `0`、`tcp_offset=0`、`world_offset=0`、`gravity_direction=[0, 0, -1]`，`estimated` 模式要求 `report_tau_or_i=0`、`current` 模式检查 `arm.currents` 可读；全程不改写工具/动力学配置，传已废弃的 `--clear-tcp-offset` / `--clear-tcp-load` 返回退出码 `2`，退出回读发现设置被外部改动即判失败）；首点预检失败立即中止；拒绝不安全 `return_home()`；`--dry-run` 仍算 MuJoCo PD 持位力矩但不连真机；真机运动须 `--confirm-real` |
| `dynamics-report-compare` | 对比两份 JSONL / CSV 验证报告 | 不接收 | 拒绝比较 `--torque-source` 不同的报告 |

- **标定查找顺序（`dynamics-*-check`）**：`--kinematics-yaml` → `--kinematics-suffix` → 环境变量 `XARM_KINEMATICS_SUFFIX` → 按所连控制器序列号后 6 位自动匹配（传入 `--ip` 时），或传 `--no-calibration`（兼容别名 `--nominal-model`）。
- **电机电流模式（`dynamics-hardware-check --torque-source current`）**：改用电机电流 × `kt_output` 代替控制器估计力矩比对，静止时只判定 `±frictionloss` 区间之外的部分；报告保留实测力矩，并逐关节给出区间、区间占比和区间外力矩。真机运行期间还会只读录制 30000 端口 250 Hz 流（可用 `--save-rt30000` 保存原始 `.npz`），并在控制台与 JSONL 中输出只作信息展示的运动段检查（逐关节刚体 / +阻尼 / 完整模型 RMS、库仑幅值与 `frictionloss` 之比及正负向模型偏差）。

### 如何解读静态检查

`--reference-backend auto` 默认选择 `mujoco-rnea`。它在单独的 MuJoCo 实例中加载同一份机械臂 MJCF，将 armature、阻尼和摩擦清零。**L2b** 在仿真角 `q_actual` 下比较 PD 持位力矩与重力矩。**L3a** 在同一仿真角下扣除仿真侧的 armature 后比较质量矩阵。两侧共用的连杆参数即使有误，这两项也可能通过。

**L3b** 用真机实测角 `q_real` 下的重力矩与原始实测力矩比较。电流模式下，L3b 只计算超出 `G(q_real) ± frictionloss` 的部分。**L1** 和逐关节报告仍以 PD 持位力矩为摩擦带中心。JSONL 中的目标角 `q`、仿真角 `q_actual` 和真机角 `q_real` 均以弧度表示。纯仿真不计算 L3b。旧版报告的 L3b 使用仿真角，可能未记录 `q_real`。

NumPy 测试用同一份 MJCF 交叉核对算法。另有测试将每个活动连杆的质量、质心和惯量张量与[固定版本的 xarm_ros2 数据](../../tests/fixtures/arm_inertial_reference.yaml)逐项对照，可发现模型参数偏离发布值的情况，无法据此确认某台真机的实际参数。

## 静态力矩验证（控制器估计值）

> **历史快照背景**：下方初轮裸臂数据采集于 `UJ_BR_2403` 合入公开 xArm 5/6/7 模型（`>= 0.1.5`）之前，对应 `HT_BR2` / `ufactory_genesis v0.3.11` 连杆惯量、Python 3.14.6、MuJoCo 4.0.1 与文中标注的控制器固件版本。当前仓库随包发布的 xArm 5/6/7 模型默认已包含 `UJ_BR_2403` 惯量，因此离线脚本若要复现 `HT_BR2` vs `UJ_BR_2403` 的 A/B 对照，需显式指定合入前的历史基线模型快照；已采集的本地离线回放数据集与各固件下的历史测试数值仍然有效。

对齐 `ufactory_genesis` Schema v4 的 20 姿态静态力矩对账（`dynamics-hardware-check`，默认 `--torque-source estimated`，真机关节运动速度硬限制 `<= 40 °/s`）比对的是**控制器估计力矩**（经 SDK `get_joint_states` / `get_joints_torque` 读取，与控制器 [TCP 30000 端口](https://docs.supportarticle.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port.html#_1-port-30000) 字节 229–256 的 `Estimated Joint Torques` 同源）。按控制器设计，静止时该输出为固件内置重力模型（含所设负载，改变负载设置会直接移动估计力矩而电机电流不变），因此下述 L2 误差反映的是本包刚体模型与固件模型的一致性，而非独立物理力矩测量。

| 机型 | 初轮裸臂数据（Python 3.14.6、MuJoCo 4.0.1） | `UJ_BR_2403` A/B 复测 |
| :--- | :--- | :--- |
| `xarm5` | 固件 v2.8.2，`--nominal-model`（`20/20 PASS`，L2 误差 `0.520–0.780 Nm`）；因 502 端口 `0x08` 在平行轴构型下返回退化参数，当时寄存器导出（现为 `--source register8`）返回退出码 `2` 跳过，改用名义 MJCF 静态力矩一致，仅相对控制盒 POE 存在约 `2.6–4.2 mm` 笛卡尔正运动学差异 | `XF130505D43A02` 配 `UJ_BR_2403` 惯量、吸盘与控制器 FK 标定：18 姿态（两零位姿态工具入地），L2 误差 `0.026–0.244 Nm`，均值 `0.096 Nm`（genesis v0.3.11 惯量为 `0.514–0.762 Nm`） |
| `xarm6` | 固件 v2.8.0（`20/20 PASS`，L2 误差 `0.470–0.765 Nm`） | `XI130505L56A01`，固件 v2.8.2（`20/20 PASS`，L2 误差 `0.029–0.183 Nm`，均值 `0.097 Nm`） |
| `xarm7` | 固件 v2.8.2（`20/20 PASS`，L2 误差 `0.816–3.303 Nm`） | `XS130510D43A04`，固件 v2.8.100 配 `UJ_BR_2403` 惯量与控制器 FK 标定（`20/20 PASS`，L2 误差 `0.127–0.453 Nm`，均值 `0.244 Nm`，genesis v0.3.11 惯量为 `0.823–3.197 Nm`） |
| `lite6` | 固件 v2.8.2（`20/20 PASS`，L2 误差 `0.028–0.156 Nm`） | — |
| `uf850` | 固件 v2.8.100（`20/20 PASS`，L2 误差 `0.086–0.569 Nm`） | — |

早期 3 kg 负载静态力矩比对（`<= 2.5%`）同样取自 `get_joints_torque()`，为单次历史记录。

## 电机电流力矩验证

- 实测物理力矩验证使用电机电流（`dynamics-hardware-check --torque-source current`，对应 `arm.currents` 与 TCP 30000 端口字节 201–228 的 `actual_current`），已在一台裸臂 xArm 6（`XI130505L56A01`，固件 v2.8.2）上运行：`20/20 PASS`。
- 各持位姿态的电机电流 × `kt_output` 都在参考重力 `±frictionloss` 区间内（最多用到区间的 84%；逐关节 RMS `0.38–0.94 Nm`），即静止时该检查只能把力矩限定在这个区间内。`arm.currents`（rich 报告，约 5 Hz）与 30000 端口 250 Hz 的 `actual_current` 相差不超过 `7 mA`。
- 姿态间运动以 250 Hz 录制，`ArmDynamics.expected_torque(source="current")` 与实测力矩的逐关节 RMS 为 `0.32–0.91 Nm`（只用刚体力矩为 `2.1–9.2 Nm`；对齐滞后并对 `actual_qdd` 做 20 Hz 低通滤波后为 `0.21–0.82 Nm`）。`dynamics-hardware-check --torque-source current` 现已内置该 30000 端口运动段检查（当前只作信息输出、不判 FAIL，阈值待补齐 xArm 5/7、Lite 6 与 UF850 真机数据后设定）。
