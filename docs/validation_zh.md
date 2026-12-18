[English](validation.md) | [中文](validation_zh.md) · [README](../README_zh.md)

# 验证记录

## 静态力矩验证（控制器估计值）

> **历史快照背景**：下方初轮裸臂数据采集于 `UJ_BR_2403` 合入公开 xArm 5/6/7 模型（`>= 0.1.5`）之前，对应 `HT_BR2` / `ufactory_genesis v0.3.11` 连杆惯量、Python 3.14.6、MuJoCo 4.0.1 与文中标注的控制器固件版本。当前仓库随包发布的 xArm 5/6/7 模型默认已包含 `UJ_BR_2403` 惯量，因此离线脚本若要复现 `HT_BR2` vs `UJ_BR_2403` 的 A/B 对照，需显式指定合入前的历史基线模型快照；已采集的本地离线回放数据集与各固件下的历史测试数值仍然有效。

- 对齐 `ufactory_genesis` Schema v4 的 20 姿态静态力矩对账（`dynamics-hardware-check`，默认 `--torque-source estimated`，真机关节运动速度硬限制 `<= 40 °/s`）比对的是**控制器估计力矩**（经 SDK `get_joint_states` / `get_joints_torque` 读取，与控制器 [TCP 30000 端口](https://docs.supportarticle.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port.html#_1-port-30000) 字节 229–256 的 `Estimated Joint Torques` 同源）。按控制器设计，静止时该输出为固件内置重力模型（含所设负载，改变负载设置会直接移动估计力矩而电机电流不变），因此下述 L2 误差与 `UJ_BR_2403` A/B 复测反映的是本包刚体模型与固件模型的一致性，而非独立物理力矩测量。已在 Python 3.14.6、MuJoCo 4.0.1 下完成全部五款机型裸臂对比：xArm 5（固件 v2.8.2，`--nominal-model`，20/20 PASS，L2 力矩误差 0.520–0.780 Nm —— 因控制盒 502 端口 `0x08` 在平行轴构型下返回退化参数，当时基于寄存器的导出（现为 `--source register8`）返回退出码 `2` 跳过，验证改用名义 MJCF 模型，静态力矩与标定前一致，仅相对控制盒 POE 存在约 `2.6–4.2 mm` 笛卡尔正运动学差异；另基于 `UJ_BR_2403` 惯量、吸盘与控制器 FK 标定在 `XF130505D43A02` 上复测 18 姿态（两个零位姿态工具会入地）：L2 力矩误差 0.026–0.244 Nm，均值 0.096 Nm，genesis v0.3.11 惯量为 0.514–0.762 Nm）、xArm 6（固件 v2.8.0，20/20 PASS，L2 力矩误差 0.470–0.765 Nm；另基于更新后的 `UJ_BR_2403` 惯量在 `XI130505L56A01` / 固件 v2.8.2 上复测 20 姿态：20/20 PASS，L2 力矩误差 0.029–0.183 Nm，均值 0.097 Nm）、xArm 7（固件 v2.8.2，20/20 PASS，L2 力矩误差 0.816–3.303 Nm；另基于 `UJ_BR_2403` 惯量与控制器 FK 标定在 `XS130510D43A04`（固件 v2.8.100）上复测：20/20 PASS，L2 力矩误差 0.127–0.453 Nm，均值 0.244 Nm，genesis v0.3.11 惯量为 0.823–3.197 Nm）、Lite 6（固件 v2.8.2，20/20 PASS，L2 力矩误差 0.028–0.156 Nm）与 UF850（固件 v2.8.100，20/20 PASS，L2 力矩误差 0.086–0.569 Nm）各一台；早期 3 kg 负载静态力矩比对（≤ 2.5 %）同样取自 `get_joints_torque()`，为单次历史记录。

## 电机电流力矩验证

- 实测物理力矩验证使用电机电流（`dynamics-hardware-check --torque-source current`，对应 `arm.currents` 与 TCP 30000 端口字节 201–228 的 `actual_current`），已在一台裸臂 xArm 6（`XI130505L56A01`，固件 v2.8.2）上运行：20/20 PASS。各持位姿态的电机电流 × `kt_output` 都在参考重力 ±frictionloss 区间内（最多用到区间的 84 %；逐关节 RMS 0.38–0.94 Nm），即静止时该检查只能把力矩限定在这个区间内。`arm.currents`（rich 报告，约 5 Hz）与 30000 端口 250 Hz 的 `actual_current` 相差不超过 7 mA。姿态间运动以 250 Hz 录制，`ArmDynamics.expected_torque(source="current")` 与实测力矩的逐关节 RMS 为 0.32–0.91 Nm（只用刚体力矩为 2.1–9.2 Nm；对齐滞后并对 `actual_qdd` 做 20 Hz 低通滤波后为 0.21–0.82 Nm）。`dynamics-hardware-check --torque-source current` 现已内置该 30000 端口运动段检查（当前只作信息输出、不判 FAIL，阈值待补齐 xArm 5/7、Lite 6 与 UF850 真机数据后设定）。

## 真机任务运行

- 已在真机上跑过的组合：xArm 6 的 Gripper G2 抓放/装箱（固件 v2.8.0）与 Robotiq 2F-85 抓放（v2.8.2），xArm 7 的 Bio Gripper G2 抓放与 Gripper G2 装箱（v2.8.2），以及 xArm 5 的吸盘抓放（v2.8.2，吸盘硬件版本 1，4 次单周期空抓，现场确认吸放切换）。

## 报告可复现性

- 任务报告在 MuJoCo 4.0.0 与 4.0.1 下逐字节一致；其他 MuJoCo 版本可能使结果在数值上不同。
