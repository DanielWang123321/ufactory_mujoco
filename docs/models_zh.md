[English](models.md) | [中文](models_zh.md) · [README](../README_zh.md)

# 模型与限制

本套件覆盖全部 5 款机械臂、7 款末端工具（含通过 11 mm `robotiq_mounting` 法兰转接板适配的 Robotiq 2F-85 与 2F-140）、4 款深度相机、相机支架、AI1500 六维力矩传感器（`ft_sensor`，附确定性 `200 Hz` `AI1500Reader`）、安装底板（`*_base_plate`）与 AL0700 700 mm 直线滑轨（`al0700`，兼容 xArm 5/6/7，支持动态叠加末端配件与运行时拖链视觉形变 `linear_motor.py`）。仓库只在 `ufactory_mujoco/models/` 下按 `robots/`、`end_effectors/`、`cameras/`、`mounts/` 与 `accessories/` 五类目录保存原子部件 MJCF（对照 `ufactory_genesis` 分类；建议通过 `model_dir("<名称>")` 解析路径）；所有机械臂+配件组合与任务场景都在运行时由 MuJoCo 原生 `MjSpec.attach` 装配（`compose.py`），也支持自定义多配件叠加，并可用 `ufactory-mujoco export-model` 导出静态 MJCF。视觉网格与多凸包碰撞体分离；Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用标定动力学与限速位置/力伺服（`g2.py`、`bio_g2.py`、`robotiq.py`）。

## 模型

| 机械臂 | 已构建的夹爪模型 | `pick-place` / `box-pack` | `dynamics` |
| :--- | :--- | :--- | :---: |
| `lite6` | `lite6_gripper`、`lite6_vacuum_gripper` | 配 `lite6_gripper` | 支持 |
| `xarm5` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `xarm6` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `xarm7` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `uf850` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |

命名模型覆盖 5 款裸臂、7 款末端工具（`gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`lite6_gripper`、`lite6_vacuum_gripper`）、`robotiq_mounting` 法兰转接板、4 款深度相机（`d405`、`d435`、`gemini_305`、`zed_x_nano`）、相机支架、AI1500 六维力矩传感器、安装底板（`{xarm,uf850,lite6}_base_plate`）、AL0700 直线滑轨（`al0700` 与 `xarm{5,6,7}_with_al0700`，并支持 `--linear-motor` 动态叠装末端配件）及各类机械臂+配件组合。`ufactory-mujoco export-model --list` 列出全部名称；用 `01_load_and_view.py --model <名称>` 加载，或用 `ufactory-mujoco export-model <名称> --out-dir <目录>` 导出独立 MJCF；模型命名规则见 [examples/simulation/README_zh.md](../examples/simulation/README_zh.md#模型)。

## 模型说明

- 运动学与惯量来自 UFACTORY 官方定义（[xarm_ros](https://github.com/xArm-Developer/xarm_ros)、[xarm_ros2](https://github.com/xArm-Developer/xarm_ros2)、[ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis)）；其中 xArm 5/6/7（`>= 1305`）连杆惯量采用官方 `UJ_BR_2403` 参数集。
- 机械臂关节的 armature、damping 与 frictionloss 在运行时由 `ufactory_mujoco/configs/joint_dynamics.yaml` 注入（数值与 `ufactory_genesis` `07b6d83` 相同，由实测电机电流按官方 `kt_output` = 电机 kt × 减速比辨识）。`compensated`（默认）取物理 armature 与 damping，frictionloss 为 0，因为控制器伺服补偿了干摩擦；`raw` 另加物理库仑摩擦。单机标定 YAML（schema v1，即 `ufactory_genesis` 格式，绑定机型与完整序列号）覆盖 armature 与 damping，frictionloss 仅在 `raw` 下覆盖。`load_model`、`compose_model`、`SimRobot`、`ArmDynamics`、`RailSimulation`、动力学检查与 `export-model` 都会注入；随包 MJCF 文件中的关节值是旧版基线，因此请经由本包加载或用 `export-model` 导出以得到所选 profile。与真机比较时，控制器估计力矩不含固件摩擦（刚体 + armature，`ArmDynamics.expected_torque(..., source="estimated")`；静止时即固件重力模型输出，含所设负载），电机电流 × `kt_output` 还包含阻尼与库仑摩擦（`source="current"`）。用 `ufactory_genesis` 记录的 xArm 5、xArm 6、xArm 7、UF850 各一台 40 s 激励数据在 MuJoCo 中回放，`raw` 预测电机电流比旧版 MJCF 值好 40–63 %，`compensated` 则没有改善。
- 执行器参数遵循 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 规范；其中 Lite 6 关节位置执行器 PD 增益按统一时间常数 `0.04 s` 调优以提升笛卡尔直线跟踪精度，Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用实测/标定伺服模型。
- 视觉网格（`group=2`，`contype=0 conaffinity=0`）与碰撞网格（`group=3`）分离；相机与支架安装基准及螺钉孔以 `group=4` 的 `<site>` 提供（D435 含 `0.055 mm` 法向间隙以避免 ROS 视觉网格越过支架安装面；安装在机械臂上的 `d435` 采用与人眼一致的正向视野朝向，工具朝下姿态下 USB-C 口位于法兰 `+Y` / 基座 `Y-` 侧）。

## 限制

- 真空吸盘（`lite6_vacuum_gripper`、`vacuum_gripper` 及其机械臂组合）为静态模型，不含吸附模型；真机上由 `XArmRobot.set_suction` 驱动 TGPIO 输出。它们与独立相机、`camera_stand*`、`<机械臂>_with_d435`、`ft_sensor`、`<机械臂>_with_ft_sensor`、`robotiq_mounting`、`*_base_plate`、`<机械臂>_with_base_plate`、`al0700` 与 `xarm*_with_al0700` 都没有夹爪执行器，`04_gripper_control.py` 会拒绝这些模型（退出码 `2`）。`XArmRobot` 可驱动 Robotiq 2F-85/2F-140（状态检查含通信超时重读、只激活不复位、寄存器位置指令）；真机任务在装得上它们的机械臂上都可运行（见[模型](#模型)与[任务夹爪](cli_zh.md#任务夹爪)）。`SimRobot` 显式拒绝滑轨模型（`ValueError`），请改用 `RailSimulation` / `RailController`（`12_linear_motor.py`）。
- AL0700 直线滑轨（`al0700`）：仅支持 `xarm5`、`xarm6`、`xarm7`（与 `*_base_plate` 互斥，拒绝 `lite6` 与 `uf850`）。动力学按凸包体积分配官方 `20 kg` 总重（固定体 `17.3515 kg`、滑块 `2.6485 kg`）并按包围盒估算惯量，伺服（`kp=20000 N/m`、`dampratio=1`、峰值推力 `±160 N`、`1 ms` 步长、`2 ms` 限位时间常数）未经实物标定，未模拟热保护与 `62 N` 持续推力限制。CAD 安装高度保持 `107.02 mm`（未按规格 `114.6 mm` 缩放），拖链 `part_35` 仅做连续网格视觉形变（链长约 `920 mm` 未经实物核实，无链节动力学）；通用 XML 查看器不执行运行时拖链形变。
- 深度相机与 `camera_stand` 模型提供外观几何、安装面/螺钉孔 `<site>`（`group=4`）、近似碰撞体（`group=3`）及真实质量与惯量参数（`camera_stand` `48 g`、`d405` `58 g`、`d435` `75 g`、`gemini_305` `68 g`、`zed_x_nano` `75 g`），不含 MuJoCo `<camera>` 光学成像传感器。
- `ft_sensor` 系列模型以实测参数对 UFACTORY AI1500 建模（总质量 `0.6 kg` 拆分为 `0.45 kg` 底座与 `0.15 kg` 浮动端头，`ft_sensor_site` 位于法兰 `+42.75 mm`（真机 AI1500 用 1 kg、3 kg 砝码实测的力矩原点）、浮动端质心超前 `+4.19 mm`、输出端面偏置 `+58.6 mm`，`1 ms` 物理步长 / `200 Hz` IEEE-754 `fp32` 采样保持，`±400 N / ±20 Nm` 超量程、`±600 N / ±30 Nm` 过载），输出与真机一致的符号极性（`+` = 施加于输出面的外力/力矩）及 `raw`（含浮动头与下游重力）/ `ext`（动态重力与零偏补偿）双通道、可选实测噪声（`noise_std="calibrated"`），并打通 `XArmRobot` 只读真机读取与防裸臂误运动预检门控（`--gripper ft_sensor*`，避免 `SERVO_R16B` 触发状态退化）；未模拟滞后、串扰、温漂与硬件低通滤波动态。`lite6`（物理/通信不兼容）没有 `ft_sensor` 组合；Bio Gripper G2 与 Robotiq 可在自定义组合中叠装在传感器上（`--ft-sensor --gripper ...`），相机支架装在传感器输出面上。
- 跨后端契约差异（`RobotInterface`）：`SimRobot.move_tcp` 执行笛卡尔直线与 SLERP 插值，而 `XArmRobot.move_tcp` 求解目标位姿 IK 后走关节空间运动（`XArmRobot.move_joints` 受 `max_joint_speed_rad_s` 限速约束，`SimRobot` 中 `wait=False` 仅跳过末尾 `settle`）；需跨仿真与真机严格走同一空间直线时请统一调用 `plan_cartesian_trajectory` + `execute_trajectory`。Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 传入 `speed_percent=0` 会暂停夹爪运动并维持接触预紧，后续省略 `speed_percent` 的指令会自动恢复上一次正速度。
- 安装底板（`*_base_plate`）碰撞网格（`group=3`）采用填孔凸棱柱以便在默认步长下稳定接触；视觉网格（`group=2`）保留完整通孔与安装槽，因此碰撞检测不适用于模拟螺栓穿孔。`<机械臂>_with_base_plate` 和 `--base-plate` 组合中，`link_base` 留在原点（控制器基座坐标系），FK 和 TCP 位姿与裸臂相同；底板按安装孔/底面最小二乘拟合位姿的逆放在臂座下方（底板偏移 `xarm5`/`xarm6`/`xarm7` `Δx ≈ +0.12 mm, Δy ≈ +0.39 mm`；`lite6` `Δx ≈ -2.99 mm`）。
