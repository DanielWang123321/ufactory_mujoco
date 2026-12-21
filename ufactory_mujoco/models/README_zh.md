[English](README.md) | [中文](README_zh.md) · [核心包](../README_zh.md) · [README](../../README_zh.md)

# 模型与限制

仓库只在 `ufactory_mujoco/models/` 下按 `robots/`、`end_effectors/`、`cameras/`、`mounts/` 与 `accessories/` 五类目录保存原子级 MJCF 部件（对照 `ufactory_genesis` 分类；建议通过 `model_dir("<名称>")` 解析路径）。所有机械臂+配件组合与任务场景都在运行时由 MuJoCo 原生 `MjSpec.attach` 装配（`compose.py`），也支持自定义多配件叠加与 `ufactory-mujoco export-model` 静态导出。视觉网格与多凸包碰撞体分离；Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用标定动力学与限速位置/力伺服（`g2.py`、`bio_g2.py`、`robotiq.py`）。

## 支持的模型

下表 `pick-place` / `box-pack` 列给出各机型的默认任务夹爪（`lite6` 配 `lite6_gripper`，xArm 5/6/7 与 UF850 配 `gripper_g2`）；xArm 5/6/7 与 UF850 还支持通过 `--gripper` 切换 `robotiq_2f_85`、`robotiq_2f_140`（两项任务的全部模式），以及 `bio_gripper_g2`、`vacuum_gripper`（仅 `pick-place` 的 `dry-run` / `sdk-sim` / `real`，见[任务夹爪](../README_zh.md#任务夹爪)）。

| 机械臂 | 已构建的夹爪与传感器模型 | `pick-place` / `box-pack`（默认） | `dynamics` |
| :--- | :--- | :--- | :---: |
| `lite6` | `lite6_gripper`、`lite6_vacuum_gripper` | 配 `lite6_gripper` | 支持 |
| `xarm5` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2`（或可选 `--gripper`） | 支持 |
| `xarm6` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2`（或可选 `--gripper`） | 支持 |
| `xarm7` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2`（或可选 `--gripper`） | 支持 |
| `uf850` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2`（或可选 `--gripper`） | 支持 |

命名模型覆盖 5 款裸臂、7 款末端工具（`gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`lite6_gripper`、`lite6_vacuum_gripper`）、`robotiq_mounting` 11 mm 法兰转接板、4 款深度相机（`d405`、`d435`；仅源码检出提供的 `gemini_305`、`zed_x_nano`）、相机支架（`camera_stand`、`camera_stand_with_<相机>`）、AI1500 六维力矩传感器（`ft_sensor`，附确定性 `200 Hz` `AI1500Reader`）、安装底板（`{xarm,uf850,lite6}_base_plate`）、AL0700 700 mm 直线滑轨（`al0700` 与 `xarm{5,6,7}_with_al0700`，支持 `--linear-motor` 动态叠装末端配件及 `linear_motor.py` 运行时拖链视觉形变）及各类组合。

用 `ufactory-mujoco export-model --list` 列出全部名称；用 `01_load_and_view.py --model <名称>` 加载，或用 `ufactory-mujoco export-model <名称> --out-dir <目录>` 导出独立 MJCF（默认写入本机绝对网格路径，跨机器复制需加 `--copy-meshes`）。模型命名规则见 [examples/simulation/README_zh.md](../../examples/simulation/README_zh.md#模型)。

## 模型说明

- **运动学与惯量**：来自 UFACTORY 官方定义（[xarm_ros](https://github.com/xArm-Developer/xarm_ros)、[xarm_ros2](https://github.com/xArm-Developer/xarm_ros2)、[ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis)）；其中 xArm 5/6/7（`>= 1305`）连杆惯量采用官方 `UJ_BR_2403` 参数集。
- **运行时关节动力学**：armature、damping 与 frictionloss 在运行时由 `ufactory_mujoco/configs/joint_dynamics.yaml` 注入（默认 `compensated` 将 frictionloss 置 0，`raw` 含库仑摩擦；静态 MJCF 文件保留旧版基线）。详见 [dynamics/README_zh.md](../dynamics/README_zh.md#运行时关节动力学注入)。
- **执行器规范**：遵循 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 规范；Lite 6 关节位置执行器 PD 增益按统一时间常数 `0.04 s` 调优以提升笛卡尔直线跟踪精度，Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用实测/标定伺服模型。
- **视觉、碰撞与安装位点组**：视觉网格（`group=2`，`contype=0 conaffinity=0`）与简化凸包碰撞网格（`group=3`，对齐 `ufactory_genesis` 凸分解）分离；相机与支架安装基准及螺钉孔以 `group=4` 的 `<site>` 提供（D435 含 `0.055 mm` 法向间隙以避免 ROS 视觉网格越过支架安装面；安装在机械臂上的 `d435` 采用与人眼一致的正向视野朝向，工具朝下姿态下 USB-C 口位于法兰 `+Y` / 基座 `Y-` 侧）。
- **力矩过载监测**：`SimRobot` 与 `RailSimulation` 通过 `ArmTorqueMonitor` 运行时监测臂关节合外力矩（偏置前馈 `data.qfrc_applied` + 反馈力矩 `data.actuator_force`）与 `forcerange` 上限的比值（默认 `overload_mode="warn"`，每次连续过载仅触发一次 `TorqueOverloadWarning`；亦支持 `"raise"` / `"ignore"` 与 `torque_overload_summary()`），`tasks/dynamics.py` 强制要求 `torque_overload_steps == 0`。
- **C31 电流/动力学碰撞检测**：`collision_detection.py`（单臂 `CurrentCollisionDetector` 与批量向量化 `BatchedCurrentCollisionDetector`）及 `collision_monitor.py`（`ArmCollisionMonitor`、`ArmCollisionMonitorConfig`）对齐 UFACTORY 固件 C31 逻辑（`error_code=31`、灵敏度 `0..5`、大小关节缩放、`0.01 rad/s` 反馈速度门控及单次锁存回弹）。`SimRobot` 与 `RailSimulation` 默认 `collision_sensitivity=0`（零开销）；启用 `1..5` 时在独立无接触/限位/等式约束的 `mj_inverse` 模型副本上比对合驱动力矩 `tau_drive = tau_ff + tau_fb` 与步前理论逆动力学。
- **伺服滞后层**：`servo_lag.py` 提供纯 NumPy、可开关的指令到编码器滞后模型（`off`、`delay_lpf` 小数步纯延迟 + 一阶低通 + 可选 PD 速度前导补偿，以及基于 MuJoCo 原生 `actuator.delay`/`nsample`/`interp` 的 `mujoco_delay`），内置五款机械臂的真机辨识预设（`SERVO_LAG_PRESETS`）。`SimRobot` 默认关闭（`servo_lag=None`，零运行时开销）；与 C31 碰撞监测联用时，保持/回弹会同步重置滞后状态，避免清错后回放碰撞前旧指令。

## 限制

- **真空吸盘与无夹爪模型**：`lite6_vacuum_gripper`、`vacuum_gripper` 及其机械臂组合为静态模型，不含吸附模型；真机上由 `XArmRobot.set_suction` 驱动 TGPIO 输出。它们与独立相机、`camera_stand*`、`<机械臂>_with_d435`、`ft_sensor`、`<机械臂>_with_ft_sensor`、`robotiq_mounting`、`*_base_plate`、`<机械臂>_with_base_plate`、`al0700` 与 `xarm*_with_al0700` 均无夹爪执行器，`04_gripper_control.py` 会拒绝这些模型（退出码 `2`）。`XArmRobot` 可驱动 Robotiq 2F-85/2F-140（状态检查含通信超时重读、只激活不复位、寄存器位置指令）。`SimRobot` 显式拒绝滑轨模型（`ValueError`），请改用 `RailSimulation` / `RailController`（`12_linear_motor.py`）。
- **AL0700 直线滑轨（`al0700`）**：仅支持 `xarm5`、`xarm6`、`xarm7`（与 `*_base_plate` 互斥，拒绝 `lite6` 与 `uf850`）。动力学按凸包体积分配官方 `20 kg` 总重（固定体 `17.3515 kg`、滑块 `2.6485 kg`）并按包围盒估算惯量，伺服（`kp=20000 N/m`、`dampratio=1`、峰值推力 `±160 N`、`1 ms` 步长、`2 ms` 限位时间常数）未经实物标定，未模拟热保护与 `62 N` 持续推力限制。CAD 安装高度保持 `107.02 mm`（未按规格 `114.6 mm` 缩放），拖链 `part_35` 仅做连续网格视觉形变（链长约 `920 mm` 未经实物核实，无链节动力学）；通用 XML 查看器不执行运行时拖链形变。
- **深度相机与 `camera_stand`**：提供外观几何、安装面/螺钉孔 `<site>`（`group=4`）、简化凸包碰撞体（`group=3`；`camera_stand` 采用 15 块凸分解，保留中心通孔、定位销孔与背面 ZED 开口净空）及真实质量与惯量参数（`camera_stand` `48 g`、`d405` `58 g`、`d435` `75 g`、`gemini_305` `68 g`、`zed_x_nano` `75 g`），不含 MuJoCo `<camera>` 光学成像传感器。其中 `gemini_305` 与 `zed_x_nano` 仅随源码仓库提供，PyPI wheel/sdist 分发包不包含这两款相机（缺失时 `available_models()` 自动过滤，`load_model` / `resolve_model_path` 抛出 `ModelResourceError`，可通过 `UFACTORY_MUJOCO_MODELS` 指向源码 `models/` 目录恢复）。
- **AI1500 六维力矩传感器（`ft_sensor`）**：总质量 `0.6 kg` 拆分为 `0.45 kg` 底座与 `0.15 kg` 浮动端头，`ft_sensor_site` 位于法兰 `+42.75 mm`（真机 AI1500 用 1 kg、3 kg 砝码实测的力矩原点），浮动端质心超前 `+4.19 mm`、输出端面偏置 `+58.6 mm`；`1 ms` 物理步长 / `200 Hz` IEEE-754 `fp32` 采样保持，`±400 N / ±20 Nm` 超量程、`±600 N / ±30 Nm` 过载；输出与真机一致的符号极性（`+` = 施加于输出面的外力/力矩）及 `raw`（含浮动头与下游重力）/ `ext`（动态重力与零偏补偿）双通道、可选实测噪声（`noise_std="calibrated"`），并打通 `XArmRobot` 只读真机读取与防裸臂误运动预检门控（`--gripper ft_sensor*`，避免 `SERVO_R16B` 触发状态退化）；未模拟滞后、串扰、温漂与硬件低通滤波动态。`lite6` 没有 `ft_sensor` 组合；Bio Gripper G2 与 Robotiq 可在自定义组合中叠装在传感器上（`--ft-sensor --gripper ...`），相机支架装在传感器输出面上。
- **安装底板（`*_base_plate`）**：碰撞网格（`group=3`）采用填孔凸棱柱以便在默认步长下稳定接触；视觉网格（`group=2`）保留完整通孔与安装槽，因此碰撞检测不适用于模拟螺栓穿孔。`<机械臂>_with_base_plate` 和 `--base-plate` 组合中，`link_base` 留在原点（控制器基座坐标系），FK 和 TCP 位姿与裸臂相同；底板按安装孔/底面最小二乘拟合位姿的逆放在臂座下方（底板偏移 `xarm5`/`xarm6`/`xarm7` `Δx ≈ +0.12 mm, Δy ≈ +0.39 mm`；`lite6` `Δx ≈ -2.99 mm`）。
- **跨后端契约差异**：`SimRobot` 与 `XArmRobot` 在直线轨迹与 `speed_percent=0` 上的差异见[跨后端语义（RobotInterface）](../README_zh.md#跨后端语义robotinterface)。
