# ufactory_mujoco

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![MuJoCo](https://img.shields.io/badge/mujoco-4.x-lightgrey) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause%20%2F%20Apache--2.0-green) [![CI](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielWang123321/ufactory_mujoco/actions/workflows/ci.yml)

[English](README.md) | [中文](README_zh.md) · [更新记录](CHANGELOG.md)

基于 MuJoCo 的 UFACTORY 机器人（Lite 6、xArm 5/6/7、UF850）、夹爪、深度相机、力矩传感器、安装底板与 AL0700 700 mm 直线滑轨仿真套件：精细 MJCF 模型、运动学与动力学工具、轨迹规划、脚本化操作任务，以及带安全门的 xArm 真机接口。

## 快速上手

需要 Python **3.12–3.14**（详见[安装](#安装)）。

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco
python -m pip install -e .
python examples/simulation/01_load_and_view.py --model xarm6_with_gripper --pose ready
```

无显示器时可无头运行任务：`ufactory-mujoco pick-place --robot xarm6 --headless`。

## 功能

- **模型**：全部 5 款机械臂、7 款末端工具（含通过 11 mm `robotiq_mounting` 法兰转接板适配的 Robotiq 2F-85 与 2F-140）、4 款深度相机、相机支架、AI1500 六维力矩传感器（`ft_sensor`，附确定性 `200 Hz` `AI1500Reader`）、安装底板（`*_base_plate`）与 AL0700 700 mm 直线滑轨（`al0700`，兼容 xArm 5/6/7，支持动态叠加末端配件与运行时拖链视觉形变 `linear_motor.py`）。仓库只保存原子部件的 MJCF（`ufactory_mujoco/models/`）；所有机械臂+配件组合与任务场景都在运行时由 MuJoCo 原生 `MjSpec.attach` 装配（`compose.py`），也支持自定义多配件叠加，并可用 `ufactory-mujoco export-model` 导出静态 MJCF。视觉网格与多凸包碰撞体分离；Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用标定动力学与限速位置/力伺服（`g2.py`、`bio_g2.py`、`robotiq.py`）。
- **运动学与规划**：正运动学、雅可比、阻尼最小二乘逆解、五次/LSPB/样条轨迹、笛卡尔直线、碰撞检测与 RRT-Connect（`kinematics.py`、`trajectory.py`、`planning.py`）。
- **动力学**：质量矩阵、重力/科氏力、正逆动力学、负载、五臂运动验收命令（`tasks/dynamics.py`），以及对齐 `ufactory_genesis` 的 Schema v4 真机静态力矩验证工具链（`dynamics/`，提供 `dynamics-sim-check`、`dynamics-sim-collision-check`、`dynamics-hardware-check`、`dynamics-report-compare`）。
- **脚本化任务**：5 组机械臂/夹爪的方块抓放与装箱，含预检（关节限位、穿透、RRT-Connect 绕行）和 JSON 报告（`tasks/`、`preflight.py`）。
- **真机**：`XArmRobot` 默认只读；运动需单机标定、控制器状态检查和 `--confirm-real`。`sdk-sim` 在控制器内置仿真中重放轨迹（`xarm_robot.py`、`calibration.py`、`safety.py`）。

## 支持的机型与任务

| 机械臂 | 已构建的夹爪模型 | `pick-place` / `box-pack` | `dynamics` |
| :--- | :--- | :--- | :---: |
| `lite6` | `lite6_gripper`、`lite6_vacuum_gripper` | 配 `lite6_gripper` | 支持 |
| `xarm5` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `xarm6` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `xarm7` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |
| `uf850` | `gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`ft_sensor`、`ft_sensor_and_gripper`、`ft_sensor_and_vacuum_gripper` | 配 `gripper_g2` | 支持 |

命名模型覆盖 5 款裸臂、7 款末端工具（`gripper_g2`、`bio_gripper_g2`、`robotiq_2f_85`、`robotiq_2f_140`、`vacuum_gripper`、`lite6_gripper`、`lite6_vacuum_gripper`）、`robotiq_mounting` 法兰转接板、4 款深度相机（`d405`、`d435`、`gemini_305`、`zed_x_nano`）、相机支架、AI1500 六维力矩传感器、安装底板（`{xarm,uf850,lite6}_base_plate`）、AL0700 直线滑轨（`al0700` 与 `xarm{5,6,7}_with_al0700`，并支持 `--linear-motor` 动态叠装末端配件）及各类机械臂+配件组合。`ufactory-mujoco export-model --list` 列出全部名称；用 `01_load_and_view.py --model <名称>` 加载，或用 `ufactory-mujoco export-model <名称> --out-dir <目录>` 导出独立 MJCF；模型命名规则见 [examples/simulation/README_zh.md](examples/simulation/README_zh.md#模型)。

xArm 5/6/7 与 UF850 可用 `--gripper` 换任务夹爪：`robotiq_2f_85`、`robotiq_2f_140`（pick-place 与 box-pack，全部模式）；`bio_gripper_g2`、`vacuum_gripper`（仅 pick-place 的 `--mode dry-run`/`sdk-sim`/`real`，空抓，不模拟抓取物理；吸盘用 `--vacuum-hardware-version 1|2`）。真机接受机械臂能装的全部任务夹爪，每次运行都要通过单机标定、控制器 TCP、预检与程序检查，以及 real 前的 sdk-sim 回放。已在真机上跑过的组合：xArm 6 的 Gripper G2 抓放/装箱（固件 v2.8.0）与 Robotiq 2F-85 抓放（v2.8.2），xArm 7 的 Bio Gripper G2 抓放与 Gripper G2 装箱（v2.8.2），以及 xArm 5 的吸盘抓放（v2.8.2，吸盘硬件版本 1，4 次单周期空抓，现场确认吸放切换）。

## 安装

| 组件 | 支持范围 | 已验证版本 | 说明 |
| :--- | :--- | :--- | :--- |
| **Python** | **3.12、3.13、3.14** (`>=3.12`) | `3.12.13`、`3.13.13`、`3.14.6` | CI 与发版验收全量覆盖三版本；**不支持 Python ≤ 3.11**；Python ≥ 3.15 未测试 |
| **MuJoCo** | **≥ 4.0、< 5** | `4.0.0`、`4.0.1` | 自 `v0.1.5` 起不再支持 MuJoCo 3.x |
| 核心依赖 | `numpy>=2.0,<3`、`scipy>=1.14,<2`、`pyyaml>=6.0,<7` | 见 `requirements-lock.txt` | 执行 `pip install -e .` 时自动安装 |
| `.[test]`（可选） | `pytest>=8` | — | 仅运行单元测试套件时需要 |
| `xarm-python-sdk`（可选） | 与控制器匹配的版本 | — | 仅 `--mode sdk-sim` / `real` / `real-read-only`、`dynamics-hardware-check` / `dynamics-sim-collision-check` 与标定导出需要 |
| `matplotlib`（可选） | `>=3.8` | — | 可选；用于在 `dynamics-hardware-check` 生成 `_torque.png` 力矩对比图（未安装时自动跳过） |

网格体积较大，请使用 `--depth 1` 克隆。可通过 `venv` 或 `conda` 创建隔离环境：

```bash
git clone --depth 1 https://github.com/DanielWang123321/ufactory_mujoco.git && cd ufactory_mujoco

# 方式 A：venv（Python 3.12 / 3.13 / 3.14）
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e .

# 方式 B：conda（Python 3.12 / 3.13 / 3.14）
conda create -n ufactory python=3.14 -y && conda activate ufactory
python -m pip install -e .
```

`requirements-lock.txt` 固定了 CI 测试使用的精确版本（MuJoCo 4.0.0）。

**把已有环境从 MuJoCo 3 升级到 MuJoCo 4**：MuJoCo 4 把 Python 包拆成了 `mujoco-core`、`mujoco-studio` 和 `mujoco`。原地升级（`pip install -U mujoco`）会得到损坏的安装，之后 `import mujoco` 报错，提示缺少 `mujoco-core`。请先卸载再安装：

```bash
pip uninstall -y mujoco && pip install "mujoco>=4,<5"
```

环境已经损坏时，用 `pip install --force-reinstall --no-deps mujoco mujoco-core mujoco-studio` 修复。新建的环境不受影响。

**wheel**：自 v0.1.0 起，[GitHub Release](https://github.com/DanielWang123321/ufactory_mujoco/releases) 附带自包含 wheel，内含全部模型、场景、任务配置和许可证。用 `pip install ufactory_mujoco-<version>-py3-none-any.whl` 安装后，`ufactory-mujoco` 与 `dynamics-*` 命令可在任意目录运行。也可用 `python -m build` 自行构建。

## 命令行任务

```bash
ufactory-mujoco pick-place --robot xarm6
ufactory-mujoco box-pack --robot lite6 --cycles 3
ufactory-mujoco dynamics --robot all --headless --report reports/dynamics.json
ufactory-mujoco export-model xarm6_with_ft_sensor_and_gripper --out-dir exported/xarm6_ft_g2
ufactory-mujoco export-calibration <ROBOT_IP> --output-dir calibrations
ufactory-mujoco kinematics-check --robot xarm6 --ip <ROBOT_IP> --calibration calibrations/xarm6_kinematics_<SN>.yaml
ufactory-mujoco ft-sensor status --robot xarm6 --ip <ROBOT_IP>
```

- `export-calibration` 按控制器自身的正运动学识别单机关节原点（只读，约 140 次 FK 查询，机械臂不动），并在 100 个留出姿态上校验（1 mm / 0.5°）。`--source register8` 改为复制 502 端口寄存器块，该数据在 xArm 5、UF850 与 Lite 6 上有误。
- `ft-sensor` 读取并控制真机 AI1500：`status`、`enable`、`disable`、`zero`，以及会让机械臂运动、须加 `--confirm-real` 的 `identify-load`、`admittance-test`、`force-test`。导纳和力控的控制回路在控制器里运行，本命令只负责配置，结束时总会把传感器切回 mode 0。`force-test --fz` 是机械臂沿工具 Z 向外施加的力：默认 −2 N 时，工具在空中会向法兰方向后退；取正值时，工具会压向前方的表面。
- 真机运行会校验控制器机型（`device_type`），并比对控制器 TCP 偏移与所选工具（10 mm / 2°；`real` 不符即拒绝，`sdk-sim` 只告警）。
- `--dynamics-profile {compensated,raw}` 与 `--dynamics-calibration <YAML>` 选择机械臂关节动力学，适用于 `pick-place` / `box-pack` 仿真、`export-model` 与 `dynamics-*` 检查（见模型说明）。`dynamics-hardware-check --torque-source current` 改用电机电流 × `kt_output` 代替控制器估计力矩比对，静止时只计 ±frictionloss 区间之外的部分；报告保留实测力矩，并逐关节给出区间、区间占比和区间外力矩；`dynamics-report-compare` 拒绝比较力矩来源不同的报告。真机运行 `--torque-source current` 期间还会只读录制 30000 端口 250 Hz 流（可用 `--save-rt30000` 保存原始 `.npz`），并在控制台与 JSONL 中输出只作信息展示的运动段检查（逐关节刚体 / +阻尼 / 完整模型 RMS、库仑幅值与 `frictionloss` 之比及正负向模型偏差）。

- `python -m ufactory_mujoco <命令>` 与之等价；示例 `05`、`08`、`10` 运行的是同一份代码。
- `pick-place`、`box-pack` 与 `dynamics` 会打开视窗，加 `--headless` 则不开视窗运行。
- `命令 --help` 列出参数。
- `--dry-run` 只做预检，不步进物理。
- 退出码：`0` 成功；`1` 运行、预检、安全门、模型资源缺失（`UFACTORY_MUJOCO_MODELS`）或报告失败；`2` 参数或配置非法（含任务与场景类型不匹配）。
- `--report` 路径相对当前目录，自动创建父目录。
- 真机模式（`--mode sdk-sim` / `real`，`dynamics` 另有 `real-read-only`）需要 `--ip`（或 `XARM_IP`）和匹配的 `--calibration` 标定文件；`real` 还需 `--confirm-real`；`sdk-sim` 与 `real` 只运行一个周期。
- `sdk-sim` 与 `real` 模式下，`pick-place` 和 `box-pack` 的 TCP 走直线：先从实测位姿点到点移到起始位，之后每段动作都在标定模型上逐点求逆解，以 50 Hz 用 `set_servo_angle_j` 下发（报告记为 `executor: servo_j`，不受 `--executor` 影响）。`real` 会先在 sdk-sim 中重放同一条关节流，通过后才运动；报告另含 `hardware_program`、`hardware_execution`、`gripper_status` 与 `object_detected` / `object_held_until_release`。
- `--base-plate`（配置 `base_plate: true`）让 `pick-place` / `box-pack` 的机械臂装在 UFACTORY 安装底板上（xArm 5/6/7：8 mm，UF850：10 mm，Lite 6：5 mm）。臂座仍在原点，即控制器的基座坐标系；地面和物体下移一个板厚，任务高度（`flange_grasp_z_m`、`lift_z_m`、`box_rim_z_m`、释放高度）也一起下移，因为它们都从桌面算起。只在装了底板时使用：没装底板时，模型桌面会低于真实桌面。`sdk-sim` 和 `real` 开始时打印该设置和桌面高度，报告记录 `base_plate` 与 `table_z_mm`；`sim` 和 `dry-run` 的报告只在开底板时记录。

| 环境变量 | 作用 |
| :--- | :--- |
| `UFACTORY_MUJOCO_MODELS` | 使用指定的模型目录，替代包内或仓库中的模型 |
| `XARM_IP` | 真机模式的默认控制器 IP |
| `MUJOCO_GL` | Linux OpenGL 后端（`egl`、`osmesa`）；`--headless` 不需要 |

## 平台说明

- **macOS**：GUI 示例用 `mujoco` 自带的 `mjpython` 启动，如 `mjpython examples/simulation/01_load_and_view.py`；`--headless` 用普通 `python` 即可。
- **Windows**：查看器用普通 `python` 即可。
- **无显示器的 Linux**：`--headless` 不需要显示器和 OpenGL，不要为此设置 `MUJOCO_GL`。`01_load_and_view.py` 的 `--headless` 只加载模型并打印摘要。`MUJOCO_GL=egl` 需要 `libegl1`，`MUJOCO_GL=osmesa` 需要 `libosmesa6`。在无显示器的服务器上打开查看器可用 `xvfb-run -a python examples/simulation/01_load_and_view.py`。

## 文档

| 内容 | 文档 |
| :--- | :--- |
| 仿真示例 `01`–`12`、模型名、起始姿态、真机命令、视窗操作 | [examples/simulation/README_zh.md](examples/simulation/README_zh.md)（[English](examples/simulation/README.md)） |
| 贡献指南、安全策略、行为准则（英文） | [CONTRIBUTING.md](CONTRIBUTING.md)、[SECURITY.md](SECURITY.md)、[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| 版本历史 | [CHANGELOG.md](CHANGELOG.md) |

## 运行测试

```bash
python -m pip install -e ".[test]"
python -m pytest tests
ruff check .                      # 与 CI 相同的静态检查（pip install ruff）
```

缺少可选包（`trimesh`、`pinocchio`、`DracoPy`）或维护者本地源快照时，相关测试自动跳过。

## 已知限制

- 对齐 `ufactory_genesis` Schema v4 的 20 姿态静态力矩对账（`dynamics-hardware-check`，默认 `--torque-source estimated`，真机关节运动速度硬限制 `<= 40 °/s`）比对的是**控制器估计力矩**（经 SDK `get_joint_states` / `get_joints_torque` 读取，与控制器 [TCP 30000 端口](https://docs.supportarticle.ufactory.cc/support_articles/developer/firmware/data-description-of-tcp-port.html#_1-port-30000) 字节 229–256 的 `Estimated Joint Torques` 同源）。按控制器设计，静止时该输出为固件内置重力模型（含所设负载，改变负载设置会直接移动估计力矩而电机电流不变），因此下述 L2 误差与 `UJ_BR_2403` A/B 复测反映的是本包刚体模型与固件模型的一致性，而非独立物理力矩测量。已在 Python 3.14.6、MuJoCo 4.0.1 下完成全部五款机型裸臂对比：xArm 5（固件 v2.8.2，`--nominal-model`，20/20 PASS，L2 力矩误差 0.520–0.780 Nm —— 因控制盒 502 端口 `0x08` 在平行轴构型下返回退化参数，当时基于寄存器的导出（现为 `--source register8`）返回退出码 `2` 跳过，验证改用名义 MJCF 模型，静态力矩与标定前一致，仅相对控制盒 POE 存在约 `2.6–4.2 mm` 笛卡尔正运动学差异；另基于 `UJ_BR_2403` 惯量、吸盘与控制器 FK 标定在 `XF130505D43A02` 上复测 18 姿态（两个零位姿态工具会入地）：L2 力矩误差 0.026–0.244 Nm，均值 0.096 Nm，genesis v0.3.11 惯量为 0.514–0.762 Nm）、xArm 6（固件 v2.8.0，20/20 PASS，L2 力矩误差 0.470–0.765 Nm；另基于更新后的 `UJ_BR_2403` 惯量在 `XI130505L56A01` / 固件 v2.8.2 上复测 20 姿态：20/20 PASS，L2 力矩误差 0.029–0.183 Nm，均值 0.097 Nm）、xArm 7（固件 v2.8.2，20/20 PASS，L2 力矩误差 0.816–3.303 Nm；另基于 `UJ_BR_2403` 惯量与控制器 FK 标定在 `XS130510D43A04`（固件 v2.8.100）上复测：20/20 PASS，L2 力矩误差 0.127–0.453 Nm，均值 0.244 Nm，genesis v0.3.11 惯量为 0.823–3.197 Nm）、Lite 6（固件 v2.8.2，20/20 PASS，L2 力矩误差 0.028–0.156 Nm）与 UF850（固件 v2.8.100，20/20 PASS，L2 力矩误差 0.086–0.569 Nm）各一台；早期 3 kg 负载静态力矩比对（≤ 2.5 %）同样取自 `get_joints_torque()`，为单次历史记录。
- 实测物理力矩验证使用电机电流（`dynamics-hardware-check --torque-source current`，对应 `arm.currents` 与 TCP 30000 端口字节 201–228 的 `actual_current`），已在一台裸臂 xArm 6（`XI130505L56A01`，固件 v2.8.2）上运行：20/20 PASS。各持位姿态的电机电流 × `kt_output` 都在参考重力 ±frictionloss 区间内（最多用到区间的 84 %；逐关节 RMS 0.38–0.94 Nm），即静止时该检查只能把力矩限定在这个区间内。`arm.currents`（rich 报告，约 5 Hz）与 30000 端口 250 Hz 的 `actual_current` 相差不超过 7 mA。姿态间运动以 250 Hz 录制，`ArmDynamics.expected_torque(source="current")` 与实测力矩的逐关节 RMS 为 0.32–0.91 Nm（只用刚体力矩为 2.1–9.2 Nm；对齐滞后并对 `actual_qdd` 做 20 Hz 低通滤波后为 0.21–0.82 Nm）。`dynamics-hardware-check --torque-source current` 现已内置该 30000 端口运动段检查（当前只作信息输出、不判 FAIL，阈值待补齐 xArm 5/7、Lite 6 与 UF850 真机数据后设定）。
- 真空吸盘（`lite6_vacuum_gripper`、`vacuum_gripper` 及其机械臂组合）为静态模型，不含吸附模型；真机上由 `XArmRobot.set_suction` 驱动 TGPIO 输出。它们与独立相机、`camera_stand*`、`<机械臂>_with_d435`、`ft_sensor`、`<机械臂>_with_ft_sensor`、`robotiq_mounting`、`*_base_plate`、`<机械臂>_with_base_plate`、`al0700` 与 `xarm*_with_al0700` 都没有夹爪执行器，`04_gripper_control.py` 会拒绝这些模型（退出码 `2`）。`XArmRobot` 可驱动 Robotiq 2F-85/2F-140（状态检查含通信超时重读、只激活不复位、寄存器位置指令）；真机任务在装得上它们的机械臂上都可运行（见「支持的机型与任务」）。`SimRobot` 显式拒绝滑轨模型（`ValueError`），请改用 `RailSimulation` / `RailController`（`12_linear_motor.py`）。
- AL0700 直线滑轨（`al0700`）：仅支持 `xarm5`、`xarm6`、`xarm7`（与 `*_base_plate` 互斥，拒绝 `lite6` 与 `uf850`）。动力学按凸包体积分配官方 `20 kg` 总重（固定体 `17.3515 kg`、滑块 `2.6485 kg`）并按包围盒估算惯量，伺服（`kp=20000 N/m`、`dampratio=1`、峰值推力 `±160 N`、`1 ms` 步长、`2 ms` 限位时间常数）未经实物标定，未模拟热保护与 `62 N` 持续推力限制。CAD 安装高度保持 `107.02 mm`（未按规格 `114.6 mm` 缩放），拖链 `part_35` 仅做连续网格视觉形变（链长约 `920 mm` 未经实物核实，无链节动力学）；通用 XML 查看器不执行运行时拖链形变。
- 深度相机与 `camera_stand` 模型提供外观几何、安装面/螺钉孔 `<site>`（`group=4`）、近似碰撞体（`group=3`）及真实质量与惯量参数（`camera_stand` `48 g`、`d405` `58 g`、`d435` `75 g`、`gemini_305` `68 g`、`zed_x_nano` `75 g`），不含 MuJoCo `<camera>` 光学成像传感器。
- `ft_sensor` 系列模型以实测参数对 UFACTORY AI1500 建模（总质量 `0.6 kg` 拆分为 `0.45 kg` 底座与 `0.15 kg` 浮动端头，`ft_sensor_site` 位于法兰 `+42.75 mm`（真机 AI1500 用 1 kg、3 kg 砝码实测的力矩原点）、浮动端质心超前 `+4.19 mm`、输出端面偏置 `+58.6 mm`，`1 ms` 物理步长 / `200 Hz` IEEE-754 `fp32` 采样保持，`±400 N / ±20 Nm` 超量程、`±600 N / ±30 Nm` 过载），输出与真机一致的符号极性（`+` = 施加于输出面的外力/力矩）及 `raw`（含浮动头与下游重力）/ `ext`（动态重力与零偏补偿）双通道、可选实测噪声（`noise_std="calibrated"`），并打通 `XArmRobot` 只读真机读取与防裸臂误运动预检门控（`--gripper ft_sensor*`，避免 `SERVO_R16B` 触发状态退化）；未模拟滞后、串扰、温漂与硬件低通滤波动态。`lite6`（物理/通信不兼容）没有 `ft_sensor` 组合；Bio Gripper G2 与 Robotiq 可在自定义组合中叠装在传感器上（`--ft-sensor --gripper ...`），相机支架装在传感器输出面上。
- 跨后端契约差异（`RobotInterface`）：`SimRobot.move_tcp` 执行笛卡尔直线与 SLERP 插值，而 `XArmRobot.move_tcp` 求解目标位姿 IK 后走关节空间运动（`XArmRobot.move_joints` 受 `max_joint_speed_rad_s` 限速约束，`SimRobot` 中 `wait=False` 仅跳过末尾 `settle`）；需跨仿真与真机严格走同一空间直线时请统一调用 `plan_cartesian_trajectory` + `execute_trajectory`。Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 传入 `speed_percent=0` 会暂停夹爪运动并维持接触预紧，后续省略 `speed_percent` 的指令会自动恢复上一次正速度。
- 安装底板（`*_base_plate`）碰撞网格（`group=3`）采用填孔凸棱柱以便在默认步长下稳定接触；视觉网格（`group=2`）保留完整通孔与安装槽，因此碰撞检测不适用于模拟螺栓穿孔。`<机械臂>_with_base_plate` 和 `--base-plate` 组合中，`link_base` 留在原点（控制器基座坐标系），FK 和 TCP 位姿与裸臂相同；底板按安装孔/底面最小二乘拟合位姿的逆放在臂座下方（底板偏移 `xarm5`/`xarm6`/`xarm7` `Δx ≈ +0.12 mm, Δy ≈ +0.39 mm`；`lite6` `Δx ≈ -2.99 mm`）。
- 任务报告在 MuJoCo 4.0.0 与 4.0.1 下逐字节一致；其他 MuJoCo 版本可能使结果在数值上不同。

## 项目结构

```text
calibrations/              单机运动学标定 YAML（绑定序列号并记录 SHA-256 指纹）
ufactory_mujoco/
  models/                  原子部件 MJCF 及其网格，以及 xarm6 避障场景
  configs/                 任务与验证配置：default.yaml（含各任务/机型预设）、dynamics_validation_pose.yaml、
                           joint_dynamics.yaml（机械臂关节动力学 profile）
  sim_robot.py             SimRobot：物理步进、关节/TCP/夹爪/力矩传感器控制、查看器
  xarm_robot.py            XArmRobot：xArm 真机，未获运动授权时只读
  robot_interface.py       SimRobot 与 XArmRobot 的共同接口
  robots.py                模型注册数据：机械臂、组合配方、挂载数据
  compose.py               MjSpec.attach 装配、任务场景、模型加载与导出
  config.py                严格 YAML 任务配置、预设加载与内容哈希
  calibration.py           单机标定、模型修补、TCP/法兰变换
  joint_dynamics.py        机械臂关节动力学 profile、单机动力学标定、运行时注入
  safety.py                真机安全门与 sdk-sim 重放
  kinematics_validation.py 与控制器的只读 FK/IK 比对
  ft_sensor.py             AI1500 六维力矩传感器 200 Hz 读取器与局部力矩加载辅助
  linear_motor.py          AL0700 700 mm 直线滑轨控制器、拖链形变与 RailSimulation/RailViewer
  g2.py                    Gripper G2 连杆模型、夹持力表与向量化位置/力伺服
  bio_g2.py                Bio Gripper G2 标定模型与限速位置/力伺服
  robotiq.py               Robotiq 2F-85 / 2F-140 连杆模型、规格力曲线与位置/力伺服
  grippers.py              夹爪规格、开口映射、指垫接触检测与接触力
  preflight.py             抓取几何与抓放/装箱预检，含 RRT-Connect 绕行
  kinematics.py            正运动学、雅可比、可操作度与 DLS 逆解
  trajectory.py            JointTrajectory、五次/LSPB、样条、笛卡尔直线
  planning.py              碰撞与间隙查询、RRT-Connect 与路径剪枝
  dynamics/                质量矩阵、重力/科氏力、正逆动力学、负载与 Schema v4 真机力矩验证工具链（`dynamics-*`）
  tasks/                   pick-place、box-pack、dynamics 命令（共用 _common.py）
  cli.py, __main__.py      `ufactory-mujoco` / `python -m ufactory_mujoco` 入口
  viewer.py                被动查看器，处理 Linux GLFW/X11
examples/simulation/       示例 01–12
scripts/                   发布包与隔离安装验收（`accept_installed.py`）
tests/                     测试套件（pytest）
```

## 模型说明

- 运动学与惯量来自 UFACTORY 官方定义（[xarm_ros](https://github.com/xArm-Developer/xarm_ros)、[xarm_ros2](https://github.com/xArm-Developer/xarm_ros2)、[ufactory_genesis](https://github.com/xArm-Developer/ufactory_genesis)）；其中 xArm 5/6/7（`>= 1305`）连杆惯量采用官方 `UJ_BR_2403` 参数集。
- 机械臂关节的 armature、damping 与 frictionloss 在运行时由 `ufactory_mujoco/configs/joint_dynamics.yaml` 注入（数值与 `ufactory_genesis` `07b6d83` 相同，由实测电机电流按官方 `kt_output` = 电机 kt × 减速比辨识）。`compensated`（默认）取物理 armature 与 damping，frictionloss 为 0，因为控制器伺服补偿了干摩擦；`raw` 另加物理库仑摩擦。单机标定 YAML（schema v1，即 `ufactory_genesis` 格式，绑定机型与完整序列号）覆盖 armature 与 damping，frictionloss 仅在 `raw` 下覆盖。`load_model`、`compose_model`、`SimRobot`、`ArmDynamics`、`RailSimulation`、动力学检查与 `export-model` 都会注入；随包 MJCF 文件中的关节值是旧版基线，因此请经由本包加载或用 `export-model` 导出以得到所选 profile。与真机比较时，控制器估计力矩不含固件摩擦（刚体 + armature，`ArmDynamics.expected_torque(..., source="estimated")`；静止时即固件重力模型输出，含所设负载），电机电流 × `kt_output` 还包含阻尼与库仑摩擦（`source="current"`）。用 `ufactory_genesis` 记录的 xArm 5、xArm 6、xArm 7、UF850 各一台 40 s 激励数据在 MuJoCo 中回放，`raw` 预测电机电流比旧版 MJCF 值好 40–63 %，`compensated` 则没有改善。
- 执行器参数遵循 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 规范；其中 Lite 6 关节位置执行器 PD 增益按统一时间常数 `0.04 s` 调优以提升笛卡尔直线跟踪精度，Gripper G2、Bio Gripper G2 与 Robotiq 2F-85/2F-140 采用实测/标定伺服模型。
- 视觉网格（`group=2`，`contype=0 conaffinity=0`）与碰撞网格（`group=3`）分离；相机与支架安装基准及螺钉孔以 `group=4` 的 `<site>` 提供（D435 含 `0.055 mm` 法向间隙以避免 ROS 视觉网格越过支架安装面；安装在机械臂上的 `d435` 采用与人眼一致的正向视野朝向，工具朝下姿态下 USB-C 口位于法兰 `+Y` / 基座 `Y-` 侧）。

## 许可

代码采用 MIT（见 `LICENSE`）。机器人与配件模型源自 UFACTORY 资产（`xarm_ros`，BSD-3-Clause；`ufactory_genesis`，MIT；`ufactory_robot_viewer`，BSD-3-Clause）、Robotiq ROS（`robotiq-ros`，BSD-3-Clause）、Intel RealSense ROS（`realsense-ros`，Apache-2.0）以及奥比中光 / Stereolabs / UFACTORY 公开机械 CAD，详见 `NOTICE`。
