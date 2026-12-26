# 更新日志

## 未发布

### 变更

- 将 [examples/panda_assembly.py](examples/panda_assembly.py) 彻底收敛为对齐 `libfranka` 的纯力矩控制 + 方案 B 内置重力补偿（`gravcomp = 1.0`）：移除位置伺服模式与 `--actuator-mode` 参数，无条件将 Panda 7 轴执行器转为显式 `±87 / ±12 N·m` 限幅纯力矩接口并保留 `armature > 0`，固化 1 kHz 步长（`0.001 s`）、`implicitfast` 积分器与全局椭圆摩擦锥（`cone = elliptic`）；对 Panda 与夹爪非 `world` 刚体统一启用 `gravcomp = 1.0`（被抓物体保持 `0.0`），并将示例臂部控制指令改为纯零（严禁再叠加 `qfrc_bias`）。
- 规范化 `build_panda_gripper_spec` 中的 Panda 与夹爪网格路径为绝对路径，修复 `--export-xml` 导出合并 MJCF 后从独立路径通过 `mujoco.MjModel.from_xml_path` 重载失败的问题，并在自测与单元测试中补齐力矩钳位、重力补偿保姿与独立重载校验；同步注明 `MjSpec.to_xml()` 导出的示例 MJCF 浮点数约保留 6 位有效数字（相对误差约 `1e-6`，物理上可忽略），需要完整 float64 精度时请直接使用 `build_gripper_spec()` 或随包 `mjcf/*.xml`。
- 将 Panda 示例 `home` 关键帧改为桌面抓取工作位 `joint7 = +45°`（不再沿用 `panda_nohand.xml` 面向原厂手爪的 `-45°`），与默认 `+45°` 法兰偏航及 `tactile_grasp` 桌面场景对齐，使双指沿世界 `±Y` 开合、D435i 朝 `+X`。

## 0.4.0 - 2026-12-26

### 新增

- 增加可选依赖组 `panda`（`robot-descriptions`）及 [examples/panda_assembly.py](examples/panda_assembly.py) 整机装配预览、抓取自测与双栏装配坐标系示意图导出（默认 `+45°` 法兰偏航）。
- 在 `build_gripper_spec()` 中新增向后兼容的可选关键字参数 `drive_damping_nms_rad` 与 `drive_armature_kg_m2`，并为机械覆盖参数补充有限值与非负域校验。
- 增加双侧 PTS 预生成模型与动态装配模型的首次接触和曲柄隔套限位配对检查，并完善全量 MJCF 物理基线覆盖。

### 变更

- 接入 MotorFit 500 Hz 辨识冻结的 DM-J4310P-2EC M1 物理电机模型（SHA-256 `33779d35a02805bc60c6302a93badbf9f8841aa1461f77ef4d4ecd30135ce5a7`）：将机械参数 `armature`（`0.00416527459937307 kg·m²`）、`damping`（`0.021118973341581693 N·m·s/rad`）与 `frictionloss`（`0.07799569947820048 N·m`）同步至 `tools/build_description.py` 命名常量、`mjcf/gripper_chassis.xml`、预生成整机 MJCF、`config/specs.yaml` 及 `tests/physics_baseline.json`；在 `config/specs.yaml` 的 `actuator` 段记录控制器侧参数 `torque_ratio`（`0.929484666800832`）、`command_delay_s`（`0.0017652319295170975 s`）与 `identification` 溯源元数据，明确排除台架零位残差 `q_offset`；保持 MJCF `<motor>` `gear="1"` 与 `±4 N·m` 保护限幅，并完整保留 `gripper_backlash`、连杆与滑块阻尼/摩擦及限位约束。
- 将 Python 依赖下限提高至 MuJoCo 4.1.0，保留 `<5` 上限，`uv.lock` 锁定 4.1.0，碰撞参数与网格保持不变。

## 0.3.1 - 2026-11-28

### 修复

- 为 `pad_wrench` 球面碰撞代理（如 `soft_dome`）增加前球冠有效感应区过滤，在 `TactileWrenchReader` 与 `TactileForceReader` 中自动剔除隐藏在指体内的侧/后半球非球冠接触，同时完整保留至球冠边缘（`z >= -3.8 mm`）的有效接触。
- 修复自定义盒式 `pad_wrench` 模组切换到 `frame="ft_sensor"` 时误用底座参考系判定感应面的问题，感应面始终由前表面 `site_name` 确定，参考点仅用于力矩平移。
- 为 `add_tactile_contact_pairs` 的显式入参与 YAML 默认值补全有限值、形状与合法域校验（拒绝 `NaN` / `Inf`、布尔值、非法 `condim` 以及越界或长度错误的 `solref` / `solimp`）。
- 修正文档与更新日志中 `soft_dome` 球冠高度（`7.5 mm`）、`ft_sensor` 坐标（球冠底面 `z = -3.8 mm`）、宿主场景椭圆摩擦锥（`scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC`）及六轴接触力旋量说明。

## 0.3.0 - 2026-11-27

### 新增

- 增加 135 测点 `paxini_m2824` 平垫触觉模组（配 3.5 mm 转接垫块、盒式碰撞与测点坐标帧）和硅胶扁球冠六轴 F/T 模组 `soft_dome`（2.0 mm 底座 + 7.5 mm 球冠、半径 12 mm 原生球面碰撞代理，含 `pad_center` 与 `ft_sensor` 双参考系），并提供两模组的装配与碰撞预览图。
- 增加统一接触配对函数 `add_tactile_contact_pairs`、兼容 `contact_geom` / `pad_sites` / `pad_wrench` 的三轴力读取器 `TactileForceReader`，以及六轴接触力旋量读取器 `TactileWrenchReader`。

### 变更

- 将机构有效曲柄角上限放宽至 `1.7 rad`（单指行程 `37.553 mm`），为对置指尖自动挂载防越心限位肌腱 `opposing_tip_stop`（预留 `3.0 mm` 总压入余量）及曲柄隔套限位接触对。
- 预计算并缓存刚性平垫测点凸包，构建前校验源 STL 闭合流形、跨交界面包络覆盖与 MuJoCo 编译有效性。

### 修复

- 采用局部非负指数倾斜与共线边界保留策略重构 `pad_sites` 压力中心及法向扭矩力偶，自动过滤垫块侧面与背面接触，并在禁用 `nativeccd` 时显式拒绝盒式平垫读取。
- 合并旧版外观配置时自动补齐新增内置模组的语义材质与 CAD 配色映射。

## 0.2.0 - 2026-11-25

### 新增

- 增加八类语义材质和真机、CAD 两套外观，支持通过 Python API 为同一场景的不同夹爪分别选色。
- 提供五张预览和坐标系、运动学、质量预算三张 300 dpi PNG 出版图，以及查询配置、构建和出图的命令行接口。
- 增加跨格式、物理基线、扩展模组与出图回归，接入 Ruff、Pyright、pre-commit 和双环境 CI。

### 变更

- 按真机照片校正配色和曲面法线，改善闭合序列、触觉局部轴及出版图图例。
- 统一 Python 与 ROS 包元数据，重排上手及集成文档。

### 修复

- 隔离宿主与模组材质命名，正确处理继承视觉组和扩展模组的 CAD 配色。
- 物理基线覆盖重复分区；固定出图环境时间，使出版图可逐字节复现。

## 0.1.0 - 2026-11-24

- 从 Onshape `Adaptive_Tactile_Gripper`（`B1` 分支）初始化独立夹爪描述仓库。
- 完成 `ament_cmake`（ROS 2 Jazzy）与 `hatchling`（Python wheel）双打包结构。
- 将夹爪底盘（DM-J4310P-2EC + 曲柄滑块 + Franka 法兰转接板）、指尖传感器（`pts_2_0`、`flat_pad`）与侧挂相机（`realsense_d435i`）解耦为可替换模块。
- 使用实测 686 g 整机总质量约束，在打印件均匀填充假设下积分估计各刚体惯量，并输出固定基座、解析闭环构型的 Franka Desk 负载表。
- 对齐 `realsense2_description` / `mujoco_menagerie` 的 `D435i` 标准外参 TF 树与双相机模型，以及 `PTS 2.0` 在 MJCF/URDF 中的 9 球体碰撞几何。
- 修复 `onshape-to-robot` 因左连杆 `CYLINDRICAL` 配合缺失的闭环约束，验证 MuJoCo 闭环与理论运动学误差小于 `0.5 mm`，以及双侧 3×3 触觉法向力正方向投影。
- 从 MJCF 位姿生成 URDF，修复右指、传感器和电机网格坐标。为转子与连杆保留独立刚体，统一跨格式质量属性与运动学。
- 修正 D435i 主惯量轴向，增加 accel 与 gyro 本体及光学帧，并支持真机驱动发布设备标定外参。
- 恢复整机 MJCF 的 `freejoint` 写法，移除被动关节附加惯量，补齐非触觉结构碰撞，区分协议角度、机构极限和模组接触界限。
- 修复 SRDF 被动关节层级和末端成员，增加单自由度规划组，并补充网格摘要、触觉布局接口与跨格式回归测试。
- 将 Python 依赖收紧为 `mujoco>=3.10.0,<5`，以支持模块装配使用的 `MjSpec` 接口。
- 同步 Onshape `B1`（微版本 `63ba637a284b7af6e2491519`）相机支架改版：将 RealSense D435i 沿 `+X` 平移 `+12.5 mm`（RGB 光心移至 `X = -20.0 mm`，Depth 光心移至 `X = -5.0 mm`），并将 `tools/build_description.py` 升级为从 STL 顶点动态生成 `camera_mount_collision` 包围盒与从主文档 `.part` 自动读取 `microversion_id`。
