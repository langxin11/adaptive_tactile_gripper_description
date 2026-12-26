#!/usr/bin/env python3
"""使用 ``robot-descriptions`` 的 Panda MuJoCo 模型装配本夹爪的预览与自测示例。

本脚本仅依赖可选依赖组 ``panda``（``robot-descriptions``），不影响核心描述包在
ROS 2 或离线环境下的安装与使用。

Panda 7 轴臂部无条件配置为对齐 ``libfranka`` 语义的**纯力矩控制接口**：
- 固定 1 kHz 物理步长（``timestep = 0.001``）、``implicitfast`` 积分器与全局椭圆摩擦锥；
- 7 轴保留 ``armature > 0``，并显式启用 ``±87 N·m``（1–4 轴）/ ``±12 N·m``（5–7 轴）力矩限幅；
- Panda 连杆与夹爪所有非 ``world`` 刚体均设置 ``gravcomp = 1.0``（仿真内置重力补偿，
  与 ``libfranka`` 一致；**严禁外部控制器再叠加重力补偿项**）；场景中后添加的被抓物体保持
  ``gravcomp = 0.0`` 正常受重力。

常见用法：
    uv run --extra panda python examples/panda_assembly.py --check --grasp-test
    uv run --extra panda python examples/panda_assembly.py --render /tmp/panda_preview.png
    uv run --extra panda python examples/panda_assembly.py --export-xml /tmp/panda_torque.xml
    uv run --extra panda python examples/panda_assembly.py --viewer
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path
from typing import Any

if importlib.util.find_spec("adaptive_tactile_gripper_description") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mujoco
import numpy as np
from PIL import Image

from adaptive_tactile_gripper_description import (
    TactileForceReader,
    TactileWrenchReader,
    add_tactile_contact_pairs,
    build_gripper_spec,
    get_tactile_layout,
    list_appearances,
    list_sensors,
)

_mj: Any = mujoco

PANDA_FLANGE_POS_M = (0.0, 0.0, 0.107)
DEFAULT_FLANGE_YAW_DEG = 45.0
# 桌面抓取工作位：joint7 = +45°，与默认 +45° 法兰偏航配合使双指沿世界 ±Y 开合、D435i 朝 +X。
# panda_nohand.xml 自带的 home（q7 = -45°）面向原厂手爪，装配后不再沿用。
DEFAULT_PANDA_HOME_QPOS = (0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, 0.7853981633974483)
PANDA_ARM_TORQUE_LIMITS_NM = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
PANDA_TORQUE_TIMESTEP_S = 0.001
GRIPPER_PREFIX = "gripper/"

# 面向中文论文出版图的笛卡尔三轴配色与排版参数
_XYZ_COLORS = {"x": "#D55E00", "y": "#009E73", "z": "#005596"}
_SLATE_DARK_RGB = (0.176, 0.208, 0.251)
_SLATE_MID_RGB = (0.188, 0.220, 0.263)
_SLATE_LIGHT_RGB = (0.192, 0.224, 0.267)
_CN_THESIS_RC: dict[str, Any] = {
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "serif",
    "font.serif": [
        "SimSun",
        "Songti SC",
        "Noto Serif CJK SC",
        "Noto Serif CJK JP",
        "AR PL UMing CN",
        "Times New Roman",
        "Liberation Serif",
        "DejaVu Serif",
    ],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.titleweight": "normal",
}

_MISSING_PANDA_MSG = (
    "未安装可选依赖 `robot-descriptions`（所属 extra: `panda`）。\n"
    "请先在源码仓库运行：\n"
    "  uv sync --extra panda\n"
    "或直接使用：\n"
    "  uv run --extra panda python examples/panda_assembly.py --check\n"
    '（pip 用户可执行：`pip install -e ".[panda]"`）'
)


def resolve_panda_nohand_xml(panda_xml: str | Path | None = None) -> Path:
    """解析无手爪 Panda 模型 ``panda_nohand.xml`` 路径。"""
    if panda_xml is not None:
        path = Path(panda_xml)
        if not path.is_file():
            raise FileNotFoundError(f"指定的 Panda MJCF 文件不存在: {path}")
        return path
    try:
        panda_desc = importlib.import_module("robot_descriptions.panda_mj_description")
    except ModuleNotFoundError as exc:
        raise RuntimeError(_MISSING_PANDA_MSG) from exc
    path = Path(panda_desc.PACKAGE_PATH) / "panda_nohand.xml"
    if not path.is_file():
        raise FileNotFoundError(f"在 panda_mj_description 中未找到 panda_nohand.xml: {path}")
    return path


def _count_spec_nq(spec: Any) -> int:
    nq = 0
    for joint in spec.joints:
        if joint.type == _mj.mjtJoint.mjJNT_FREE:
            nq += 7
        elif joint.type == _mj.mjtJoint.mjJNT_BALL:
            nq += 4
        else:
            nq += 1
    return nq


def _absolutize_mesh_files(spec: Any, base_dir: Path) -> None:
    """将 MjSpec 中所有相对网格路径解析为绝对路径，保证导出合并 XML 后可从任意目录重载。"""
    mesh_root = (base_dir / spec.meshdir).resolve() if spec.meshdir else base_dir.resolve()
    for mesh in spec.meshes:
        if mesh.file:
            mesh_path = Path(mesh.file)
            if not mesh_path.is_absolute():
                mesh.file = str((mesh_root / mesh_path).resolve())
    spec.meshdir = ""


def _convert_arm_actuators_to_torque(spec: Any) -> None:
    """将 Panda 7 轴执行器无条件转为对齐 ``libfranka`` 的纯力矩接口并显式固化力矩限幅。"""
    if len(spec.actuators) != len(PANDA_ARM_TORQUE_LIMITS_NM):
        raise ValueError(
            f"Panda 臂部必须恰好包含 {len(PANDA_ARM_TORQUE_LIMITS_NM)} 个执行器，"
            f"当前为 {len(spec.actuators)}"
        )
    for act, default_limit in zip(spec.actuators, PANDA_ARM_TORQUE_LIMITS_NM, strict=True):
        raw_low, raw_high = float(act.forcerange[0]), float(act.forcerange[1])
        if math.isfinite(raw_low) and math.isfinite(raw_high) and raw_low < raw_high:
            low, high = raw_low, raw_high
        else:
            low, high = -default_limit, default_limit
        act.dyntype = _mj.mjtDyn.mjDYN_NONE
        act.gaintype = _mj.mjtGain.mjGAIN_FIXED
        act.biastype = _mj.mjtBias.mjBIAS_NONE
        act.gainprm = [1.0, *([0.0] * 9)]
        act.biasprm = [0.0] * 10
        act.forcerange = [low, high]
        act.ctrlrange = [low, high]
        act.forcelimited = _mj.mjtLimited.mjLIMITED_TRUE
        act.ctrllimited = _mj.mjtLimited.mjLIMITED_TRUE


def _add_preview_stage(spec: Any) -> None:
    """为整机场景补充无碰撞地面与温和补光，便于预览和交互查看。"""
    existing_geoms = {geom.name for geom in spec.worldbody.geoms}
    if "floor" not in existing_geoms:
        spec.add_texture(
            name="preview_grid",
            type=_mj.mjtTexture.mjTEXTURE_2D,
            builtin=_mj.mjtBuiltin.mjBUILTIN_CHECKER,
            mark=_mj.mjtMark.mjMARK_EDGE,
            width=256,
            height=256,
            rgb1=[0.16, 0.19, 0.23],
            rgb2=[0.13, 0.16, 0.20],
            markrgb=[0.24, 0.29, 0.35],
        )
        floor_mat = spec.add_material(
            name="preview_floor_mat",
            texrepeat=[12, 12],
            texuniform=True,
            specular=0.05,
            shininess=0.1,
            reflectance=0.04,
        )
        floor_mat.textures[_mj.mjtTextureRole.mjTEXROLE_RGB] = "preview_grid"
        spec.worldbody.add_geom(
            name="floor",
            type=_mj.mjtGeom.mjGEOM_PLANE,
            size=[0.0, 0.0, 0.05],
            pos=[0.0, 0.0, 0.0],
            material=floor_mat.name,
            contype=0,
            conaffinity=0,
        )

    existing_lights = {light.name for light in spec.worldbody.lights}
    if "preview_key" not in existing_lights:
        spec.worldbody.add_light(
            name="preview_key",
            pos=[1.2, -1.0, 1.8],
            dir=[-0.5, 0.4, -0.75],
            type=_mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.65, 0.65, 0.62],
            specular=[0.25, 0.25, 0.25],
            castshadow=True,
        )
    if "preview_fill" not in existing_lights:
        spec.worldbody.add_light(
            name="preview_fill",
            pos=[-1.0, 1.1, 1.2],
            dir=[0.5, -0.5, -0.5],
            type=_mj.mjtLightType.mjLIGHT_DIRECTIONAL,
            diffuse=[0.25, 0.28, 0.34],
            specular=[0.08, 0.09, 0.11],
            castshadow=False,
        )


def build_panda_gripper_spec(
    *,
    left_sensor: str | None = "pts_2_0",
    right_sensor: str | None = "pts_2_0",
    with_camera: bool = True,
    appearance: str | None = None,
    flange_yaw_deg: float = DEFAULT_FLANGE_YAW_DEG,
    backlash_rad: float | None = None,
    with_floor: bool = True,
    panda_xml: str | Path | None = None,
    prefix: str = GRIPPER_PREFIX,
) -> Any:
    """加载 ``panda_nohand.xml`` 并将本自适应触觉夹爪装配到 ``link7`` 末端法兰。

    返回的 ``MjSpec`` 已固化为对齐 ``libfranka`` 的纯力矩控制配置：
    7 轴纯力矩执行器、1 kHz 步长（``0.001 s``）、``implicitfast`` 积分器、全局椭圆摩擦锥，
    以及所有 Panda 与夹爪非 ``world`` 刚体 ``gravcomp = 1.0``（严禁外控再叠加重力项）。
    """
    panda_path = resolve_panda_nohand_xml(panda_xml)
    spec = _mj.MjSpec.from_file(str(panda_path))
    _absolutize_mesh_files(spec, panda_path.parent)

    # 删除 panda_nohand.xml 的原厂手爪 home（q7 = -45°），装配后以桌面工作位重建。
    for key in list(spec.keys):
        spec.delete(key)

    arm_nq = _count_spec_nq(spec)
    arm_nu = len(spec.actuators)
    home_arm_qpos = list(DEFAULT_PANDA_HOME_QPOS)

    arm_joints = list(spec.joints)
    if len(arm_joints) != len(PANDA_ARM_TORQUE_LIMITS_NM):
        raise ValueError(
            f"Panda 臂部必须恰好包含 {len(PANDA_ARM_TORQUE_LIMITS_NM)} 个关节，"
            f"当前为 {len(arm_joints)}"
        )
    if arm_nq != len(home_arm_qpos):
        raise ValueError(f"Panda 臂部 nq 应为 {len(home_arm_qpos)}，当前为 {arm_nq}")
    for jnt in arm_joints:
        if float(jnt.armature) <= 0.0:
            raise ValueError(
                f"Panda 臂部关节 {jnt.name!r} 必须保留 armature > 0（当前为 {jnt.armature}）"
            )

    _convert_arm_actuators_to_torque(spec)

    spec.compiler.autolimits = True
    spec.option.integrator = _mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = PANDA_TORQUE_TIMESTEP_S
    spec.option.cone = _mj.mjtCone.mjCONE_ELLIPTIC

    yaw_rad = float(np.deg2rad(flange_yaw_deg))
    mount_frame = spec.body("link7").add_frame(
        pos=list(PANDA_FLANGE_POS_M),
        quat=[float(np.cos(yaw_rad / 2.0)), 0.0, 0.0, float(np.sin(yaw_rad / 2.0))],
    )

    gripper_spec = build_gripper_spec(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=with_camera,
        fixed_base=True,
        backlash_rad=backlash_rad,
        appearance=appearance,
    )
    gripper_mesh_base = Path(gripper_spec.meshdir) if gripper_spec.meshdir else Path.cwd()
    _absolutize_mesh_files(gripper_spec, gripper_mesh_base)
    spec.attach(gripper_spec, prefix=prefix, frame=mount_frame)

    spec.add_exclude(bodyname1="link7", bodyname2=f"{prefix}base")
    if with_camera:
        spec.add_exclude(bodyname1="link7", bodyname2=f"{prefix}cam_camera_assembly")

    # 方案 B（对齐 libfranka）：对 Panda 与夹爪全部非 world 刚体启用仿真内置重力补偿，
    # 严禁外部控制器再叠加重力项；后续添加到场景的被抓物体保持 gravcomp = 0.0 正常受重力。
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    if with_floor:
        _add_preview_stage(spec)

    total_nq = _count_spec_nq(spec)
    total_nu = len(spec.actuators)
    qpos = home_arm_qpos + [0.0] * (total_nq - arm_nq)
    ctrl = [0.0] * arm_nu + [0.0] * (total_nu - arm_nu)
    spec.add_key(name="home", qpos=qpos, ctrl=ctrl)
    return spec


def _step_gripper_closure(
    model: Any,
    data: Any,
    *,
    prefix: str,
    drive_torque_nm: float = 1.5,
    duration_s: float = 0.6,
) -> None:
    arm_nu = len(PANDA_ARM_TORQUE_LIMITS_NM)
    drive_act_id = model.actuator(f"{prefix}gripper_drive").id
    steps = max(1, int(round(duration_s / float(model.opt.timestep))))

    # 臂部已通过 gravcomp = 1.0 完成重力补偿，保持纯零指令即可，严禁再写入 qfrc_bias。
    for _ in range(steps):
        data.ctrl[:arm_nu] = 0.0
        data.ctrl[drive_act_id] = drive_torque_nm
        _mj.mj_step(model, data)


def _validate_torque_control_model(
    model: Any,
    *,
    zero_gravcomp_bodies: tuple[str, ...] = (),
) -> None:
    """核验纯力矩执行器、1 kHz 求解器选项、关节 armature 与方案 B 重力补偿配置。"""
    arm_nu = len(PANDA_ARM_TORQUE_LIMITS_NM)
    if not math.isclose(float(model.opt.timestep), PANDA_TORQUE_TIMESTEP_S, abs_tol=1e-12):
        raise RuntimeError(f"仿真步长应为 {PANDA_TORQUE_TIMESTEP_S} s，实际为 {model.opt.timestep}")
    if int(model.opt.integrator) != int(_mj.mjtIntegrator.mjINT_IMPLICITFAST):
        raise RuntimeError(f"积分器应为 mjINT_IMPLICITFAST，实际为 {model.opt.integrator}")
    if int(model.opt.cone) != int(_mj.mjtCone.mjCONE_ELLIPTIC):
        raise RuntimeError(f"摩擦锥应为 mjCONE_ELLIPTIC，实际为 {model.opt.cone}")

    if not bool(np.all(model.dof_armature[:arm_nu] > 0.0)):
        raise RuntimeError(f"Panda 7 轴关节必须保留 armature > 0：{model.dof_armature[:arm_nu]}")

    if not np.allclose(model.key("home").ctrl[:arm_nu], 0.0, atol=1e-12):
        raise RuntimeError(
            f"home keyframe 前 7 维 ctrl 必须全零：{model.key('home').ctrl[:arm_nu]}"
        )

    for idx, limit in enumerate(PANDA_ARM_TORQUE_LIMITS_NM):
        if int(model.actuator_dyntype[idx]) != int(_mj.mjtDyn.mjDYN_NONE):
            raise RuntimeError(f"轴 {idx + 1} 执行器 dyntype 必须为 mjDYN_NONE")
        if int(model.actuator_gaintype[idx]) != int(_mj.mjtGain.mjGAIN_FIXED):
            raise RuntimeError(f"轴 {idx + 1} 执行器 gaintype 必须为 mjGAIN_FIXED")
        if int(model.actuator_biastype[idx]) != int(_mj.mjtBias.mjBIAS_NONE):
            raise RuntimeError(f"轴 {idx + 1} 执行器 biastype 必须为 mjBIAS_NONE")
        if not math.isclose(float(model.actuator_gainprm[idx, 0]), 1.0, abs_tol=1e-12):
            raise RuntimeError(f"轴 {idx + 1} 执行器 gainprm[0] 必须为 1.0")
        if not np.allclose(model.actuator_biasprm[idx], 0.0, atol=1e-12):
            raise RuntimeError(f"轴 {idx + 1} 执行器 biasprm 必须全零")
        if int(model.actuator_ctrllimited[idx]) != 1 or int(model.actuator_forcelimited[idx]) != 1:
            raise RuntimeError(f"轴 {idx + 1} 执行器必须显式开启 ctrllimited 与 forcelimited")
        expected_range = [-limit, limit]
        if not np.allclose(model.actuator_ctrlrange[idx], expected_range, atol=1e-9):
            raise RuntimeError(
                f"轴 {idx + 1} ctrlrange 应为 {expected_range}，实际为 {model.actuator_ctrlrange[idx]}"
            )
        if not np.allclose(model.actuator_forcerange[idx], expected_range, atol=1e-9):
            raise RuntimeError(
                f"轴 {idx + 1} forcerange 应为 {expected_range}，实际为 {model.actuator_forcerange[idx]}"
            )

    zero_set = set(zero_gravcomp_bodies)
    for bid in range(1, model.nbody):
        bname = model.body(bid).name
        grav = float(model.body_gravcomp[bid])
        expected = 0.0 if bname in zero_set else 1.0
        if not math.isclose(grav, expected, abs_tol=1e-12):
            raise RuntimeError(f"刚体 {bname!r} gravcomp 应为 {expected}，实际为 {grav}")


def run_self_test(
    *,
    left_sensor: str | None = "pts_2_0",
    right_sensor: str | None = "pts_2_0",
    with_camera: bool = True,
    appearance: str | None = None,
    flange_yaw_deg: float = DEFAULT_FLANGE_YAW_DEG,
    backlash_rad: float | None = None,
    panda_xml: str | Path | None = None,
    prefix: str = GRIPPER_PREFIX,
    grasp_test: bool = False,
) -> dict[str, Any]:
    """编译装配模型、验证纯力矩/重力补偿与空载闭合，并可选在 TCP 放置方块验证触觉读数。"""
    spec = build_panda_gripper_spec(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=with_camera,
        appearance=appearance,
        flange_yaw_deg=flange_yaw_deg,
        backlash_rad=backlash_rad,
        with_floor=True,
        panda_xml=panda_xml,
        prefix=prefix,
    )
    model = spec.compile()
    _validate_torque_control_model(model)

    arm_nu = len(PANDA_ARM_TORQUE_LIMITS_NM)
    home_id = model.key("home").id
    data = _mj.MjData(model)
    _mj.mj_resetDataKeyframe(model, data, home_id)
    _mj.mj_forward(model, data)

    home_arm_qpos = data.qpos[:arm_nu].copy()
    tcp_pos_m = data.site(f"{prefix}tcp").xpos.copy()
    tcp_mat = data.site(f"{prefix}tcp").xmat.copy()
    camera_sites_m: dict[str, list[float]] = {}
    if with_camera:
        for key, site_suffix in (
            ("color_optical", "cam_d435i_color_optical_frame"),
            ("depth_optical", "cam_d435i_depth_optical_frame"),
        ):
            camera_sites_m[key] = data.site(f"{prefix}{site_suffix}").xpos.tolist()

    # 1. 力矩钳位实测：超限指令必须严格钳位到 ±87 / ±12 N·m
    data.ctrl[:] = 0.0
    data.ctrl[0] = 100.0
    data.ctrl[4] = 20.0
    _mj.mj_step(model, data)
    clamped_j1 = float(data.actuator_force[0])
    clamped_j5 = float(data.actuator_force[4])
    if not (
        math.isclose(clamped_j1, 87.0, abs_tol=1e-6)
        and math.isclose(clamped_j5, 12.0, abs_tol=1e-6)
    ):
        raise RuntimeError(f"力矩钳位校验失败：j1={clamped_j1:.4f} N·m, j5={clamped_j5:.4f} N·m")

    # 2. 重力补偿保姿实测：ctrl[:7] = 0 步进后臂身无重力塌落
    _mj.mj_resetDataKeyframe(model, data, home_id)
    data.ctrl[:] = 0.0
    hold_steps = max(1, int(round(0.5 / float(model.opt.timestep))))
    for _ in range(hold_steps):
        _mj.mj_step(model, data)
    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        raise RuntimeError("重力补偿保姿步进出现非有限状态。")
    arm_hold_error_rad = float(np.max(np.abs(data.qpos[:arm_nu] - home_arm_qpos)))
    if arm_hold_error_rad >= 1e-4:
        raise RuntimeError(f"重力补偿保姿漂移过大：{arm_hold_error_rad:.6f} rad")

    # 3. 零臂力矩下夹爪空载闭合自测
    _mj.mj_resetDataKeyframe(model, data, home_id)
    _mj.mj_forward(model, data)
    _step_gripper_closure(model, data, prefix=prefix, drive_torque_nm=1.5, duration_s=0.6)

    if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
        raise RuntimeError("Panda + 夹爪仿真出现非有限状态。")

    left_slide_m = float(data.joint(f"{prefix}left_finger_slide").qpos[0])
    right_slide_m = float(data.joint(f"{prefix}right_finger_slide").qpos[0])
    slide_diff_m = abs(left_slide_m - right_slide_m)
    if left_slide_m <= 0.01 or right_slide_m <= 0.01:
        raise RuntimeError(
            f"夹爪未能正常闭合：left={left_slide_m * 1000:.2f} mm, right={right_slide_m * 1000:.2f} mm"
        )
    if slide_diff_m >= 1e-3:
        raise RuntimeError(f"左右滑块对称偏差过大：{slide_diff_m * 1000:.3f} mm")

    arm_error_rad = float(np.max(np.abs(data.qpos[:arm_nu] - home_arm_qpos)))

    result: dict[str, Any] = {
        "total_mass_kg": float(model.body_mass.sum()),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "tcp_pos_m": tcp_pos_m.tolist(),
        "camera_sites_m": camera_sites_m,
        "left_slide_m": left_slide_m,
        "right_slide_m": right_slide_m,
        "drive_q_rad": float(data.joint(f"{prefix}gripper_drive").qpos[0]),
        "arm_hold_error_rad": arm_hold_error_rad,
        "arm_max_error_rad": arm_error_rad,
        "clamped_torques_nm": [clamped_j1, clamped_j5],
        "tactile_fz_n": {},
        "wrenches": {},
    }

    layout = get_tactile_layout(left_sensor, right_sensor, prefix=prefix)
    if grasp_test and any(side_cfg is not None for side_cfg in layout.values()):
        tcp_quat = np.zeros(4, dtype=np.float64)
        _mj.mju_mat2Quat(tcp_quat, tcp_mat)

        grasp_spec = build_panda_gripper_spec(
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            with_camera=with_camera,
            appearance=appearance,
            flange_yaw_deg=flange_yaw_deg,
            backlash_rad=backlash_rad,
            with_floor=True,
            panda_xml=panda_xml,
            prefix=prefix,
        )
        cube_body = grasp_spec.worldbody.add_body(
            name="target_cube", pos=tcp_pos_m.tolist(), quat=tcp_quat.tolist()
        )
        cube_body.add_geom(
            name="target_cube_geom",
            type=_mj.mjtGeom.mjGEOM_BOX,
            size=[0.018, 0.018, 0.018],
            rgba=[0.20, 0.72, 0.50, 0.90],
        )
        add_tactile_contact_pairs(
            grasp_spec,
            "target_cube_geom",
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            prefix=prefix,
        )
        grasp_model = grasp_spec.compile()
        _validate_torque_control_model(grasp_model, zero_gravcomp_bodies=("target_cube",))
        grasp_data = _mj.MjData(grasp_model)
        _mj.mj_resetDataKeyframe(grasp_model, grasp_data, grasp_model.key("home").id)
        _mj.mj_forward(grasp_model, grasp_data)
        _step_gripper_closure(
            grasp_model,
            grasp_data,
            prefix=prefix,
            drive_torque_nm=1.5,
            duration_s=0.6,
        )

        reader = TactileForceReader(
            grasp_model,
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            prefix=prefix,
            target_geoms="target_cube_geom",
        )
        forces = reader.read(grasp_data)
        has_pad_wrench = any(
            side_cfg is not None and side_cfg["mode"] == "pad_wrench"
            for side_cfg in layout.values()
        )
        wrench_reader = (
            TactileWrenchReader(
                grasp_model,
                left_sensor=left_sensor,
                right_sensor=right_sensor,
                prefix=prefix,
                target_geoms="target_cube_geom",
            )
            if has_pad_wrench
            else None
        )
        wrenches = wrench_reader.read(grasp_data) if wrench_reader is not None else {}

        for side in ("left", "right"):
            side_cfg = layout[side]
            if side_cfg is None:
                continue
            arr = forces[side]
            if arr is None or not np.all(np.isfinite(arr)):
                raise RuntimeError(f"{side} 侧触觉阵列读数异常。")
            fz_total = float(np.sum(arr[:, 2]))
            if fz_total <= 0.5:
                raise RuntimeError(f"{side} 侧抓握法向力过小：{fz_total:.3f} N")
            result["tactile_fz_n"][side] = fz_total
            if side_cfg["mode"] == "pad_wrench":
                w = wrenches.get(side)
                if w is None or not np.all(np.isfinite(w)):
                    raise RuntimeError(f"{side} 侧六轴接触力旋量读数异常。")
                result["wrenches"][side] = [float(x) for x in w]

    return result


def render_preview(
    spec: Any,
    out_path: Path,
    *,
    with_camera: bool,
    prefix: str = GRIPPER_PREFIX,
) -> Path:
    """离屏渲染 Panda + 夹爪整机视图（含相机时并排附上 D435i 第一视角）。"""
    os.environ.setdefault("MUJOCO_GL", "egl")
    model = spec.compile()
    data = _mj.MjData(model)
    _mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    _mj.mj_forward(model, data)

    width, height = 960, 720
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)

    renderer = _mj.Renderer(model, height=height, width=width)
    try:
        opt = _mj.MjvOption()
        _mj.mjv_defaultOption(opt)
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 0

        cam = _mj.MjvCamera()
        _mj.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.22, 0.0, 0.44]
        cam.distance = 1.45
        cam.azimuth = 135.0
        cam.elevation = -20.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img_main = renderer.render().copy()

        if with_camera:
            renderer.update_scene(data, camera=f"{prefix}cam_d435i_color", scene_option=opt)
            img_cam = renderer.render().copy()
            output_img = Image.fromarray(np.hstack([img_main, img_cam]))
        else:
            output_img = Image.fromarray(img_main)
    finally:
        renderer.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_img.save(out_path)
    return out_path


def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> list[float]:
    h = hex_color.lstrip("#")
    return [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)] + [alpha]


def _build_slate_diagram_model(
    *,
    left_sensor: str | None,
    right_sensor: str | None,
    with_camera: bool,
    appearance: str | None,
    flange_yaw_deg: float,
    backlash_rad: float | None,
    panda_xml: str | Path | None,
    prefix: str,
    joint7_deg: float,
    transparent_bodies: tuple[str, ...],
    alpha: float,
) -> tuple[Any, Any]:
    spec = build_panda_gripper_spec(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=with_camera,
        appearance=appearance,
        flange_yaw_deg=flange_yaw_deg,
        backlash_rad=backlash_rad,
        with_floor=False,
        panda_xml=panda_xml,
        prefix=prefix,
    )
    for light in spec.worldbody.lights:
        light.castshadow = False

    spec.visual.headlight.ambient = [0.22, 0.23, 0.26]
    spec.visual.headlight.diffuse = [0.22, 0.22, 0.22]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.fogstart = 2.6
    spec.visual.map.fogend = 6.2

    dark = np.array(_SLATE_DARK_RGB, dtype=float)
    mid = np.array(_SLATE_MID_RGB, dtype=float)
    light = np.array(_SLATE_LIGHT_RGB, dtype=float)
    fog_rgb = (mid * 0.88).tolist()
    spec.visual.rgba.fog = [*fog_rgb, 1.0]
    spec.visual.rgba.haze = [*fog_rgb, 1.0]

    spec.add_texture(
        name="diagram_slate_sky",
        type=_mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=_mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        width=256,
        height=1536,
        rgb1=(dark * 0.78).tolist(),
        rgb2=(mid * 0.95).tolist(),
    )
    spec.add_texture(
        name="diagram_slate_grid",
        type=_mj.mjtTexture.mjTEXTURE_2D,
        builtin=_mj.mjtBuiltin.mjBUILTIN_CHECKER,
        width=256,
        height=256,
        rgb1=np.clip(light * 1.18, 0.0, 1.0).tolist(),
        rgb2=np.clip(dark * 1.12, 0.0, 1.0).tolist(),
    )
    floor_mat = spec.add_material(
        name="diagram_slate_floor_mat",
        texrepeat=[8, 8],
        texuniform=True,
        specular=0.02,
        shininess=0.08,
        reflectance=0.02,
    )
    floor_mat.textures[_mj.mjtTextureRole.mjTEXROLE_RGB] = "diagram_slate_grid"
    spec.worldbody.add_geom(
        name="floor",
        type=_mj.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        pos=[0.0, 0.0, 0.0],
        material=floor_mat.name,
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_light(
        name="diagram_key_light",
        pos=[1.4, -1.2, 2.2],
        dir=[-0.52, 0.44, -0.73],
        type=_mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.56, 0.55, 0.53],
        specular=[0.16, 0.16, 0.15],
        castshadow=True,
    )
    spec.worldbody.add_light(
        name="diagram_fill_light",
        pos=[-1.3, -0.5, 1.4],
        dir=[0.65, 0.25, -0.60],
        type=_mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.20, 0.23, 0.28],
        specular=[0.06, 0.07, 0.09],
        castshadow=False,
    )
    spec.worldbody.add_light(
        name="diagram_rim_light",
        pos=[-1.0, 1.3, 1.5],
        dir=[0.45, -0.60, -0.55],
        type=_mj.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.24, 0.27, 0.31],
        specular=[0.10, 0.11, 0.13],
        castshadow=False,
    )

    model = spec.compile()
    trans_ids = {
        model.body(name).id
        for name in transparent_bodies
        if _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_BODY, name) >= 0
    }
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] in trans_ids and model.geom_group[gid] == 2:
            mat_id = int(model.geom_matid[gid])
            if mat_id >= 0:
                rgba = model.mat_rgba[mat_id].copy()
                model.geom_matid[gid] = -1
            else:
                rgba = model.geom_rgba[gid].copy()
            rgba[3] = alpha
            model.geom_rgba[gid] = rgba

    data = _mj.MjData(model)
    _mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[6] = float(np.deg2rad(joint7_deg))
    _mj.mj_forward(model, data)
    return model, data


def _add_scene_arrow(
    scene: Any, p0: np.ndarray, tip: np.ndarray, hex_color: str, radius: float
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    p0_arr = np.asarray(p0, dtype=np.float64)
    tip_arr = np.asarray(tip, dtype=np.float64)
    # MuJoCo mjv_connector 渲染 mjGEOM_ARROW 时视觉长度为传入矢量的一半，故翻倍以对齐尖端
    p1_arr = p0_arr + 2.0 * (tip_arr - p0_arr)
    geom = scene.geoms[scene.ngeom]
    _mj.mjv_initGeom(
        geom,
        _mj.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.asarray(_hex_to_rgba(hex_color, 1.0), dtype=np.float32),
    )
    _mj.mjv_connector(geom, _mj.mjtGeom.mjGEOM_ARROW, radius, p0_arr, p1_arr)
    scene.ngeom += 1


def _add_scene_sphere(scene: Any, pos: np.ndarray, hex_color: str, radius: float) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    _mj.mjv_initGeom(
        geom,
        _mj.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius]),
        np.asarray(pos, dtype=np.float64),
        np.eye(3).flatten(),
        np.asarray(_hex_to_rgba(hex_color, 1.0), dtype=np.float32),
    )
    scene.ngeom += 1


def _project_world_point(
    pt_world: np.ndarray, scene_cam: Any, model: Any, width: int, height: int
) -> tuple[float, float]:
    pos = np.asarray(scene_cam.pos, dtype=float)
    forward = np.asarray(scene_cam.forward, dtype=float)
    up = np.asarray(scene_cam.up, dtype=float)
    right = np.cross(forward, up)
    rel = np.asarray(pt_world, dtype=float) - pos
    z = float(np.dot(rel, forward))
    x = float(np.dot(rel, right))
    y = float(np.dot(rel, up))
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    focal = 0.5 * height / np.tan(0.5 * fovy)
    return 0.5 * width + focal * (x / z), 0.5 * height - focal * (y / z)


def _render_diagram_panel(
    model: Any,
    data: Any,
    *,
    lookat: list[float],
    distance: float,
    azimuth: float,
    elevation: float,
    arrows: list[tuple[np.ndarray, np.ndarray, str, float]],
    spheres: list[tuple[np.ndarray, str, float]],
    proj_targets: dict[str, np.ndarray],
    size: tuple[int, int] = (1400, 1120),
    light_samples: int = 12,
) -> tuple[np.ndarray, dict[str, tuple[float, float]]]:
    width, height = size
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    cam = _mj.MjvCamera()
    _mj.mjv_defaultCamera(cam)
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation

    renderer = _mj.Renderer(model, height=height, width=width)
    try:
        opt = _mj.MjvOption()
        _mj.mjv_defaultOption(opt)
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 0
        opt.frame = _mj.mjtFrame.mjFRAME_NONE
        renderer.update_scene(data, camera=cam, scene_option=opt)
        renderer.scene.flags[_mj.mjtRndFlag.mjRND_SHADOW] = True
        renderer.scene.flags[_mj.mjtRndFlag.mjRND_FOG] = True

        for pos, color, radius in spheres:
            _add_scene_sphere(renderer.scene, pos, color, radius)
        for p0, tip, color, radius in arrows:
            _add_scene_arrow(renderer.scene, p0, tip, color, radius)

        gl_cam = renderer.scene.camera[0]
        pts = {
            key: _project_world_point(pt, gl_cam, model, width, height)
            for key, pt in proj_targets.items()
        }

        shadow_lights = [
            light for light in renderer.scene.lights[: renderer.scene.nlight] if light.castshadow
        ]
        if shadow_lights and light_samples > 1:
            key = shadow_lights[0]
            base_dir = key.dir.copy()
            ref_up = (
                np.array([0.0, 0.0, 1.0]) if abs(base_dir[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
            )
            tangent = np.cross(base_dir, ref_up)
            tangent /= np.linalg.norm(tangent)
            bitangent = np.cross(base_dir, tangent)
            accum = np.zeros((height, width, 3), dtype=np.float32)
            for idx in range(light_samples):
                angle = idx * np.pi * (3.0 - np.sqrt(5.0))
                radius_s = 0.24 * np.sqrt((idx + 0.5) / light_samples)
                sample = base_dir + radius_s * (np.cos(angle) * tangent + np.sin(angle) * bitangent)
                key.dir[:] = sample / np.linalg.norm(sample)
                accum += renderer.render()
            img = np.rint(accum / light_samples).astype(np.uint8)
        else:
            img = renderer.render().copy()
    finally:
        renderer.close()
    return img, pts


def render_mounting_diagram(
    out_path: Path,
    *,
    left_sensor: str | None = "pts_2_0",
    right_sensor: str | None = "pts_2_0",
    with_camera: bool = True,
    appearance: str | None = None,
    flange_yaw_deg: float = DEFAULT_FLANGE_YAW_DEG,
    joint7_deg: float = 45.0,
    backlash_rad: float | None = None,
    panda_xml: str | Path | None = None,
    prefix: str = GRIPPER_PREFIX,
    dpi: int = 600,
    light_samples: int = 12,
) -> list[Path]:
    """渲染带半透明基座坐标系与腕部特写的双栏论文级装配示意图（支持 PNG / 矢量 PDF）。

    若 ``out_path`` 后缀为 ``.png`` 或 ``.pdf``，仅导出对应格式；若无后缀则同时导出
    ``600 DPI`` PNG 与 Type 42 矢量 PDF。
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")

    cx, cy, cz = _XYZ_COLORS["x"], _XYZ_COLORS["y"], _XYZ_COLORS["z"]

    m_full, d_full = _build_slate_diagram_model(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=with_camera,
        appearance=appearance,
        flange_yaw_deg=flange_yaw_deg,
        backlash_rad=backlash_rad,
        panda_xml=panda_xml,
        prefix=prefix,
        joint7_deg=joint7_deg,
        transparent_bodies=("link0", "link1"),
        alpha=0.36,
    )
    origin = np.array([0.0, 0.0, 0.008])
    x_tip = origin + np.array([0.27, 0.0, 0.0])
    y_tip = origin + np.array([0.0, 0.27, 0.0])
    z_tip = origin + np.array([0.0, 0.0, 0.26])

    tcp_pos = d_full.site(f"{prefix}tcp").xpos.copy()
    fin_mid = tcp_pos + np.array([0.0, 0.0, -0.055])
    fin_yp = fin_mid + np.array([0.0, 0.08, 0.0])
    fin_ym = fin_mid + np.array([0.0, -0.08, 0.0])

    arrows_a: list[tuple[np.ndarray, np.ndarray, str, float]] = [
        (origin, x_tip, cx, 0.0105),
        (origin, y_tip, cy, 0.0105),
        (origin, z_tip, cz, 0.0105),
        (fin_mid, fin_yp, cy, 0.0070),
        (fin_mid, fin_ym, cy, 0.0070),
    ]
    proj_a: dict[str, np.ndarray] = {
        "origin": origin,
        "x": x_tip,
        "y": y_tip,
        "z": z_tip,
        "fin": fin_ym,
    }
    if with_camera:
        cam_opt = d_full.site(f"{prefix}cam_d435i_color_optical_frame").xpos.copy()
        cam_a0 = cam_opt + np.array([0.02, 0.0, 0.0])
        cam_a1 = cam_a0 + np.array([0.11, 0.0, 0.0])
        arrows_a.append((cam_a0, cam_a1, cx, 0.0075))
        proj_a["cam"] = cam_a1

    img_a, pts_a = _render_diagram_panel(
        m_full,
        d_full,
        lookat=[0.27, 0.04, 0.41],
        distance=1.38,
        azimuth=130.0,
        elevation=-21.0,
        arrows=arrows_a,
        spheres=[(origin, "#E5E7EB", 0.014)],
        proj_targets=proj_a,
        light_samples=light_samples,
    )

    m_wrist, d_wrist = _build_slate_diagram_model(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=with_camera,
        appearance=appearance,
        flange_yaw_deg=flange_yaw_deg,
        backlash_rad=backlash_rad,
        panda_xml=panda_xml,
        prefix=prefix,
        joint7_deg=joint7_deg,
        transparent_bodies=(),
        alpha=1.0,
    )
    link7_pos = d_wrist.body("link7").xpos.copy()
    flange_pos = d_wrist.body(f"{prefix}base").xpos.copy()
    tcp_w = d_wrist.site(f"{prefix}tcp").xpos.copy()
    r7 = d_wrist.body("link7").xmat.reshape(3, 3)
    pod_pt = link7_pos + r7 @ np.array([0.06, 0.06, 0.082])

    w_fin_mid = tcp_w + np.array([0.0, 0.0, -0.036])
    w_fin_yp = w_fin_mid + np.array([0.0, 0.055, 0.0])
    w_fin_ym = w_fin_mid + np.array([0.0, -0.055, 0.0])
    arrows_b: list[tuple[np.ndarray, np.ndarray, str, float]] = [
        (w_fin_mid, w_fin_yp, cy, 0.0055),
        (w_fin_mid, w_fin_ym, cy, 0.0055),
    ]
    proj_b: dict[str, np.ndarray] = {
        "pod": pod_pt,
        "flange": flange_pos + np.array([-0.03, -0.03, 0.0]),
        "fin_tip": w_fin_mid,
    }
    if with_camera:
        cam_w = d_wrist.site(f"{prefix}cam_d435i_color_optical_frame").xpos.copy()
        w_cam0 = cam_w + np.array([0.015, 0.0, 0.0])
        w_cam1 = w_cam0 + np.array([0.075, 0.0, 0.0])
        arrows_b.append((w_cam0, w_cam1, cx, 0.006))
        proj_b["cam_tip"] = w_cam1

    img_b, pts_b = _render_diagram_panel(
        m_wrist,
        d_wrist,
        lookat=[0.55, 0.00, 0.54],
        distance=0.62,
        azimuth=135.0,
        elevation=-18.0,
        arrows=arrows_b,
        spheres=[],
        proj_targets=proj_b,
        light_samples=light_samples,
    )

    yaw_label = f"{flange_yaw_deg:+g}"
    j7_label = f"{joint7_deg:+g}"
    suffix = out_path.suffix.lower()
    if suffix in (".png", ".pdf"):
        targets = [(out_path, suffix.lstrip("."))]
    else:
        targets = [(out_path.with_suffix(".png"), "png"), (out_path.with_suffix(".pdf"), "pdf")]

    with matplotlib.rc_context(_CN_THESIS_RC):
        fig, axes = plt.subplots(
            nrows=1,
            ncols=2,
            figsize=(5.80, 5.80 * 0.45),
            gridspec_kw={"wspace": 0.05},
        )
        fig.patch.set_facecolor("#FFFFFF")
        for ax, img in zip(axes, (img_a, img_b), strict=True):
            ax.imshow(img)
            ax.set_facecolor("#FFFFFF")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#94A3B8")
                spine.set_linewidth(0.6)

        box_kw = {"boxstyle": "round,pad=0.18", "facecolor": "#FFFFFF", "alpha": 0.95, "lw": 0.75}
        arrow_light = {
            "arrowstyle": "->",
            "color": "#F1F5F9",
            "lw": 0.95,
            "shrinkA": 2,
            "shrinkB": 4,
        }
        cx_arr, cy_arr, cz_arr = "#F97316", "#34D399", "#60A5FA"

        ax0 = axes[0]
        ax0.annotate(
            r"$+Z_0$（向上）",
            xy=pts_a["z"],
            xytext=(215, 620),
            color=cz,
            fontsize=7.6,
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": cz},
            arrowprops={
                "arrowstyle": "->",
                "color": cz_arr,
                "lw": 0.95,
                "shrinkA": 2,
                "shrinkB": 5,
            },
        )
        ax0.annotate(
            r"$+Y_0$（左侧）",
            xy=pts_a["y"],
            xytext=(940, 760),
            color=cy,
            fontsize=7.6,
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": cy},
            arrowprops={
                "arrowstyle": "->",
                "color": cy_arr,
                "lw": 0.95,
                "shrinkA": 2,
                "shrinkB": 5,
            },
        )
        ax0.annotate(
            r"$+X_0$（前方）",
            xy=pts_a["x"],
            xytext=(965, 1020),
            color=cx,
            fontsize=7.6,
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": cx},
            arrowprops={
                "arrowstyle": "->",
                "color": cx_arr,
                "lw": 0.95,
                "shrinkA": 2,
                "shrinkB": 5,
            },
        )
        ax0.annotate(
            r"基座原点 $O_0(0,0,0)$",
            xy=pts_a["origin"],
            xytext=(265, 1010),
            fontsize=7.5,
            color="#111827",
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": "#64748B"},
            arrowprops=arrow_light,
        )
        if with_camera:
            ax0.text(
                1175,
                600,
                "D435i\n" + r"朝 $+X_0$",
                color=cx,
                fontsize=7.4,
                ha="center",
                va="center",
                bbox={**box_kw, "edgecolor": cx},
            )
        ax0.set_title(rf"(a) 整机装配与基座坐标系（$q_7 = {j7_label}^\circ$）", fontsize=8.8, pad=5)

        ax1 = axes[1]
        ax1.annotate(
            r"$\mathrm{link7}$ 凸台",
            xy=pts_b["pod"],
            xytext=(265, 250),
            fontsize=7.6,
            color="#111827",
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": "#64748B"},
            arrowprops=arrow_light,
        )
        ax1.annotate(
            f"法兰偏航 ${yaw_label}^\\circ$\n($\\Delta z = 0.107\\,\\mathrm{{m}}$)",
            xy=pts_b["flange"],
            xytext=(270, 565),
            fontsize=7.5,
            color="#111827",
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": "#64748B"},
            arrowprops=arrow_light,
        )
        if with_camera and "cam_tip" in pts_b:
            ax1.annotate(
                r"D435i 朝 $+X_0$",
                xy=pts_b["cam_tip"],
                xytext=(1120, 690),
                color=cx,
                fontsize=7.6,
                ha="center",
                va="center",
                bbox={**box_kw, "edgecolor": cx},
                arrowprops={
                    "arrowstyle": "->",
                    "color": cx_arr,
                    "lw": 0.95,
                    "shrinkA": 2,
                    "shrinkB": 6,
                },
            )
        ax1.annotate(
            r"双指开合 $\pm Y_0$",
            xy=pts_b["fin_tip"],
            xytext=(860, 1015),
            color=cy,
            fontsize=7.6,
            ha="center",
            va="center",
            bbox={**box_kw, "edgecolor": cy},
            arrowprops={
                "arrowstyle": "->",
                "color": cy_arr,
                "lw": 0.95,
                "shrinkA": 2,
                "shrinkB": 8,
            },
        )
        ax1.set_title(
            rf"(b) 腕部法兰安装特写（$\Delta\psi = {yaw_label}^\circ$）", fontsize=8.8, pad=5
        )

        saved: list[Path] = []
        for path, fmt in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                path,
                format=fmt,
                dpi=dpi if fmt == "png" else None,
                bbox_inches="tight",
                pad_inches=0.06,
                facecolor="white",
                edgecolor="none",
            )
            saved.append(path)
        plt.close(fig)
    return saved


def launch_viewer(spec: Any) -> None:
    """打开 MuJoCo 交互式窗口查看装配后的 Panda + 夹爪模型。"""
    viewer = importlib.import_module("mujoco.viewer")
    model = spec.compile()
    data = _mj.MjData(model)
    _mj.mj_resetDataKeyframe(model, data, model.key("home").id)
    _mj.mj_forward(model, data)
    viewer.launch(model, data)


def _normalize_sensor(value: str) -> str | None:
    return None if value == "none" else value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sensor_choices = [*list_sensors(), "none"]
    parser.add_argument("--left-sensor", choices=sensor_choices, default="pts_2_0")
    parser.add_argument("--right-sensor", choices=sensor_choices, default="pts_2_0")
    parser.add_argument("--no-camera", action="store_true", help="卸下侧挂 RealSense D435i")
    parser.add_argument("--appearance", choices=list_appearances(), default=None)
    parser.add_argument(
        "--flange-yaw-deg",
        type=float,
        default=DEFAULT_FLANGE_YAW_DEG,
        help="夹爪相对 Panda link7 末端法兰绕 Z 轴安装偏航角（度，默认 45.0°：对齐 M6 螺孔且 Ready 位姿下相机朝 +X）",
    )
    parser.add_argument("--backlash-rad", type=float, default=None, help="覆盖齿轮回差宽度 (rad)")
    parser.add_argument("--panda-xml", type=Path, default=None, help="自定义 panda_nohand.xml 路径")
    parser.add_argument(
        "--check",
        action="store_true",
        help="运行装配、纯力矩限幅、gravcomp=1.0 保姿与闭环闭合自测",
    )
    parser.add_argument("--grasp-test", action="store_true", help="附加方块抓握与触觉读数验证")
    parser.add_argument("--render", type=Path, default=None, help="离屏渲染预览图输出路径")
    parser.add_argument(
        "--render-diagram",
        type=Path,
        default=None,
        help="渲染双栏论文级装配坐标系示意图（支持 .png/.pdf，省略后缀时同时导出两种格式）",
    )
    parser.add_argument(
        "--diagram-joint7-deg",
        type=float,
        default=45.0,
        help="装配坐标系示意图中的 joint7 角度（度，默认 45.0°）",
    )
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 交互式预览窗口")
    parser.add_argument(
        "--export-xml",
        type=Path,
        default=None,
        help=(
            "导出装配后的纯力矩合并 MJCF（含绝对网格路径，可直接重载；"
            "MjSpec.to_xml() 导出的示例 MJCF 浮点数约保留 6 位有效数字，相对误差约 1e-6，物理上可忽略；"
            "需要完整 float64 精度时请直接使用 build_gripper_spec() 或随包 mjcf/*.xml）"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    left = _normalize_sensor(args.left_sensor)
    right = _normalize_sensor(args.right_sensor)
    with_camera = not args.no_camera
    has_output = bool(args.render or args.render_diagram or args.viewer or args.export_xml)
    run_check = args.check or args.grasp_test or not has_output

    try:
        if run_check:
            summary = run_self_test(
                left_sensor=left,
                right_sensor=right,
                with_camera=with_camera,
                appearance=args.appearance,
                flange_yaw_deg=args.flange_yaw_deg,
                backlash_rad=args.backlash_rad,
                panda_xml=args.panda_xml,
                grasp_test=args.grasp_test,
            )
            tcp_mm = ", ".join(f"{v * 1000:.2f}" for v in summary["tcp_pos_m"])
            print(
                f"装配自测通过（纯力矩 + gravcomp=1.0）：总质量 {summary['total_mass_kg']:.3f} kg，"
                f"nq={summary['nq']}, nu={summary['nu']}，"
                f"TCP=({tcp_mm}) mm，"
                f"保姿误差={summary['arm_hold_error_rad']:.2e} rad，"
                f"闭合滑块=({summary['left_slide_m'] * 1000:.2f}, "
                f"{summary['right_slide_m'] * 1000:.2f}) mm"
            )
            if summary["tactile_fz_n"]:
                fz_desc = ", ".join(f"{k}={v:.2f} N" for k, v in summary["tactile_fz_n"].items())
                print(f"触觉抓握验证通过：Fz({fz_desc})")

        if args.render_diagram:
            outputs = render_mounting_diagram(
                args.render_diagram,
                left_sensor=left,
                right_sensor=right,
                with_camera=with_camera,
                appearance=args.appearance,
                flange_yaw_deg=args.flange_yaw_deg,
                joint7_deg=args.diagram_joint7_deg,
                backlash_rad=args.backlash_rad,
                panda_xml=args.panda_xml,
            )
            print("已保存装配示意图：" + ", ".join(str(p) for p in outputs))

        if args.render or args.viewer or args.export_xml:
            spec = build_panda_gripper_spec(
                left_sensor=left,
                right_sensor=right,
                with_camera=with_camera,
                appearance=args.appearance,
                flange_yaw_deg=args.flange_yaw_deg,
                backlash_rad=args.backlash_rad,
                panda_xml=args.panda_xml,
            )
            if args.export_xml:
                args.export_xml.parent.mkdir(parents=True, exist_ok=True)
                args.export_xml.write_text(spec.to_xml(), encoding="utf-8")
                print(f"已导出装配 MJCF：{args.export_xml}")
            if args.render:
                out = render_preview(spec, args.render, with_camera=with_camera)
                print(f"已保存预览图：{out}")
            if args.viewer:
                launch_viewer(spec)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
