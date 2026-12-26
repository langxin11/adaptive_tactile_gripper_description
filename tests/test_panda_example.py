"""验证 Panda + 夹爪装配示例脚本、可选依赖隔离与触觉抓握自测。"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import tomllib
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from adaptive_tactile_gripper_description import get_data_root

_SYNTHETIC_PANDA_XML = """\
<mujoco model="synthetic_panda_nohand">
  <compiler angle="radian" autolimits="true"/>
  <option integrator="implicitfast" impratio="10"/>
  <default>
    <default class="panda">
      <joint armature="0.1" damping="1" axis="0 0 1" range="-2.8973 2.8973"/>
      <general dyntype="none" biastype="affine" ctrlrange="-2.8973 2.8973" forcerange="-87 87"/>
    </default>
  </default>
  <worldbody>
    <body name="link0" childclass="panda">
      <inertial mass="1.0" pos="0 0 0" diaginertia="0.01 0.01 0.01"/>
      <body name="link1" pos="0 0 0.333">
        <inertial mass="2.0" pos="0 0 0" diaginertia="0.02 0.02 0.02"/>
        <joint name="joint1"/>
        <body name="link2" quat="1 -1 0 0">
          <inertial mass="2.0" pos="0 0 0" diaginertia="0.02 0.02 0.02"/>
          <joint name="joint2" range="-1.7628 1.7628"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
            <inertial mass="2.0" pos="0 0 0" diaginertia="0.02 0.02 0.02"/>
            <joint name="joint3"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="2.0" pos="0 0 0" diaginertia="0.02 0.02 0.02"/>
              <joint name="joint4" range="-3.0718 -0.0698"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.5" pos="0 0 0" diaginertia="0.015 0.015 0.015"/>
                <joint name="joint5"/>
                <body name="link6" quat="1 1 0 0">
                  <inertial mass="1.5" pos="0 0 0" diaginertia="0.015 0.015 0.015"/>
                  <joint name="joint6" range="-0.0175 3.7525"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="0.74" pos="0 0 0.06" diaginertia="0.01 0.01 0.005"/>
                    <joint name="joint7"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <general class="panda" name="actuator1" joint="joint1" gainprm="4500" biasprm="0 -4500 -450"/>
    <general class="panda" name="actuator2" joint="joint2" gainprm="4500" biasprm="0 -4500 -450" ctrlrange="-1.7628 1.7628"/>
    <general class="panda" name="actuator3" joint="joint3" gainprm="3500" biasprm="0 -3500 -350"/>
    <general class="panda" name="actuator4" joint="joint4" gainprm="3500" biasprm="0 -3500 -350" ctrlrange="-3.0718 -0.0698"/>
    <general class="panda" name="actuator5" joint="joint5" gainprm="2000" biasprm="0 -2000 -200" forcerange="-12 12"/>
    <general class="panda" name="actuator6" joint="joint6" gainprm="2000" biasprm="0 -2000 -200" forcerange="-12 12" ctrlrange="-0.0175 3.7525"/>
    <general class="panda" name="actuator7" joint="joint7" gainprm="2000" biasprm="0 -2000 -200" forcerange="-12 12"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0 0 -1.57079 0 1.57079 -0.7853" ctrl="0 0 0 -1.57079 0 1.57079 -0.7853"/>
  </keyframe>
</mujoco>
"""


def _load_panda_example() -> Any:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "examples" / "panda_assembly.py"
    spec = importlib.util.spec_from_file_location("panda_assembly_example", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_panda(tmp_path: Path) -> Path:
    path = tmp_path / "panda_nohand.xml"
    path.write_text(_SYNTHETIC_PANDA_XML, encoding="utf-8")
    return path


def test_panda_optional_dependency_only():
    pyproject = tomllib.loads((get_data_root() / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = pyproject["project"]["dependencies"]
    assert all(
        "robot-descriptions" not in dep and "robot_descriptions" not in dep for dep in core_deps
    )
    panda_extras = pyproject["project"]["optional-dependencies"]["panda"]
    assert any("robot-descriptions" in dep for dep in panda_extras)


def test_missing_robot_descriptions_message(monkeypatch, capsys):
    example = _load_panda_example()
    real_import_module = importlib.import_module

    def _raise_missing(name: str, package: str | None = None) -> Any:
        if name.startswith("robot_descriptions"):
            raise ModuleNotFoundError("No module named 'robot_descriptions'")
        return real_import_module(name, package)

    monkeypatch.setattr(example.importlib, "import_module", _raise_missing)
    with pytest.raises(RuntimeError, match=r"--extra panda"):
        example.resolve_panda_nohand_xml(None)

    rc = example.main(["--check"])
    assert rc == 2
    assert "--extra panda" in capsys.readouterr().err


def _assert_torque_and_gravcomp(
    model: mujoco.MjModel, *, zero_gravcomp_bodies: tuple[str, ...] = ()
) -> None:
    assert model.opt.timestep == pytest.approx(0.001, abs=1e-12)
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert np.all(model.dof_armature[:7] > 0.0)
    assert np.allclose(model.key("home").ctrl[:7], 0.0)
    for idx in range(7):
        limit = 87.0 if idx < 4 else 12.0
        assert model.actuator_dyntype[idx] == mujoco.mjtDyn.mjDYN_NONE
        assert model.actuator_gaintype[idx] == mujoco.mjtGain.mjGAIN_FIXED
        assert model.actuator_biastype[idx] == mujoco.mjtBias.mjBIAS_NONE
        assert model.actuator_gainprm[idx, 0] == pytest.approx(1.0)
        assert np.allclose(model.actuator_biasprm[idx], 0.0)
        assert model.actuator_ctrllimited[idx] == 1
        assert model.actuator_forcelimited[idx] == 1
        assert np.allclose(model.actuator_ctrlrange[idx], [-limit, limit])
        assert np.allclose(model.actuator_forcerange[idx], [-limit, limit])

    zero_set = set(zero_gravcomp_bodies)
    assert float(model.body_gravcomp[0]) == 0.0
    for bid in range(1, model.nbody):
        bname = model.body(bid).name
        expected = 0.0 if bname in zero_set else 1.0
        assert float(model.body_gravcomp[bid]) == pytest.approx(expected, abs=1e-12), bname

    # 力矩钳位实测：超限指令必须严格钳位至 ±87 / ±12 N·m
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[:] = 0.0
    data.ctrl[0] = 100.0
    data.ctrl[4] = 20.0
    mujoco.mj_step(model, data)
    assert float(data.actuator_force[0]) == pytest.approx(87.0, abs=1e-6)
    assert float(data.actuator_force[4]) == pytest.approx(12.0, abs=1e-6)

    # 重力补偿保姿实测：ctrl[:7] = 0 步进后臂身无重力塌落
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    home_qpos = data.qpos[:7].copy()
    data.ctrl[:] = 0.0
    for _ in range(500):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    assert float(np.max(np.abs(data.qpos[:7] - home_qpos))) < 1e-4


def _assert_home_desktop_pose(model: mujoco.MjModel, *, with_camera: bool) -> None:
    """校验 home 关键帧为桌面抓取工作位（q7 = +45°）且双指沿世界 +Y 开合、相机朝 +X。"""
    home = model.key("home")
    assert home.qpos[6] == pytest.approx(np.pi / 4, abs=1e-6)
    assert np.allclose(home.qpos[7:], 0.0)
    assert np.allclose(home.ctrl, 0.0)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, home.id)
    mujoco.mj_forward(model, data)
    axis = data.site("gripper/left_fingertip").xpos - data.site("gripper/right_fingertip").xpos
    np.testing.assert_allclose(axis / np.linalg.norm(axis), [0.0, 1.0, 0.0], atol=1e-3)
    if with_camera:
        cam = data.site("gripper/cam_d435i_color_optical_frame").xpos
        assert cam[0] - data.site("gripper/tcp").xpos[0] > 0.0


def test_position_servo_mode_removed():
    example = _load_panda_example()
    assert "actuator_mode" not in inspect.signature(example.build_panda_gripper_spec).parameters
    assert "actuator_mode" not in inspect.signature(example.run_self_test).parameters
    assert "actuator_mode" not in inspect.signature(example._step_gripper_closure).parameters
    with pytest.raises(SystemExit):
        example._build_parser().parse_args(["--actuator-mode", "position"])


def test_convert_arm_actuators_fallback_and_count_validation():
    example = _load_panda_example()
    # 缺少显式 forcerange 时应回落至 PANDA_ARM_TORQUE_LIMITS_NM；非 7 轴应报错
    xml_no_limits = _SYNTHETIC_PANDA_XML.replace(' forcerange="-87 87"', "").replace(
        ' forcerange="-12 12"', ""
    )
    spec = mujoco.MjSpec.from_string(xml_no_limits)
    example._convert_arm_actuators_to_torque(spec)
    for idx, act in enumerate(spec.actuators):
        limit = 87.0 if idx < 4 else 12.0
        assert np.allclose(act.forcerange, [-limit, limit])
        assert np.allclose(act.ctrlrange, [-limit, limit])
        assert act.forcelimited == mujoco.mjtLimited.mjLIMITED_TRUE
        assert act.ctrllimited == mujoco.mjtLimited.mjLIMITED_TRUE

    bad_spec = mujoco.MjSpec.from_string(_SYNTHETIC_PANDA_XML)
    bad_spec.delete(bad_spec.actuators[-1])
    with pytest.raises(ValueError, match="7"):
        example._convert_arm_actuators_to_torque(bad_spec)


def test_synthetic_panda_torque_default_and_grasp(tmp_path):
    example = _load_panda_example()
    panda_xml = _write_synthetic_panda(tmp_path)

    spec = example.build_panda_gripper_spec(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        panda_xml=panda_xml,
    )
    model = spec.compile()
    _assert_torque_and_gravcomp(model)
    _assert_home_desktop_pose(model, with_camera=True)

    data = mujoco.MjData(model)
    home_id = model.key("home").id
    assert model.key_qpos.shape[1] == model.nq
    assert model.key_ctrl.shape[1] == model.nu

    mujoco.mj_resetDataKeyframe(model, data, home_id)
    mujoco.mj_forward(model, data)

    link7_pos = data.body("link7").xpos
    link7_rot = data.body("link7").xmat.reshape(3, 3)
    base_pos = data.body("gripper/base").xpos
    base_rot = data.body("gripper/base").xmat.reshape(3, 3)

    rel_pos = link7_rot.T @ (base_pos - link7_pos)
    rel_rot = link7_rot.T @ base_rot
    yaw = np.deg2rad(45.0)
    expected_rot = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(rel_pos, [0.0, 0.0, 0.107], atol=1e-6)
    assert np.allclose(rel_rot, expected_rot, atol=1e-6)

    # 导出到独立目录后必须可直接由 MjModel.from_xml_path 重载并保持纯力矩与重力补偿
    export_xml = tmp_path / "exported" / "panda_pts_torque.xml"
    assert example.main(["--panda-xml", str(panda_xml), "--export-xml", str(export_xml)]) == 0
    reloaded = mujoco.MjModel.from_xml_path(str(export_xml))
    _assert_torque_and_gravcomp(reloaded)
    _assert_home_desktop_pose(reloaded, with_camera=True)

    summary = example.run_self_test(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        panda_xml=panda_xml,
        grasp_test=True,
    )
    assert summary["arm_hold_error_rad"] < 1e-4
    assert summary["clamped_torques_nm"] == pytest.approx([87.0, 12.0], abs=1e-6)
    assert summary["tactile_fz_n"]["left"] > 0.5
    assert summary["tactile_fz_n"]["right"] > 0.5


def test_synthetic_panda_heterogeneous_sensors_and_yaw(tmp_path):
    example = _load_panda_example()
    panda_xml = _write_synthetic_panda(tmp_path)

    spec = example.build_panda_gripper_spec(
        left_sensor="paxini_m2824",
        right_sensor="soft_dome",
        with_camera=False,
        flange_yaw_deg=-45.0,
        panda_xml=panda_xml,
    )
    model = spec.compile()
    _assert_torque_and_gravcomp(model)
    assert model.key("home").qpos[6] == pytest.approx(np.pi / 4, abs=1e-6)

    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    link7_rot = data.body("link7").xmat.reshape(3, 3)
    base_rot = data.body("gripper/base").xmat.reshape(3, 3)
    yaw = np.deg2rad(-45.0)
    expected_rot = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0.0],
            [np.sin(yaw), np.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(link7_rot.T @ base_rot, expected_rot, atol=1e-6)

    summary = example.run_self_test(
        left_sensor="paxini_m2824",
        right_sensor="soft_dome",
        with_camera=False,
        flange_yaw_deg=-45.0,
        panda_xml=panda_xml,
        grasp_test=True,
    )
    assert summary["tactile_fz_n"]["left"] > 0.5
    assert summary["tactile_fz_n"]["right"] > 0.5
    assert len(summary["wrenches"]["right"]) == 6
    assert np.all(np.isfinite(summary["wrenches"]["right"]))


def test_synthetic_panda_render_mounting_diagram(tmp_path):
    example = _load_panda_example()
    panda_xml = _write_synthetic_panda(tmp_path)
    out_stem = tmp_path / "panda_diagram"

    saved = example.render_mounting_diagram(
        out_stem,
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        panda_xml=panda_xml,
        dpi=150,
        light_samples=1,
    )
    assert [p.suffix for p in saved] == [".png", ".pdf"]
    for path in saved:
        assert path.is_file() and path.stat().st_size > 0
    assert (get_data_root() / "docs" / "images" / "panda_mounting_yaw45.png").is_file()


def test_real_robot_descriptions_panda(tmp_path):
    pytest.importorskip("robot_descriptions")
    example = _load_panda_example()
    summary = example.run_self_test(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        grasp_test=True,
    )
    assert summary["nq"] == 13
    assert summary["nu"] == 8
    assert summary["arm_hold_error_rad"] < 1e-4
    assert summary["clamped_torques_nm"] == pytest.approx([87.0, 12.0], abs=1e-6)
    assert summary["tactile_fz_n"]["left"] > 0.5
    assert summary["tactile_fz_n"]["right"] > 0.5

    export_xml = tmp_path / "real_panda_torque_export.xml"
    assert example.main(["--export-xml", str(export_xml)]) == 0
    reloaded = mujoco.MjModel.from_xml_path(str(export_xml))
    _assert_torque_and_gravcomp(reloaded)
    _assert_home_desktop_pose(reloaded, with_camera=True)
