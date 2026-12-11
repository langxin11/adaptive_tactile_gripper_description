"""验证 Panda + 夹爪装配示例脚本、可选依赖隔离与触觉抓握自测。"""

from __future__ import annotations

import importlib
import importlib.util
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


def test_synthetic_panda_position_and_grasp(tmp_path):
    example = _load_panda_example()
    panda_xml = _write_synthetic_panda(tmp_path)

    spec = example.build_panda_gripper_spec(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        actuator_mode="position",
        panda_xml=panda_xml,
    )
    model = spec.compile()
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

    summary = example.run_self_test(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        actuator_mode="position",
        panda_xml=panda_xml,
        grasp_test=True,
    )
    assert summary["tactile_fz_n"]["left"] > 0.5
    assert summary["tactile_fz_n"]["right"] > 0.5


def test_synthetic_panda_torque_and_heterogeneous_sensors(tmp_path):
    example = _load_panda_example()
    panda_xml = _write_synthetic_panda(tmp_path)

    spec = example.build_panda_gripper_spec(
        left_sensor="paxini_m2824",
        right_sensor="soft_dome",
        with_camera=False,
        flange_yaw_deg=-45.0,
        actuator_mode="torque",
        panda_xml=panda_xml,
    )
    model = spec.compile()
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
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert np.allclose(model.key("home").ctrl[:7], 0.0)
    for idx in range(7):
        assert model.actuator_biastype[idx] == mujoco.mjtBias.mjBIAS_NONE
        assert model.actuator_gainprm[idx, 0] == pytest.approx(1.0)
        limit = 87.0 if idx < 4 else 12.0
        assert np.allclose(model.actuator_ctrlrange[idx], [-limit, limit])

    summary = example.run_self_test(
        left_sensor="paxini_m2824",
        right_sensor="soft_dome",
        with_camera=False,
        flange_yaw_deg=-45.0,
        actuator_mode="torque",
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


def test_real_robot_descriptions_panda():
    pytest.importorskip("robot_descriptions")
    example = _load_panda_example()
    summary = example.run_self_test(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=True,
        actuator_mode="position",
        grasp_test=True,
    )
    assert summary["nq"] == 13
    assert summary["nu"] == 8
    assert summary["tactile_fz_n"]["left"] > 0.5
    assert summary["tactile_fz_n"]["right"] > 0.5
