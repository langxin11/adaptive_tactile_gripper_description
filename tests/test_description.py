"""验证模块化夹爪描述仓库的 MuJoCo 编译、质量标定、闭环运动学、触觉符号与相机模型。"""

from __future__ import annotations

import math
from typing import get_type_hints

import mujoco
import numpy as np
import pytest

from adaptive_tactile_gripper_description import (
    build_gripper_spec,
    get_data_root,
    get_joint_positions,
    get_mjcf_path,
    get_sensor_spec,
    get_specs,
    get_stroke_limits,
    list_accessories,
    list_sensors,
)
from adaptive_tactile_gripper_description.kinematics import drive_angle_for_closure


def _crank_slider_aperture(q: float, specs: dict) -> float:
    k = specs["kinematics"]
    r = k["crank_radius_m"]
    link_length = k["link_length_m"]
    off = k["offset_m"]
    alpha = q + k["theta0_rad"]
    radicand = link_length**2 - (r * math.sin(alpha) - off) ** 2
    return 2.0 * (r * math.cos(alpha) + math.sqrt(radicand))


def test_build_gripper_spec_return_annotation():
    assert get_type_hints(build_gripper_spec)["return"] is mujoco.MjSpec


def test_build_gripper_spec_drive_dynamics_overrides():
    """验证 build_gripper_spec 默认采用 M1 驱动机械参数，支持按需覆盖并拒绝非法输入。"""
    act = get_specs()["actuator"]
    default_model = build_gripper_spec(
        left_sensor=None, right_sensor=None, with_camera=False, fixed_base=True
    ).compile()
    drive_dof = int(default_model.jnt_dofadr[default_model.joint("gripper_drive").id])
    assert float(default_model.dof_armature[drive_dof]) == pytest.approx(
        act["armature_kg_m2"], abs=1e-12
    )
    assert float(default_model.dof_damping[drive_dof]) == pytest.approx(
        act["damping_nms_rad"], abs=1e-12
    )
    assert float(default_model.dof_frictionloss[drive_dof]) == pytest.approx(
        act["frictionloss_nm"], abs=1e-12
    )
    assert float(default_model.qpos0[default_model.jnt_qposadr[0]]) == pytest.approx(0.0, abs=1e-12)
    assert float(default_model.actuator("gripper_drive").gear[0]) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(default_model.actuator("gripper_drive").ctrlrange, [-4.0, 4.0])
    np.testing.assert_allclose(default_model.actuator("gripper_drive").forcerange, [-4.0, 4.0])

    custom_model = build_gripper_spec(
        left_sensor=None,
        right_sensor=None,
        with_camera=False,
        fixed_base=True,
        drive_armature_kg_m2=0.0055,
        drive_damping_nms_rad=0.031,
        drive_frictionloss_nm=0.0,
    ).compile()
    c_drive_dof = int(custom_model.jnt_dofadr[custom_model.joint("gripper_drive").id])
    assert float(custom_model.dof_armature[c_drive_dof]) == pytest.approx(0.0055, abs=1e-12)
    assert float(custom_model.dof_damping[c_drive_dof]) == pytest.approx(0.031, abs=1e-12)
    assert float(custom_model.dof_frictionloss[c_drive_dof]) == pytest.approx(0.0, abs=1e-12)
    # 覆盖驱动参数不应污染滑块、销轴或回差关节，也不改变电机保护限幅。
    for slide_name in ("left_finger_slide", "right_finger_slide"):
        s_dof = int(custom_model.jnt_dofadr[custom_model.joint(slide_name).id])
        assert float(custom_model.dof_frictionloss[s_dof]) == pytest.approx(0.1, abs=1e-12)
        assert float(custom_model.dof_damping[s_dof]) == pytest.approx(0.01, abs=1e-12)
    for pin_name in ("left_link_crank_pin", "right_link_crank_pin"):
        p_dof = int(custom_model.jnt_dofadr[custom_model.joint(pin_name).id])
        assert float(custom_model.dof_damping[p_dof]) == pytest.approx(0.01, abs=1e-12)
    np.testing.assert_allclose(custom_model.joint("gripper_backlash").range, [-0.0025, 0.0025])
    np.testing.assert_allclose(custom_model.actuator("gripper_drive").ctrlrange, [-4.0, 4.0])

    for param in (
        "drive_armature_kg_m2",
        "drive_damping_nms_rad",
        "drive_frictionloss_nm",
        "slide_frictionloss_n",
    ):
        for bad_value in (-0.01, float("nan"), float("inf"), True, "bad"):
            with pytest.raises(ValueError, match=param):
                build_gripper_spec(**{param: bad_value})  # type: ignore[arg-type]

    for bad_backlash in (float("nan"), float("inf"), True, "bad"):
        with pytest.raises(ValueError, match="backlash_rad"):
            build_gripper_spec(backlash_rad=bad_backlash)  # type: ignore[arg-type]


def test_package_discovery_and_specs():
    """验证资产列表、单一真值规格、电机/相机参数和传感器规格均可正常读取。"""
    assert "pts_2_0" in list_sensors()
    assert "flat_pad" in list_sensors()
    assert "paxini_m2824" in list_sensors()
    assert "soft_dome" in list_sensors()
    assert "realsense_d435i" in list_accessories()

    specs = get_specs()
    assert math.isclose(specs["kinematics"]["crank_radius_m"], 0.025, abs_tol=1e-9)
    assert specs["geometry"]["tool_center_in_flange_m"] == [0.0, 0.0, 0.14555]
    assert specs["actuator"]["model"] == "DM-J4310P-2EC"
    actuator = specs["actuator"]
    assert math.isclose(actuator["armature_kg_m2"], 0.00416527459937307, abs_tol=1e-12)
    assert math.isclose(actuator["damping_nms_rad"], 0.021118973341581693, abs_tol=1e-12)
    assert math.isclose(actuator["frictionloss_nm"], 0.07799569947820048, abs_tol=1e-12)
    assert math.isclose(actuator["backlash_rad"], 0.005, abs_tol=1e-12)
    assert math.isclose(actuator["torque_ratio"], 0.929484666800832, abs_tol=1e-12)
    assert math.isclose(actuator["command_delay_s"], 0.0017652319295170975, abs_tol=1e-12)
    assert "q_offset" not in actuator
    ident = actuator["identification"]
    assert ident["method"] == "motorfit"
    assert ident["model_family"] == "m1"
    assert ident["actuator_id"] == "dm_4310p"
    assert ident["sample_rate_hz"] == 500
    assert (
        ident["model_sha256"] == "33779d35a02805bc60c6302a93badbf9f8841aa1461f77ef4d4ecd30135ce5a7"
    )
    assert ident["mjcf_applied_parameters"] == [
        "armature_kg_m2",
        "damping_nms_rad",
        "frictionloss_nm",
    ]
    assert ident["controller_side_parameters"] == ["torque_ratio", "command_delay_s"]
    assert ident["excluded_bench_parameters"] == ["q_offset"]
    assert math.isclose(specs["camera"]["bare_camera_mass_kg"], 0.072, abs_tol=1e-6)
    assert math.isclose(
        specs["materials_and_mass_budget"]["breakdown_kg"]["total_without_camera"],
        0.686,
        abs_tol=1e-4,
    )

    pts = get_sensor_spec("pts_2_0")
    assert pts["tactile"]["rows"] == 3 and pts["tactile"]["cols"] == 3
    assert math.isclose(pts["mass_kg"], 0.015, abs_tol=1e-6)
    assert len(pts["taxels_in_sensor_mount"]) == 9

    paxini = get_sensor_spec("paxini_m2824")
    assert paxini["tactile"]["mode"] == "pad_sites"
    assert paxini["tactile"]["count"] == 135
    assert len(paxini["taxels_in_sensor_mount"]) == 135
    assert math.isclose(paxini["thickness_to_tip_m"], 0.0037, abs_tol=1e-9)

    dome = get_sensor_spec("soft_dome")
    assert dome["tactile"]["mode"] == "pad_wrench"
    assert math.isclose(dome["thickness_to_tip_m"], 0.0037, abs_tol=1e-9)
    assert math.isclose(dome["dome_geometry"]["curvature_radius_m"], 0.012, abs_tol=1e-9)
    assert math.isclose(dome["dome_geometry"]["cap_height_m"], 0.0075, abs_tol=1e-9)
    assert math.isclose(dome["dome_geometry"]["base_thickness_m"], 0.002, abs_tol=1e-9)
    assert dome["contact"]["condim"] == 4


def test_mass_budget_matches_686g_and_no_double_counting():
    """验证无相机整机严格匹配 686 g、带相机为 777 g 附近，且拆卸传感器无重复计重。"""
    m_no_cam = mujoco.MjModel.from_xml_path(str(get_mjcf_path("gripper_no_camera")))
    mass_no_cam = float(np.sum(m_no_cam.body_mass[1:]))
    assert math.isclose(mass_no_cam, 0.686, abs_tol=2e-4), f"got {mass_no_cam}"

    m_with_cam = mujoco.MjModel.from_xml_path(str(get_mjcf_path("gripper")))
    mass_with_cam = float(np.sum(m_with_cam.body_mass[1:]))
    expected_cam = get_specs()["camera"]["total_module_mass_kg"]
    assert math.isclose(mass_with_cam, 0.686 + expected_cam, abs_tol=2e-4)
    assert m_with_cam.camera("cam_d435i_color").id >= 0
    assert m_with_cam.camera("cam_d435i_depth").id >= 0

    m_chassis = build_gripper_spec(
        left_sensor=None, right_sensor=None, with_camera=False, fixed_base=True
    ).compile()
    mass_chassis = float(np.sum(m_chassis.body_mass[1:]))
    # 拆掉两只 15 g PTS 2.0 后精确减少 30 g（656 g），证明无重复计重
    assert math.isclose(mass_no_cam - mass_chassis, 0.030, abs_tol=1e-4)


@pytest.mark.parametrize("prebuilt", [True, False], ids=["mjcf", "assembled"])
def test_pts_first_contact_and_spacer_stops(prebuilt):
    """检查双 PTS 夹爪的中心触点接触界限和独立的曲柄隔套限位。"""
    if prebuilt:
        model = mujoco.MjModel.from_xml_path(str(get_mjcf_path("gripper")))
    else:
        model = build_gripper_spec(fixed_base=True).compile()

    pairs = {
        frozenset((model.geom(a).name, model.geom(b).name))
        for a, b in zip(model.pair_geom1, model.pair_geom2, strict=True)
    }
    assert pairs == {
        frozenset(("left_crank_spacer", "right_mgn9_block_back_collision")),
        frozenset(("right_crank_spacer", "left_mgn9_block_back_collision")),
    }
    np.testing.assert_allclose(model.pair_margin, 0.0017)

    data = mujoco.MjData(model)
    # 在名义相切点两侧各取 0.01 mm，避免依赖恰好零间隙时的浮点判定。
    for offset in (-1e-5, 1e-5):
        drive = drive_angle_for_closure(0.03315 + offset)
        for name, pos in get_joint_positions(drive).items():
            data.joint(name).qpos[0] = pos
        mujoco.mj_forward(model, data)
        if offset < 0:
            assert data.ncon == 0
        else:
            assert data.ncon == 1
            contact = data.contact[0]
            assert {model.geom(i).name for i in contact.geom} == {
                "left_taxel_geom_11",
                "right_taxel_geom_11",
            }
            assert contact.dist == pytest.approx(-2 * offset, abs=1e-8)


def test_prebuilt_and_modular_mjcf_compile():
    """验证预生成 MJCF 及动态模组组合能编译并保留预期触点。"""
    for variant in ("gripper_chassis", "gripper", "gripper_no_camera"):
        model = mujoco.MjModel.from_xml_path(str(get_mjcf_path(variant)))
        assert model.nu == 1

    combos = [
        ("pts_2_0", "pts_2_0", True),
        ("pts_2_0", "flat_pad", False),
        ("flat_pad", "flat_pad", True),
        ("paxini_m2824", "paxini_m2824", True),
        ("pts_2_0", "paxini_m2824", False),
        ("soft_dome", "soft_dome", True),
        ("pts_2_0", "soft_dome", False),
        (None, None, False),
    ]
    for left, right, cam in combos:
        spec = build_gripper_spec(
            left_sensor=left, right_sensor=right, with_camera=cam, fixed_base=True
        )
        m = spec.compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        assert m.actuator("gripper_drive").id >= 0
        if left == "pts_2_0":
            for r in range(3):
                for c in range(3):
                    gid = m.geom(f"left_taxel_geom_{r}{c}").id
                    assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE
                    assert math.isclose(float(m.geom_size[gid, 0]), 0.0028, abs_tol=1e-6)
                    assert m.site(f"left_taxel_{r}{c}").id >= 0
        if right == "flat_pad":
            assert m.geom("right_pad_collision").id >= 0
            assert m.site("right_pad_center").id >= 0
        for side, sensor_name in (("left", left), ("right", right)):
            if sensor_name == "paxini_m2824":
                gid = m.geom(f"{side}_pad_collision").id
                assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX
                body_id = m.body(f"{side}_sensor_body").id
                body_geoms = np.flatnonzero(m.geom_bodyid == body_id)
                assert all(m.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE for g in body_geoms)
                assert m.site(f"{side}_pad_center").id >= 0
                assert m.site(f"{side}_taxel_001").id >= 0
                assert m.site(f"{side}_taxel_135").id >= 0
            elif sensor_name == "soft_dome":
                gid = m.geom(f"{side}_pad_collision").id
                assert m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE
                assert math.isclose(float(m.geom_size[gid, 0]), 0.012, abs_tol=1e-9)
                assert int(m.geom_condim[gid]) == 4
                assert m.site(f"{side}_pad_center").id >= 0
                assert m.site(f"{side}_ft_sensor").id >= 0


def test_taxel_poses_match_onshape_export():
    """逐点对照原始导出的球心位置与受力坐标系。"""
    raw_xml = get_data_root() / "tools" / "onshape_export" / "raw_gripper.xml"
    if not raw_xml.is_file():
        pytest.skip(f"缺少可选 Onshape 原始导出：{raw_xml}")
    raw = mujoco.MjModel.from_xml_path(str(raw_xml))
    modular = build_gripper_spec(fixed_base=True).compile()
    raw_data, modular_data = mujoco.MjData(raw), mujoco.MjData(modular)
    mujoco.mj_forward(raw, raw_data)
    mujoco.mj_forward(modular, modular_data)
    for side in ("left", "right"):
        for row in range(3):
            for col in range(3):
                name = f"{side}_taxel_{row}{col}"
                np.testing.assert_allclose(
                    raw_data.site(name).xpos, modular_data.site(name).xpos, atol=1e-7
                )
                np.testing.assert_allclose(
                    raw_data.site(name).xmat, modular_data.site(name).xmat, atol=1e-7
                )


def test_closed_loop_crank_slider_kinematics_sweep():
    """验证闭环曲柄滑块左右对称性与理论行程一致（误差 < 0.5 mm）。"""
    specs = get_specs()
    spec = build_gripper_spec(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=False,
        fixed_base=True,
        backlash_rad=0.0,
        slide_frictionloss_n=0.0,
        drive_frictionloss_nm=0.0,
    )
    m = spec.compile()
    m.actuator_gainprm[0, 0] = 200.0
    m.actuator_biasprm[0, 1] = -200.0
    m.actuator_biastype[0] = mujoco.mjtBias.mjBIAS_AFFINE
    d = mujoco.MjData(m)

    q_left_adr = m.jnt_qposadr[m.joint("left_finger_slide").id]
    q_right_adr = m.jnt_qposadr[m.joint("right_finger_slide").id]
    q_drive_adr = m.jnt_qposadr[m.joint("gripper_drive").id]
    a0 = _crank_slider_aperture(0.0, specs)

    for target_q in (0.0, 0.4, 0.8, 1.2, 1.5):
        d.ctrl[0] = target_q
        for _ in range(800):
            mujoco.mj_step(m, d)
        ql = float(d.qpos[q_left_adr])
        qr = float(d.qpos[q_right_adr])
        qd = float(d.qpos[q_drive_adr])
        assert abs(ql - qr) < 3e-4
        expected = a0 - _crank_slider_aperture(qd, specs)
        assert abs((ql + qr) - expected) < 5e-4


def test_pts_2_0_tactile_normal_force_positive_on_compression():
    """验证指间夹紧方块时，左右所有接触触点在局部 site 坐标系下均输出正法向力 Fz > 0。"""
    spec = build_gripper_spec(
        left_sensor="pts_2_0",
        right_sensor="pts_2_0",
        with_camera=False,
        fixed_base=True,
        backlash_rad=0.0,
    )
    cube = spec.worldbody.add_body(name="test_box", pos=[0.0, 0.0, 0.14555])
    cube.add_geom(
        name="test_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.015, 0.015],
        rgba=[0.2, 0.7, 0.3, 1.0],
    )
    m = spec.compile()
    d = mujoco.MjData(m)
    d.ctrl[0] = 1.0
    for _ in range(800):
        mujoco.mj_step(m, d)

    taxel_sites = {}
    for side in ("left", "right"):
        for r in range(3):
            for c in range(3):
                gid = m.geom(f"{side}_taxel_geom_{r}{c}").id
                sid = m.site(f"{side}_taxel_{r}{c}").id
                taxel_sites[gid] = (side, sid)

    contact_forces = {"left": [], "right": []}
    cfrc = np.empty(6, dtype=float)
    for cid in range(d.ncon):
        con = d.contact[cid]
        for gid in (con.geom1, con.geom2):
            if gid not in taxel_sites:
                continue
            side, sid = taxel_sites[gid]
            mujoco.mj_contactForce(m, d, cid, cfrc)
            f_on_geom2_w = np.asarray(con.frame).reshape(3, 3).T @ cfrc[:3]
            f_on_pillar_w = f_on_geom2_w if gid == con.geom2 else -f_on_geom2_w
            f_local = np.asarray(d.site_xmat[sid]).reshape(3, 3).T @ f_on_pillar_w
            contact_forces[side].append(float(f_local[2]))

    assert len(contact_forces["left"]) >= 3
    assert len(contact_forces["right"]) >= 3
    assert all(fz > 0.05 for fz in contact_forces["left"])
    assert all(fz > 0.05 for fz in contact_forces["right"])


def test_paxini_m2824_pad_normal_force_positive_on_compression():
    """验证 paxini_m2824 盒式平垫夹紧方块时，接触发生于 pad_collision 且局部 Fz > 0。"""
    spec = build_gripper_spec(
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        with_camera=False,
        fixed_base=True,
        backlash_rad=0.0,
    )
    cube = spec.worldbody.add_body(name="test_box", pos=[0.0, 0.0, 0.14555])
    cube.add_geom(
        name="test_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.015, 0.015],
        rgba=[0.2, 0.7, 0.3, 1.0],
    )
    m = spec.compile()
    d = mujoco.MjData(m)
    d.ctrl[0] = 1.0
    for _ in range(800):
        mujoco.mj_step(m, d)

    pad_sites = {
        m.geom(f"{side}_pad_collision").id: (side, m.site(f"{side}_pad_center").id)
        for side in ("left", "right")
    }
    contact_forces = {"left": [], "right": []}
    cfrc = np.empty(6, dtype=float)
    for cid in range(d.ncon):
        con = d.contact[cid]
        for gid in (con.geom1, con.geom2):
            if gid not in pad_sites:
                continue
            side, sid = pad_sites[gid]
            mujoco.mj_contactForce(m, d, cid, cfrc)
            f_on_geom2_w = np.asarray(con.frame).reshape(3, 3).T @ cfrc[:3]
            f_on_pad_w = f_on_geom2_w if gid == con.geom2 else -f_on_geom2_w
            f_local = np.asarray(d.site_xmat[sid]).reshape(3, 3).T @ f_on_pad_w
            contact_forces[side].append(float(f_local[2]))

    assert contact_forces["left"] and contact_forces["right"]
    assert sum(contact_forces["left"]) > 0.1
    assert sum(contact_forces["right"]) > 0.1


@pytest.mark.parametrize(
    ("left_sensor", "right_sensor"),
    [
        ("pts_2_0", "pts_2_0"),
        ("pts_2_0", "flat_pad"),
        ("flat_pad", "flat_pad"),
        ("pts_2_0", "paxini_m2824"),
        ("paxini_m2824", "paxini_m2824"),
    ],
)
def test_empty_grasp_does_not_jam_and_reopens(left_sensor, right_sensor):
    """验证空夹大扭矩闭合后对置指尖不反转穿模卡死，反向力矩可顺利重新张开。"""
    model = build_gripper_spec(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=False,
        fixed_base=True,
    ).compile()
    for close_torque in (0.3, 4.0):
        data = mujoco.MjData(model)
        data.ctrl[0] = close_torque
        for _ in range(1000):
            mujoco.mj_step(model, data)
        assert data.ncon >= 1
        data.ctrl[0] = -4.0
        for _ in range(1000):
            mujoco.mj_step(model, data)
        q_eff = float(data.joint("gripper_drive").qpos[0] + data.joint("gripper_backlash").qpos[0])
        assert q_eff < 0.02


def _mesh_local_vertices(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    mesh_id = int(model.geom_dataid[geom_id])
    adr = int(model.mesh_vertadr[mesh_id])
    num = int(model.mesh_vertnum[mesh_id])
    return np.asarray(model.mesh_vert[adr : adr + num], dtype=np.float64)


def test_unloaded_chassis_overshoot_stays_clear_of_opposing_slider():
    """验证空载底盘在 1 N·m 与满量程 4 N·m 急闭步进仿真中，曲柄轴套与对侧滑块保持正间隙。"""
    model = build_gripper_spec(
        left_sensor=None,
        right_sensor=None,
        with_camera=False,
        fixed_base=True,
    ).compile()
    opposing_pairs = []
    for rod_name, opp_finger_name in (
        ("rod_bearing_shim_subassembly", "right_finger"),
        ("rod_bearing_shim_subassembly_2", "left_finger"),
    ):
        rod_bid = model.body(rod_name).id
        opp_bid = model.body(opp_finger_name).id
        spacers = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == rod_bid
            and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            and model.mesh(model.geom_dataid[gid]).name == "link_spacer"
        ]
        blocks = [
            gid
            for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == opp_bid
            and model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            and model.mesh(model.geom_dataid[gid]).name == "mgn9_block"
        ]
        assert len(spacers) == 2 and len(blocks) == 1
        block_verts = _mesh_local_vertices(model, blocks[0])
        for s_gid in spacers:
            opposing_pairs.append(
                (s_gid, blocks[0], _mesh_local_vertices(model, s_gid), block_verts)
            )

    # 使用变换后网格顶点的分离轴（SAT）下界，兼容 MuJoCo 3.10 与 4.0（规避 3.10 mj_geomDistance 假零）。
    sat_axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    for deg in range(5, 180, 5):
        rad = math.radians(deg)
        sat_axes.append(np.array([math.cos(rad), math.sin(rad), 0.0]))
    axes_mat = np.stack(sat_axes, axis=1)

    # 校验默认 2 ms 步长全扭矩档位以及 4/5 ms 宿主步长典型扭矩下均保持正间隙。
    cases = [
        *((0.002, tq) for tq in (0.5, 1.0, 1.25, 2.0, 2.75, 3.5, 4.0)),
        (0.004, 1.25),
        (0.005, 0.75),
    ]
    for dt, torque in cases:
        model.opt.timestep = dt
        data = mujoco.MjData(model)
        data.ctrl[0] = torque
        min_clearance = float("inf")
        for _ in range(round(0.4 / dt)):
            mujoco.mj_step(model, data)
            for s_gid, b_gid, vs_loc, vb_loc in opposing_pairs:
                vs = vs_loc @ data.geom_xmat[s_gid].reshape(3, 3).T + data.geom_xpos[s_gid]
                vb = vb_loc @ data.geom_xmat[b_gid].reshape(3, 3).T + data.geom_xpos[b_gid]
                ps = vs @ axes_mat
                pb = vb @ axes_mat
                gaps = np.maximum(ps.min(axis=0) - pb.max(axis=0), pb.min(axis=0) - ps.max(axis=0))
                min_clearance = min(min_clearance, float(gaps.max()))
        assert min_clearance > 0.0, (dt, torque, min_clearance)


def test_custom_offset_pads_do_not_get_premature_closure_stop(tmp_path, monkeypatch):
    """验证声明了 thickness_to_tip_m 但未正对重叠的自定义偏置垫块不会被误加对置止档肌腱。"""
    import yaml

    from adaptive_tactile_gripper_description import assembly

    root = get_data_root()
    for rel in (
        "meshes",
        "mjcf/gripper_chassis.xml",
        "config/specs.yaml",
        "config/appearance.yaml",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(root / rel)

    sensors_mjcf = tmp_path / "mjcf/sensors"
    sensors_cfg = tmp_path / "config/sensors"
    sensors_mjcf.mkdir(parents=True, exist_ok=True)
    sensors_cfg.mkdir(parents=True, exist_ok=True)
    for name, y_offset, opt_in in (
        ("offset_a", 0.020, False),
        ("offset_b", 0.020, False),
        ("centered_optin", 0.0, True),
    ):
        (sensors_mjcf / f"{name}.xml").write_text(
            f"""<mujoco><worldbody><body name="sensor_body">
            <inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>
            <geom name="pad_collision" type="box" pos="0 {y_offset} 0.0007" size="0.010 0.008 0.003" group="3"/>
            </body></worldbody></mujoco>""",
            encoding="utf-8",
        )
        cfg: dict[str, object] = {"name": name, "thickness_to_tip_m": 0.0037, "tactile": None}
        if opt_in:
            cfg["opposing_tip_stop"] = True
        (sensors_cfg / f"{name}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setattr(assembly, "get_data_root", lambda: tmp_path)

    # 未声明 opposing_tip_stop 的偏置自定义垫块不挂载止档肌腱，可无接触闭合到完整 37.55 mm 行程。
    spec_offset = build_gripper_spec(
        left_sensor="offset_a", right_sensor="offset_b", with_camera=False, fixed_base=True
    )
    assert all(t.name != "opposing_tip_stop" for t in spec_offset.tendons)
    m_off = spec_offset.compile()
    d_off = mujoco.MjData(m_off)
    d_off.ctrl[0] = 1.0
    for _ in range(500):
        mujoco.mj_step(m_off, d_off)
    assert d_off.ncon == 0
    assert float(d_off.joint("left_finger_slide").qpos[0]) > 0.0374

    # 显式声明 opposing_tip_stop: true 的自定义正对模组则挂载止档肌腱。
    spec_optin = build_gripper_spec(
        left_sensor="centered_optin",
        right_sensor="centered_optin",
        with_camera=False,
        fixed_base=True,
    )
    assert any(t.name == "opposing_tip_stop" for t in spec_optin.tendons)


@pytest.mark.parametrize("timestep", [0.004, 0.005])
@pytest.mark.parametrize(
    ("left_sensor", "right_sensor"),
    [
        (None, None),
        ("pts_2_0", "pts_2_0"),
        ("paxini_m2824", "paxini_m2824"),
        ("pts_2_0", "paxini_m2824"),
        ("flat_pad", "flat_pad"),
    ],
)
def test_attached_gripper_reopens_cleanly_at_non_default_timestep(
    timestep, left_sensor, right_sensor
):
    """验证挂载到宿主场景且使用 4/5 ms 步长时，空载与带指尖模组在 1/4 N·m 急闭后均不卡死并顺利张开。"""
    scene = mujoco.MjSpec()
    scene.option.timestep = timestep
    carrier = scene.worldbody.add_body(name="carrier", pos=[0.0, 0.0, 0.5])
    scene.attach(
        build_gripper_spec(
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            with_camera=False,
            fixed_base=True,
        ),
        prefix="gripper/",
        frame=carrier.add_frame(),
    )
    model = scene.compile()
    limits = get_stroke_limits(left_sensor, right_sensor)
    contact_slide = limits["first_contact_single_finger_closure_m"]
    steps_per_phase = round(1.0 / timestep)
    for close_torque in (1.0, 4.0):
        data = mujoco.MjData(model)
        prev_time = -1.0
        data.ctrl[0] = close_torque
        for _ in range(steps_per_phase):
            mujoco.mj_step(model, data)
            assert data.time > prev_time
            assert np.all(np.isfinite(data.qacc))
            prev_time = float(data.time)
        if contact_slide is not None:
            assert data.ncon >= 1
            total_slide = float(
                data.joint("gripper/left_finger_slide").qpos[0]
                + data.joint("gripper/right_finger_slide").qpos[0]
            )
            assert total_slide <= 2.0 * contact_slide + 0.0045
        data.ctrl[0] = -4.0
        for _ in range(steps_per_phase):
            mujoco.mj_step(model, data)
            assert data.time > prev_time
            assert np.all(np.isfinite(data.qacc))
            prev_time = float(data.time)
        assert math.isclose(float(data.time), 2.0, abs_tol=1e-6)
        q_eff = float(
            data.joint("gripper/gripper_drive").qpos[0]
            + data.joint("gripper/gripper_backlash").qpos[0]
        )
        assert q_eff < 0.02
