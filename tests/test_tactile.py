"""验证统一触觉接触对注册与 contact_geom / pad_sites 三轴力读取辅助函数。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, get_type_hints

import mujoco
import numpy as np
import pytest

from adaptive_tactile_gripper_description import (
    TactileForceReader,
    TactileWrenchReader,
    add_tactile_contact_pairs,
    build_gripper_spec,
    tactile,
)


def _attach_gripper_and_box(
    *,
    left_sensor: str | None,
    right_sensor: str | None,
    box_size: tuple[float, float, float] = (0.016, 0.010, 0.010),
    box_pos: tuple[float, float, float] = (0.0, 0.0, 0.14555),
    box_contype: int = 0,
    box_conaffinity: int = 2,
    box_mass: float = 0.05,
    prefix: str = "gripper/",
) -> mujoco.MjSpec:
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.option.noslip_iterations = 5
    gripper = build_gripper_spec(
        left_sensor=left_sensor,
        right_sensor=right_sensor,
        with_camera=False,
        fixed_base=True,
        backlash_rad=0.0,
    )
    scene.attach(gripper, prefix=prefix, frame=scene.worldbody.add_frame())

    cube_body = scene.worldbody.add_body(name="cube_body", pos=list(box_pos))
    cube_body.add_joint(name="cube_free", type=mujoco.mjtJoint.mjJNT_FREE, damping=0.05)
    cube_body.add_geom(
        name="cube/target_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(box_size),
        mass=box_mass,
        contype=box_contype,
        conaffinity=box_conaffinity,
    )
    return scene


def _raw_pad_net_force_local(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pad_geom_name: str,
    ref_site_name: str,
    *,
    other_geom_id: int | None = None,
) -> tuple[np.ndarray, int]:
    pad_id = model.geom(pad_geom_name).id
    ref_rot = np.asarray(data.site_xmat[model.site(ref_site_name).id], dtype=np.float64).reshape(
        3, 3
    )
    net_world = np.zeros(3, dtype=np.float64)
    count = 0
    cfrc = np.empty(6, dtype=np.float64)
    for cid in range(data.ncon):
        con = data.contact[cid]
        if pad_id not in (con.geom1, con.geom2):
            continue
        other = con.geom2 if con.geom1 == pad_id else con.geom1
        if other_geom_id is not None and other != other_geom_id:
            continue
        count += 1
        mujoco.mj_contactForce(model, data, cid, cfrc)
        f_on_g2_w = np.asarray(con.frame, dtype=np.float64).reshape(3, 3).T @ cfrc[:3]
        f_on_pad_w = f_on_g2_w if con.geom2 == pad_id else -f_on_g2_w
        net_world += f_on_pad_w
    return ref_rot.T @ net_world, count


def test_tactile_type_annotations():
    """校验导出接口的公共类型标注可反射解析为 MuJoCo 类型。"""
    assert get_type_hints(add_tactile_contact_pairs)["scene"] is mujoco.MjSpec
    assert get_type_hints(TactileForceReader.__init__)["model"] is mujoco.MjModel
    assert get_type_hints(TactileForceReader.read)["data"] is mujoco.MjData
    assert get_type_hints(TactileForceReader.__init__)["target_geoms"] == (
        str | int | np.integer[Any] | Sequence[str | int | np.integer[Any]] | None
    )
    assert get_type_hints(TactileWrenchReader.__init__)["model"] is mujoco.MjModel
    assert get_type_hints(TactileWrenchReader.read)["data"] is mujoco.MjData
    assert get_type_hints(TactileWrenchReader.__init__)["target_geoms"] == (
        str | int | np.integer[Any] | Sequence[str | int | np.integer[Any]] | None
    )


def _probe_pad(monkeypatch, xy, condim, *, pad_on_geom2=False):
    points = [(-0.004, -0.003), (0.004, 0.003), (0.0, 0.0), (0.004, -0.003), (-0.004, 0.003)]
    taxels = [{"id": i, "site_name": f"taxel_{i}"} for i in range(len(points))]
    # The probe overlaps the plane by 0.2 mm. All sites share the pad normal.
    quat = "1 0 0 0" if pad_on_geom2 else "0 1 0 0"
    sites = "".join(
        f'<site name="taxel_{i}" pos="{x} {y} 0" quat="{quat}"/>' for i, (x, y) in enumerate(points)
    )
    plane_name, sphere_name = ("probe_geom", "pad") if pad_on_geom2 else ("pad", "probe_geom")
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option gravity="0 0 0" cone="elliptic"/>
        <worldbody>
          <geom name="{plane_name}" type="plane" size=".03 .03 .001"
                condim="{condim}" friction=".8 .02 .01"/>
          {"" if pad_on_geom2 else sites}
          <body pos="{xy[0]} {xy[1]} .0018">
            <freejoint/>
            <geom name="{sphere_name}" type="sphere" size=".002" mass=".05"/>
            {sites if pad_on_geom2 else ""}
          </body>
        </worldbody>
      </mujoco>
    """)
    monkeypatch.setattr(
        tactile,
        "get_tactile_layout",
        lambda *args, **kwargs: {
            "left": {"mode": "pad_sites", "pad_geom_name": "pad", "taxels": taxels},
            "right": None,
        },
    )
    return model, mujoco.MjData(model)


@pytest.mark.parametrize(("condim", "pad_on_geom2"), [(4, False), (4, True), (6, False)])
def test_pad_reconstructs_contact_twist_without_changing_net_force(
    monkeypatch, condim, pad_on_geom2
):
    model, data = _probe_pad(monkeypatch, (0.0013, -0.0007), condim, pad_on_geom2=pad_on_geom2)
    spin = np.array([2.0, 1.0, 5.0])
    # Cancel the sliding velocity of the spinning probe at the contact.
    data.qvel[:3] = -np.cross(spin, [0.0, 0.0, -0.0019])
    data.qvel[3:] = spin
    mujoco.mj_forward(model, data)
    assert data.ncon == 1
    contact = data.contact[0]
    assert contact.dim == condim
    assert contact.geom[int(pad_on_geom2)] == model.geom("pad").id
    sign = 1 if pad_on_geom2 else -1
    wrench = np.zeros(6)
    mujoco.mj_contactForce(model, data, 0, wrench)
    assert abs(wrench[3]) > 1e-6
    if condim == 6:
        assert np.linalg.norm(wrench[4:]) > 1e-6
    contact_frame = contact.frame.reshape(3, 3)
    raw_force = sign * contact_frame.T @ wrench[:3]
    raw_twist = sign * contact_frame[0] * wrench[3]

    reader = TactileForceReader(model, right_sensor=None, target_geoms="probe_geom")
    forces = reader.read(data)["left"]
    assert forces is not None
    assert np.all(forces[:, 2] >= 0.0)
    positions = data.site_xpos[list(reader.site_ids("left"))]
    rotation = data.site_xmat[reader.site_ids("left")[0]].reshape(3, 3)
    world_forces = forces @ rotation.T
    np.testing.assert_allclose(world_forces.sum(axis=0), raw_force, atol=1e-12)
    # A matching centroid gives the distributed contact force zero moment
    # about the projected contact, even when rolling induces shear.
    origin = np.array([*contact.pos[:2], positions[0, 2]])
    moment = np.cross(positions - origin, world_forces).sum(axis=0)
    np.testing.assert_allclose(moment, raw_twist, atol=1e-12)

    narrow_reader = TactileForceReader(model, right_sensor=None, pad_sigma_m=1e-200)
    narrow_forces = narrow_reader.read(data)["left"]
    assert narrow_forces is not None
    narrow_world = narrow_forces @ rotation.T
    np.testing.assert_allclose(narrow_world.sum(axis=0), raw_force, atol=1e-12)
    np.testing.assert_allclose(
        np.cross(positions - origin, narrow_world).sum(axis=0), 0.0, atol=1e-12
    )


@pytest.mark.parametrize(
    ("probe_xy", "expected_xy"),
    [
        ((0.0013, -0.0007), (0.0013, -0.0007)),
        ((0.0039999, -0.0029999), (0.0039999, -0.0029999)),
        ((0.004, 0.003), (0.004, 0.003)),
        ((0.005, 0.004), (0.004, 0.003)),
        ((0.005, 0.001), (0.004, 0.001)),
    ],
)
def test_pad_pressure_center_matches_interior_and_clamps_to_hull(
    monkeypatch, probe_xy, expected_xy
):
    model, data = _probe_pad(monkeypatch, probe_xy, 3)
    mujoco.mj_forward(model, data)
    assert data.ncon == 1
    reader = TactileForceReader(model, right_sensor=None)
    forces = reader.read(data)["left"]
    assert forces is not None
    fz = forces[:, 2]
    assert np.all(fz >= 0)
    assert fz.sum() > 0
    sites = data.site_xpos[list(reader.site_ids("left"))]
    np.testing.assert_allclose(fz @ sites[:, :2] / fz.sum(), expected_xy, atol=1e-12)
    wrench = np.zeros(6)
    mujoco.mj_contactForce(model, data, 0, wrench)
    np.testing.assert_allclose(forces.sum(axis=0), [0, 0, wrench[0]], atol=1e-12)


@pytest.fixture
def shuffled_grid(monkeypatch):
    scene = mujoco.MjSpec.from_string("""
      <mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
          <geom name="probe_geom" type="plane" size=".03 .03 .001"/>
        </worldbody>
      </mujoco>
    """)
    cells = [(1, 2), (0, 1), (1, 0), (0, 2), (0, 0), (1, 1)]
    taxels = []
    for i, (row, col) in enumerate(cells):
        body = scene.worldbody.add_body(pos=[0.006 * col, 0.006 * row, 0.0019 - i * 0.00005])
        body.add_freejoint()
        geom = body.add_geom(
            name=f"geom_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0, 0], mass=0.01
        )
        site = body.add_site(name=f"site_{i}")
        taxels.append({"row": row, "col": col, "geom_name": geom.name, "site_name": site.name})
    monkeypatch.setattr(
        tactile,
        "get_tactile_layout",
        lambda *args, **kwargs: {
            "left": {"mode": "contact_geom", "rows": 2, "cols": 3, "taxels": taxels},
            "right": None,
        },
    )
    return scene.compile(), taxels


def test_read_grid_uses_declared_coordinates(shuffled_grid):
    model, taxels = shuffled_grid
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    reader = TactileForceReader(model, right_sensor=None)
    forces = reader.read(data)["left"]
    assert forces is not None
    grid = reader.read_grid(data, "left")
    assert grid.shape == (3, 2, 3)
    assert np.all(grid[2] > 0)
    assert np.unique(grid[2]).size == 6
    for idx, taxel in enumerate(taxels):
        expected, count = _raw_pad_net_force_local(
            model, data, taxel["geom_name"], taxel["site_name"]
        )
        assert count == 1
        np.testing.assert_allclose(forces[idx], expected, atol=1e-12)
        np.testing.assert_allclose(grid[:, taxel["row"], taxel["col"]], expected, atol=1e-12)


@pytest.mark.parametrize(
    "coords",
    [None, (0, 1), (-1, 0), (2, 0), (0, -1), (1, 3), (1, 2.0), (True, 2)],
)
def test_read_grid_rejects_invalid_coverage(shuffled_grid, coords):
    model, taxels = shuffled_grid
    if coords is None:
        taxels.pop()
    else:
        taxels[0]["row"], taxels[0]["col"] = coords
    with pytest.raises(ValueError, match="row"):
        TactileForceReader(model, right_sensor=None)


def test_add_tactile_contact_pairs_deduplicated_and_idempotent():
    """验证 contact_geom 逐球配对、pad_sites 严格单次配对及幂等跳过。"""
    scene = _attach_gripper_and_box(left_sensor="pts_2_0", right_sensor="paxini_m2824")

    # 物体屏蔽默认位掩码（contype=0, conaffinity=2）：未添加显式 <pair> 前闭合时与物体零接触。
    m_before = scene.compile()
    before_cube_gid = m_before.geom("cube/target_cube_geom").id
    d_before = mujoco.MjData(m_before)
    d_before.ctrl[0] = 0.25
    for _ in range(400):
        mujoco.mj_step(m_before, d_before)
    assert not any(before_cube_gid in (con.geom1, con.geom2) for con in d_before.contact)

    initial_pairs = len(scene.pairs)
    added = add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="pts_2_0",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    assert len(added) == 10
    assert len(scene.pairs) == initial_pairs + 10
    assert sum(name.startswith("tactile_object_left_") for name in added) == 9
    assert [name for name in added if name.startswith("tactile_object_right_")] == [
        "tactile_object_right_0"
    ]

    # 重复调用及无触觉组合不再新增重复 pair。
    assert (
        add_tactile_contact_pairs(
            scene,
            "cube/target_cube_geom",
            left_sensor="pts_2_0",
            right_sensor="paxini_m2824",
            prefix="gripper/",
        )
        == []
    )
    assert (
        add_tactile_contact_pairs(
            scene,
            "cube/target_cube_geom",
            left_sensor="flat_pad",
            right_sensor=None,
            prefix="gripper/",
        )
        == []
    )

    m_after = scene.compile()
    after_cube_gid = m_after.geom("cube/target_cube_geom").id
    d_after = mujoco.MjData(m_after)
    d_after.ctrl[0] = 0.25
    for _ in range(400):
        mujoco.mj_step(m_after, d_after)
    assert d_after.ncon == 13
    assert all(after_cube_gid in (con.geom1, con.geom2) for con in d_after.contact)
    touched = {
        m_after.geom(con.geom2 if con.geom1 == after_cube_gid else con.geom1).name
        for con in d_after.contact
    }
    assert "gripper/right_pad_collision" in touched
    assert any(name.startswith("gripper/left_taxel_geom_") for name in touched)


def test_paxini_pad_sites_three_axis_conservation_shear_and_torsion():
    """验证 paxini_m2824 在平面接触下：三维合力严格守恒、多测点响应、且保留剪切与扭矩偶。"""
    scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor="paxini_m2824")
    added = add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    assert len(added) == 2

    model = scene.compile()
    data = mujoco.MjData(model)
    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    assert len(reader.site_ids("left")) == 135
    assert len(reader.site_ids("right")) == 135

    cube_bid = model.body("cube_body").id
    data.ctrl[0] = 0.25
    for step in range(800):
        # 稳定夹持后先施加切向推力，后段切换为绕闭合轴 X 的扭转力矩。
        if 300 <= step < 550:
            data.xfrc_applied[cube_bid, :] = [0.0, 0.5, 0.8, 0.0, 0.0, 0.0]
        elif step >= 550:
            data.xfrc_applied[cube_bid, :] = [0.0, 0.0, 0.0, 0.02, 0.0, 0.0]
        else:
            data.xfrc_applied[cube_bid, :] = 0.0
        mujoco.mj_step(model, data)

        if step in (549, 799):
            forces = reader.read(data)
            for side in ("left", "right"):
                arr = forces[side]
                assert arr is not None and arr.shape == (135, 3)
                assert np.all(arr[:, 2] >= -1e-12)
                # 相较于原生 <touch> 仅有角点 2 个测点非零，高斯核投影使周围阵列连续响应。
                assert np.count_nonzero(arr[:, 2] > 1e-3) >= 20
                expected_net, ncon = _raw_pad_net_force_local(
                    model, data, f"gripper/{side}_pad_collision", f"gripper/{side}_taxel_001"
                )
                assert ncon >= 1
                assert expected_net[2] > 0.5
                np.testing.assert_allclose(arr.sum(axis=0), expected_net, atol=1e-11)

            if step == 549:
                # 切向推力应在至少一侧（且两侧合力）体现明显切向剪切 [Fx, Fy]。
                left_shear = np.linalg.norm(forces["left"].sum(axis=0)[:2])
                right_shear = np.linalg.norm(forces["right"].sum(axis=0)[:2])
                assert left_shear + right_shear > 0.4

            if step == 799:
                # 绕接触法向施加扭矩时，分布式测点需重构出同号面内扭矩偶。
                for side in ("left", "right"):
                    arr = forces[side]
                    assert arr is not None
                    sids = np.array(reader.site_ids(side), dtype=np.intp)
                    center = np.asarray(
                        data.site_xpos[model.site(f"gripper/{side}_pad_center").id],
                        dtype=np.float64,
                    )
                    center_rot = np.asarray(
                        data.site_xmat[model.site(f"gripper/{side}_pad_center").id],
                        dtype=np.float64,
                    ).reshape(3, 3)
                    pos_local = (
                        np.asarray(data.site_xpos[sids], dtype=np.float64) - center
                    ) @ center_rot
                    # left/right site_z 指向垫背，施加绕世界 +X 扭矩时两侧力偶同向抵抗。
                    torque_z = float(
                        np.sum(pos_local[:, 0] * arr[:, 1] - pos_local[:, 1] * arr[:, 0])
                    )
                    assert abs(torque_z) > 1e-3


def test_paxini_spatial_localization_target_filter_and_read_grid():
    """验证点探针压力中心随触点移动、target_geoms 过滤有效，且 contact_geom read_grid 一致。"""
    scene = _attach_gripper_and_box(
        left_sensor="pts_2_0",
        right_sensor="paxini_m2824",
    )
    add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="pts_2_0",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)

    data.ctrl[0] = 0.25
    for _ in range(400):
        mujoco.mj_step(model, data)

    reader = TactileForceReader(
        model,
        left_sensor="pts_2_0",
        right_sensor="paxini_m2824",
        prefix="gripper/",
        target_geoms=["cube/target_cube_geom"],
    )
    forces = reader.read(data)
    grid = reader.read_grid(data, "left")
    assert grid.shape == (3, 3, 3)
    assert grid[2].sum() > 4.0
    assert forces["right"] is not None and forces["right"][:, 2].sum() > 4.0
    np.testing.assert_allclose(grid.transpose(1, 2, 0).reshape(9, 3), forces["left"], atol=1e-12)

    # 验证 contact_geom 逐球聚合与手动 mj_contactForce 精确一致。
    for r in range(3):
        for c in range(3):
            expected, _ = _raw_pad_net_force_local(
                model,
                data,
                f"gripper/left_taxel_geom_{r}{c}",
                f"gripper/left_taxel_{r}{c}",
                other_geom_id=model.geom("cube/target_cube_geom").id,
            )
            np.testing.assert_allclose(grid[:, r, c], expected, atol=1e-12)

    with pytest.raises(ValueError, match="规则行列网格"):
        reader.read_grid(data, "right")

    # 独立场景验证 paxini 点接触 CoP 随探针沿局部 X 移动（远端 vs 近端）。
    cop_x: list[float] = []
    for x_offset in (-0.008, 0.008):
        probe_scene = mujoco.MjSpec()
        probe_scene.option.gravity = [0.0, 0.0, 0.0]
        probe_scene.attach(
            build_gripper_spec(
                left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
            ),
            prefix="gripper/",
            frame=probe_scene.worldbody.add_frame(),
        )
        # 在 left_pad_center 平面沿 +X_mount / -X_mount 偏移，用半球探针压入左侧硅胶表面。
        probe = probe_scene.worldbody.add_body(
            name="probe_body", pos=[-0.036, 0.0, 0.14555 + x_offset]
        )
        probe.add_geom(
            name="probe_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.002, 0.0, 0.0],
            contype=0,
            conaffinity=2,
        )
        distractor = probe_scene.worldbody.add_body(
            name="distractor_body", pos=[-0.036, 0.005, 0.14555]
        )
        distractor.add_geom(
            name="distractor_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.002, 0.0, 0.0],
            contype=0,
            conaffinity=2,
        )
        add_tactile_contact_pairs(
            probe_scene,
            ["probe_geom", "distractor_geom"],
            left_sensor="paxini_m2824",
            right_sensor=None,
            prefix="gripper/",
        )
        pm = probe_scene.compile()
        pd = mujoco.MjData(pm)
        pd.ctrl[0] = 0.0
        for _ in range(150):
            mujoco.mj_step(pm, pd)

        filtered = TactileForceReader(
            pm,
            left_sensor="paxini_m2824",
            right_sensor=None,
            prefix="gripper/",
            target_geoms="probe_geom",
        )
        pf = filtered.read(pd)
        assert pf["right"] is None and pf["left"] is not None
        expected_probe_only, _ = _raw_pad_net_force_local(
            pm,
            pd,
            "gripper/left_pad_collision",
            "gripper/left_pad_center",
            other_geom_id=pm.geom("probe_geom").id,
        )
        np.testing.assert_allclose(pf["left"].sum(axis=0), expected_probe_only, atol=1e-12)
        probe_gid = pm.geom("probe_geom").id
        for target in (
            probe_gid,
            np.int64(probe_gid),
            np.int32(probe_gid),
            ["probe_geom", np.int64(probe_gid)],
        ):
            equivalent = TactileForceReader(
                pm,
                left_sensor="paxini_m2824",
                right_sensor=None,
                prefix="gripper/",
                target_geoms=target,
            )
            np.testing.assert_array_equal(equivalent.read(pd)["left"], pf["left"])
        sids = np.array(filtered.site_ids("left"), dtype=np.intp)
        fz = pf["left"][:, 2]
        assert fz.sum() > 0.1
        cop_world = np.sum(pd.site_xpos[sids] * fz[:, None], axis=0) / fz.sum()
        cop_x.append(float(cop_world[2] - 0.14555))

    assert cop_x[0] < -0.005
    assert cop_x[1] > 0.005


def test_tactile_helper_validation_errors():
    """验证非法参数、缺省名称与无触觉侧读取报错。"""
    scene = _attach_gripper_and_box(left_sensor="flat_pad", right_sensor=None)
    with pytest.raises(ValueError, match="condim"):
        add_tactile_contact_pairs(scene, "cube/target_cube_geom", condim=2)
    with pytest.raises(ValueError, match="friction_coefficient"):
        add_tactile_contact_pairs(scene, "cube/target_cube_geom", friction_coefficient=-0.1)
    with pytest.raises(ValueError, match="object_geom"):
        add_tactile_contact_pairs(scene, [])

    model = scene.compile()
    data = mujoco.MjData(model)
    with pytest.raises(ValueError, match="pad_sigma_m"):
        TactileForceReader(model, left_sensor="flat_pad", right_sensor=None, pad_sigma_m=0.0)
    with pytest.raises(ValueError, match="target_geoms"):
        TactileForceReader(
            model, left_sensor="flat_pad", right_sensor=None, target_geoms=[model.ngeom]
        )
    for bad_target in (True, [False]):
        with pytest.raises(TypeError, match="target_geoms"):
            TactileForceReader(
                model, left_sensor="flat_pad", right_sensor=None, target_geoms=bad_target
            )

    reader = TactileForceReader(model, left_sensor="flat_pad", right_sensor=None, prefix="gripper/")
    assert reader.read(data) == {"left": None, "right": None}
    assert reader.site_ids("left") == ()
    with pytest.raises(ValueError, match="规则行列网格"):
        reader.read_grid(data, "left")


def test_rigid_pad_reuses_cached_hull_across_reads(monkeypatch):
    """验证刚性平垫在 __init__ 预计算凸包，read() 逐帧调用不再重复构建凸包。"""
    scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor="paxini_m2824")
    add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )

    def _fail_if_rebuilt(_xy):
        raise AssertionError("刚性平垫的凸包不应在 read() 期间重复计算")

    monkeypatch.setattr(tactile, "_convex_hull_indices", _fail_if_rebuilt)
    data.ctrl[0] = 0.25
    for _ in range(400):
        mujoco.mj_step(model, data)
    forces = reader.read(data)
    for side in ("left", "right"):
        arr = forces[side]
        assert arr is not None and arr.shape == (135, 3)
        expected, ncon = _raw_pad_net_force_local(
            model, data, f"gripper/{side}_pad_collision", f"gripper/{side}_taxel_001"
        )
        assert ncon >= 1 and expected[2] > 1.0
        np.testing.assert_allclose(arr.sum(axis=0), expected, atol=1e-11)


def test_rigid_pad_refreshes_cache_when_site_transforms_change():
    """验证标定修改 model.site_pos / model.site_quat 后，read() 自动刷新缓存并保持合力与符号一致。"""
    scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor="paxini_m2824")
    add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor="paxini_m2824",
        prefix="gripper/",
    )
    data.ctrl[0] = 0.25
    for _ in range(400):
        mujoco.mj_step(model, data)

    before = reader.read(data)["left"]
    assert before is not None
    peak_idx = int(np.argmax(before[1:, 2])) + 1
    assert before[peak_idx, 2] > 1e-3

    # 同时翻转首个测点（taxel_001）与受压峰值测点的局部坐标系，不应误屏蔽前感应面接触。
    sid0 = reader.site_ids("left")[0]
    peak_sid = reader.site_ids("left")[peak_idx]
    model.site_quat[sid0] = [1.0, 0.0, 0.0, 0.0]
    model.site_quat[peak_sid] = [1.0, 0.0, 0.0, 0.0]
    model.site_pos[peak_sid, 0] += 0.0005
    mujoco.mj_forward(model, data)

    after = reader.read(data)["left"]
    assert after is not None
    # 翻转该测点法向后，其局部 Fz 符号须反转为负，未翻转测点保持正值，世界合力与 MuJoCo 严格一致。
    assert after[peak_idx, 2] < -1e-3
    unflipped = np.ones(135, dtype=bool)
    unflipped[[0, peak_idx]] = False
    assert np.all(after[unflipped, 2] >= -1e-12)
    assert after[unflipped, 2].sum() > 1.0
    sids = np.array(reader.site_ids("left"), dtype=np.intp)
    world_sum = np.einsum(
        "nij,nj->ni", np.asarray(data.site_xmat[sids]).reshape(-1, 3, 3), after
    ).sum(axis=0)
    pad_rot = np.asarray(
        data.site_xmat[model.site("gripper/left_pad_center").id], dtype=np.float64
    ).reshape(3, 3)
    expected_local, _ = _raw_pad_net_force_local(
        model, data, "gripper/left_pad_collision", "gripper/left_pad_center"
    )
    np.testing.assert_allclose(pad_rot.T @ world_sum, expected_local, atol=1e-11)


@pytest.mark.parametrize(
    ("xy_mount", "sigma_m"),
    [
        ((-0.013, 0.009), 0.0002),
        ((0.0143082, 0.001), 1e-200),
        ((0.015, 0.0), 1e-200),
    ],
)
def test_paxini_small_sigma_keeps_finite_exact_cop(xy_mount, sigma_m):
    """验证极小 pad_sigma_m（含有限下溢与边界外全 -inf 先验）仍返回有限、归一化且精确压力中心的读数。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    mount_pos = ref_data.body("gripper/left_sensor_body").xpos.copy()
    mount_rot = ref_data.body("gripper/left_sensor_body").xmat.reshape(3, 3)
    target_mount = np.array([xy_mount[0], xy_mount[1], 0.0037])
    probe_pos = mount_pos + mount_rot @ (target_mount + np.array([0.0, 0.0, 0.0018]))
    probe = scene.worldbody.add_body(name="small_sigma_probe", pos=probe_pos.tolist())
    probe.add_geom(
        name="small_sigma_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "small_sigma_probe_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)

    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        pad_sigma_m=sigma_m,
        target_geoms="small_sigma_probe_geom",
    )
    forces = reader.read(data)["left"]
    assert forces is not None
    assert np.all(np.isfinite(forces))
    fz = forces[:, 2]
    assert np.all(fz >= -1e-12)
    assert fz.sum() > 0.05
    expected_local, _ = _raw_pad_net_force_local(
        model,
        data,
        "gripper/left_pad_collision",
        "gripper/left_pad_center",
        other_geom_id=model.geom("small_sigma_probe_geom").id,
    )
    np.testing.assert_allclose(forces.sum(axis=0), expected_local, atol=1e-11)
    sids = np.array(reader.site_ids("left"), dtype=np.intp)
    cop_world = np.sum(data.site_xpos[sids] * fz[:, None], axis=0) / fz.sum()
    cop_mount = (cop_world - data.body("gripper/left_sensor_body").xpos) @ data.body(
        "gripper/left_sensor_body"
    ).xmat.reshape(3, 3)
    if xy_mount[0] <= 0.0143082:
        np.testing.assert_allclose(cop_mount[:2], xy_mount, atol=5e-5)
    else:
        assert cop_mount[0] == pytest.approx(0.0143082, abs=5e-5)
        assert abs(cop_mount[1] - xy_mount[1]) < 5e-5


@pytest.mark.parametrize("taxel_id", [39, 78])
def test_paxini_edge_taxel_receives_local_load(taxel_id):
    """验证压在共线及微内缩边缘测点（taxel 39 / 78）正上方时，受力集中在当地测点且压力中心一致。"""
    probe_scene = mujoco.MjSpec()
    probe_scene.option.gravity = [0.0, 0.0, 0.0]
    probe_scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=probe_scene.worldbody.add_frame(),
    )
    ref_model = probe_scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    site_name = f"gripper/left_taxel_{taxel_id:03d}"
    t_pos = ref_data.site(site_name).xpos.copy()
    t_rot = ref_data.site(site_name).xmat.reshape(3, 3)
    probe_pos = t_pos - 0.0018 * t_rot[:, 2]
    probe = probe_scene.worldbody.add_body(name="edge_probe", pos=probe_pos.tolist())
    probe.add_geom(
        name="edge_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        probe_scene,
        "edge_probe_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = probe_scene.compile()
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)

    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="edge_probe_geom",
    )
    forces = reader.read(data)["left"]
    assert forces is not None
    fz = forces[:, 2]
    assert fz.sum() > 0.05
    idx = next(i for i, t in enumerate(reader.layout["left"]["taxels"]) if t["id"] == taxel_id)
    assert int(np.argmax(fz)) == idx
    assert fz[idx] > 0.25 * fz.sum()
    assert float(model.site_size[model.site(site_name).id, 0]) < 0.0011
    sids = np.array(reader.site_ids("left"), dtype=np.intp)
    cop_world = np.sum(data.site_xpos[sids] * fz[:, None], axis=0) / fz.sum()
    np.testing.assert_allclose(cop_world, data.site(site_name).xpos, atol=5e-5)


@pytest.mark.parametrize("contact_side", ["rear_lip", "side_wall"])
def test_paxini_excludes_side_and_rear_pad_contacts(contact_side):
    """验证作用于 pad_collision 背面裸露唇边或侧壁的接触不会误报到前感应面阵列。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    pad_gid = ref_model.geom("gripper/left_pad_collision").id
    pad_pos = ref_data.geom_xpos[pad_gid].copy()
    pad_rot = ref_data.geom_xmat[pad_gid].reshape(3, 3)
    half = ref_model.geom_size[pad_gid]
    if contact_side == "rear_lip":
        local_offset = np.array([0.0125, 0.0, -(half[2] + 0.0016)])
    else:
        local_offset = np.array([0.0, half[1] + 0.0016, 0.0])
    probe = scene.worldbody.add_body(
        name="side_rear_probe", pos=(pad_pos + pad_rot @ local_offset).tolist()
    )
    probe.add_geom(
        name="side_rear_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "side_rear_probe_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)

    probe_gid = model.geom("side_rear_probe_geom").id
    assert any(probe_gid in (c.geom1, c.geom2) for c in data.contact)
    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="side_rear_probe_geom",
    )
    forces = reader.read(data)["left"]
    assert forces is not None
    np.testing.assert_array_equal(forces, np.zeros((135, 3)))


def test_paxini_deep_front_penetration_keeps_reading_load():
    """验证物体前表面深度压入超过单倍垫厚（> 6 mm）时，仍按垫面接触点判定为前感应面接触。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    face_pos = ref_data.site("gripper/left_pad_center").xpos.copy()
    face_rot = ref_data.site("gripper/left_pad_center").xmat.reshape(3, 3)
    # 方块半厚 15 mm，中心沿局部 -Z（垫前外侧）仅放 8.5 mm，使前表面深度嵌入约 6.5 mm（> 垫厚 6.0 mm）。
    box_pos = face_pos - 0.0085 * face_rot[:, 2]
    box = scene.worldbody.add_body(name="deep_box", pos=box_pos.tolist())
    box.add_geom(
        name="deep_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.015, 0.008, 0.008],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "deep_box_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # 确认接触穿透深度大于整块垫厚（6.0 mm），使接触中点落到垫块中心之后。
    box_gid = model.geom("deep_box_geom").id
    dists = [c.dist for c in data.contact if box_gid in (c.geom1, c.geom2)]
    assert dists and min(dists) < -0.0061

    reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="deep_box_geom",
    )
    forces = reader.read(data)["left"]
    assert forces is not None
    expected_local, _ = _raw_pad_net_force_local(
        model,
        data,
        "gripper/left_pad_collision",
        "gripper/left_pad_center",
        other_geom_id=box_gid,
    )
    assert expected_local[2] > 1.0
    np.testing.assert_allclose(forces.sum(axis=0), expected_local, atol=1e-11)


def test_rigid_pad_refreshes_cache_when_geom_size_changes():
    """验证原地修改 pad_collision 的 geom_size 后，既有 reader 自动刷新缓存并与新建 reader 一致。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    pad_gid_ref = ref_model.geom("gripper/left_pad_collision").id
    pad_pos = ref_data.geom_xpos[pad_gid_ref].copy()
    pad_rot = ref_data.geom_xmat[pad_gid_ref].reshape(3, 3)
    # 探针球放在新减薄（half_z=1.0 mm）后前表面外侧 1.8 mm（r=2.0 mm），使减薄后产生 0.2 mm 轻压。
    probe_pos = pad_pos + pad_rot @ np.array([0.0, 0.0, 0.001 + 0.0018])
    probe = scene.worldbody.add_body(name="resize_probe", pos=probe_pos.tolist())
    probe.add_geom(
        name="resize_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "resize_probe_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    reused = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="resize_probe_geom",
    )

    # 原地减薄 pad_collision 厚度至 1.0 mm 半厚并刷新前向计算。
    pad_gid = model.geom("gripper/left_pad_collision").id
    model.geom_size[pad_gid, 2] = 0.001
    mujoco.mj_forward(model, data)

    fresh = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="resize_probe_geom",
    )
    reused_forces = reused.read(data)["left"]
    fresh_forces = fresh.read(data)["left"]
    assert reused_forces is not None and fresh_forces is not None
    assert fresh_forces[:, 2].sum() > 0.05
    np.testing.assert_allclose(reused_forces, fresh_forces, atol=1e-12)


def test_paxini_rotated_box_excludes_side_wall_contacts():
    """验证旋转方块同时压到前缘与侧壁且法向一致时，刚性与非刚性路径均排除侧壁接触。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    pad_gid_ref = ref_model.geom("gripper/left_pad_collision").id
    pad_pos = ref_data.geom_xpos[pad_gid_ref].copy()
    pad_rot = ref_data.geom_xmat[pad_gid_ref].reshape(3, 3).copy()
    half_z = float(ref_model.geom_size[pad_gid_ref, 2])

    # 该位姿下的 10 mm 旋转立方体会在前缘 (z=+half_z) 与侧壁 (z≈+0.63/+1.05 mm) 产生同向斜接触。
    cube_local_pos = np.array([0.01916924, 0.00811148, 0.000781])
    cube_local_quat = np.array([-0.28553788, -0.74897952, 0.4641934, 0.37685844])
    cube_local_quat /= np.linalg.norm(cube_local_quat)
    pad_quat = np.empty(4, dtype=np.float64)
    world_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(pad_quat, pad_rot.ravel())
    mujoco.mju_mulQuat(world_quat, pad_quat, cube_local_quat)
    probe = scene.worldbody.add_body(
        name="rotated_cube",
        pos=(pad_pos + pad_rot @ cube_local_pos).tolist(),
        quat=world_quat.tolist(),
    )
    probe.add_geom(
        name="rotated_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.005, 0.005, 0.005],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "rotated_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )

    model = scene.compile()
    data = mujoco.MjData(model)
    data.ctrl[0] = 1.0
    mujoco.mj_forward(model, data)

    pad_gid = model.geom("gripper/left_pad_collision").id
    cube_gid = model.geom("rotated_cube_geom").id
    pad_pos_w = data.geom_xpos[pad_gid]
    pad_rot_w = data.geom_xmat[pad_gid].reshape(3, 3)
    site_rot_w = data.site_xmat[model.site("gripper/left_pad_center").id].reshape(3, 3)

    cfrc = np.empty(6, dtype=np.float64)
    front_only_local = np.zeros(3, dtype=np.float64)
    side_wall_loaded = 0
    for cid in range(data.ncon):
        con = data.contact[cid]
        if {con.geom1, con.geom2} != {pad_gid, cube_gid}:
            continue
        sign = 1.0 if con.geom2 == pad_gid else -1.0
        frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        n_into_pad = sign * frame[0]
        pos_on_pad_local = (
            np.asarray(con.pos, dtype=np.float64) + 0.5 * float(con.dist) * n_into_pad - pad_pos_w
        ) @ pad_rot_w
        mujoco.mj_contactForce(model, data, cid, cfrc)
        f_on_pad_local = site_rot_w.T @ (sign * (frame.T @ cfrc[:3]))
        if abs(float(pos_on_pad_local[2]) - half_z) < 5e-5:
            front_only_local += f_on_pad_local
        elif float(pos_on_pad_local[2]) > 0.0 and float(cfrc[0]) > 0.1:
            side_wall_loaded += 1

    assert side_wall_loaded >= 2
    assert front_only_local[2] > 0.5

    # 校验刚性缓存路径
    rigid_reader = TactileForceReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="rotated_cube_geom",
    )
    rigid_forces = rigid_reader.read(data)["left"]
    assert rigid_forces is not None
    np.testing.assert_allclose(rigid_forces.sum(axis=0), front_only_local, atol=1e-11)

    # 校验非刚性路径（使其中一个 taxel site 位于独立子刚体上，自然禁用刚性缓存）
    non_rigid_spec = scene.copy()
    sub_body = non_rigid_spec.body("gripper/left_sensor_body").add_body(name="taxel_carrier")
    moved = non_rigid_spec.site("gripper/left_taxel_001")
    moved_pos, moved_quat, moved_size = list(moved.pos), list(moved.quat), list(moved.size)
    non_rigid_spec.delete(moved)
    sub_body.add_site(
        name="gripper/left_taxel_001",
        pos=moved_pos,
        quat=moved_quat,
        size=moved_size,
    )
    nr_model = non_rigid_spec.compile()
    nr_data = mujoco.MjData(nr_model)
    nr_data.ctrl[0] = 1.0
    mujoco.mj_forward(nr_model, nr_data)
    non_rigid_reader = TactileForceReader(
        nr_model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="rotated_cube_geom",
    )
    assert non_rigid_reader._rigid_pads["left"] is None
    nr_forces = non_rigid_reader.read(nr_data)["left"]
    assert nr_forces is not None
    np.testing.assert_allclose(nr_forces.sum(axis=0), front_only_local, atol=1e-11)


def test_add_tactile_contact_pairs_lazy_contact_defaults(monkeypatch):
    """验证传感器规格无 contact 块时，全量覆写可注册接触对，缺省某项时报错指明缺失字段。"""
    real_get_sensor_spec = tactile.get_sensor_spec

    def _spec_without_contact(name: str):
        spec = dict(real_get_sensor_spec(name))
        spec.pop("contact", None)
        return spec

    monkeypatch.setattr(tactile, "get_sensor_spec", _spec_without_contact)

    scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor=None)
    added = add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        friction_coefficient=0.8,
        solref=(-1200.0, -10.0),
        solimp=(0.75, 0.95, 0.0025, 0.5, 2.0),
    )
    assert len(added) == 1
    # 全部接触对已存在时应直接视为幂等空操作，即使不传覆写也不触发缺省接触参数报错。
    assert (
        add_tactile_contact_pairs(
            scene,
            "cube/target_cube_geom",
            left_sensor="paxini_m2824",
            right_sensor=None,
            prefix="gripper/",
        )
        == []
    )

    base_kwargs = {
        "left_sensor": "paxini_m2824",
        "right_sensor": None,
        "prefix": "gripper/",
        "friction_coefficient": 0.8,
        "solref": (-1200.0, -10.0),
        "solimp": (0.75, 0.95, 0.0025, 0.5, 2.0),
    }
    for omitted in ("friction_coefficient", "solref", "solimp"):
        kwargs = {k: v for k, v in base_kwargs.items() if k != omitted}
        fresh_scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor=None)
        with pytest.raises(ValueError, match=omitted):
            add_tactile_contact_pairs(fresh_scene, "cube/target_cube_geom", **kwargs)


def test_pad_sites_off_center_recessed_array_selects_sensing_face(monkeypatch):
    """验证自定义盒式垫的偏置内缩测点阵列仍按测点法向识别 +Z 感应面，不会误判为侧壁。"""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0.0, 0.0, 0.0]
    pad_body = spec.worldbody.add_body(name="custom_pad_body")
    pad_body.add_geom(
        name="custom_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.010, 0.010, 0.003],
    )
    # 测点靠近 +X 边缘 (x=9.7 mm, 97% 半宽) 且沿 +Z 微内缩 (z=2.8 mm, 93.3% 半厚)，法向朝向 -Z（垫内）。
    taxel_positions = [
        (0.0097, -0.001, 0.0028),
        (0.0097, 0.001, 0.0028),
    ]
    for idx, pos in enumerate(taxel_positions, start=1):
        pad_body.add_site(
            name=f"custom_taxel_{idx:03d}",
            pos=list(pos),
            quat=[0.0, 1.0, 0.0, 0.0],
            size=[0.0005, 0.0, 0.0],
        )
    probe = spec.worldbody.add_body(name="top_probe", pos=[0.005, 0.0, 0.0046])
    probe.add_joint(name="probe_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 0.0, 1.0])
    probe.add_geom(
        name="top_probe_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.002, 0.0, 0.0], mass=0.05
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qfrc_applied[0] = -2.0
    mujoco.mj_forward(model, data)

    custom_layout = {
        "left": {
            "mode": "pad_sites",
            "count": 2,
            "pad_geom_name": "custom_pad_geom",
            "site_quat_in_sensor_mount_wxyz": [0.0, 1.0, 0.0, 0.0],
            "taxels": [
                {"id": idx, "pos_m": list(pos), "site_name": f"custom_taxel_{idx:03d}"}
                for idx, pos in enumerate(taxel_positions, start=1)
            ],
        },
        "right": None,
    }
    monkeypatch.setattr(tactile, "get_tactile_layout", lambda *a, **kw: custom_layout)
    reader = TactileForceReader(
        model, left_sensor="custom_pad", right_sensor=None, target_geoms="top_probe_geom"
    )
    forces = reader.read(data)["left"]
    assert forces is not None
    expected_local, ncon = _raw_pad_net_force_local(
        model,
        data,
        "custom_pad_geom",
        "custom_taxel_001",
        other_geom_id=model.geom("top_probe_geom").id,
    )
    assert ncon >= 1 and expected_local[2] > 0.1
    np.testing.assert_allclose(forces.sum(axis=0), expected_local, atol=1e-11)


def test_paxini_rejects_disabled_nativeccd_instead_of_dropping_load():
    """验证禁用 nativeccd 时明确报错而非静默丢力，启用 nativeccd 且禁用 multiccd 时仍精确读数。"""
    dsbl_nativeccd = int(getattr(mujoco.mjtDisableBit, "mjDSBL_NATIVECCD", 0))
    if not dsbl_nativeccd:
        pytest.skip("当前 MuJoCo 版本不含 mjDSBL_NATIVECCD")

    def _build_mesh_probe_model(*, disable_nativeccd: bool, disable_multiccd: bool):
        scene = mujoco.MjSpec()
        scene.option.gravity = [0.0, 0.0, 0.0]
        if disable_nativeccd:
            scene.option.disableflags |= dsbl_nativeccd
        if disable_multiccd:
            scene.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        scene.attach(
            build_gripper_spec(
                left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
            ),
            prefix="gripper/",
            frame=scene.worldbody.add_frame(),
        )
        cube_verts = [
            x
            for vx in (-0.005, 0.005)
            for vy in (-0.005, 0.005)
            for vz in (-0.005, 0.005)
            for x in (vx, vy, vz)
        ]
        scene.add_mesh(name="probe_cube_mesh", uservert=cube_verts)
        ref_m = scene.compile()
        ref_d = mujoco.MjData(ref_m)
        mujoco.mj_forward(ref_m, ref_d)
        face_pos = ref_d.site("gripper/left_pad_center").xpos.copy()
        face_rot = ref_d.site("gripper/left_pad_center").xmat.reshape(3, 3)
        body = scene.worldbody.add_body(
            name="mesh_probe", pos=(face_pos - 0.004 * face_rot[:, 2]).tolist()
        )
        body.add_geom(
            name="mesh_probe_geom",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="probe_cube_mesh",
            contype=0,
            conaffinity=2,
        )
        add_tactile_contact_pairs(
            scene,
            "mesh_probe_geom",
            left_sensor="paxini_m2824",
            right_sensor=None,
            prefix="gripper/",
        )
        return scene.compile()

    # 1. 初始化时已禁用 nativeccd -> 立即报错
    bad_model = _build_mesh_probe_model(disable_nativeccd=True, disable_multiccd=False)
    with pytest.raises(ValueError, match="nativeccd"):
        TactileForceReader(
            bad_model,
            left_sensor="paxini_m2824",
            right_sensor=None,
            prefix="gripper/",
            target_geoms="mesh_probe_geom",
        )

    # 2. 启用 nativeccd（即使禁用 multiccd）-> 正常读出完整网格法向力
    ok_model = _build_mesh_probe_model(disable_nativeccd=False, disable_multiccd=True)
    ok_data = mujoco.MjData(ok_model)
    mujoco.mj_forward(ok_model, ok_data)
    reader = TactileForceReader(
        ok_model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="mesh_probe_geom",
    )
    forces = reader.read(ok_data)["left"]
    assert forces is not None
    expected, ncon = _raw_pad_net_force_local(
        ok_model,
        ok_data,
        "gripper/left_pad_collision",
        "gripper/left_pad_center",
        other_geom_id=ok_model.geom("mesh_probe_geom").id,
    )
    assert ncon >= 1 and expected[2] > 0.1
    np.testing.assert_allclose(forces.sum(axis=0), expected, atol=1e-11)

    # 3. 运行时临时切换禁用 nativeccd -> read() 明确报错而非静默归零
    ok_model.opt.disableflags |= dsbl_nativeccd
    mujoco.mj_forward(ok_model, ok_data)
    with pytest.raises(ValueError, match="nativeccd"):
        reader.read(ok_data)


@pytest.mark.parametrize(
    ("left_sensor", "right_sensor", "thickness_m"),
    [
        ("pts_2_0", "pts_2_0", 0.003),
        ("paxini_m2824", "paxini_m2824", 0.002),
        ("soft_dome", "soft_dome", 0.002),
    ],
)
def test_opposing_tip_stop_does_not_divert_thin_object_grip_force(
    left_sensor, right_sensor, thickness_m
):
    """验证薄板满扭矩抓取时 opposing_tip_stop 不分流有效夹持力，与无止档肌腱结果一致。"""

    def _steady_normal_force(*, keep_stop: bool) -> float:
        spec = build_gripper_spec(
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            with_camera=False,
            fixed_base=True,
        )
        if not keep_stop:
            spec.delete(spec.tendon("opposing_tip_stop"))
        spec.option.gravity = [0.0, 0.0, 0.0]
        spec.worldbody.add_geom(
            name="thin_plate",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.0, 0.0, 0.14555],
            size=[thickness_m / 2.0, 0.012, 0.012],
        )
        if "paxini_m2824" in (left_sensor, right_sensor) or "soft_dome" in (
            left_sensor,
            right_sensor,
        ):
            add_tactile_contact_pairs(
                spec, "thin_plate", left_sensor=left_sensor, right_sensor=right_sensor
            )
        model = spec.compile()
        reader = TactileForceReader(
            model,
            left_sensor=left_sensor,
            right_sensor=right_sensor,
            target_geoms="thin_plate",
        )
        data = mujoco.MjData(model)
        for torque in np.linspace(0.0, 4.0, 2001):
            data.ctrl[0] = float(torque)
            mujoco.mj_step(model, data)
        mujoco.mj_step(model, data, nstep=500)
        left_f = reader.read(data)["left"]
        assert left_f is not None
        return float(left_f[:, 2].sum())

    with_stop = _steady_normal_force(keep_stop=True)
    without_stop = _steady_normal_force(keep_stop=False)
    assert with_stop > 50.0
    assert with_stop == pytest.approx(without_stop, rel=1e-4, abs=1e-2)


def test_soft_dome_six_axis_wrench_conservation_torsion_and_frame_shift():
    """验证 soft_dome 单点球面接触：三维力 + 抗扭扭矩六轴精确守恒，且 pad_center 与 ft_sensor 满足力臂平移关系。"""
    scene = _attach_gripper_and_box(left_sensor="soft_dome", right_sensor="soft_dome")
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    added = add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="soft_dome",
        right_sensor="soft_dome",
        prefix="gripper/",
    )
    assert added == ["tactile_object_left_0", "tactile_object_right_0"]
    # 验证 soft_dome 默认显式接触对使用 condim=4（含抗扭摩擦力矩）与声明的扭转摩擦系数。
    for pair_name in added:
        pair = next(p for p in scene.pairs if p.name == pair_name)
        assert pair.condim == 4
        np.testing.assert_allclose(pair.friction[:3], [0.8, 0.8, 0.0064], atol=1e-9)

    model = scene.compile()
    data = mujoco.MjData(model)
    wrench_pad = TactileWrenchReader(
        model,
        left_sensor="soft_dome",
        right_sensor="soft_dome",
        prefix="gripper/",
        frame="pad_center",
        target_geoms="cube/target_cube_geom",
    )
    wrench_ft = TactileWrenchReader(
        model,
        left_sensor="soft_dome",
        right_sensor="soft_dome",
        prefix="gripper/",
        frame="ft_sensor",
        target_geoms="cube/target_cube_geom",
    )
    force_reader = TactileForceReader(
        model,
        left_sensor="soft_dome",
        right_sensor="soft_dome",
        prefix="gripper/",
        target_geoms="cube/target_cube_geom",
    )
    assert wrench_pad.frame == "pad_center"
    assert wrench_ft.frame == "ft_sensor"
    assert wrench_pad.site_id("left") == model.site("gripper/left_pad_center").id
    assert wrench_ft.site_id("left") == model.site("gripper/left_ft_sensor").id

    cube_bid = model.body("cube_body").id
    cube_gid = model.geom("cube/target_cube_geom").id
    data.ctrl[0] = 0.35
    for step in range(900):
        if step >= 300:
            # 同时施加三维外力 + 绕夹持闭合轴 X 的扭转力矩 + 绕 Y 的偏载弯矩。
            data.xfrc_applied[cube_bid, :] = [0.0, 0.45, -0.75, 0.024, 0.004, 0.0]
        else:
            data.xfrc_applied[cube_bid, :] = 0.0
        mujoco.mj_step(model, data)

    # 球面与长方体平面在每侧严格只产生 1 个光滑接触点（Limit Surface 单斑块前提）。
    cube_contacts = [c for c in data.contact[: data.ncon] if cube_gid in (c.geom1, c.geom2)]
    assert len(cube_contacts) == 2
    assert all(c.dim == 4 for c in cube_contacts)

    w_pad = wrench_pad.read(data)
    w_ft = wrench_ft.read(data)
    f_only = force_reader.read(data)
    w_via_force_reader = force_reader.read_wrench(data, frame="pad_center")
    w_ft_via_force_reader = force_reader.read_wrench(data, frame="ft_sensor")

    cube_com = np.asarray(data.xipos[cube_bid], dtype=np.float64)
    net_force_on_pads_w = np.zeros(3)
    net_moment_about_com_w = np.zeros(3)
    for side in ("left", "right"):
        wp = w_pad[side]
        wf = w_ft[side]
        fo = f_only[side]
        assert wp is not None and wf is not None and fo is not None
        assert wp.shape == (6,) and wf.shape == (6,) and fo.shape == (1, 3)
        np.testing.assert_allclose(w_via_force_reader[side], wp, atol=1e-15)
        np.testing.assert_allclose(w_ft_via_force_reader[side], wf, atol=1e-15)
        np.testing.assert_allclose(fo[0], wp[:3], atol=1e-14)
        # 压缩法向力 Fz > 0，且两侧均测得显著抗扭扭矩 Tz。
        assert wp[2] > 3.0
        assert abs(wp[5]) > 0.005

        # pad_center 与 ft_sensor 同向，仅沿局部 +Z 相差 7.5 mm：力与法向扭矩不变，弯矩精确平移。
        np.testing.assert_allclose(wf[:3], wp[:3], atol=1e-13)
        assert wf[5] == pytest.approx(wp[5], abs=1e-14)
        # r_pad_in_ft = (0, 0, -0.0075) => delta_T = (0, 0, -0.0075) x (Fx, Fy, Fz) = (0.0075*Fy, -0.0075*Fx, 0)
        assert wf[3] - wp[3] == pytest.approx(0.0075 * wp[1], abs=1e-13)
        assert wf[4] - wp[4] == pytest.approx(-0.0075 * wp[0], abs=1e-13)

        sid = wrench_pad.site_id(side)
        assert sid is not None
        rot_w = np.asarray(data.site_xmat[sid], dtype=np.float64).reshape(3, 3)
        pos_w = np.asarray(data.site_xpos[sid], dtype=np.float64)
        f_side_w = rot_w @ wp[:3]
        t_side_w = rot_w @ wp[3:]
        net_force_on_pads_w += f_side_w
        net_moment_about_com_w += t_side_w + np.cross(pos_w - cube_com, f_side_w)

    # 独立对比原始 mj_contactForce 对物块质心的总六轴接触力旋量，验证精确守恒与外载静力平衡。
    raw_force_w = np.zeros(3)
    raw_moment_w = np.zeros(3)
    cfrc = np.zeros(6)
    for cid in range(data.ncon):
        con = data.contact[cid]
        if cube_gid not in (con.geom1, con.geom2):
            continue
        cfrc.fill(0.0)
        mujoco.mj_contactForce(model, data, cid, cfrc)
        cf = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
        sign = -1.0 if con.geom2 == cube_gid else 1.0
        fw = sign * (cf.T @ cfrc[:3])
        tw = sign * (cf.T @ cfrc[3:])
        raw_force_w += fw
        raw_moment_w += tw + np.cross(con.pos - cube_com, fw)

    np.testing.assert_allclose(net_force_on_pads_w, raw_force_w, atol=1e-12)
    np.testing.assert_allclose(net_moment_about_com_w, raw_moment_w, atol=1e-12)
    # 准静态平衡下，物体对两侧球冠的总接触力和对物块质心的总力矩平衡外部施加载荷。
    np.testing.assert_allclose(net_force_on_pads_w[1:3], [0.45, -0.75], atol=5e-3)
    np.testing.assert_allclose(net_moment_about_com_w[:2], [0.024, 0.004], atol=2e-3)


def test_wrench_reader_heterogeneous_modes_and_validation():
    """验证 TactileWrenchReader 支持混装模组（pts_2_0 / paxini_m2824 / soft_dome / flat_pad）及参数校验。"""
    scene = _attach_gripper_and_box(left_sensor="pts_2_0", right_sensor="soft_dome")
    scene.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    added = add_tactile_contact_pairs(
        scene,
        "cube/target_cube_geom",
        left_sensor="pts_2_0",
        right_sensor="soft_dome",
        prefix="gripper/",
        condim=6,
        torsional_friction=0.008,
        rolling_friction=0.0005,
    )
    assert len(added) == 10
    model = scene.compile()
    data = mujoco.MjData(model)
    data.ctrl[0] = 0.3
    mujoco.mj_step(model, data, nstep=500)

    reader = TactileWrenchReader(
        model,
        left_sensor="pts_2_0",
        right_sensor="soft_dome",
        prefix="gripper/",
    )
    wrenches = reader.read(data)
    assert wrenches["left"] is not None and wrenches["left"].shape == (6,)
    assert wrenches["right"] is not None and wrenches["right"].shape == (6,)
    assert wrenches["left"][2] > 2.0 and wrenches["right"][2] > 2.0

    # 无传感侧返回 None，非法参数与未声明 ft_sensor 的模组明确报错。
    passive_scene = _attach_gripper_and_box(left_sensor="paxini_m2824", right_sensor="flat_pad")
    add_tactile_contact_pairs(
        passive_scene,
        "cube/target_cube_geom",
        left_sensor="paxini_m2824",
        right_sensor="flat_pad",
        prefix="gripper/",
        condim=4,
    )
    pm = passive_scene.compile()
    pd = mujoco.MjData(pm)
    pd.ctrl[0] = 0.3
    mujoco.mj_step(pm, pd, nstep=400)
    p_reader = TactileWrenchReader(
        pm, left_sensor="paxini_m2824", right_sensor="flat_pad", prefix="gripper/"
    )
    pw = p_reader.read(pd)
    assert pw["right"] is None and p_reader.site_id("right") is None
    assert pw["left"] is not None and pw["left"][2] > 2.0

    with pytest.raises(ValueError, match="frame"):
        TactileWrenchReader(model, frame="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="底座测量系"):
        TactileWrenchReader(
            model,
            left_sensor="pts_2_0",
            right_sensor="soft_dome",
            prefix="gripper/",
            frame="ft_sensor",
        )
    with pytest.raises(ValueError, match="底座测量系"):
        TactileWrenchReader(
            pm, left_sensor="paxini_m2824", right_sensor=None, prefix="gripper/", frame="ft_sensor"
        )
    with pytest.raises(ValueError, match="side"):
        reader.site_id("middle")
    with pytest.raises(ValueError, match="torsional_friction"):
        add_tactile_contact_pairs(scene, "cube/target_cube_geom", torsional_friction=-0.01)
    with pytest.raises(ValueError, match="rolling_friction"):
        add_tactile_contact_pairs(scene, "cube/target_cube_geom", rolling_friction=-0.01)


def test_wrench_reader_refreshes_cache_when_geom_size_changes():
    """验证原地修改盒式 pad_collision 的 geom_size 后，既有 TactileWrenchReader 自动刷新缓存并与新建一致。"""
    scene = mujoco.MjSpec()
    scene.option.gravity = [0.0, 0.0, 0.0]
    scene.attach(
        build_gripper_spec(
            left_sensor="paxini_m2824", right_sensor=None, with_camera=False, fixed_base=True
        ),
        prefix="gripper/",
        frame=scene.worldbody.add_frame(),
    )
    ref_model = scene.compile()
    ref_data = mujoco.MjData(ref_model)
    mujoco.mj_forward(ref_model, ref_data)
    pad_gid_ref = ref_model.geom("gripper/left_pad_collision").id
    pad_pos = ref_data.geom_xpos[pad_gid_ref].copy()
    pad_rot = ref_data.geom_xmat[pad_gid_ref].reshape(3, 3)
    probe_pos = pad_pos + pad_rot @ np.array([0.0, 0.0, 0.001 + 0.0018])
    probe = scene.worldbody.add_body(name="resize_probe", pos=probe_pos.tolist())
    probe.add_geom(
        name="resize_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        contype=0,
        conaffinity=2,
    )
    add_tactile_contact_pairs(
        scene,
        "resize_probe_geom",
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
    )
    model = scene.compile()
    data = mujoco.MjData(model)
    reused = TactileWrenchReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="resize_probe_geom",
    )

    pad_gid = model.geom("gripper/left_pad_collision").id
    model.geom_size[pad_gid, 2] = 0.001
    mujoco.mj_forward(model, data)

    fresh = TactileWrenchReader(
        model,
        left_sensor="paxini_m2824",
        right_sensor=None,
        prefix="gripper/",
        target_geoms="resize_probe_geom",
    )
    reused_wrench = reused.read(data)["left"]
    fresh_wrench = fresh.read(data)["left"]
    assert reused_wrench is not None and fresh_wrench is not None
    assert fresh_wrench[2] > 0.05
    np.testing.assert_allclose(reused_wrench, fresh_wrench, atol=1e-12)


def test_soft_dome_filters_non_cap_contacts_and_preserves_rim_contacts():
    """验证 soft_dome 自动过滤隐藏在指体内的侧/后半球接触，同时完整保留至球冠边缘的有效接触。"""

    def _run_probe(
        probe_in_mount: tuple[float, float, float],
        *,
        explicit_pair_only: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scene = mujoco.MjSpec()
        scene.option.gravity = [0.0, 0.0, 0.0]
        scene.attach(
            build_gripper_spec(
                left_sensor="soft_dome",
                right_sensor=None,
                with_camera=False,
                fixed_base=True,
            ),
            prefix="gripper/",
            frame=scene.worldbody.add_frame(),
        )
        ref_model = scene.compile()
        ref_data = mujoco.MjData(ref_model)
        mujoco.mj_forward(ref_model, ref_data)
        mount_bid = ref_model.body("gripper/left_sensor_body").id
        mount_pos = ref_data.xpos[mount_bid].copy()
        mount_rot = ref_data.xmat[mount_bid].reshape(3, 3).copy()

        probe_pos_w = mount_pos + mount_rot @ np.asarray(probe_in_mount, dtype=np.float64)
        probe = scene.worldbody.add_body(name="probe", pos=probe_pos_w.tolist())
        probe.add_geom(
            name="probe_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.002, 0.0, 0.0],
            contype=0 if explicit_pair_only else 1,
            conaffinity=2 if explicit_pair_only else 15,
        )
        if explicit_pair_only:
            add_tactile_contact_pairs(
                scene,
                "probe_geom",
                left_sensor="soft_dome",
                right_sensor=None,
                prefix="gripper/",
            )
        model = scene.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        raw_local, ncon = _raw_pad_net_force_local(
            model,
            data,
            "gripper/left_pad_collision",
            "gripper/left_pad_center",
            other_geom_id=model.geom("probe_geom").id,
        )
        assert ncon >= 1 and float(np.linalg.norm(raw_local)) > 0.1

        wrench_pad = TactileWrenchReader(
            model,
            left_sensor="soft_dome",
            right_sensor=None,
            prefix="gripper/",
            frame="pad_center",
            target_geoms="probe_geom",
        ).read(data)["left"]
        wrench_ft = TactileWrenchReader(
            model,
            left_sensor="soft_dome",
            right_sensor=None,
            prefix="gripper/",
            frame="ft_sensor",
            target_geoms="probe_geom",
        ).read(data)["left"]
        force_only = TactileForceReader(
            model,
            left_sensor="soft_dome",
            right_sensor=None,
            prefix="gripper/",
            target_geoms="probe_geom",
        ).read(data)["left"]
        assert wrench_pad is not None and wrench_ft is not None and force_only is not None
        return raw_local, wrench_pad, wrench_ft, force_only, mount_rot

    # 1. 手指侧面压入 0.2 mm（位于球体赤道 z=-8.3 mm，非硅胶球冠区）：原始球体受侧向力，但读数必须为零。
    _, wp_side, wf_side, f_side, _ = _run_probe((0.0, 0.0138, -0.0083), explicit_pair_only=False)
    np.testing.assert_allclose(wp_side, 0.0, atol=1e-15)
    np.testing.assert_allclose(wf_side, 0.0, atol=1e-15)
    np.testing.assert_allclose(f_side, 0.0, atol=1e-15)

    # 2. 显式配对下接触后半球顶点（z=-20.3 mm）与底座圆柱高度处（z=-4.8 mm，深度 8.5 mm > 7.5 mm）：均须过滤。
    for non_cap_pos in ((0.0, 0.0, -0.0221), (0.0, 0.01325, -0.0048)):
        _, wp_nc, wf_nc, f_nc, _ = _run_probe(non_cap_pos, explicit_pair_only=True)
        np.testing.assert_allclose(wp_nc, 0.0, atol=1e-15)
        np.testing.assert_allclose(wf_nc, 0.0, atol=1e-15)
        np.testing.assert_allclose(f_nc, 0.0, atol=1e-15)

    # 3. 接触前球冠近边缘区域（z=-3.0 mm，深度 6.7 mm < 7.5 mm，极角约 64°、cosθ≈0.44 < 0.5）：完整保留。
    r_sphere = 0.012
    dz = -0.0030 - (-0.0083)
    r_xy = float(np.sqrt(r_sphere**2 - dz**2))
    dist_center = r_sphere + 0.002 - 0.0003
    rim_probe = (0.0, dist_center * (r_xy / r_sphere), -0.0083 + dist_center * (dz / r_sphere))
    raw_rim, wp_rim, wf_rim, f_rim, _ = _run_probe(rim_probe, explicit_pair_only=True)
    assert raw_rim[2] > 0.1
    np.testing.assert_allclose(wp_rim[:3], raw_rim, atol=1e-12)
    np.testing.assert_allclose(wf_rim[:3], raw_rim, atol=1e-12)
    np.testing.assert_allclose(f_rim[0], raw_rim, atol=1e-12)
    assert wf_rim[3] - wp_rim[3] == pytest.approx(0.0075 * wp_rim[1], abs=1e-12)
    assert wf_rim[4] - wp_rim[4] == pytest.approx(-0.0075 * wp_rim[0], abs=1e-12)


def test_custom_box_pad_wrench_ft_sensor_keeps_front_sensing_face(monkeypatch):
    """验证自定义盒式 pad_wrench 切换 frame='ft_sensor' 时仍以 pad_center 判定前感应面并过滤背面接触。"""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0.0, 0.0, 0.0]
    pad_body = spec.worldbody.add_body(name="custom_pad_body")
    pad_body.add_geom(
        name="custom_pad_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.010, 0.010, 0.003],
    )
    pad_body.add_site(
        name="custom_pad_center",
        pos=[0.0, 0.0, 0.003],
        quat=[0.0, 1.0, 0.0, 0.0],
        size=[0.0005, 0.0, 0.0],
    )
    pad_body.add_site(
        name="custom_ft_sensor",
        pos=[0.0, 0.0, -0.003],
        quat=[0.0, 1.0, 0.0, 0.0],
        size=[0.0005, 0.0, 0.0],
    )
    # 正面偏心接触探针（+Z 感应面，沿 X/Y 偏置以同时校验力臂平移）
    front_probe = spec.worldbody.add_body(name="front_probe", pos=[0.002, -0.001, 0.0047])
    front_probe.add_joint(name="front_x", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1.0, 0.0, 0.0])
    front_probe.add_geom(
        name="front_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        mass=0.05,
    )
    # 背面干扰探针（-Z 背面，位于 ft_sensor 侧，必须被过滤）
    back_probe = spec.worldbody.add_body(name="back_probe", pos=[0.0, 0.0, -0.0047])
    back_probe.add_joint(name="back_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, 0.0, 1.0])
    back_probe.add_geom(
        name="back_probe_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.002, 0.0, 0.0],
        mass=0.05,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qfrc_applied[0] = 0.5
    data.qfrc_applied[1] = 2.0
    mujoco.mj_step(model, data, nstep=20)

    custom_layout = {
        "left": {
            "mode": "pad_wrench",
            "pad_geom_name": "custom_pad_geom",
            "site_name": "custom_pad_center",
            "base_site_name": "custom_ft_sensor",
            "site_quat_in_sensor_mount_wxyz": [0.0, 1.0, 0.0, 0.0],
        },
        "right": None,
    }
    monkeypatch.setattr(tactile, "get_tactile_layout", lambda *a, **kw: custom_layout)

    raw_front, n_front = _raw_pad_net_force_local(
        model,
        data,
        "custom_pad_geom",
        "custom_pad_center",
        other_geom_id=model.geom("front_probe_geom").id,
    )
    raw_back, n_back = _raw_pad_net_force_local(
        model,
        data,
        "custom_pad_geom",
        "custom_pad_center",
        other_geom_id=model.geom("back_probe_geom").id,
    )
    assert n_front >= 1 and raw_front[2] > 0.5
    assert n_back >= 1 and abs(raw_back[2]) > 0.5

    w_pad = TactileWrenchReader(
        model, left_sensor="custom_box", right_sensor=None, frame="pad_center"
    ).read(data)["left"]
    w_ft = TactileWrenchReader(
        model, left_sensor="custom_box", right_sensor=None, frame="ft_sensor"
    ).read(data)["left"]
    force_reader = TactileForceReader(model, left_sensor="custom_box", right_sensor=None)
    f_only = force_reader.read(data)["left"]
    w_ft_via_force = force_reader.read_wrench(data, frame="ft_sensor")["left"]

    assert (
        w_pad is not None and w_ft is not None and f_only is not None and w_ft_via_force is not None
    )
    np.testing.assert_allclose(w_pad[:3], raw_front, atol=1e-11)
    np.testing.assert_allclose(w_ft[:3], raw_front, atol=1e-11)
    np.testing.assert_allclose(f_only[0], raw_front, atol=1e-11)
    np.testing.assert_allclose(w_ft_via_force, w_ft, atol=1e-15)
    # pad_center (z=+3 mm) 相对 ft_sensor (z=-3 mm) 在局部系下为 (0, 0, -0.006)
    assert w_ft[3] - w_pad[3] == pytest.approx(0.006 * w_pad[1], abs=1e-12)
    assert w_ft[4] - w_pad[4] == pytest.approx(-0.006 * w_pad[0], abs=1e-12)
    assert w_ft[5] == pytest.approx(w_pad[5], abs=1e-12)


def test_add_tactile_contact_pairs_validates_finite_and_domain_params(monkeypatch):
    """验证 add_tactile_contact_pairs 拒绝显式与 YAML 中的 NaN/Inf、布尔值及非法形状/范围参数。"""
    invalid_cases: list[tuple[dict[str, object], str]] = [
        ({"condim": True}, "condim"),
        ({"condim": 3.0}, "condim"),
        ({"condim": 5}, "condim"),
        ({"friction_coefficient": float("nan")}, "friction_coefficient"),
        ({"friction_coefficient": float("inf")}, "friction_coefficient"),
        ({"friction_coefficient": True}, "friction_coefficient"),
        ({"torsional_friction": float("nan")}, "torsional_friction"),
        ({"torsional_friction": float("inf")}, "torsional_friction"),
        ({"rolling_friction": float("nan")}, "rolling_friction"),
        ({"rolling_friction": float("-inf")}, "rolling_friction"),
        ({"solref": (float("nan"), -10.0)}, "solref"),
        ({"solref": (-1200.0, float("inf"))}, "solref"),
        ({"solref": (-1200.0,)}, "solref"),
        ({"solref": (-1200.0, -10.0, 0.0)}, "solref"),
        ({"solref": (True, -10.0)}, "solref"),
        ({"solimp": (float("nan"), 0.95, 0.002, 0.5, 2.0)}, "solimp"),
        ({"solimp": (0.75, float("inf"), 0.002, 0.5, 2.0)}, "solimp"),
        ({"solimp": (0.75, 0.95, 0.002)}, "solimp"),
        ({"solimp": (1.2, 0.95, 0.002, 0.5, 2.0)}, "solimp"),
        ({"solimp": (0.75, 0.95, -0.001, 0.5, 2.0)}, "solimp"),
        ({"solimp": (0.75, 0.95, 0.002, 1.5, 2.0)}, "solimp"),
        ({"solimp": (0.75, 0.95, 0.002, 0.5, 0.5)}, "solimp"),
    ]
    for kwargs, match in invalid_cases:
        scene = _attach_gripper_and_box(left_sensor="soft_dome", right_sensor=None)
        with pytest.raises(ValueError, match=match):
            add_tactile_contact_pairs(
                scene,
                "cube/target_cube_geom",
                left_sensor="soft_dome",
                right_sensor=None,
                prefix="gripper/",
                **kwargs,  # type: ignore[arg-type]
            )

    # 校验 1D numpy 数组作为合法 solref/solimp 输入被正常接受。
    ok_scene = _attach_gripper_and_box(left_sensor="soft_dome", right_sensor=None)
    added = add_tactile_contact_pairs(
        ok_scene,
        "cube/target_cube_geom",
        left_sensor="soft_dome",
        right_sensor=None,
        prefix="gripper/",
        solref=np.array([-4800.0, -24.0]),  # type: ignore[arg-type]
        solimp=np.array([0.75, 0.97, 0.002, 0.5, 2.0]),  # type: ignore[arg-type]
    )
    assert len(added) == 1

    # 校验 YAML 默认值中的 NaN/Inf 同样被拦截。
    real_get_sensor_spec = tactile.get_sensor_spec
    for bad_key, bad_val in (
        ("friction_coefficient", float("nan")),
        ("torsional_friction", float("inf")),
        ("solimp", [0.75, float("nan"), 0.002, 0.5, 2.0]),
    ):

        def _bad_spec(name: str, _k: str = bad_key, _v: object = bad_val):
            spec_copy = dict(real_get_sensor_spec(name))
            contact = dict(spec_copy["contact"])
            contact[_k] = _v
            spec_copy["contact"] = contact
            return spec_copy

        monkeypatch.setattr(tactile, "get_sensor_spec", _bad_spec)
        bad_scene = _attach_gripper_and_box(left_sensor="soft_dome", right_sensor=None)
        with pytest.raises(ValueError, match=bad_key):
            add_tactile_contact_pairs(
                bad_scene,
                "cube/target_cube_geom",
                left_sensor="soft_dome",
                right_sensor=None,
                prefix="gripper/",
            )
