# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-component variant composition, cached resets, and policy contracts."""

import subprocess
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
import warp as wp
from scipy.spatial.transform import Rotation
from tensordict import TensorDict

from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab import cloner
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sim import SimulationContext, UsdFileCfg
from isaaclab.sim.utils import use_stage
from isaaclab.utils import math as math_utils

from isaaclab_tasks.contrib.nist.assembly_keypoints import SymmetryOffsets
from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.config.agents.models import MLPEncoder, SimBaModel
from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryEnvCfg
from isaaclab_tasks.contrib.nist.factory_variant_env import FactoryVariantEnv
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import FactoryVariantEnvCfg
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.mdp.observations import scene_point_cloud_b, target_asset_pose_in_root_asset_frame
from isaaclab_tasks.contrib.nist.utils import reset_state
from isaaclab_tasks.contrib.nist.utils.rigid_object_hasher import RigidObjectHasher
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg
from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator
from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab_tasks.utils.success_monitor import SuccessMonitorCfg


def test_static_and_variant_tasks_resolve_with_their_policy_inputs():
    """Both public task IDs remain usable, and play mode selects random starts."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, gymnasium, isaaclab_tasks; "
            "assert 'IsaacContrib-Factory-Variant-Franka' in gymnasium.registry; "
            "assert 'isaaclab_tasks.contrib.nist.factory_presets' not in sys.modules",
        ],
        check=True,
    )
    static, static_agent = resolve_task_config("IsaacContrib-Factory-Franka", "rsl_rl_cfg_entry_point", overrides=[])
    variant, variant_agent = resolve_task_config(
        "IsaacContrib-Factory-Variant-Franka", "rsl_rl_cfg_entry_point", play_mode=True, overrides=[]
    )
    assert type(static) is FactoryEnvCfg
    assert isinstance(variant, FactoryVariantEnvCfg)
    assert gym.spec("IsaacContrib-Factory-Variant-Franka").entry_point == (
        "isaaclab_tasks.contrib.nist.factory_variant_env:FactoryVariantEnv"
    )
    assert not hasattr(static.terminations, "solver_reset_required")
    assert variant.terminations.solver_reset_required.func == "isaaclab_newton.envs.mdp:SolverResetRequired"
    assert list(variant.rewards.__dict__)[-1] == "solver_reset_reward"
    assert len(variant.events.assembly_variants.params["variant_names"]) == 19
    assert len(variant.scene.fixed_asset.spawn.assets_cfg) == len(variant.scene.held_asset.spawn.assets_cfg) == 19
    assert not variant.scene.fixed_asset.spawn.static and not variant.scene.held_asset.spawn.static
    assert not variant.scene.clone_cfg.clone_combinations
    count = len(ASSEMBLY_VARIANTS)
    paired = variant.scene.clone_cfg.clone_strategy(np.ones(count**3), count)
    np.testing.assert_array_equal(paired, np.arange(count) * (count**2 + count + 1))
    assert static_agent.obs_groups == {"actor": ["policy"], "critic": ["policy"]}
    assert variant_agent.obs_groups == {"actor": ["policy", "perception"], "critic": ["policy", "perception"]}
    for group in variant_agent.obs_groups["actor"]:
        assert getattr(variant.observations, group) is not None
    reset = variant.events.reset_strategies.params["reset_term"]
    choice = reset.params["terms"]["reset_strategies"]
    assert list(choice.params["terms"]) == ["start_random"]
    assert variant.episode_length_s == 14.0
    assert variant.events.held_asset_material.mode == variant.events.fixed_asset_material.mode == "startup"
    assert list(variant.events.__dict__).index("held_asset_material") < list(variant.events.__dict__).index(
        "reset_strategies"
    )


def test_variant_recovers_nonfinite_step_outputs_and_initial_reset(monkeypatch):
    """The policy boundary retries bad worlds and leaves valid worlds' histories alone."""
    from isaaclab.envs import ManagerBasedRLEnv

    env = object.__new__(FactoryVariantEnv)
    env._is_closed = True
    calls = []
    env.scene = SimpleNamespace(num_envs=2, write_data_to_sim=lambda: calls.append("write"))
    env.sim = SimpleNamespace(device="cpu", forward=lambda: calls.append("forward"))
    env.reset_buf = torch.zeros(2, dtype=torch.bool)
    env._reset_idx = lambda ids: calls.append(("reset", ids.tolist()))
    env.observation_manager = SimpleNamespace(
        compute=lambda update_history: {"policy": torch.ones(2, 1), "perception": torch.ones(2, 1)}
    )
    observations = {"policy": torch.tensor([[float("nan")], [2.0]]), "perception": torch.ones(2, 1)}
    reward = torch.tensor([float("nan"), 2.0])
    terminated = torch.zeros(2, dtype=torch.bool)
    timeouts = torch.zeros(2, dtype=torch.bool)
    monkeypatch.setattr(
        ManagerBasedRLEnv, "step", lambda self, action: (observations, reward, terminated, timeouts, {})
    )
    result = env.step(torch.tensor([[float("nan")], [0.0]]))
    assert calls == [("reset", [0]), "write", "forward"]
    assert torch.isfinite(result[0]["policy"]).all() and torch.isfinite(result[1]).all()
    assert result[0]["policy"][1, 0] == 2.0 and result[1][1] == 2.0
    assert result[2].tolist() == [True, False] and result[3].tolist() == [False, False]

    calls.clear()
    monkeypatch.setattr(
        ManagerBasedRLEnv,
        "reset",
        lambda self, **kwargs: ({"policy": torch.tensor([[float("nan")], [2.0]]), "perception": torch.ones(2, 1)}, {}),
    )
    initial_obs, _ = env.reset()
    assert calls == [("reset", [0]), "write", "forward"]
    assert torch.isfinite(initial_obs["policy"]).all() and initial_obs["policy"][1, 0] == 2.0


def test_simba_point_cloud_encoder_trains_and_exports():
    """Point clouds contribute gradients, and exported inference matches the actor."""
    observations = TensorDict({"policy": torch.randn(4, 7), "perception": torch.randn(4, 45)}, batch_size=[4])
    model = SimBaModel(
        observations,
        {"actor": ["policy", "perception"]},
        "actor",
        output_dim=2,
        hidden_dim=16,
        obs_normalization=True,
        encoder_cfg={"perception": {"class_name": MLPEncoder, "hidden_dims": [16], "output_dim": 6}},
    )
    model.update_normalization(observations)
    output = model(observations)
    assert output.shape == (4, 2)
    output.square().mean().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    exported = torch.jit.script(model.as_jit())
    torch.testing.assert_close(exported(observations["policy"], observations["perception"]), output)


def test_point_cloud_sampling_preserves_checkpoint_order_and_observation_geometry(tmp_path, monkeypatch):
    """Variant insertions preserve prior samples, and observation meshes do not modify physics."""
    stage = Usd.Stage.CreateInMemory()
    geometry = Usd.Stage.CreateInMemory()
    for target, root, size, collider_count in (
        (stage, "/Parts/extra", 0.3, 1),
        (stage, "/Parts/small", 0.1, 1),
        (stage, "/Parts/compound", 0.2, 2),
        (stage, "/World/envs/env_0/Robot/tool", 4.0, 1),
        (geometry, "/Observation/tool", 1.0, 1),
    ):
        body = UsdGeom.Xform.Define(target, root)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        for index in range(collider_count):
            cube = UsdGeom.Cube.Define(target, f"{root}/collider_{index}")
            cube.CreateSizeAttr(size)
            cube.AddTranslateOp().Set((index * size, 0.0, 0.0))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    geometry_path = str(tmp_path / "observation.usda")
    geometry.GetRootLayer().Export(geometry_path)
    physical_layer = stage.GetRootLayer().ExportToString()
    with pytest.raises(ValueError, match="Explicit geometry sources require source_paths"):
        RigidObjectHasher(1, "/Observation/tool", stage=geometry)
    monkeypatch.setattr(SimulationContext, "instance", lambda: SimpleNamespace(get_clone_plan=lambda: None))

    def observe(names, sampling_order=None, seed=42, geometry_source=geometry_path):
        num_envs = len(names)
        plan = cloner.make_clone_plan(
            [
                RigidObjectCfg(
                    prim_path="/Parts", spawn=UsdFileCfg(usd_path="unused.usda", spawn_path=f"/Parts/{name}")
                )
                for name in names
            ],
            [(0,)],
            num_envs,
        )
        poses = wp.from_torch(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).repeat(num_envs, 1, 1), wp.transformf)
        asset = SimpleNamespace(
            cfg=SimpleNamespace(
                prim_path="/Parts",
                spawn=SimpleNamespace(spawn_paths=tuple(f"/Parts/{name}" for name in names)),
            ),
            num_mesh_variants=num_envs,
            mesh_variant_ids=SimpleNamespace(warp=wp.from_torch(torch.arange(num_envs, dtype=torch.int32))),
            data=SimpleNamespace(body_link_pose_w=SimpleNamespace(warp=poses)),
        )
        robot = SimpleNamespace(
            cfg=SimpleNamespace(prim_path="/World/envs/env_.*/Robot"),
            num_bodies=1,
            body_names=["tool"],
            data=SimpleNamespace(
                body_link_pose_w=SimpleNamespace(warp=poses),
                root_link_pose_w=SimpleNamespace(
                    warp=wp.from_torch(wp.to_torch(poses)[:, 0].contiguous(), wp.transformf)
                ),
            ),
        )
        env = SimpleNamespace(
            num_envs=num_envs,
            device="cpu",
            sim=SimpleNamespace(get_clone_plan=lambda: plan),
            scene={"fixed_asset": asset, "held_asset": asset, "robot": robot},
            event_manager=SimpleNamespace(
                get_term_cfg=lambda _: SimpleNamespace(func=SimpleNamespace(variant_names=names))
            ),
        )
        cfg = ObservationTermCfg(
            func=scene_point_cloud_b,
            params={
                "fixed_num_points": 16,
                "held_num_points": 16,
                "robot_num_points": 16,
                "flatten": False,
                "sampling_variant_order": sampling_order,
                "sampling_seed": seed,
                "robot_geometry_usd_path": geometry_source,
            },
        )
        term = scene_point_cloud_b(cfg, env)
        return term(env, **cfg.params).clone()

    with use_stage(stage):
        reference = observe(("small", "compound"))
        names = ("extra", "small", "compound")
        restored = observe(names, ("small", "compound", "extra"))
        torch.testing.assert_close(restored[1:], reference, rtol=0, atol=0)
        assert not torch.equal(observe(names)[1:, :32], reference[:, :32])
        assert not torch.equal(observe(names, ("small", "compound", "extra"), seed=43), restored)
        with pytest.raises(ValueError, match="full permutation"):
            observe(names, ("small", "small", "extra"))
        live_geometry = observe(names, geometry_source=None)

    # The pinned unit cube, not the physical four-meter cube, supplies robot surface points.
    torch.testing.assert_close(restored[:, 32:].abs().amax(dim=-1), torch.full((3, 16), 0.5), rtol=0, atol=1.0e-6)
    torch.testing.assert_close(live_geometry[:, 32:].abs().amax(dim=-1), torch.full((3, 16), 2.0), rtol=0, atol=1.0e-6)
    assert stage.GetRootLayer().ExportToString() == physical_layer


@pytest.mark.parametrize("num_variants, state_width", [(1, 13), (20, 14)])
def test_cached_reset_restores_variant_before_pose_and_preserves_input(num_variants, state_width):
    """Ordinary objects save only pose/velocity; variant ID is restored before those fields."""
    calls = []

    class Asset:
        num_mesh_variants = num_variants
        root_view = SimpleNamespace(is_fixed_base=False)
        data = SimpleNamespace(root_state_w=SimpleNamespace(torch=torch.arange(26).float().reshape(2, 13)))

        @property
        def mesh_variant_ids(self):
            if num_variants == 1:
                raise NotImplementedError("This ordinary object does not support runtime variant selection.")
            return SimpleNamespace(torch=torch.tensor([2, 7], dtype=torch.int32))

        def write_mesh_variant_to_sim(self, variant_ids, env_ids):
            calls.append(("mesh", variant_ids.clone(), env_ids.clone()))

        def write_root_link_pose_to_sim_index(self, *, root_pose, env_ids):
            calls.append(("pose", root_pose.clone(), env_ids.clone()))

        def write_root_com_velocity_to_sim_index(self, *, root_velocity, env_ids):
            calls.append(("velocity", root_velocity.clone(), env_ids.clone()))

    asset = Asset()
    origins = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={"part": asset}, env_origins=origins),
    )
    cfg = EventTermCfg(
        func=variant_reset_accumulator,
        mode="reset",
        params={
            "reset_assets": ["part"],
            "acceptance_conditions": {},
            "state_table_size": 4,
            "success_monitor_cfg": SuccessMonitorCfg(),
            "sampling": SamplerCfg(),
        },
    )
    accumulator = variant_reset_accumulator(cfg, env)
    assert accumulator.state_data.shape == (4, state_width)
    ids = torch.tensor([1, 0])
    packed = reset_state.get_reset_state(env, ids, ["part"], is_relative=True)
    assert packed.shape == (2, state_width)
    if num_variants > 1:
        torch.testing.assert_close(packed[:, 0], torch.tensor([7.0, 2.0]))
    torch.testing.assert_close(packed[:, -13:-10], asset.data.root_state_w.torch[ids, :3] - origins[ids])
    original = packed.clone()
    reset_state.set_reset_state(env, packed, ids, ["part"], is_relative=True)
    assert [call[0] for call in calls] == (["mesh"] if num_variants > 1 else []) + ["pose", "velocity"]
    if num_variants > 1:
        torch.testing.assert_close(calls[0][1], torch.tensor([7, 2], dtype=torch.int32))
    torch.testing.assert_close(calls[-2][1], asset.data.root_state_w.torch[ids, :7])
    torch.testing.assert_close(calls[-1][1], asset.data.root_state_w.torch[ids, 7:])
    torch.testing.assert_close(packed, original)


@pytest.mark.parametrize("name", ["gear_mesh_small", "gear_mesh_medium", "gear_mesh_large"])
def test_gear_profile_reaches_assembled_and_entry_poses(name):
    variant = next(variant for variant in ASSEMBLY_VARIANTS if variant.name == name)
    segment = variant.profile.segments[0]
    profile = AssemblyProfile(variant.profile)
    assembled, _ = profile.sample((0.0, 0.0), 1, "cpu")
    entry, _ = profile.sample((1.0, 1.0), 1, "cpu")
    torch.testing.assert_close(assembled[0], torch.tensor(segment.start_pose.pos))
    torch.testing.assert_close(entry[0], torch.tensor(segment.start_pose.pos) + torch.tensor(segment.distance))


@pytest.mark.parametrize("fraction", [0.2, 0.4, 0.7])
def test_bnc_profile_turns_then_withdraws(fraction):
    """The bayonet turns 90 degrees before withdrawing along its authored pose."""
    variant = next(variant for variant in ASSEMBLY_VARIANTS if variant.name == "bnc")
    twist, withdrawal = variant.profile.segments
    position, orientation = AssemblyProfile(variant.profile).sample((fraction, fraction), 1, "cpu")
    segment = twist if fraction <= twist.fraction[1] else withdrawal
    progress = (fraction - segment.fraction[0]) / (segment.fraction[1] - segment.fraction[0])
    expected_position = torch.lerp(torch.tensor(segment.start_pose.pos), torch.tensor(segment.end_pose.pos), progress)
    angle = torch.tensor([fraction / twist.fraction[1] * torch.pi / 2 if segment is twist else torch.pi / 2])
    expected_orientation = math_utils.quat_mul(
        torch.tensor([twist.start_pose.quat]),
        math_utils.quat_from_euler_xyz(torch.zeros_like(angle), torch.zeros_like(angle), angle),
    )
    torch.testing.assert_close(position[0], expected_position, atol=1.0e-7, rtol=0)
    assert math_utils.quat_error_magnitude(orientation, expected_orientation).item() < 1.0e-4


@pytest.mark.parametrize("env_ids", [slice(None), slice(1, 4, 2), slice(3, 1), torch.tensor([3, 0])])
def test_reset_selectors_preserve_unselected_states_and_monitor_only_completed_attempts(env_ids, monkeypatch):
    """Partial or empty resets must not overwrite other environments or record nonexistent attempts."""
    progress = SimpleNamespace(is_success=torch.tensor([True, False, True, False]))
    env = SimpleNamespace(
        num_envs=4,
        device="cpu",
        scene=SimpleNamespace(_articulations={}, _rigid_objects={}),
        extras={},
        termination_manager=SimpleNamespace(
            get_term_cfg=lambda _: SimpleNamespace(func=progress),
            _term_names=["abnormal"],
            _term_name_to_term_idx={"abnormal": 0},
            _last_episode_dones=torch.tensor([[False], [False], [True], [False]]),
        ),
    )
    cfg = EventTermCfg(
        func=variant_reset_accumulator,
        mode="reset",
        params={
            "reset_assets": [],
            "acceptance_conditions": {},
            "state_table_size": 4,
            "success_monitor_cfg": SuccessMonitorCfg(),
            "sampling": SamplerCfg(),
            "monitor_exclude_terms": ["abnormal"],
        },
    )
    accumulator = variant_reset_accumulator(cfg, env)
    accumulator.precollecting_phase = False
    accumulator.sampled_slots[:] = torch.tensor([3, -1, 2, 1])
    accumulator.state_cell_indices[:] = torch.arange(4)
    accumulator._sampler = object()
    updates, restores = [], []
    accumulator.success_monitor = SimpleNamespace(
        success_update=lambda slots, successes: updates.append((slots, successes))
    )
    monkeypatch.setattr(accumulator, "_sample_marginally_balanced", lambda n: (torch.ones(4) / 4, torch.arange(n)))
    monkeypatch.setattr(reset_state, "set_reset_state", lambda env, states, ids, *args, **kwargs: restores.append(ids))
    before = accumulator.sampled_slots.clone()
    selected = torch.arange(4)[env_ids]
    eligible = selected[(before[selected] >= 0) & ~env.termination_manager._last_episode_dones[selected, 0]]
    accumulator(env, env_ids, **cfg.params)
    expected = before.clone()
    expected[selected] = torch.arange(len(selected))
    torch.testing.assert_close(accumulator.sampled_slots, expected)
    assert len(restores) == int(bool(len(selected)))
    if len(selected):
        torch.testing.assert_close(restores[0], selected)
    assert len(updates) == int(bool(len(eligible)))
    if len(eligible):
        torch.testing.assert_close(updates[0][0], before[eligible])
        torch.testing.assert_close(updates[0][1], progress.is_success[eligible])


def _variant_context(ids):
    fixed = SimpleNamespace(
        num_mesh_variants=len(ASSEMBLY_VARIANTS),
        mesh_variant_ids=SimpleNamespace(torch=ids, warp=wp.from_torch(ids)),
    )
    held = SimpleNamespace(num_mesh_variants=len(ASSEMBLY_VARIANTS))
    env = SimpleNamespace(
        device="cpu", num_envs=len(ids), scene={"fixed_asset": fixed, "held_asset": held, "nistboard": None}
    )
    cfg = EventTermCfg(
        func=AssemblyVariantContext,
        mode="startup",
        params={
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "variant_names": ASSEMBLY_VARIANT_NAMES,
        },
    )
    return AssemblyVariantContext(cfg, env), fixed, held


def test_mating_observation_minimizes_frame_distance_over_every_asset_symmetry() -> None:
    """Compare every catalog symmetry with independent six-point rigid alignment, including free axial rotation."""
    rng = np.random.default_rng(83)

    def matrix(pose):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        value[:3, 3] = pose[:3]
        return value

    def axial_rotation(origin, axis, angle):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        value[:3, 3] = origin - value[:3, :3] @ origin
        return value

    variant_ids, queries, groups, free_axes = [], [], [], []
    equivalent_rows = []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        group = np.stack([matrix(pose) for pose in variant.insertion_keypoint.offsets_group().numpy()])
        free = next(
            (
                (np.asarray(entry.origin.pos), Rotation.from_quat(entry.origin.quat).apply(axis))
                for entry in variant.insertion_keypoint.offsets
                if isinstance(entry, SymmetryOffsets)
                for axis, angles in entry.axis_angles
                if not angles
            ),
            None,
        )
        groups.append(group)
        free_axes.append(free)
        base = np.eye(4)
        base[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        base[:3, 3] = rng.uniform(-0.025, 0.025, 3)
        equivalent = [base @ candidate @ np.linalg.inv(group[0]) for candidate in group]
        if free is not None:
            equivalent.extend(base @ axial_rotation(*free, angle) for angle in (0.37, 2.1, 4.7))
        first = len(queries)
        equivalent_rows.append(slice(first, first + len(equivalent)))
        random_queries = []
        for _ in range(5):
            query = np.eye(4)
            query[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            query[:3, 3] = rng.uniform(-0.05, 0.05, 3)
            random_queries.append(query)
        queries.extend(equivalent + random_queries)
        variant_ids.extend([variant_id] * (len(equivalent) + len(random_queries)))

    context, fixed, held = _variant_context(ids=torch.tensor(variant_ids, dtype=torch.int32))
    count = len(queries)
    fixed_world = np.repeat(np.eye(4)[None], count, axis=0)
    fixed_world[:, :3, :3] = Rotation.random(count, random_state=rng).as_matrix()
    fixed_world[:, :3, 3] = rng.uniform(-1, 1, (count, 3))
    goals = [matrix(AssemblyProfile(v.profile).assembled_offset.pose) for v in ASSEMBLY_VARIANTS]
    held_world = np.stack([fixed_world[i] @ goals[v] @ queries[i] for i, v in enumerate(variant_ids)])
    for asset, values in ((fixed, fixed_world), (held, held_world)):
        poses = torch.tensor(
            np.concatenate((values[:, :3, 3], Rotation.from_matrix(values[:, :3, :3]).as_quat()), -1),
            dtype=torch.float32,
        )
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(poses[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        extras={},
        scene={"fixed_asset": fixed, "held_asset": held},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={"context": "assembly_variants", "target_asset_cfg": SceneEntityCfg("held_asset")},
    )
    observation = cfg.func(cfg, env)(env, **cfg.params).numpy()

    measured = []
    for row, (variant_id, query) in enumerate(zip(variant_ids, queries)):
        variant = ASSEMBLY_VARIANTS[variant_id]
        anchors = np.concatenate((np.eye(3), -np.eye(3))) * variant.insertion_keypoint.frame_radius
        candidates = []
        for candidate in groups[variant_id]:
            if (free := free_axes[variant_id]) is not None:
                origin, axis = free
                source = anchors @ candidate[:3, :3].T + candidate[:3, 3] - origin
                target = (anchors - query[:3, 3] - query[:3, :3] @ origin) @ query[:3, :3]
                perpendicular = source - np.outer(source @ axis, axis)
                angle = np.arctan2(np.sum(np.cross(axis, source) * target), np.sum(perpendicular * target))
                candidate = axial_rotation(origin, axis, angle) @ candidate
            pose = query @ candidate
            candidates.append(anchors @ pose[:3, :3].T + pose[:3, 3])
        candidates = np.stack(candidates)
        expected_costs = np.square(candidates - anchors).sum(-1).mean(-1)
        tip = matrix(variant.fixed_tip.pose)
        observed = np.linalg.inv(goals[variant_id]) @ tip @ matrix(observation[row])
        points = anchors @ observed[:3, :3].T + observed[:3, 3]
        cost = np.square(points - anchors).sum(-1).mean()
        np.testing.assert_allclose(cost, expected_costs.min(), rtol=3e-5, atol=3e-9, err_msg=variant.name)
        assert np.square(candidates - points).sum(-1).mean(-1).min() < 3e-10, variant.name
        measured.append(cost)
    for rows in equivalent_rows:
        np.testing.assert_allclose(
            measured[rows], np.full(rows.stop - rows.start, measured[rows.start]), rtol=3e-5, atol=3e-9
        )


def test_current_asset_success_at_every_declared_equivalent_pose() -> None:
    """All 19 mating geometries accept their assembled symmetries and reject a 10 mm displacement."""
    from isaaclab_tasks.contrib.nist.mdp.terminations import variant_progress_context

    ids, poses = [], []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        goal = AssemblyProfile(variant.profile).assembled_offset
        goal_matrix = np.eye(4)
        goal_matrix[:3, :3] = Rotation.from_quat(goal.quat).as_matrix()
        goal_matrix[:3, 3] = goal.pos
        seating = np.eye(4)
        if variant.seating_face_height is not None:
            seating[2, 3] = variant.seating_face_height - variant.held_align.pos[2]
        for candidate in variant.insertion_keypoint.offsets_group().numpy():
            frame = np.eye(4)
            frame[:3, :3] = Rotation.from_quat(candidate[3:]).as_matrix()
            frame[:3, 3] = candidate[:3]
            pose = goal_matrix @ seating @ np.linalg.inv(frame)
            poses.append(np.concatenate((pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())))
            ids.append(variant_id)
    context, fixed, held = _variant_context(ids=torch.tensor(ids, dtype=torch.int32))
    held_pose = torch.tensor(np.asarray(poses), dtype=torch.float32)
    fixed_pose = torch.zeros_like(held_pose)
    fixed_pose[:, 6] = 1.0
    for asset, pose in ((fixed, fixed_pose), (held, held_pose)):
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(pose[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        extras={},
        scene={"held_asset": held, "fixed_asset": fixed},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = SimpleNamespace(
        params={
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "success_threshold": 0.001,
        }
    )
    progress = variant_progress_context(cfg, env)
    progress(env, **cfg.params)
    assert progress.is_success.all(), [
        ASSEMBLY_VARIANTS[ids[i]].name for i in (~progress.is_success).nonzero().flatten()
    ]
    held_pose[:, 0] += 0.01
    progress(env, **cfg.params)
    assert not progress.is_success.any()
