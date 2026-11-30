# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Native variant selection and reset-bank physical property regressions."""

from isaaclab_newton.physics import NewtonCfg

from isaaclab.sim import SimulationCfg
from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(SimulationCfg(physics=NewtonCfg()))

from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.test.utils import DeviceScope, test_devices

from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.factory_variant_env_cfg import FactoryVariantEnvCfg
from isaaclab_tasks.contrib.nist.factory_variant_scene_cfg import FactoryVariantSceneCfg
from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state, set_reset_state

pytestmark = [pytest.mark.integration, pytest.mark.kitless]


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_board_variant_and_bank_restore_keep_per_environment_contact_materials(device):
    scene_cfg = InteractiveSceneCfg(num_envs=2, env_spacing=2.0)
    scene_cfg.nistboard = FactoryVariantSceneCfg().nistboard.replace(
        spawn=sim_utils.MultiAssetSpawnerCfg(
            static=False,
            assets_cfg=[
                sim_utils.MeshCuboidCfg(
                    size=(width, 0.2, 0.03),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                )
                for width in (0.2, 0.3)
            ],
        )
    )
    cfg = SimulationCfg(device=device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False)))
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(scene_cfg)
        sim.register_interactive_scene(scene)
        sim.reset()

        board = scene["nistboard"]
        model = sim.backend_manager.backend.model
        friction = wp.to_torch(board.root_view.get_attribute("shape_material_mu", model))
        restitution = wp.to_torch(board.root_view.get_attribute("shape_material_restitution", model))
        for row, (mu, bounce) in enumerate(((0.36, 0.05), (0.49, 0.1))):
            friction[row].fill_(mu)
            restitution[row].fill_(bounce)
        expected_friction, expected_restitution = friction.clone(), restitution.clone()

        rows = torch.arange(2, dtype=torch.int32, device=device)
        names = ("nistboard",)
        env = SimpleNamespace(scene=scene)
        bank = get_reset_state(env, rows, names)
        initial_ids = board.mesh_variant_ids.torch.clone()
        swapped_ids = 1 - initial_ids
        board.write_mesh_variant_to_sim(swapped_ids, rows)
        torch.testing.assert_close(board.mesh_variant_ids.torch, swapped_ids)
        torch.testing.assert_close(friction, expected_friction)
        torch.testing.assert_close(restitution, expected_restitution)

        set_reset_state(env, bank[1:], rows[1:], names)
        torch.testing.assert_close(board.mesh_variant_ids.torch, torch.stack((swapped_ids[0], initial_ids[1])))
        torch.testing.assert_close(friction, expected_friction)
        torch.testing.assert_close(restitution, expected_restitution)


@pytest.mark.parametrize("device", test_devices(DeviceScope.DEFAULT_CUDA))
def test_mass_randomization_follows_held_variant_after_bank_restore(device):
    """Nut floors follow swapped meshes, while other assets still sample below nominal mass."""
    torch.manual_seed(42)
    scene_cfg = InteractiveSceneCfg(num_envs=128, env_spacing=2.0)
    factory_scene = FactoryVariantSceneCfg()
    # Simple geometry exercises the real variant and inertia writes without loading the full task.
    for name in ("fixed_asset", "held_asset"):
        setattr(
            scene_cfg,
            name,
            getattr(factory_scene, name).replace(
                spawn=sim_utils.MultiAssetSpawnerCfg(
                    static=False,
                    assets_cfg=[
                        sim_utils.MeshCuboidCfg(
                            size=(0.01 + i * 0.001, 0.02, 0.03),
                            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                            mass_props=sim_utils.MassPropertiesCfg(mass=variant.held_asset.spawn.mass_props.mass),
                        )
                        for i, variant in enumerate(ASSEMBLY_VARIANTS)
                    ],
                ),
            ),
        )
    cfg = SimulationCfg(device=device, physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(use_mujoco_contacts=False)))
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        sim._app_control_on_stop_handle = None
        scene = InteractiveScene(scene_cfg)
        sim.register_interactive_scene(scene)
        sim.reset()
        env = SimpleNamespace(scene=scene, sim=sim, device=device, num_envs=scene.num_envs)
        event_cfg = FactoryVariantEnvCfg().events.variant_properties
        randomize = event_cfg.func(event_cfg, env)
        model = sim.backend_manager.backend.model
        held = scene["held_asset"]
        bodies = wp.to_torch(held._variant_body_indices).long()
        mass = wp.to_torch(model.body_mass)
        inertia = wp.to_torch(model.body_inertia)
        inv_mass = wp.to_torch(model.body_inv_mass)
        inv_inertia = wp.to_torch(model.body_inv_inertia)
        rows = torch.arange(scene.num_envs, dtype=torch.int32, device=device)
        selected = rows[1::2]
        selected_bodies = bodies[selected.long()]
        nut_names = {f"nut_thread_m{size}" for size in (4, 8, 12, 16)}
        for variant_id, name in enumerate(ASSEMBLY_VARIANT_NAMES):
            held.write_mesh_variant_to_sim(torch.full_like(rows, variant_id), rows)
            bank = get_reset_state(env, rows, ("held_asset",))
            held.write_mesh_variant_to_sim(torch.full_like(rows, (variant_id + 1) % len(ASSEMBLY_VARIANTS)), rows)
            set_reset_state(env, bank, rows, ("held_asset",))
            nominal = mass[bodies].clone()
            initial_inertia = inertia[bodies].clone()
            initial_inv_inertia = inv_inertia[bodies].clone()
            # The fixed object deliberately retains a different mix of variants.
            randomize.apply(selected, held_only=bool(variant_id % 2))
            scale = mass[selected_bodies] / nominal[selected.long()]
            floor = 1.0 if name in nut_names else 0.25
            assert bool(((scale >= floor) & (scale <= 4.0)).all()), name
            if name not in nut_names:
                assert bool((scale < 1.0).any()), name
            torch.testing.assert_close(mass[bodies[::2]], nominal[::2])
            torch.testing.assert_close(inv_mass[selected_bodies], mass[selected_bodies].reciprocal())
            torch.testing.assert_close(inertia[selected_bodies], initial_inertia[1::2] * scale[:, None, None])
            torch.testing.assert_close(inv_inertia[selected_bodies], initial_inv_inertia[1::2] / scale[:, None, None])
