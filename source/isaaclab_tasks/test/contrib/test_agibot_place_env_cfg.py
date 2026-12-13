# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Agibot place environment backend compatibility."""

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.assets import RigidObjectCfg
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.contrib.place.config.agibot.place_toy2box_ik_rel_env_cfg import IKAgibotPlaceToy2BoxEnvCfg
from isaaclab_tasks.contrib.place.config.agibot.place_upright_mug_ik_rel_env_cfg import (
    IKAgibotPlaceUprightMugEnvCfg,
)


@pytest.mark.parametrize(
    ("env_cfg_cls", "expected_objects"),
    (
        (IKAgibotPlaceToy2BoxEnvCfg, {"toy_truck", "box"}),
        (IKAgibotPlaceUprightMugEnvCfg, {"mug"}),
    ),
    ids=("toy2box", "mug"),
)
def test_agibot_place_scene_contains_only_task_objects(env_cfg_cls, expected_objects) -> None:
    """Place tasks should spawn only their manipulated objects, without stacking cubes."""
    env_cfg = env_cfg_cls()
    rigid_objects = {name for name, cfg in vars(env_cfg.scene).items() if isinstance(cfg, RigidObjectCfg)}

    assert rigid_objects == expected_objects


@pytest.mark.parametrize("env_cfg_cls", (IKAgibotPlaceToy2BoxEnvCfg, IKAgibotPlaceUprightMugEnvCfg))
def test_agibot_accepts_newton_visualizer_with_ovphysx(env_cfg_cls) -> None:
    """Both placement tasks support NewtonGL visualization with OVPhysX."""
    env_cfg = env_cfg_cls()
    env_cfg.sim.physics = OvPhysxCfg()
    env_cfg.sim.visualizer_cfgs = VisualizerCfg(headless=True, backend=NewtonGLBackendCfg())

    env_cfg.validate_config()


def test_agibot_rejects_newton_physics_for_incompatible_collision_mesh() -> None:
    """Newton physics should report the remaining asset collision-mesh limitation."""
    env_cfg = IKAgibotPlaceToy2BoxEnvCfg()
    env_cfg.sim.physics = NewtonCfg()
    env_cfg.sim.visualizer_cfgs = VisualizerCfg(headless=True, backend=NewtonGLBackendCfg())

    with pytest.raises(ValueError, match=r"generated convex collision mesh.*physics=ovphysx"):
        env_cfg.validate_config()
