# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

##
# Register Gym environments.
##

##
# Agibot Right Arm: place toy2box task, with IK
##
gym.register(
    id="IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_toy2box_ik_rel_env_cfg:IKAgibotPlaceToy2BoxEnvCfg",
    },
    disable_env_checker=True,
)

##
# Agibot Left Arm: place upright mug task, with IK
##
gym.register(
    id="IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.place_upright_mug_ik_rel_env_cfg:IKAgibotPlaceUprightMugEnvCfg",
    },
    disable_env_checker=True,
)
