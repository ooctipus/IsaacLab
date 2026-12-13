# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.devices.device_base import DevicesCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass, replace

from .stack_joint_pos_env_cfg import GalbotLeftArmCubeStackEnvCfg
from .stack_visuomotor_env_cfg import GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg


def _configure_left_arm(cfg: GalbotLeftArmCubeStackEnvCfg, relative: bool) -> None:
    # Keep the authored joint stiffness. With the authored damping the arm misses the IK targets; 1e3 settles it.
    actuators = cfg.scene.robot.actuators
    cfg.scene.robot = replace(
        cfg.scene.robot,
        actuators={**actuators, "left_arm": replace(actuators["left_arm"], stiffness=None, damping=1000.0)},
    )
    cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["left_arm_joint.*"],
        body_name="left_gripper_tcp_link",
        controller=DifferentialIKControllerCfg(
            command_type="pose", use_relative_mode=relative, ik_method="adaptive_dls", joint_limit_avoidance_gain=0.002
        ),
        scale=1.0,
    )
    if relative:
        cfg.teleop_devices = DevicesCfg(
            devices={
                "keyboard": Se3KeyboardCfg(pos_sensitivity=0.05, rot_sensitivity=0.05),
                "spacemouse": Se3SpaceMouseCfg(pos_sensitivity=0.05, rot_sensitivity=0.05),
            }
        )


@configclass
class IKGalbotLeftArmCubeStackEnvCfg(GalbotLeftArmCubeStackEnvCfg):
    """Left-arm Galbot stacking with end-effector pose control."""

    use_relative_mode: bool = True

    def __post_init__(self):
        super().__post_init__()
        _configure_left_arm(self, self.use_relative_mode)
        self.sim.dt = 1 / 60
        self.sim.render_interval = 6
        self.decimation = 3
        self.episode_length_s = 30.0


@configclass
class GalbotVisuomotorIKRelAbsGripperEnvCfg(GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg):
    """Relative pose commands and absolute finger positions for camera-based policy evaluation."""

    def __post_init__(self):
        super().__post_init__()
        _configure_left_arm(self, True)
        # The pose devices provide a binary gripper command, not an absolute finger position.
        self.teleop_devices = DevicesCfg()


@configclass
class GalbotVisuomotorIKRelEnvCfg(GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg):
    """Relative pose commands and a binary gripper for camera-based recording."""

    def __post_init__(self):
        super().__post_init__()
        _configure_left_arm(self, True)
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["left_gripper_.*_joint"],
            open_command_expr={"left_gripper_.*_joint": 0.035},
            close_command_expr={"left_gripper_.*_joint": 0.0},
        )
