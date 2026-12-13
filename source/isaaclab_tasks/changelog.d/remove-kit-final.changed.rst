* Renamed ``isaaclab_tasks.contrib.stack.config.galbot.stack_rmp_rel_env_cfg`` to ``stack_visuomotor_env_cfg``.
  :class:`~isaaclab_tasks.contrib.stack.config.galbot.stack_visuomotor_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`
  no longer reads the ``USE_RELATIVE_MODE`` environment variable and always uses keyboard and SpaceMouse
  teleoperation, the previous default.
* Replaced RMPflow with differential IK in the Galbot and AgiBot tasks, which are renamed:
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow`` to ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor`` to
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel-Abs-Gripper``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow`` to
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel``,
  ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow`` to ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel`` and
  ``IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow`` to ``IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel``. The AgiBot
  tasks run on OVPhysX only.
* Changed the H2 Sharpa and ``IsaacContrib-PickPlace-G1-InspireFTP-Abs`` tasks to run on OVPhysX.
