* Fixed :obj:`~isaaclab_assets.robots.agibot.AGIBOT_A2D_CFG` kicking the hand at every reset and sagging under a zero
  relative-pose action: the gripper follower joints start where the open driver holds them, robot gravity is off as
  in the differential-IK Franka configuration, and the arm drives are critically damped instead of undamped.
