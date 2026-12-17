* Added :class:`~isaaclab_neural.physics.NeDOSolverCfg` to run a trained reduced NeDO optimizer
  through Isaac Lab's Newton solver lifecycle, with optional BF16 inference, configurable learned iterations and CUDA graph capture.
  Requires a newton-neural build exposing the experimental ``nedo`` API.
