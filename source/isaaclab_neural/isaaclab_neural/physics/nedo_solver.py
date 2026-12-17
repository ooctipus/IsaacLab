# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Connect the reduced NeDO optimizer to Isaac Lab's Newton solver lifecycle."""

import warp as wp
from isaaclab_newton.physics import MJWarpSolver
from isaaclab_newton.physics.newton_solver import solver_kwargs
from newton import Model
from newton_neural.nedo import SolverNeDOReduced

from .nedo_solver_cfg import NeDOSolverCfg


class NeDOSolver(MJWarpSolver):
    """Use learned iterations while retaining MJWarp stepping, contacts and masked history resets."""

    cfg: NeDOSolverCfg
    solver_class = SolverNeDOReduced
    max_deterministic_mode = wp.DeterministicMode.NOT_GUARANTEED

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverNeDOReduced:
        """Create the optimizer once; Isaac Lab captures the complete physics step."""
        self.cfg.validate_config()
        options = solver_kwargs(self.solver_class, self.cfg, mode)
        return self.solver_class(model, use_cuda_graph=False, **options)

    def supports_capture(self) -> bool:
        """Include the optimizer's PyTorch operations only in CUDA captures."""
        return super().supports_capture() and self.native.model.device.is_cuda
