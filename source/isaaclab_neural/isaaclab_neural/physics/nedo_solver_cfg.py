# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a learned reduced-coordinate Newton optimizer."""

from isaaclab_newton.physics import MJWarpSolverCfg

from isaaclab.utils import configclass


@configclass
class NeDOSolverCfg(MJWarpSolverCfg):
    """Run ``newton_neural.nedo.SolverNeDOReduced`` through Isaac Lab's Newton lifecycle.

    Requires a newton-neural build exposing G2. Newton Neural binds the shared optimizer to
    the compiled MuJoCo trees and owns its checkpoint and per-world history.
    """

    class_type: type | str = "{DIR}.nedo_solver:NeDOSolver"

    optimizer: str = "alphanist_g2"
    """Bundled direct-update optimizer selected by Newton Neural."""

    precision: str = "fp32"
    """G2 network precision. BF16 requires Triton and retains FP32 solver state."""

    neural_iterations: int = 20
    """Learned optimizer iterations per physics substep, independent of the policy training budget."""

    integrator: str = "implicitfast"

    def validate_config(self) -> None:
        """Reject unsupported deployment settings before constructing the physics model."""
        if self.optimizer != "alphanist_g2":
            raise ValueError("Unknown NeDO optimizer. Expected alphanist_g2.")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("NeDO precision must be fp32 or bf16.")
        if self.neural_iterations < 1:
            raise ValueError("neural_iterations must be positive.")
        if self.use_mujoco_cpu:
            raise ValueError("Reduced NeDO requires CUDA MuJoCo Warp.")
        if (self.integrator, self.cone, self.solver) != ("implicitfast", "pyramidal", "newton"):
            raise ValueError("Reduced NeDO requires implicitfast, pyramidal friction and Newton rows.")
