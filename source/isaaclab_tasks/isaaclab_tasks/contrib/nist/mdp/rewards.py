# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory reward terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CONTROL_COST_TERMS = ("action_l2", "action_rate_l2", "joint_effort")


def remaining_control_budget(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the unspent fraction of the timestep-scaled failure budget."""
    manager = env.reward_manager
    budget = -manager.get_term_cfg("failure_reward").weight * env.step_dt
    if budget <= 0:
        raise ValueError("Compensated failure requires a negative failure reward weight.")
    spent = -sum(manager._episode_sums[name] for name in CONTROL_COST_TERMS)
    return (1 - spent / budget).clamp(0, 1)


def compensated_failure(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cap control costs and charge their unspent budget on failure, including timeout.

    With gamma=1 every unsuccessful episode has the same total return. Configure this
    after the control costs, before the manager accumulates their weighted contributions.
    """
    failed = (env.termination_manager.dones & ~success_reward(env).bool()).float()
    manager = env.reward_manager
    budget = -manager.get_term_cfg("failure_reward").weight
    remaining = remaining_control_budget(env) * budget
    indices = [manager.active_terms.index(name) for name in CONTROL_COST_TERMS]
    if max(indices) >= manager.active_terms.index("failure_reward"):
        raise ValueError("Compensated failure must follow all control cost terms.")
    costs = -manager._step_reward[:, indices]
    costs.nan_to_num_(nan=budget, posinf=budget, neginf=0).clamp_(0, budget)
    total = costs.sum(dim=1)
    costs *= torch.minimum(torch.ones_like(total), remaining / total.clamp_min(1e-12)).unsqueeze(-1)
    manager._step_reward[:, indices] = -costs
    return failed * ((remaining - costs.sum(dim=1)) / budget).clamp(0, 1)


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clamp(-5000, 5000)


def action_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the actions using L2 squared kernel."""
    return torch.sum(torch.square(env.action_manager.action), dim=1).clamp(-5000, 5000)


def success_reward(env: ManagerBasedRLEnv, context: str = "progress_context") -> torch.Tensor:
    context_term: ManagerTermBase = env.termination_manager.get_term_cfg(context).func  # type: ignore
    orientation_aligned: torch.Tensor = getattr(context_term, "orientation_aligned")
    position_centered: torch.Tensor = getattr(context_term, "position_centered")
    z_distance_reached: torch.Tensor = getattr(context_term, "z_distance_reached")
    return torch.where(orientation_aligned & position_centered & z_distance_reached, 1.0, 0.0)
