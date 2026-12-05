# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inactive receptacles welded to a measured taskboard, excluding its separately simulated target."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass

from .assembly_keypoints import Offset
from .assembly_variants import ASSEMBLY_VARIANTS


@sim_utils.clone
def spawn_board_with_fixtures(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Compose fixture references as shapes of the board, preserving a single rigid body."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    board = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    # Keep the board override on its existing geometry. A strong binding on the
    # parent would otherwise recolor the fixtures added below, hiding their finishes.
    binding = UsdShade.MaterialBindingAPI(board).GetDirectBindingRel()
    if binding and binding.GetTargets():
        for prim in Usd.PrimRange(board):
            if prim.IsA(UsdGeom.Gprim):
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if material:
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )
        board.RemoveProperty(binding.GetName())
    body = next(prim for prim in Usd.PrimRange(board) if prim.HasAPI(UsdPhysics.RigidBodyAPI))
    for name, source, offset in cfg.fixtures:
        root = sim_utils.spawn_from_usd(
            f"{body.GetPath()}/Fixtures/{name}", source, translation=offset.pos, orientation=offset.quat
        )
        for prim in list(Usd.PrimRange(root)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            if prim.HasAPI(UsdPhysics.MassAPI):
                prim.RemoveAPI(UsdPhysics.MassAPI)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if prim.IsA(UsdPhysics.Joint):
                prim.SetActive(False)
    return board


@configclass
class BoardWithFixturesCfg(sim_utils.UsdFileCfg):
    """Measured board plus fixtures other than the task's separately simulated target."""

    func: Callable = spawn_board_with_fixtures
    fixtures: list[tuple[str, sim_utils.UsdFileCfg, Offset]] = []


def board_with_fixtures(board: RigidObjectCfg, active_fixed: RigidObjectCfg) -> RigidObjectCfg:
    """Add every inactive mating fixture without duplicating the selected target's collision geometry."""
    active_source = Path(active_fixed.spawn.usd_path).name
    fixtures, seen = [], {active_source}
    for variant in ASSEMBLY_VARIANTS:
        source = Path(variant.fixed_asset.spawn.usd_path).name
        if source in seen:
            continue
        seen.add(source)
        spawn = variant.fixed_asset.spawn.replace(
            rigid_props=None,
            mass_props=None,
            articulation_props=None,
            activate_contact_sensors=False,
            make_uninstanceable=True,
        )
        fixtures.append((variant.name, spawn, variant.board_offset))
    values = {field.name: copy.deepcopy(getattr(board.spawn, field.name)) for field in fields(sim_utils.UsdFileCfg)}
    values.pop("func")
    return board.replace(spawn=BoardWithFixturesCfg(**values, fixtures=fixtures))
