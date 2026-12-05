# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim-to-real assembly symmetry observations and success criteria."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from scipy.spatial.transform import Rotation

from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg

from isaaclab_tasks.contrib.nist.assembly_keypoints import SymmetryOffsets
from isaaclab_tasks.contrib.nist.assembly_profile import AssemblyProfile
from isaaclab_tasks.contrib.nist.assembly_variants import ASSEMBLY_VARIANT_NAMES, ASSEMBLY_VARIANTS
from isaaclab_tasks.contrib.nist.mdp.assembly_variants import AssemblyVariantContext
from isaaclab_tasks.contrib.nist.mdp.observations import target_asset_pose_in_root_asset_frame

pytestmark = pytest.mark.kitless


def _variant_context(ids):
    fixed = SimpleNamespace(
        num_mesh_variants=len(ASSEMBLY_VARIANTS),
        mesh_variant_ids=SimpleNamespace(torch=ids, warp=wp.from_torch(ids)),
    )
    held = SimpleNamespace(num_mesh_variants=len(ASSEMBLY_VARIANTS))
    env = SimpleNamespace(
        device="cpu", num_envs=len(ids), scene={"fixed_asset": fixed, "held_asset": held, "nistboard": None}
    )
    cfg = EventTermCfg(
        func=AssemblyVariantContext,
        mode="startup",
        params={
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "variant_names": ASSEMBLY_VARIANT_NAMES,
        },
    )
    return AssemblyVariantContext(cfg, env), fixed, held


def test_mating_observation_minimizes_frame_distance_over_every_asset_symmetry() -> None:
    """Compare every catalog symmetry with independent six-point rigid alignment, including free axial rotation."""
    rng = np.random.default_rng(83)

    def matrix(pose):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        value[:3, 3] = pose[:3]
        return value

    def axial_rotation(origin, axis, angle):
        value = np.eye(4)
        value[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
        value[:3, 3] = origin - value[:3, :3] @ origin
        return value

    variant_ids, queries, groups, free_axes = [], [], [], []
    equivalent_rows = []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        group = np.stack([matrix(pose) for pose in variant.insertion_keypoint.offsets_group().numpy()])
        free = next(
            (
                (np.asarray(entry.origin.pos), Rotation.from_quat(entry.origin.quat).apply(axis))
                for entry in variant.insertion_keypoint.offsets
                if isinstance(entry, SymmetryOffsets)
                for axis, angles in entry.axis_angles
                if not angles
            ),
            None,
        )
        groups.append(group)
        free_axes.append(free)
        base = np.eye(4)
        base[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        base[:3, 3] = rng.uniform(-0.025, 0.025, 3)
        equivalent = [base @ candidate @ np.linalg.inv(group[0]) for candidate in group]
        if free is not None:
            equivalent.extend(base @ axial_rotation(*free, angle) for angle in (0.37, 2.1, 4.7))
        first = len(queries)
        equivalent_rows.append(slice(first, first + len(equivalent)))
        random_queries = []
        for _ in range(5):
            query = np.eye(4)
            query[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            query[:3, 3] = rng.uniform(-0.05, 0.05, 3)
            random_queries.append(query)
        queries.extend(equivalent + random_queries)
        variant_ids.extend([variant_id] * (len(equivalent) + len(random_queries)))

    context, fixed, held = _variant_context(ids=torch.tensor(variant_ids, dtype=torch.int32))
    count = len(queries)
    fixed_world = np.repeat(np.eye(4)[None], count, axis=0)
    fixed_world[:, :3, :3] = Rotation.random(count, random_state=rng).as_matrix()
    fixed_world[:, :3, 3] = rng.uniform(-1, 1, (count, 3))
    goals = [matrix(AssemblyProfile(v.profile).assembled_offset.pose) for v in ASSEMBLY_VARIANTS]
    held_world = np.stack([fixed_world[i] @ goals[v] @ queries[i] for i, v in enumerate(variant_ids)])
    for asset, values in ((fixed, fixed_world), (held, held_world)):
        poses = torch.tensor(
            np.concatenate((values[:, :3, 3], Rotation.from_matrix(values[:, :3, :3]).as_quat()), -1),
            dtype=torch.float32,
        )
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(poses[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        num_envs=count,
        device="cpu",
        extras={},
        scene={"fixed_asset": fixed, "held_asset": held},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = ObservationTermCfg(
        func=target_asset_pose_in_root_asset_frame,
        params={"context": "assembly_variants", "target_asset_cfg": SceneEntityCfg("held_asset")},
    )
    observation = cfg.func(cfg, env)(env, **cfg.params).numpy()

    measured = []
    for row, (variant_id, query) in enumerate(zip(variant_ids, queries)):
        variant = ASSEMBLY_VARIANTS[variant_id]
        anchors = np.concatenate((np.eye(3), -np.eye(3))) * variant.insertion_keypoint.frame_radius
        candidates = []
        for candidate in groups[variant_id]:
            if (free := free_axes[variant_id]) is not None:
                origin, axis = free
                source = anchors @ candidate[:3, :3].T + candidate[:3, 3] - origin
                target = (anchors - query[:3, 3] - query[:3, :3] @ origin) @ query[:3, :3]
                perpendicular = source - np.outer(source @ axis, axis)
                angle = np.arctan2(np.sum(np.cross(axis, source) * target), np.sum(perpendicular * target))
                candidate = axial_rotation(origin, axis, angle) @ candidate
            pose = query @ candidate
            candidates.append(anchors @ pose[:3, :3].T + pose[:3, 3])
        candidates = np.stack(candidates)
        expected_costs = np.square(candidates - anchors).sum(-1).mean(-1)
        tip = matrix(variant.fixed_tip.pose)
        observed = np.linalg.inv(goals[variant_id]) @ tip @ matrix(observation[row])
        points = anchors @ observed[:3, :3].T + observed[:3, 3]
        cost = np.square(points - anchors).sum(-1).mean()
        np.testing.assert_allclose(cost, expected_costs.min(), rtol=3e-5, atol=3e-9, err_msg=variant.name)
        assert np.square(candidates - points).sum(-1).mean(-1).min() < 3e-10, variant.name
        measured.append(cost)
    for rows in equivalent_rows:
        np.testing.assert_allclose(
            measured[rows], np.full(rows.stop - rows.start, measured[rows.start]), rtol=3e-5, atol=3e-9
        )


def test_current_asset_success_at_every_declared_equivalent_pose() -> None:
    """All 19 mating geometries accept their assembled symmetries and reject a 10 mm displacement."""
    from isaaclab_tasks.contrib.nist.mdp.terminations import variant_progress_context

    ids, poses = [], []
    for variant_id, variant in enumerate(ASSEMBLY_VARIANTS):
        goal = AssemblyProfile(variant.profile).assembled_offset
        goal_matrix = np.eye(4)
        goal_matrix[:3, :3] = Rotation.from_quat(goal.quat).as_matrix()
        goal_matrix[:3, 3] = goal.pos
        seating = np.eye(4)
        if variant.seating_face_height is not None:
            seating[2, 3] = variant.seating_face_height - variant.held_align.pos[2]
        for candidate in variant.insertion_keypoint.offsets_group().numpy():
            frame = np.eye(4)
            frame[:3, :3] = Rotation.from_quat(candidate[3:]).as_matrix()
            frame[:3, 3] = candidate[:3]
            pose = goal_matrix @ seating @ np.linalg.inv(frame)
            poses.append(np.concatenate((pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())))
            ids.append(variant_id)
    context, fixed, held = _variant_context(ids=torch.tensor(ids, dtype=torch.int32))
    held_pose = torch.tensor(np.asarray(poses), dtype=torch.float32)
    fixed_pose = torch.zeros_like(held_pose)
    fixed_pose[:, 6] = 1.0
    for asset, pose in ((fixed, fixed_pose), (held, held_pose)):
        asset.data = SimpleNamespace(
            body_link_pose_w=SimpleNamespace(warp=wp.from_torch(pose[:, None], dtype=wp.transformf))
        )
    env = SimpleNamespace(
        device="cpu",
        num_envs=len(ids),
        extras={},
        scene={"held_asset": held, "fixed_asset": fixed},
        event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(func=context)),
    )
    cfg = SimpleNamespace(
        params={
            "held_asset_cfg": SceneEntityCfg("held_asset"),
            "fixed_asset_cfg": SceneEntityCfg("fixed_asset"),
            "success_threshold": 0.001,
        }
    )
    progress = variant_progress_context(cfg, env)
    progress(env, **cfg.params)
    assert progress.is_success.all(), [
        ASSEMBLY_VARIANTS[ids[i]].name for i in (~progress.is_success).nonzero().flatten()
    ]
    held_pose[:, 0] += 0.01
    progress(env, **cfg.params)
    assert not progress.is_success.any()
