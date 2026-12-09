# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check timing scope and incompatible cached-baseline rejection without a simulator."""

import unittest
from types import SimpleNamespace

import numpy as np
from check_suite import (
    PRESETS,
    GraphTimer,
    collision_work_snapshot,
    comparison,
    contact_drop_account,
    physics_launches_per_step,
    scene_actions,
)


class TestCollisionWorkSnapshot(unittest.TestCase):
    class Array:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.int32)
            self.shape = self.values.shape

        def __getitem__(self, key):
            return TestCollisionWorkSnapshot.Array(self.values[key])

        def numpy(self):
            return self.values

    def fixture(self, raw=3, active=2):
        return SimpleNamespace(
            global_contact_reducer=SimpleNamespace(
                contact_count=self.Array([raw]),
                capacity=5,
                values_per_key=7,
                hashtable=SimpleNamespace(active_slots=self.Array([8, 9, active]), capacity=2),
            )
        )

    def test_counts_read_the_live_populations(self):
        work = collision_work_snapshot(self.fixture())
        self.assertEqual(work["raw_contacts"], 3)
        self.assertEqual(work["active_keys"], 2)
        self.assertEqual(work["candidate_slots"], 14)

    def test_empty_and_unavailable_are_distinct(self):
        self.assertIsNone(collision_work_snapshot(SimpleNamespace(global_contact_reducer=None)))
        self.assertEqual(collision_work_snapshot(self.fixture(raw=0))["raw_contacts"], 0)

    def test_invalid_counts_are_rejected(self):
        for raw, active in ((6, 2), (3, 3), (-1, 2)):
            with self.subTest(raw=raw, active=active), self.assertRaises(ValueError):
                collision_work_snapshot(self.fixture(raw=raw, active=active))


class TestContactDropAccount(unittest.TestCase):
    CLEAN = {"contacts": False, "triangle": False}
    DROPPED = {"contacts": True, "triangle": False}

    def test_drops_while_the_rows_settle_are_counted(self):
        account = contact_drop_account("warm", (2, 19176, 18), (0, 0, 0), self.DROPPED)
        self.assertEqual(
            account, {"passes": 2, "contacts": 19176, "last_pass": 18, "new_passes": 2, "new_contacts": 19176}
        )
        # The record is cumulative: a later check with no new pass adds nothing and stands.
        later = contact_drop_account("after_run", (2, 19176, 18), (2, 19176, 18), self.CLEAN)
        self.assertEqual((later["new_passes"], later["new_contacts"], later["passes"]), (0, 0, 2))

    def test_a_drop_inside_the_timed_window_fails(self):
        with self.assertRaisesRegex(RuntimeError, "1 collision pass.*37 contact.*inside the timed window"):
            contact_drop_account("after_run", (3, 19213, 131), (2, 19176, 18), self.DROPPED)
        # After the window (the reset check) it is counted again, not failed.
        account = contact_drop_account("after_reset", (3, 19213, 131), (2, 19176, 18), self.DROPPED)
        self.assertEqual((account["new_passes"], account["new_contacts"]), (1, 37))

    def test_other_overflows_and_unrecorded_losses_fail(self):
        with self.assertRaisesRegex(RuntimeError, "verification failed at warm: triangle"):
            contact_drop_account("warm", (1, 5, 3), (0, 0, 0), {"contacts": True, "triangle": True})
        # Rows that do not grow record no dropping pass: the flag alone is a loss.
        with self.assertRaisesRegex(RuntimeError, "no collision pass recorded"):
            contact_drop_account("warm", (0, 0, 0), (0, 0, 0), self.DROPPED)


class TestSuiteScale(unittest.TestCase):
    def test_every_check_retains_the_required_world_count(self):
        for name, protocol in PRESETS.items():
            with self.subTest(mode=name):
                self.assertEqual(protocol["worlds"], 16384)
                self.assertEqual(protocol["seed"], 0)


class TestSceneActions(unittest.TestCase):
    def setUp(self):
        self.sampled = []

    def sample(self, env):
        self.sampled.append(env)
        return "random"

    def test_a_scene_without_a_policy_steps_the_random_actions(self):
        self.assertEqual(scene_actions(self.sample, None, "env", {"policy": 1}), "random")
        self.assertEqual(self.sampled, ["env"])

    def test_a_policy_takes_the_observation_groups_in_declared_order(self):
        actions = scene_actions(self.sample, lambda *groups: groups, "env", {"policy": 1, "slots": 2})
        self.assertEqual(actions, (1, 2))
        # The tools around the worker count environment steps by the sampler's calls.
        self.assertEqual(self.sampled, ["env"])


class TestQuickGraphTiming(unittest.TestCase):
    def fixture(self):
        physics, auxiliary = object(), object()
        backend = SimpleNamespace(graphs={("simulate", 1): physics})
        records = []
        default = SimpleNamespace(record_event=lambda event: records.append(("default", event)))
        explicit = SimpleNamespace(record_event=lambda event: records.append(("explicit", event)))

        def launch(graph, stream=None):
            records.append(("launch", graph, stream))
            return "result"

        warp = SimpleNamespace(
            Event=lambda *args, **kwargs: object(),
            capture_launch=launch,
            get_stream=lambda device: default,
            synchronize_device=lambda device: None,
            get_event_elapsed_time=lambda *args, **kwargs: 0.5,
        )
        return warp, backend, physics, auxiliary, explicit, records

    def test_physics_only_and_explicit_stream(self):
        warp, backend, physics, auxiliary, explicit, records = self.fixture()
        original = warp.capture_launch
        with GraphTimer(warp, backend, "cuda:0", 2) as timer:
            self.assertEqual(warp.capture_launch(auxiliary), "result")
            warp.capture_launch(physics, stream=explicit)
            backend.graphs = {("simulate", 1): auxiliary}
            warp.capture_launch(auxiliary)
        self.assertIs(warp.capture_launch, original)
        self.assertEqual(timer.milliseconds(1, 2), [1.0])
        self.assertEqual(
            [row[0] for row in records], ["launch", "explicit", "launch", "explicit", "default", "launch", "default"]
        )

    def test_missing_launch_fails_and_wrapper_is_restored(self):
        warp, backend, physics, _, _, _ = self.fixture()
        original = warp.capture_launch
        with self.assertRaisesRegex(RuntimeError, "expected"):
            with GraphTimer(warp, backend, "cuda:0", 2) as timer:
                warp.capture_launch(physics)
                raise RuntimeError("expected")
        self.assertIs(warp.capture_launch, original)
        with self.assertRaisesRegex(RuntimeError, "Missing physics"):
            timer.milliseconds(1, 2)

    def test_graph_that_contains_the_full_decimation_loop(self):
        warp, backend, physics, _, _, _ = self.fixture()
        sim = SimpleNamespace(backend_manager=SimpleNamespace(backend=SimpleNamespace(actuators=None)))
        env = SimpleNamespace(
            unwrapped=SimpleNamespace(cfg=SimpleNamespace(decimation=4), _physics_handles_decimation=True, sim=sim)
        )
        with GraphTimer(warp, backend, "cuda:0", 1) as timer:
            warp.capture_launch(physics)
        self.assertEqual(timer.milliseconds(1, physics_launches_per_step(env)), [0.5])
        env.unwrapped._physics_handles_decimation = False
        self.assertEqual(physics_launches_per_step(env), 4)

    def test_eager_actuators_split_the_step_into_graphs(self):
        """Actuators that cannot be captured run between a before and an after graph per physics step."""
        actuators = SimpleNamespace(is_all_graphable=False)
        sim = SimpleNamespace(backend_manager=SimpleNamespace(backend=SimpleNamespace(actuators=actuators)))
        env = SimpleNamespace(
            unwrapped=SimpleNamespace(cfg=SimpleNamespace(decimation=4), _physics_handles_decimation=True, sim=sim)
        )
        self.assertEqual(physics_launches_per_step(env), 9)
        actuators.is_all_graphable = True
        self.assertEqual(physics_launches_per_step(env), 1)


class TestCachedComparison(unittest.TestCase):
    def test_incompatible_protocol_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "different hardware"):
            comparison({"comparison_key": {"worlds": 256}}, {"comparison_key": {"worlds": 16384}})

    def test_changes_and_unstable_blocks_are_flagged(self):
        def summary(mean, blocks, state="same"):
            return {
                "comparison_key": {"worlds": 16384},
                "results": [
                    {
                        "scene": "fixture",
                        "complete": True,
                        "model": {},
                        "checks": [
                            {
                                "state_sha256": state,
                                "sim_dt": 0.01,
                                "decimation": 2,
                                "solver_dt": 0.005,
                                "substeps": 2,
                                "pgs_iterations": 8,
                            }
                        ],
                        "timing": {"mean_ms": mean, "blocks_ms": blocks},
                    }
                ],
            }

        baseline = summary(10, [10, 10, 10])
        self.assertEqual(comparison(baseline, summary(10.5, [10.5] * 3))[0]["status"], "investigate")
        self.assertEqual(comparison(baseline, summary(10, [9, 10, 11]))[0]["status"], "investigate")
        self.assertEqual(
            comparison(baseline, summary(10, [10] * 3, state="different"))[0]["status"],
            "investigate: initial state or configuration changed",
        )
        self.assertEqual(comparison(baseline, summary(10.01, [10.01] * 3))[0]["status"], "within screen tolerance")


if __name__ == "__main__":
    unittest.main()
