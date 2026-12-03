"""Non-neural matching, selective retention and exact private return semantics."""

# Focused record assertions intentionally inspect the bounded public memory API.
# pylint: disable=missing-class-docstring,missing-function-docstring

import copy
import math
import random
import unittest

from tests.native_core_support import _engine, encoded
from wtf.learning.brain import Experience
from wtf.learning.gep import (
    GEPBrain,
    GEPMemory,
    compact_feature_names,
    compact_state,
    settings,
)
from wtf.simulation.compact_observations import compact_layout


def gep_config(**options):
    """Small valid policy contract without any neural parameters."""
    return {
        "type": "gep",
        "observation_version": 8,
        "observation_top_k": 3,
        "observation_actions": [
            "move_forward",
            "turn_left",
            "rest",
            "attack",
            "reproduce",
        ],
        "discount_factor": 0.5,
        "exploration": {"initial": 0.2, "minimum": 0.01, "decay_per_decision": 0.99},
        "gep": options,
    }


def observation(config):
    """Supply sensed inputs only, with explicit initial health and energy."""
    names = compact_layout(config).names
    result = [0.0] * len(names)
    result[names.index("Energy")] = 0.8
    result[names.index("Health")] = 1.0
    return result


class GEPPolicyTests(unittest.TestCase):
    def test_compaction_keeps_geography_and_aggregates_sensed_targets(self):
        config = gep_config()
        values = observation(config)
        names = compact_layout(config).names
        for field, value in (
            ("Water depth", 0.7),
            ("Front climb", 0.4),
            ("Food 1 forward", 0.25),
            ("Food 1 present", 1),
            ("Food 2 right", 0.5),
            ("Food 2 present", 1),
        ):
            values[names.index(field)] = value
        compact = compact_state(values, config)
        labels = compact_feature_names(config)
        self.assertLess(len(compact), len(values))
        self.assertAlmostEqual(compact[labels.index("Hunger")], 0.2)
        self.assertEqual(compact[labels.index("Water depth")], 0.7)
        self.assertEqual(compact[labels.index("Front climb")], 0.4)
        self.assertGreater(compact[labels.index("Food direction forward")], 0)
        self.assertGreater(compact[labels.index("Food direction right")], 0)
        self.assertGreater(compact[labels.index("Food pressure")], 0.8)
        self.assertNotIn("Heading x", labels)
        self.assertFalse(any("Food 1" in label for label in labels))

    def test_neighbors_are_per_action_and_match_full_sort_reference(self):
        config = gep_config(neighbors=3, merge_distance=0)
        for metric in ("weighted_euclidean", "cosine", "hybrid"):
            config["gep"]["metric"] = metric
            bank = GEPMemory(config)
            for i in range(25):
                state = [0.0] * len(bank.names)
                state[i % len(state)] = i / 30
                bank.add(state, "rest" if i % 5 else "attack", i - 12, str(i))
            query = [0.1] * len(bank.names)
            for action in ("rest", "attack"):
                expected = sorted(
                    (
                        (bank.distance(query, row["state"]), index, row)
                        for index, row in enumerate(bank.rows)
                        if row["action"] == action
                    ),
                    key=lambda item: (item[0], item[1]),
                )[:3]
                actual = bank.neighbors(query, action)
                self.assertEqual(
                    [match["row"] for match in actual], [row for _, _, row in expected]
                )
                self.assertTrue(all(math.isfinite(match["weight"]) for match in actual))

    def test_retention_preserves_action_coverage_when_capacity_permits(self):
        bank = GEPMemory(gep_config(capacity=4, merge_distance=0))
        state = [0.0] * len(bank.names)
        bank.add(state, "reproduce", 1.0, "rare-birth")
        for index in range(12):
            routine = list(state)
            routine[0] = (index + 1) / 12
            bank.add(routine, "move_forward", -10.0, str(index))
        self.assertEqual(len(bank.rows), 4)
        self.assertEqual(
            {row["action"] for row in bank.rows}, {"reproduce", "move_forward"}
        )
        # A bank smaller than the number of actions cannot promise full coverage.
        tiny = GEPMemory(gep_config(capacity=1, merge_distance=0))
        tiny.add(state, "reproduce", 1.0, "rare-birth")
        tiny.add(state, "move_forward", -10.0, "hazard")
        self.assertEqual(len(tiny.rows), 1)
        self.assertEqual(tiny.rows[0]["action"], "move_forward")

    def test_memory_merges_repetition_and_retains_old_significant_failures(self):
        bank = GEPMemory(
            gep_config(capacity=2, merge_distance=0.01, recency_half_life=1)
        )
        state = [0.0] * len(bank.names)
        bank.add(state, "move_forward", -100, "severe-hazard")
        bank.add(state, "attack", 20, "rare-success")
        for i in range(50):
            routine = list(state)
            routine[0] = i / 100
            bank.add(routine, "rest", 0.01, str(i))
        self.assertEqual(len(bank.rows), 2)
        self.assertEqual(
            {row["owner"] for row in bank.rows}, {"severe-hazard", "rare-success"}
        )
        repeated = GEPMemory(gep_config())
        for _ in range(20):
            repeated.add(state, "rest", 2, "one-animal")
        self.assertEqual(len(repeated.rows), 1)
        self.assertEqual(repeated.rows[0]["count"], 20)
        self.assertEqual(repeated.rows[0]["mean_return"], 2)

    def test_inheritance_keeps_each_parent_case_age_and_deduplicates_ancestry(self):
        config = gep_config()
        first, second = GEPMemory(config), GEPMemory(config)
        state = [0.0] * len(first.names)
        for _ in range(8):
            first.add(state, "rest", 1, "mother")
        for _ in range(3):
            second.add(state, "attack", -1, "father")
        ages = {
            row["owner"]: bank.clock - row["last_seen"]
            for bank in (first, second)
            for row in bank.rows
        }
        first.merge(second)
        self.assertEqual(
            {row["owner"]: first.clock - row["last_seen"] for row in first.rows}, ages
        )
        before = first.checkpoint()
        first.merge(first)
        self.assertEqual(before, first.checkpoint())
        first.merge(second)
        self.assertEqual(len(first.rows), 2)

    def test_shared_pool_excludes_all_private_origins(self):
        config = gep_config(neighbors=8)
        brain = GEPBrain(config, config["observation_actions"], 0, 7)
        values = observation(config)
        state = compact_state(values, config)
        brain.memory.add(state, "rest", 2, "parent")
        shared = GEPMemory(config)
        shared.add(state, "rest", 100, "parent")
        shared.add(state, "rest", 4, "peer")
        brain.set_shared(shared, "child")
        estimate = brain.explain(values)["matches"]
        rest = next(row for row in estimate if row["action"] == "rest")
        self.assertEqual(rest["personal_count"], 1)
        self.assertEqual(rest["shared_count"], 1)
        self.assertLess(rest["score"], 4)
        self.assertGreater(rest["score"], 2)
        shared_before = shared.checkpoint()
        brain.learn(Experience(tuple(values), "rest", 1, None, True))
        self.assertEqual(shared_before, shared.checkpoint())
        self.assertEqual(len(brain.take_shared_updates()), 1)
        self.assertFalse(brain.take_shared_updates())

    def test_return_windows_terminal_and_truncation_are_observed_only(self):
        config = gep_config(return_horizon=3)
        for terminal, truncated in ((True, False), (False, True)):
            brain = GEPBrain(config, config["observation_actions"], 0, 9)
            values = tuple(observation(config))
            brain.learn(Experience(values, "move_forward", 1, values, False))
            self.assertEqual(brain.updates, 0)
            brain.learn(
                Experience(
                    values, "rest", 3, None if terminal else values, terminal, truncated
                )
            )
            rows = {row["action"]: row for row in brain.memory.rows}
            self.assertEqual(rows["move_forward"]["mean_return"], 2.5)
            self.assertEqual(rows["rest"]["mean_return"], 3)
            self.assertEqual(brain.updates, 2)
            self.assertFalse(brain.pending)

    def test_exact_midwindow_resume_and_readonly_diagnostics(self):
        config = gep_config(return_horizon=4)
        brain = GEPBrain(config, config["observation_actions"], 0, 100)
        values = tuple(observation(config))
        brain.learn(Experience(values, "rest", 1, values, False))
        restored = GEPBrain.restore(brain.checkpoint())
        for step in range(20):
            self.assertEqual(brain.choose(values), restored.choose(values))
            before = brain.checkpoint()
            diagnostic = brain.diagnostics(values, True)
            brain.choose(values, explore=False)
            self.assertEqual(before, brain.checkpoint())
            self.assertNotIn("activations", diagnostic)
            for item in (brain, restored):
                item.learn(
                    Experience(values, "rest", step / 10, values, False, step == 19)
                )
            self.assertEqual(brain.checkpoint(), restored.checkpoint())
            self.assertLessEqual(
                len(brain.shared_updates), config["gep"]["return_horizon"]
            )

    def test_masks_and_private_inheritance_remain_independent(self):
        config = gep_config()
        mother = GEPBrain(config, config["observation_actions"], 0, 1)
        father = GEPBrain(config, config["observation_actions"], 0, 2)
        values = observation(config)
        state = compact_state(values, config)
        mother.memory.add(state, "rest", 2, "mother")
        father.memory.add(state, "attack", -5, "father")
        mother.inherit_parameters(father)
        mother.reset_birth_training()
        mother.set_context({"mask": [False, False, True, False, False]})
        for _ in range(20):
            self.assertEqual(mother.choose(values), "rest")
        original = father.memory.checkpoint()
        mother.memory.rows[-1]["state"][0] = 0.7
        self.assertEqual(original, father.memory.checkpoint())
        self.assertEqual(mother.updates, 0)
        self.assertEqual(
            mother.trial_action(
                values, random.Random(9), [False, True, False, False, False]
            ),
            "turn_left",
        )
        self.assertEqual(mother.diagnostics(values)["action_mask"]["rest"], True)

    def test_corrupt_settings_and_memory_reject_atomically(self):
        config = gep_config()
        brain = GEPBrain(config, config["observation_actions"], 0, 1)
        for key, value in (
            ("capacity", True),
            ("neighbors", 1000),
            ("bandwidth", math.nan),
            ("group_weights", None),
        ):
            bad = copy.deepcopy(config)
            bad["gep"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                settings(bad)
        values = observation(config)
        brain.learn(Experience(tuple(values), "rest", 1, None, True))
        saved = brain.model_parameters()
        for field, value in (
            ("count", 0),
            ("m2", -1),
            ("mean_return", math.inf),
            ("action", "invented"),
        ):
            bad = copy.deepcopy(saved)
            bad["memory"]["rows"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                brain.load_parameters(bad)
            self.assertEqual(saved, brain.model_parameters())
        bad = brain.checkpoint()
        bad["steps"] = True
        with self.assertRaises(ValueError):
            GEPBrain.restore(bad)


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 14,
    "Rebuild native GEP controller",
)
class NativeGEPPolicyTests(unittest.TestCase):
    # Compiled regression probes are not discoverable through static introspection.
    # pylint: disable=c-extension-no-member

    def test_private_matching_updates_and_resume_match_exactly(self):
        for metric in ("weighted_euclidean", "cosine", "hybrid"):
            config = gep_config(
                metric=metric, capacity=7, neighbors=3, return_horizon=3
            )
            brain = GEPBrain(config, config["observation_actions"], 0, 100)
            handle = _engine.policy_create(brain.checkpoint())
            names = compact_layout(config).names
            for step in range(30):
                values = observation(config)
                values[names.index("Energy")] = 0.2 + 0.01 * step
                values[names.index("Front climb")] = 0.4 if step % 2 else 0.1
                values = tuple(values)
                self.assertEqual(
                    encoded(brain.checkpoint()),
                    encoded(_engine.policy_checkpoint(handle)),
                )
                self.assertEqual(
                    encoded(brain.diagnostics(values)),
                    encoded(_engine.policy_diagnostics(handle, values, True)),
                )
                self.assertEqual(
                    brain.choose(values),
                    _engine.policy_choose(handle, values, True, False),
                )
                action = config["observation_actions"][
                    step % len(config["observation_actions"])
                ]
                terminal = step % 11 == 10
                brain.learn(
                    Experience(
                        values,
                        action,
                        step / 10 - 1,
                        None if terminal else values,
                        terminal,
                    )
                )
                _engine.policy_learn(
                    handle,
                    values,
                    action,
                    step / 10 - 1,
                    None if terminal else values,
                    terminal,
                    False,
                )
                if step == 13:
                    handle = _engine.policy_create(_engine.policy_checkpoint(handle))
            self.assertEqual(
                encoded(brain.checkpoint()), encoded(_engine.policy_checkpoint(handle))
            )

    def test_gaussian_similarity_preserves_python_pow_operation_order(self):
        config = gep_config()
        brain = GEPBrain(config, config["observation_actions"], 0, 22)
        previous = observation(config)
        current = list(previous)
        current[0] = 0.15
        first, second = (
            compact_state(values, config) for values in (previous, current)
        )
        distance = brain.memory.distance(first, second)
        # This deterministic ratio distinguishes libm pow from a multiplied
        # square on the validated platform; comparison remains portable.
        ratio = float.fromhex("0x1.d3e516867ea34p+1")
        config["gep"]["bandwidth"] = distance / ratio
        brain = GEPBrain(config, config["observation_actions"], 0, 22)
        brain.memory.add(first, "rest", 3.0, "retained")
        native = _engine.policy_create(brain.checkpoint())
        self.assertEqual(
            encoded(brain.diagnostics(current)),
            encoded(_engine.policy_diagnostics(native, current)),
        )

    def test_selective_action_coverage_matches_native_exactly(self):
        config = gep_config(capacity=4, merge_distance=0, return_horizon=1)
        brain = GEPBrain(config, config["observation_actions"], 0, 22)
        native = _engine.policy_create(brain.checkpoint())
        for index in range(9):
            values = observation(config)
            values[0] = index / 9
            action = "reproduce" if index == 0 else "move_forward"
            reward = 1.0 if index == 0 else -10.0
            brain.learn(Experience(tuple(values), action, reward, None, True))
            _engine.policy_learn(native, values, action, reward, None, True, False)
            self.assertEqual(
                encoded(brain.checkpoint()), encoded(_engine.policy_checkpoint(native))
            )
        self.assertEqual(
            {row["action"] for row in brain.memory.rows}, {"reproduce", "move_forward"}
        )

    def test_shared_exclusion_mask_and_frozen_trial_are_exact(self):
        config = gep_config()
        brain = GEPBrain(config, config["observation_actions"], 0, 22)
        values = tuple(observation(config))
        compact = compact_state(values, config)
        pool = GEPMemory(config)
        pool.add(compact, "attack", -10, "peer")
        pool.add(compact, "rest", 3, "peer")
        brain.memory.add(compact, "rest", 100, "parent")
        pool.add(compact, "rest", 100, "parent")
        handle = _engine.policy_create(brain.checkpoint())
        context = {
            "shared": pool.checkpoint(),
            "owner": "child",
            "mask": [True, True, True, False, False],
        }
        brain.set_context(context)
        _engine.policy_context(handle, context)
        self.assertEqual(
            encoded(brain.diagnostics(values)),
            encoded(_engine.policy_diagnostics(handle, values)),
        )
        self.assertEqual(
            brain.choose(values, False),
            _engine.policy_choose(handle, values, False, False),
        )
        rng = random.Random(9)
        original = brain.checkpoint()
        expected = brain.trial_action(values, rng, context["mask"])
        rng2 = random.Random(9)
        actual = _engine.policy_trial(
            handle, values, rng2.getstate(), None, {"mask": context["mask"]}
        )
        self.assertEqual(expected, actual["action"])
        self.assertEqual(encoded(rng.getstate()), encoded(actual["rng"]))
        self.assertEqual(original, brain.checkpoint())


if __name__ == "__main__":
    unittest.main()


class GEPBlockWeightTests(unittest.TestCase):
    """Changing one block's width must not implicitly increase its total weight."""

    def test_group_weights_are_distributed_over_their_available_axes(self):
        """Feature counts are normalized once, outside the matching hot path."""
        # The checked helper defines the same immutable name-to-group contract.
        # pylint: disable=import-outside-toplevel,protected-access
        from collections import defaultdict
        from wtf.learning.gep import _group

        memory = GEPMemory(gep_config(group_weights={"geography": 3.0}))
        totals = defaultdict(float)
        for name, weight in zip(memory.names, memory.weights):
            totals[_group(name)] += weight
        for name, total in totals.items():
            self.assertAlmostEqual(total, 3.0 if name == "geography" else 1.0)


@unittest.skipUnless(_engine is not None, "Build the optional native GEP engine")
class NativeGEPQueueAndIndexTests(unittest.TestCase):
    """Internal typed buffers preserve the existing checkpoint and matching contracts."""

    # Optional compiled probes are checked at runtime.
    # pylint: disable=c-extension-no-member

    def assert_policy(self, brain, handle, values):
        self.assertEqual(
            encoded(brain.checkpoint()), encoded(_engine.policy_checkpoint(handle))
        )
        self.assertEqual(
            encoded(brain.diagnostics(values)),
            encoded(_engine.policy_diagnostics(handle, values)),
        )

    def test_pending_owner_order_nonmonotonic_ages_terminal_and_truncated_flush(self):
        config = gep_config(capacity=7, return_horizon=4, merge_distance=0, neighbors=4)
        brain = GEPBrain(config, config["observation_actions"], 0, 93)
        values = tuple(observation(config))
        for owner in ("old-a", "old-b"):
            brain.set_context({"owner": owner})
            brain.learn(Experience(values, "rest", 0.25, values, False))
        saved = brain.checkpoint()
        saved["pending"][0]["age"] = 1
        saved["pending"][1]["age"] = 3
        saved["shared_updates"] = [
            {
                "state": compact_state(values, config),
                "action": "rest",
                "return": -0.0,
                "owner": "carried",
            }
        ]
        brain = GEPBrain.restore(saved)
        handle = _engine.policy_create(saved)
        for step in range(13):
            owner = f"owner-{step % 3}"
            brain.set_context({"owner": owner})
            _engine.policy_context(handle, {"owner": owner})
            action = brain.actions[step % len(brain.actions)]
            terminated, truncated = step == 6, step == 11
            reward = (step - 4) / 8
            brain.learn(
                Experience(
                    values,
                    action,
                    reward,
                    None if terminated else values,
                    terminated,
                    truncated,
                )
            )
            _engine.policy_learn(
                handle,
                values,
                action,
                reward,
                None if terminated else values,
                terminated,
                truncated,
            )
            self.assert_policy(brain, handle, values)
            if step in (0, 5, 9):
                handle = _engine.policy_create(_engine.policy_checkpoint(handle))
            self.assertLessEqual(len(brain.pending), 3)
            self.assertLessEqual(len(brain.shared_updates), 4)

    def test_action_indices_survive_repeated_evictions_parent_merges_and_restore(self):
        for capacity in (3, 7):
            config = gep_config(
                capacity=capacity, merge_distance=0, return_horizon=1, neighbors=4
            )
            parents = [
                GEPBrain(config, config["observation_actions"], 0, seed)
                for seed in (18, 29)
            ]
            for parent_index, parent in enumerate(parents):
                for index in range(18):
                    state = [0.0] * len(parent.memory.names)
                    state[index % len(state)] = (index + parent_index + 1) / 32
                    parent.memory.add(
                        state,
                        parent.actions[index % len(parent.actions)],
                        (index % 7 - 3) / 4,
                        f"parent-{parent_index}-{index % 2}",
                    )
            brain = GEPBrain.restore(parents[0].checkpoint())
            brain.inherit_parameters(parents[1])
            child = _engine.policy_inherit(
                parents[0].checkpoint(), parents[1].checkpoint(), [123, 45], True
            )
            self.assertEqual(
                encoded(brain.memory.checkpoint()), encoded(child["memory"])
            )
            brain = GEPBrain.restore(child)
            handle = _engine.policy_create(child)
            names = compact_layout(config).names
            for step in range(15):
                values = observation(config)
                values[names.index("Energy")] = (step + 1) / 16
                values = tuple(values)
                action = brain.actions[step % len(brain.actions)]
                brain.learn(Experience(values, action, (step % 5 - 2) / 8, None, True))
                _engine.policy_learn(
                    handle, values, action, (step % 5 - 2) / 8, None, True, False
                )
                self.assert_policy(brain, handle, values)
                if step % 3 == 0:
                    handle = _engine.policy_create(_engine.policy_checkpoint(handle))

    def test_native_legacy_numeric_kinds_and_row_order_remain_unchanged(self):
        config = gep_config(return_horizon=3)
        brain = GEPBrain(config, config["observation_actions"], 0, 19)
        saved = brain.checkpoint()
        width = len(brain.memory.names)
        legacy_state = [False, 1, -0.0] + [0] * (width - 3)
        saved["steps"] = 1
        # Deliberately noncanonical field order and accepted old native bool numerics.
        saved["pending"] = [
            {
                "owner": "old-owner",
                "age": 2,
                "discount": False,
                "return": True,
                "action": "rest",
                "state": legacy_state,
            }
        ]
        publication = {
            "owner": "published",
            "return": True,
            "action": "rest",
            "state": legacy_state,
        }
        saved["shared_updates"] = [publication]
        handle = _engine.policy_create(saved)
        restored = _engine.policy_checkpoint(handle)
        self.assertEqual(encoded(saved), encoded(restored))
        for field in ("pending", "shared_updates"):
            self.assertEqual(list(saved[field][0]), list(restored[field][0]))
        values = tuple(observation(config))
        _engine.policy_learn(handle, values, "rest", 0.5, values, False, False)
        actual = _engine.policy_checkpoint(handle)
        self.assertEqual(encoded(publication), encoded(actual["shared_updates"][0]))
        self.assertEqual(list(publication), list(actual["shared_updates"][0]))
        expected = {
            "state": legacy_state,
            "action": "rest",
            "return": 1.0,
            "owner": "old-owner",
        }
        self.assertEqual(encoded(expected), encoded(actual["shared_updates"][1]))
        self.assertEqual(
            encoded([float(value) for value in legacy_state]),
            encoded(actual["memory"]["rows"][0]["state"]),
        )
        # Restored rows keep their order; updated scalars acquire the old double type.
        saved["pending"][0]["age"] = 1
        handle = _engine.policy_create(saved)
        _engine.policy_learn(handle, values, "rest", 0.5, values, False, False)
        row = _engine.policy_checkpoint(handle)["pending"][0]
        expected = copy.deepcopy(saved["pending"][0])
        expected.update(age=2, discount=0.0, **{"return": 1.0})
        self.assertEqual(encoded(expected), encoded(row))
        self.assertEqual(list(expected), list(row))

    def test_invalid_pending_envelopes_still_reject(self):
        config = gep_config(return_horizon=3)
        brain = GEPBrain(config, config["observation_actions"], 0, 19)
        values = tuple(observation(config))
        brain.learn(Experience(values, "rest", 0.5, values, False))
        saved = brain.checkpoint()
        for field, value in (
            ("age", True),
            ("age", 3),
            ("discount", -0.1),
            ("return", math.inf),
            ("owner", 12),
            ("action", "unknown"),
        ):
            invalid = copy.deepcopy(saved)
            invalid["pending"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                _engine.policy_create(invalid)
        invalid = copy.deepcopy(saved)
        invalid["pending"] *= 3
        with self.assertRaises(ValueError):
            _engine.policy_create(invalid)
