"""Late consequence gradients, private reference policies and actor lifecycles."""

# Tests inspect private optimizer/training state to verify separate ownership.
# pylint: disable=protected-access,missing-function-docstring,missing-class-docstring

import copy
import math
import random
import unittest
from unittest.mock import patch

from tests.test_advanced_algorithms import settings as advanced_settings
from tests.new_policy_support import settings as new_settings
from tests.test_policy_algorithms import (
    settings as actor_settings,
    environment as actor_environment,
)
from wtf.learning.batched import choose_actions
from wtf.learning import grouped_rollouts
from wtf.experiment.runner import Experiment
from wtf.learning.brain import Experience
from wtf.learning.brains import create_brain, restore_brain
from wtf.learning.policy_gradients import PolicyStep
from wtf.learning.ppo import policy_distribution
from wtf.learning.trpo import (
    ConsequenceActor,
    assign,
    flatten,
    logit_tangent,
    fisher_product,
)
from wtf.native.numeric import precision_scope
from wtf.simulation.compact_observations import compact_layout

ACTIONS = ["rest", "move_forward", "reproduce"]
KINDS = ("a2c", "reinforce", "grpo", "recurrent_ppo", "lstm_ppo", "mappo", "trpo")


def configuration(kind):
    """Small explicit V7 contract independent of evolving preset defaults."""
    if kind in ("a2c", "reinforce", "grpo"):
        config = actor_settings(kind)
    elif kind in ("recurrent_ppo", "mappo"):
        config = advanced_settings(kind)
    else:
        config = new_settings(kind)
    config.update(
        observation_version=7,
        observation_top_k=1,
        observation_actions=ACTIONS[:],
        movement_history_steps=0,
        consequence_observation=True,
        consequence_scope="species_action",
        late_consequence={"max_adjustment": 2.0},
    )
    config.pop("scent_observation", None)
    config.pop("social_observation", None)
    if kind != "grpo":
        config["normalize_advantages"] = False
    if kind == "grpo":
        config.update(epochs=1, batch_size=2, target_kl=0, kl_coefficient=0.2)
    return config


def observation(config):
    layout = compact_layout(config)
    values = [0.0] * layout.width
    values[0], values[1] = 0.3, 0.8
    values[layout.names.index("Self ready")] = 1.0
    for start in range(layout.consequence_start, layout.width, 4):
        values[start : start + 4] = [0.8, 0.2, 0.6, 0.4]
    return tuple(values)


def set_adjustments(brain):
    weights = brain.late.network.layers[0]["weights"]
    for i, _ in enumerate(weights):
        weights[i] = 0.01 * ((i // brain.late.features) + 1)


class LateActorTests(unittest.TestCase):
    def test_offset_plans_are_shared_but_dynamic_evidence_and_weights_are_private(self):
        config = configuration("a2c")
        first = create_brain(config, ACTIONS, 2, 3)
        second = create_brain(config, ACTIONS, 2, 4)
        self.assertIs(first.late.offsets, second.late.offsets)
        self.assertIsNot(
            first.late.network.layers[0]["weights"],
            second.late.network.layers[0]["weights"],
        )
        original = observation(config)
        previous = first.late.feature_rows(original)
        changed = list(original)
        changed[compact_layout(config).consequence_start + 2] = 0.1
        self.assertNotEqual(first.late.feature_rows(changed), previous)
        self.assertEqual(second.late.feature_rows(original), previous)

    def test_separate_physical_trunks_final_distributions_and_restore(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = configuration(kind)
                brain = create_brain(config, ACTIONS, 4, 7)
                values = observation(config)
                width = compact_layout(config).physical_width
                if kind in ("recurrent_ppo", "lstm_ppo"):
                    self.assertEqual(brain.network.inputs, width)
                elif kind in ("trpo", "mappo"):
                    self.assertEqual(brain.network.actor.sizes[0], width)
                    critic = (
                        brain.network.critics[0]
                        if kind == "trpo"
                        else brain.network.critic
                    )
                    self.assertEqual(
                        critic.sizes[0], width + (16 if kind == "mappo" else 0)
                    )
                else:
                    self.assertEqual(brain.network.sizes[0], width)
                set_adjustments(brain)
                info = brain.diagnostics(values)
                self.assertIn("late_consequence", info)
                expected = policy_distribution(
                    info["late_consequence"]["final_logits"]
                )[0]
                self.assertEqual(list(info["action_probabilities"].values()), expected)
                self.assertEqual(brain.action_probabilities(values), expected)
                restored = restore_brain(brain.checkpoint())
                self.assertEqual(brain.checkpoint(), restored.checkpoint())
                self.assertEqual(brain.choose(values), restored.choose(values))
                self.assertEqual(brain.checkpoint(), restored.checkpoint())

    def test_each_actor_trains_private_late_parameters_and_resumes_exactly(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = configuration(kind)
                first = create_brain(config, ACTIONS, 2, 3)
                values = observation(config)
                initial = first.late.network.checkpoint()
                if kind == "grpo":
                    trajectories = []
                    for reward in (0.0, 2.0):
                        action = first.choose(values)
                        trajectories.append(
                            [
                                PolicyStep(
                                    values,
                                    ACTIONS.index(action),
                                    reward,
                                    first.pending[2],
                                    False,
                                    True,
                                )
                            ]
                        )
                    clone = restore_brain(first.checkpoint())
                    first.update_group(trajectories)
                    clone.update_group(trajectories)
                    self.assertEqual(first.reference_late.network.checkpoint(), initial)
                else:
                    clone = restore_brain(first.checkpoint())
                    for tick in range(4):
                        a = first.choose(values)
                        b = clone.choose(values)
                        self.assertEqual(a, b)
                        item = Experience(
                            values, a, float(tick + 1), values, False, tick == 3
                        )
                        first.learn(item)
                        clone.learn(item)
                self.assertEqual(first.checkpoint(), clone.checkpoint())
                self.assertNotEqual(first.late.network.checkpoint(), initial)
                self.assertEqual(
                    first.late.updates, 0 if kind == "trpo" else first.updates
                )
                if kind == "trpo":
                    self.assertTrue(first.last_metrics["policy_accepted"])
                    self.assertLessEqual(
                        first.last_metrics["empirical_kl"], config["max_kl"]
                    )

    def test_batched_private_action_sampling_matches_scalar_path(self):
        for kind in ("a2c", "reinforce", "grpo", "mappo"):
            with self.subTest(kind=kind):
                config = configuration(kind)
                brains = {i: create_brain(config, ACTIONS, 2, i + 3) for i in range(3)}
                for brain in brains.values():
                    set_adjustments(brain)
                cloned = {
                    i: restore_brain(brain.checkpoint()) for i, brain in brains.items()
                }
                values = {i: observation(config) for i in brains}
                self.assertEqual(
                    choose_actions(brains, values),
                    choose_actions(cloned, values, allow_batch=False),
                )
                for i, brain in brains.items():
                    self.assertEqual(brain.checkpoint(), cloned[i].checkpoint())

    def test_trial_neighbors_use_adjusted_probabilities_without_mutating_brains(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = configuration(kind)
                brain = create_brain(config, ACTIONS, 2, 3)
                set_adjustments(brain)
                values = observation(config)
                memories = {1: brain.hidden[:]} if hasattr(brain, "hidden") else {}
                expected = brain.action_probabilities(values)
                outputs = None
                if kind in ("a2c", "reinforce", "grpo"):
                    outputs = brain.network.predict(values)
                elif kind == "mappo":
                    outputs = brain.network.actor.predict(
                        values[: brain.network.inputs]
                    )
                before = brain.checkpoint()
                with patch.object(
                    grouped_rollouts, "sample_index", return_value=0
                ) as sampled:
                    grouped_rollouts.other_action(
                        brain,
                        values,
                        random.Random(1),
                        animal_id=1,
                        memories=memories,
                        outputs=outputs,
                    )
                    self.assertEqual(sampled.call_args.args[0], expected)
                self.assertEqual(brain.checkpoint(), before)

    def test_focal_grpo_trial_log_probabilities_use_the_late_policy(self):
        config = actor_environment("grpo")
        config["brains"] = {}
        config["consequence_learning"] = {"enabled": True}
        for name, species in config["species"].items():
            actions = ACTIONS + ["eat" if species["diet"] == "resource" else "attack"]
            template = configuration("grpo")
            template["observation_actions"] = actions[:]
            config["brains"][name] = template
            species["brain"] = name
            species["allowed_actions"] = actions
        experiment = Experiment(config)
        focal_id = next(iter(experiment.brains))
        focal = experiment.brains[focal_id]
        with patch.object(
            focal.late,
            "scores",
            side_effect=lambda values, _observation: [
                v + d for v, d in zip(values, (2, 0, -2, 1))
            ],
        ):
            trajectories = grouped_rollouts.collect_group(
                experiment.world, experiment.brains, focal_id
            )
            for trajectory in trajectories:
                for step in trajectory:
                    logits = focal._logits(
                        focal.network.predict(step.observation), step.observation
                    )
                    self.assertEqual(
                        step.log_probability,
                        policy_distribution(logits)[1][step.action],
                    )

    def test_recurrent_memory_never_receives_consequence_tail(self):
        for kind in ("recurrent_ppo", "lstm_ppo"):
            with self.subTest(kind=kind):
                config = configuration(kind)
                brain = create_brain(config, ACTIONS, 5, 6)
                values = observation(config)
                missing = list(values)
                missing[compact_layout(config).consequence_start :] = [0.0] * (
                    len(values) - compact_layout(config).consequence_start
                )
                set_adjustments(brain)
                _out, state = brain.network.step(values, brain.hidden)
                _other, other_state = brain.network.step(missing, brain.hidden)
                self.assertEqual(state, other_state)
                self.assertNotEqual(
                    brain.action_probabilities(values),
                    brain.action_probabilities(missing),
                )

    def test_mappo_critic_uses_physical_prefix_and_actual_context_only(self):
        config = configuration("mappo")
        brain = create_brain(config, ACTIONS, 5, 6)
        values = observation(config)
        packed = values + tuple(0.1 * i for i in range(16))
        changed = list(packed)
        layout = compact_layout(config)
        for i in range(layout.physical_width, layout.width):
            changed[i] = 100.0
        self.assertEqual(brain.network.value(packed), brain.network.value(changed))
        self.assertEqual(brain.network._critic_observation(packed)[-16:], packed[-16:])

    def test_grpo_rejects_both_updates_at_kl_gate(self):
        config = configuration("grpo")
        config["target_kl"] = 1e-10
        brain = create_brain(config, ACTIONS, 5, 6)
        values = observation(config)
        samples = [
            [PolicyStep(values, 0, reward, -20.0, False, True)] for reward in (0.0, 3.0)
        ]
        before = copy.deepcopy((brain.network.checkpoint(), brain.late.checkpoint()))
        brain.update_group(samples)
        self.assertTrue(brain.last_metrics["early_stopped"])
        self.assertEqual((brain.network.checkpoint(), brain.late.checkpoint()), before)

    # Keep finite-difference branches and their exact reference vectors together.
    # pylint: disable-next=too-many-locals
    def test_late_actor_parameter_jvp_and_fisher_include_adapter(self):
        with precision_scope("float64"):
            config = configuration("trpo")
            brain = create_brain(config, ACTIONS, 5, 6)
            values = observation(config)
            set_adjustments(brain)
            actor = ConsequenceActor(brain.network.actor, brain.late)
            outputs, tape = actor.forward(values)
            base = flatten(actor.layers)
            vector = [math.sin(i + 1) * 0.1 for i in range(len(base))]
            tangent = logit_tangent(actor, tape, vector)
            epsilon = 1e-6
            assign(actor.layers, [v + epsilon * d for v, d in zip(base, vector)])
            plus = actor.predict(values)
            assign(actor.layers, [v - epsilon * d for v, d in zip(base, vector)])
            minus = actor.predict(values)
            assign(actor.layers, base)
            for analytic, upper, lower in zip(tangent, plus, minus):
                self.assertAlmostEqual(
                    analytic, (upper - lower) / (2 * epsilon), places=8
                )
            p = policy_distribution(outputs)[0]
            applied = fisher_product(actor, [tape], [p], vector, 0.1)
            self.assertGreater(sum(v * f for v, f in zip(vector, applied)), 0)
            # Pure late parameter directions affect the constrained distribution.
            offset = len(flatten(brain.network.actor.layers))
            only_late = [0.0] * len(base)
            only_late[offset] = 1.0
            self.assertTrue(any(logit_tangent(actor, tape, only_late)))

    def test_recurrent_kl_rejection_preserves_actor_and_adapter(self):
        for kind in ("recurrent_ppo", "lstm_ppo"):
            with self.subTest(kind=kind):
                config = configuration(kind)
                config["target_kl"] = 1e-10
                brain = create_brain(config, ACTIONS, 5, 6)
                values = observation(config)
                action = brain.choose(values)
                brain.pending = (
                    brain.pending[0],
                    brain.pending[1],
                    -20.0,
                    *brain.pending[3:],
                )
                before = copy.deepcopy(
                    (brain.network.checkpoint(), brain.late.checkpoint())
                )
                brain.learn(Experience(values, action, 1.0, values, False, True))
                self.assertTrue(brain.last_metrics["early_stopped"])
                self.assertEqual(
                    (brain.network.checkpoint(), brain.late.checkpoint()), before
                )


if __name__ == "__main__":
    unittest.main()
