"""Exact native private late-adapter gradients and continuation across actor families."""

# Native extension APIs and test fixtures intentionally expose private state.
# pylint: disable=c-extension-no-member,protected-access
# Descriptive regression names identify the behavioral contract.
# pylint: disable=missing-class-docstring,missing-function-docstring

import math
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_cpp_actor_policies import KINDS, settings
from wtf.learning.brain import Experience, observation_inputs
from wtf.learning.brains import create_brain, restore_brain
from wtf.learning.policy_gradients import PolicyStep
from wtf.learning.ppo import policy_distribution
from wtf.simulation.compact_observations import compact_layout

ACTIONS = ["move_forward", "turn_left", "rest", "eat", "reproduce"]


def late_settings(kind):
    config = settings(kind, [4, 3])
    config.update(
        observation_version=7,
        observation_actions=ACTIONS[:],
        consequence_observation=True,
        consequence_scope="both",
        late_consequence={"max_adjustment": 2},
        social_observation={"history_steps": 4, "max_neighbors": 8},
        target_kl=0,
    )
    return config


def evidence(config, step):
    layout = compact_layout(config)
    values = [math.sin(step * 0.17 + i * 0.23) * 0.7 for i in range(layout.width)]
    for start in range(layout.physical_width, len(values), 4):
        values[start : start + 4] = [0.8, 0.2, 0.4, 0.6]
    return tuple(values)


@unittest.skipUnless(
    _engine is not None and hasattr(_engine, "policy_create"),
    "Build the optional native policy factory",
)
class NativeLateActorTests(unittest.TestCase):
    # Compare every private array, RNG, sample and lifecycle boundary, not only actions.
    # pylint: disable-next=too-many-locals
    def test_all_actor_families_train_and_restore_the_adjusted_policy(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = late_settings(kind)
                brain = create_brain(config, ACTIONS, 17, 901)
                self.assertEqual(brain.late.layout.width, observation_inputs(config))
                for i in range(len(brain.late.network.layers[0]["weights"])):
                    brain.late.network.layers[0]["weights"][i] = (
                        math.sin(i * 0.13) * 0.04
                    )
                # References are independently frozen, so do not update reference_late.
                handle = _engine.policy_create(brain.checkpoint())
                initial = encoded(brain.late.network.checkpoint())
                for step in range(24):
                    current, following = evidence(config, step), evidence(
                        config, step + 1
                    )
                    action = brain.choose(current)
                    self.assertEqual(
                        action, _engine.policy_choose(handle, current, True)
                    )
                    self.assertEqual(
                        encoded(brain.diagnostics(current, include_activations=True)),
                        encoded(_engine.policy_diagnostics(handle, current, True)),
                    )
                    terminal = step in (11, 23)
                    reward = math.sin(step * 0.41) - 0.1
                    next_input = None if terminal else following
                    brain.learn(
                        Experience(current, action, reward, next_input, terminal)
                    )
                    _engine.policy_learn(
                        handle, current, action, reward, next_input, terminal, False
                    )
                    if kind == "grpo" and step % 3 == 2:
                        groups = []
                        for group in range(3):
                            trajectory = []
                            for t in range(group + 1):
                                obs = evidence(config, step + t + group)
                                logits = brain.network.predict(obs)
                                logits = brain.late.adjusted(logits + [0.0], obs)[:-1]
                                logs = policy_distribution(logits)[1]
                                index = (t + group) % len(ACTIONS)
                                trajectory.append(
                                    PolicyStep(
                                        obs,
                                        index,
                                        math.sin(t * 0.3 + group),
                                        logs[index],
                                        t == group,
                                        False,
                                    )
                                )
                            groups.append(trajectory)
                        brain.update_group(groups)
                        _engine.policy_group(
                            handle, [[item._asdict() for item in row] for row in groups]
                        )
                    self.assertEqual(
                        encoded(brain.checkpoint()),
                        encoded(_engine.policy_checkpoint(handle)),
                    )
                    if step == 12:
                        state = brain.checkpoint()
                        brain = restore_brain(state)
                        handle = _engine.policy_create(state)
                self.assertNotEqual(initial, encoded(brain.late.network.checkpoint()))

    def test_grpo_kl_rejection_keeps_both_parameter_owners_unchanged(self):
        config = late_settings("grpo")
        config["target_kl"] = 0.000001
        brain = create_brain(config, ACTIONS, 17, 901)
        handle = _engine.policy_create(brain.checkpoint())
        before = encoded(brain.late.checkpoint())
        groups = [
            [
                PolicyStep(
                    evidence(config, group), group, float(group), -50.0, True, False
                )
            ]
            for group in range(3)
        ]
        brain.update_group(groups)
        _engine.policy_group(
            handle, [[item._asdict() for item in row] for row in groups]
        )
        self.assertEqual(
            encoded(brain.checkpoint()), encoded(_engine.policy_checkpoint(handle))
        )
        self.assertEqual(before, encoded(brain.late.checkpoint()))
        self.assertEqual(brain.updates, 0)
        self.assertTrue(brain.last_metrics["early_stopped"])

    def test_recurrent_kl_rejection_keeps_both_parameter_owners_unchanged(self):
        for kind in ("recurrent_ppo", "lstm_ppo"):
            with self.subTest(kind=kind):
                config = late_settings(kind)
                config["target_kl"] = 0.000001
                brain = create_brain(config, ACTIONS, 17, 901)
                for step in range(6):
                    obs = evidence(config, step)
                    action = brain.choose(obs)
                    brain.learn(
                        Experience(obs, action, 1.0, evidence(config, step + 1), False)
                    )
                obs = evidence(config, 6)
                action = brain.choose(obs)
                state = brain.checkpoint()
                for sample in state["rollout"]:
                    sample["log_probability"] = -50.0
                state["pending"] = (*state["pending"][:2], -50.0, *state["pending"][3:])
                brain = restore_brain(state)
                handle = _engine.policy_create(state)
                before = encoded(brain.late.checkpoint())
                brain.learn(Experience(obs, action, 1.0, None, True))
                _engine.policy_learn(handle, obs, action, 1.0, None, True, False)
                self.assertEqual(
                    encoded(brain.checkpoint()),
                    encoded(_engine.policy_checkpoint(handle)),
                )
                self.assertEqual(before, encoded(brain.late.checkpoint()))
                self.assertEqual(brain.updates, 0)
                self.assertTrue(brain.last_metrics["early_stopped"])


if __name__ == "__main__":
    unittest.main()
