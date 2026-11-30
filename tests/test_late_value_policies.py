"""Late value targets, quantile gradients and private continuation are consistent."""

# Regression probes intentionally inspect private training/optional extension state.
# pylint: disable=protected-access,c-extension-no-member
import copy
import math
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_late_explainability import late_brain
from tests.test_cpp_value_policies import mismatch
from wtf.learning.brain import Experience
from wtf.learning.brains import restore_brain
from wtf.simulation.compact_observations import compact_layout

KINDS = ("q_network", "dqn", "ddqn", "qrdqn", "discrete_sac")


def observation(brain, step):
    """Include nonzero saved evidence and changing physical needs."""
    layout = compact_layout(brain.config)
    values = [0.3 + math.sin(i + step * 0.3) * 0.2 for i in range(layout.width)]
    for index in range(layout.physical_width, layout.width, 4):
        values[index : index + 4] = [0.7, 0.2, 0.4, 0.6]
    return tuple(values)


class LateValueTests(unittest.TestCase):
    """Targets use their own adapter, while SAC trains the final categorical actor."""

    def test_each_value_family_learns_and_restores_exactly(self):
        """Each private adapter updates and survives exact continuation."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                brain.config.update(
                    batch_size=2,
                    learning_starts_after=2,
                    train_every_steps=1,
                    target_update_every_training_steps=2,
                )
                initial = encoded(brain.late.network.checkpoint())
                restored = restore_brain(brain.checkpoint())
                for step in range(8):
                    current, following = observation(brain, step), observation(
                        brain, step + 1
                    )
                    action = brain.choose(current)
                    self.assertEqual(action, restored.choose(current))
                    experience = Experience(
                        current, action, math.sin(step + 0.3), following, False
                    )
                    brain.learn(experience)
                    restored.learn(experience)
                    self.assertEqual(
                        encoded(brain.checkpoint()), encoded(restored.checkpoint())
                    )
                    if (
                        brain.updates
                        and brain.updates % 2 == 0
                        and hasattr(brain, "target_late")
                    ):
                        self.assertEqual(
                            brain.late.network.checkpoint(),
                            brain.target_late.network.checkpoint(),
                        )
                        self.assertIsNot(
                            brain.late.network.layers[0]["weights"],
                            brain.target_late.network.layers[0]["weights"],
                        )
                self.assertNotEqual(initial, encoded(brain.late.network.checkpoint()))

    def test_ddqn_target_and_qrdqn_quantiles_use_target_adjustment(self):
        """Target evidence changes value bootstraps independently of online state."""
        for kind in ("dqn", "ddqn", "qrdqn"):
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                current = observation(brain, 0)
                before = brain.values(current, brain.target_network)
                for layer in brain.target_late.network.layers:
                    for i, _ in enumerate(layer["weights"]):
                        layer["weights"][i] += 0.1
                after = brain.values(current, brain.target_network)
                self.assertNotEqual(before, after)
                self.assertNotEqual(
                    brain.late.network.checkpoint(),
                    brain.target_late.network.checkpoint(),
                )
                if kind == "ddqn":
                    best = max(
                        range(len(brain.actions)), key=brain.values(current).__getitem__
                    )
                    self.assertEqual(brain.bootstrap(current), after[best])

    @unittest.skipUnless(_engine is not None, "Build optional native engine")
    def test_exact_native_values_and_sac_every_update_and_restore(self):
        """Native updates match every private array, RNG and replay sample."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                brain.config.update(
                    batch_size=2,
                    learning_starts_after=2,
                    train_every_steps=1,
                    target_update_every_training_steps=2,
                )
                # LateAdapter also reads config owned by its own private copy.
                handle = _engine.policy_create(brain.checkpoint())
                for step in range(10):
                    current, following = observation(brain, step), observation(
                        brain, step + 1
                    )
                    action = brain.choose(current)
                    self.assertEqual(
                        action, _engine.policy_choose(handle, current, True)
                    )
                    terminal = step == 9
                    next_obs = None if terminal else following
                    reward = math.sin(step + 0.3)
                    brain.learn(Experience(current, action, reward, next_obs, terminal))
                    _engine.policy_learn(
                        handle, current, action, reward, next_obs, terminal, False
                    )
                    actual = _engine.policy_checkpoint(handle)
                    expected = brain.checkpoint()
                    self.assertEqual(
                        encoded(expected),
                        encoded(actual),
                        str(mismatch(expected, actual)),
                    )
                    if step == 5:
                        brain = restore_brain(copy.deepcopy(expected))
                        handle = _engine.policy_create(expected)
