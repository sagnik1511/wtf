"""Independent late-routing review regressions for captured private state."""

# Numerical tests inspect private parameter/checkpoint state deliberately.
# pylint: disable=protected-access,c-extension-no-member
import math
import unittest
from unittest.mock import patch

from tests.native_core_support import _engine, encoded
from tests.test_late_actor_policies import ACTIONS, configuration, observation
from tests.test_late_native_actors import (
    late_settings,
    evidence,
    ACTIONS as NATIVE_ACTIONS,
)
from wtf.learning.brain import Experience
from wtf.learning.brains import create_brain, restore_brain
from wtf.learning.late_consequence import LateConsequence
from wtf.learning.trpo import ConsequenceActor, assign, flatten, logit_tangent
from wtf.native.numeric import precision_scope


def bias_first_late(brain):
    """Simulate a valid parameter dictionary restored from sorted-key JSON."""
    layer = brain.late.network.layers[0]
    brain.late.network.layers[0] = {"bias": layer["bias"], "weights": layer["weights"]}


class LateReviewTests(unittest.TestCase):
    """Ordering and restoration preserve the actual constrained private policy."""

    def test_bias_first_late_trpo_tangent_matches_finite_difference(self):
        """The late JVP must partition the same vector that flatten/assign use."""
        with precision_scope("float64"):
            config = configuration("trpo")
            brain = create_brain(config, ACTIONS, 42, 123)
            bias_first_late(brain)
            actor = ConsequenceActor(brain.network.actor, brain.late)
            current = observation(config)
            _, tape = actor.forward(current)
            base = flatten(actor.layers)
            direction = [math.sin(i + 0.5) * 0.01 for i in range(len(base))]
            actual = logit_tangent(actor, tape, direction)
            epsilon = 1e-5
            assign(actor.layers, [x + epsilon * y for x, y in zip(base, direction)])
            plus = actor.predict(current)
            assign(actor.layers, [x - epsilon * y for x, y in zip(base, direction)])
            minus = actor.predict(current)
            assign(actor.layers, base)
            for tangent, high, low in zip(actual, plus, minus):
                self.assertAlmostEqual(tangent, (high - low) / (2 * epsilon), places=9)

    def test_ppo_restore_unpacks_private_late_state_once(self):
        """One numeric restore owns the private head; no duplicate packed copies."""
        config = configuration("a2c")
        brain = create_brain(config, ACTIONS, 42, 123)
        state = brain.checkpoint()
        restore = LateConsequence.restore_state
        calls = []

        def tracked(head, *args):
            calls.append(head)
            return restore(head, *args)

        with patch.object(LateConsequence, "restore_state", tracked):
            restored = restore_brain(state)
        self.assertEqual(len(calls), 1)
        self.assertEqual(encoded(state), encoded(restored.checkpoint()))

    @unittest.skipUnless(_engine is not None, "Build optional native policy factory")
    def test_bias_first_late_trpo_has_exact_native_continuation(self):
        """Fisher products and line search use the same captured late ordering."""
        config = late_settings("trpo")
        brain = create_brain(config, NATIVE_ACTIONS, 17, 901)
        bias_first_late(brain)
        for i, _ in enumerate(brain.late.network.layers[0]["weights"]):
            brain.late.network.layers[0]["weights"][i] = math.sin(i * 0.13) * 0.04
        handle = _engine.policy_create(brain.checkpoint())
        for step in range(16):
            current = evidence(config, step)
            following = evidence(config, step + 1)
            action = brain.choose(current)
            self.assertEqual(action, _engine.policy_choose(handle, current, True))
            terminated = step in (7, 15)
            reward = math.sin(step * 0.41) - 0.1
            next_input = None if terminated else following
            brain.learn(Experience(current, action, reward, next_input, terminated))
            _engine.policy_learn(
                handle, current, action, reward, next_input, terminated, False
            )
            self.assertEqual(
                encoded(brain.checkpoint()), encoded(_engine.policy_checkpoint(handle))
            )
            if step == 8:
                state = brain.checkpoint()
                brain = restore_brain(state)
                handle = _engine.policy_create(state)
