"""Small independent Q network, replay, target network and clipped loss.

Packed float32 parameters and standard-library math keep installation self-contained.
Networks are small deliberately; immutable replay tuples reduce overhead.
"""

import copy
import math
import random
from operator import mul
from typing import NamedTuple, Optional
from wtf.learning.activation_diagnostics import activation_sample
from wtf.simulation.tracking import tracking_width
from wtf.simulation.observations import BASE_WIDTHS
from wtf.simulation.soft_observations import soft_layout
from wtf.simulation.compact_observations import compact_layout
from wtf.simulation.social import social_width
from wtf.native import kernels
from wtf.native.kernels import gradient_zeros
from wtf.native.numeric import Float32, packed, plain, precision_of, restore_numeric


INPUTS = 20
TERRAIN_INPUTS = 32
MATING_INPUTS = 42
INTENT_INPUTS = 45


def observation_inputs(config):
    """Compute the observation width required by the brain contract."""
    if config.get("type") == "gep" and "gep_scene" in config:
        # Scene inputs are already compact; their named species contract fixes width.
        # pylint: disable=import-outside-toplevel
        from wtf.simulation.gep_scene import scene_names

        return len(scene_names(config))
    if config.get("observation_version", 1) >= 7:
        return compact_layout(config).width
    if config.get("observation_version", 1) == 6:
        return soft_layout(config).width
    base = BASE_WIDTHS[config.get("observation_version", 1)]
    return (
        base
        + 12 * (config.get("observation_top_k", 1) - 1)
        + tracking_width(config)
        + social_width(config)
    )


class Experience(NamedTuple):
    """One transition with separate terminal and time-limit flags."""

    observation: tuple
    action: str
    reward: float
    next_observation: Optional[tuple]
    terminated: bool
    truncated: bool = False


class Brain:
    """Independent value-learning controller with private replay and random state."""

    # This record/owner deliberately keeps its related fields and lifecycle operations
    # together without artificial wrappers.
    # pylint: disable=too-many-instance-attributes

    def __init__(self, config, actions, base_seed, individual_seed):
        self.config = copy.deepcopy(config)
        self.actions = list(actions)
        self.action_indices = {action: i for i, action in enumerate(self.actions)}
        self.hidden = config["hidden_layers"][0]
        # Import after the brain module has defined the observation contract.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from wtf.learning.late_consequence import LateConsequence, policy_input_width

        self.inputs = policy_input_width(config)
        if "late_consequence" in config:
            self.late = LateConsequence(config, actions)
            self.target_late = copy.deepcopy(self.late)
        self.rng = random.Random(individual_seed)
        self.training_rng = random.Random(individual_seed ^ 0x5F3759DF)
        init = random.Random(base_seed)
        self.weights = {
            "w1": [
                init.uniform(-1, 1) * math.sqrt(6 / (self.inputs + self.hidden))
                for _ in range(self.inputs * self.hidden)
            ],
            "b1": [0.0] * self.hidden,
            "w2": [
                init.uniform(-1, 1) * math.sqrt(6 / (self.hidden + len(actions)))
                for _ in range(self.hidden * len(actions))
            ],
            "b2": [0.0] * len(actions),
        }
        self.weights = packed(self.weights)
        self.target = {k: v.copy() for k, v in self.weights.items()}
        self.replay = []
        self.cursor = self.steps = self.updates = 0
        self.epsilon = config["exploration"]["initial"]

    def _hidden(self, observation, weights):

        # The optional CPython API is checked by its wrapper and native/reference
        # equivalence tests.
        # pylint: disable=c-extension-no-member

        observation = observation[: self.inputs]
        w1 = weights["w1"]
        hidden = self.hidden
        if kernels.native is not None and isinstance(w1, Float32):
            return kernels.native.affine(
                observation, w1, weights["b1"], True, 0, hidden
            )
        return [
            math.tanh(
                bias
                + sum(
                    map(mul, observation, w1[j * self.inputs : (j + 1) * self.inputs])
                )
            )
            for j, bias in enumerate(weights["b1"])
        ]

    def forward(self, observation, weights=None, *, apply_late=True):
        """Evaluate the network and retain intermediates needed by backpropagation."""

        # The optional CPython API is checked by its wrapper and native/reference
        # equivalence tests.
        # pylint: disable=c-extension-no-member

        w = self.weights if weights is None else weights
        h = self._hidden(observation, w)
        w2, hidden = w["w2"], self.hidden
        if kernels.native is not None and isinstance(w2, Float32):
            q = kernels.native.affine(h, w2, w["b2"], False, 0, len(self.actions))
            if apply_late and hasattr(self, "late"):
                head = self.target_late if w is self.target else self.late
                q = head.adjust_values(q, observation)
            return h, q
        # Preserve summation order for policies, diagnostics and target values.
        q = [
            bias + sum(map(mul, h, w2[a * hidden : (a + 1) * hidden]))
            for a, bias in enumerate(w["b2"])
        ]
        if apply_late and hasattr(self, "late"):
            head = self.target_late if w is self.target else self.late
            q = head.adjust_values(q, observation)
        return h, q

    def choose(self, observation, explore=True, random_baseline=False):
        """Choose an action using this animal's private policy and exploration state."""
        if random_baseline or (explore and self.rng.random() < self.epsilon):
            return self.rng.choice(self.actions)
        q = self.forward(observation)[1]
        return self.actions[max(range(len(q)), key=q.__getitem__)]

    def learn(self, experience):
        """Consume a transition and apply the configured learning schedule."""

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-branches
        # pylint: disable=too-many-locals
        # The optional CPython API is checked by its wrapper and native/reference
        # equivalence tests.
        # pylint: disable=c-extension-no-member

        c = self.config
        if len(self.replay) < c["replay_capacity"]:
            self.replay.append(experience)
        else:
            self.replay[self.cursor] = experience
        self.cursor = (self.cursor + 1) % c["replay_capacity"]
        self.steps += 1
        self.epsilon = max(
            c["exploration"]["minimum"],
            self.epsilon * c["exploration"]["decay_per_decision"],
        )
        if (
            len(self.replay) < max(c["learning_starts_after"], c["batch_size"])
            or self.steps % c["train_every_steps"]
        ):
            return
        gradients = {k: gradient_zeros(v) for k, v in self.weights.items()}
        gw1, gb1, gw2, gb2 = (gradients[k] for k in ("w1", "b1", "w2", "b2"))
        late_gradients = self.late.network.zeros() if hasattr(self, "late") else None
        w2, hidden = self.weights["w2"], self.hidden
        for e in self.training_rng.sample(self.replay, c["batch_size"]):
            h = self._hidden(e.observation, self.weights)
            a = self.action_indices[e.action]
            # Only Q(s, action_taken) contributes to this replay loss. Other
            # output heads are still computed for policy and target inference.
            offset = a * hidden
            value = (
                kernels.native.affine(h, w2, self.weights["b2"], False, a, a + 1)[0]
                if kernels.native is not None and isinstance(w2, Float32)
                else self.weights["b2"][a]
                + sum(map(mul, h, w2[offset : offset + hidden]))
            )
            if late_gradients is not None:
                value += self.late.residuals(e.observation)[a]
            expected = e.reward
            if not e.terminated:
                expected += c["discount_factor"] * max(
                    self.forward(e.next_observation, self.target)[1]
                )
            delta = max(-1.0, min(1.0, value - expected))
            if late_gradients is not None:
                derivative = [0.0] * len(self.actions)
                derivative[a] = delta
                self.late.accumulate(e.observation, derivative, late_gradients)
            if kernels.native is not None and isinstance(w2, Float32):
                kernels.native.q_backward(
                    e.observation[: self.inputs], h, w2, a, gw1, gb1, gw2, gb2, delta
                )
            else:
                gb2[a] += delta
                for j in range(self.hidden):
                    gw2[a * hidden + j] += delta * h[j]
                    dh = delta * w2[a * hidden + j] * (1 - h[j] ** 2)
                    gb1[j] += dh
                    offset = j * self.inputs
                    for i, x in enumerate(e.observation[: self.inputs]):
                        gw1[offset + i] += dh * x
        scale = c["learning_rate"] / c["batch_size"]
        for k, gradient in gradients.items():
            if kernels.native is not None and isinstance(self.weights[k], Float32):
                kernels.native.sgd(self.weights[k], gradient, scale)
                continue
            for i, value in enumerate(gradient):
                self.weights[k][i] -= scale * value
        if late_gradients is not None:
            self.late.apply(late_gradients, c["batch_size"])
        self.updates += 1
        if self.updates % c["target_update_every_training_steps"] == 0:
            for key, values in self.weights.items():
                self.target[key][:] = values
            if late_gradients is not None:
                self.target_late.network.layers = copy.deepcopy(
                    self.late.network.layers
                )

    def diagnostics(self, observation, include_activations=False):
        """Return predictions and optional activation samples for inspection."""
        if hasattr(self, "late"):
            hidden, raw = self.forward(observation, apply_late=False)
            late_info = self.late.diagnostic(raw, observation)
            outputs = late_info["final_logits"]
        else:
            hidden, outputs = self.forward(observation)
            late_info = None
        info = {
            "algorithm": "q_learning",
            "features": observation,
            "action_values": dict(zip(self.actions, outputs)),
            "epsilon": self.epsilon,
            "updates": self.updates,
            "replay_size": len(self.replay),
        }
        if late_info is not None:
            info["late_consequence"] = {**late_info, "output_kind": "q_values"}
        return activation_sample(info, [hidden]) if include_activations else info

    def checkpoint(self):
        """Serialize state required to resume this component."""
        state = {
            "precision": precision_of(self),
            "config": copy.deepcopy(self.config),
            "actions": self.actions[:],
            "weights": plain(self.weights),
            "target": plain(self.target),
            "replay": [
                {
                    "observation": tuple(e.observation),
                    "action": e.action,
                    "reward": e.reward,
                    "next_observation": (
                        tuple(e.next_observation)
                        if e.next_observation is not None
                        else None
                    ),
                    "terminated": e.terminated,
                    "truncated": e.truncated,
                }
                for e in self.replay
            ],
            "cursor": self.cursor,
            "steps": self.steps,
            "updates": self.updates,
            "epsilon": self.epsilon,
            "rng_state": self.rng.getstate(),
            "training_rng_state": self.training_rng.getstate(),
        }

        if hasattr(self, "late"):
            state["late"] = self.late.checkpoint()
            state["target_late"] = self.target_late.checkpoint()
        return state

    @classmethod
    def restore(cls, state):
        """Reconstruct the component from its persisted continuation state."""

        # Keep independent numeric/compatibility or benchmark paths explicit to
        # preserve their exact contracts.
        # pylint: disable=duplicate-code

        b = cls(state["config"], state["actions"], 0, 0)
        for k in ("cursor", "steps", "updates", "epsilon"):
            setattr(b, k, copy.deepcopy(state[k]))
        restore_numeric(b, state)
        b.replay = [
            Experience(
                tuple(e["observation"]),
                e["action"],
                e["reward"],
                None if e["next_observation"] is None else tuple(e["next_observation"]),
                e["terminated"],
                e["truncated"],
            )
            for e in state["replay"]
        ]

        def tuples(value):
            return (
                tuple(tuples(x) for x in value)
                if isinstance(value, (list, tuple))
                else value
            )

        b.rng.setstate(tuples(state["rng_state"]))
        b.training_rng.setstate(tuples(state["training_rng_state"]))
        return b
