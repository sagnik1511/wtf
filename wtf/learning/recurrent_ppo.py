"""GRU PPO with chronological truncated backpropagation through time."""

import math
import random
from operator import mul
from typing import NamedTuple
from wtf.learning.activation_diagnostics import activation_sample
from wtf.native import kernels
from wtf.native.kernels import gradient_zeros
from wtf.native.numeric import Float32, packed
from wtf.learning.late_consequence import policy_input_width
from wtf.learning.ppo import MLP, PPOBrain, advantages_and_returns


class RecurrentStep(NamedTuple):
    """One recurrent rollout sample and its memory/context information."""

    # Keep independent numeric/compatibility or benchmark paths explicit to preserve
    # their exact contracts.
    # pylint: disable=duplicate-code

    observation: tuple
    action: int
    reward: float
    log_probability: float
    value: float
    next_value: float
    terminated: bool
    truncated: bool
    hidden: tuple


def sigmoid(value):
    """Evaluate the stable sigmoid used by recurrent gates."""
    return (
        1.0 / (1.0 + math.exp(-value))
        if value >= 0
        else math.exp(value) / (1.0 + math.exp(value))
    )


class GRUNetwork:
    """GRU memory cell followed by a policy/value head."""

    def __init__(self, config, actions, seed):
        self.hidden_size = h = config["recurrent_size"]
        self.inputs = policy_input_width(config)
        rng = random.Random(seed ^ 0x6A09E667)
        self.cell = {
            "input_weights": [
                rng.uniform(-1, 1) * math.sqrt(6 / (self.inputs + h))
                for _ in range(3 * h * self.inputs)
            ],
            "recurrent_weights": [
                rng.uniform(-1, 1) * math.sqrt(3 / h) for _ in range(3 * h * h)
            ],
            "bias": [0.0] * (3 * h),
        }
        self.cell = packed(self.cell)
        self.head = MLP(config["network"]["hidden_layers"], actions, seed, inputs=h)

    @property
    def layers(self):
        """Expose the ordered trainable parameter layers."""
        return [self.cell] + self.head.layers

    @layers.setter
    def layers(self, values):
        """Expose the ordered trainable parameter layers."""
        self.cell, self.head.layers = values[0], values[1:]

    def zeros(self):
        """Allocate zero gradients matching the ordered parameter layout."""
        return [
            {k: gradient_zeros(v) for k, v in layer.items()} for layer in self.layers
        ]

    clear_gradients = staticmethod(MLP.clear_gradients)

    def step(self, observation, hidden, tape=False, value_only=False):
        """Advance the recurrent memory and evaluate the policy/value head."""

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-locals
        # The optional CPython API is checked by its wrapper and native/reference
        # equivalence tests.
        # pylint: disable=c-extension-no-member

        if len(observation) > self.inputs:
            observation = observation[: self.inputs]
        h = self.hidden_size
        wx, wh, bias = (
            self.cell[k] for k in ("input_weights", "recurrent_weights", "bias")
        )
        if kernels.available("gru_step") and isinstance(wx, Float32):
            current, gates = kernels.native.gru_step(
                observation, hidden, wx, wh, bias, tape
            )
            if tape:
                outputs, ht = self.head.forward(current)
                return outputs, current, (tuple(observation), tuple(hidden), *gates, ht)
            return (
                self.head.value(current) if value_only else self.head.predict(current)
            ), current

        def gate(offset, previous, activation):
            return [
                activation(
                    bias[offset + j]
                    + sum(
                        map(
                            mul,
                            observation,
                            wx[
                                (offset + j)
                                * self.inputs : (offset + j + 1)
                                * self.inputs
                            ],
                        )
                    )
                    + sum(
                        map(mul, previous, wh[(offset + j) * h : (offset + j + 1) * h])
                    )
                )
                for j in range(h)
            ]

        z, r = gate(0, hidden, sigmoid), gate(h, hidden, sigmoid)
        rh = [a * b for a, b in zip(r, hidden)]
        candidate = gate(2 * h, rh, math.tanh)
        current = [(1 - a) * n + a * old for a, n, old in zip(z, candidate, hidden)]
        if tape:
            outputs, ht = self.head.forward(current)
            return (
                outputs,
                current,
                (tuple(observation), tuple(hidden), z, r, candidate, rh, ht),
            )
        return (
            self.head.value(current) if value_only else self.head.predict(current)
        ), current

    def backward(self, tape, output_gradient, future_gradient, gradients):
        """Propagate stored recurrent derivatives into parameter gradients."""

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-locals
        # The optional CPython API is checked by its wrapper and native/reference
        # equivalence tests.
        # pylint: disable=c-extension-no-member

        x, old, z, r, candidate, rh, ht = tape
        h = self.hidden_size
        derivative = self.head.accumulate_gradient(
            ht, output_gradient, gradients[1:], return_input_gradient=True
        )
        if (
            kernels.available("gru_backward")
            and isinstance(self.cell["recurrent_weights"], Float32)
            and not isinstance(gradients[0]["bias"], list)
        ):
            return kernels.native.gru_backward(
                (x, old, z, r, candidate, rh, derivative, future_gradient),
                self.cell["recurrent_weights"],
                gradients[0],
            )
        dh = [a + b for a, b in zip(derivative, future_gradient)]
        dz = [d * (v - n) * a * (1 - a) for d, v, n, a in zip(dh, old, candidate, z)]
        dn = [d * (1 - a) * (1 - n * n) for d, a, n in zip(dh, z, candidate)]
        wh = self.cell["recurrent_weights"]
        drh = [sum(dn[j] * wh[(2 * h + j) * h + i] for j in range(h)) for i in range(h)]
        dr = [d * v * a * (1 - a) for d, v, a in zip(drh, old, r)]
        previous_gradient = [
            dh[i] * z[i]
            + drh[i] * r[i]
            + sum(dz[j] * wh[j * h + i] + dr[j] * wh[(h + j) * h + i] for j in range(h))
            for i in range(h)
        ]
        gradient = gradients[0]
        for offset, delta, previous in ((0, dz, old), (h, dr, old), (2 * h, dn, rh)):
            for j, d in enumerate(delta):
                row = offset + j
                gradient["bias"][row] += d
                for i, v in enumerate(x):
                    gradient["input_weights"][row * self.inputs + i] += d * v
                for i, v in enumerate(previous):
                    gradient["recurrent_weights"][row * h + i] += d * v
        return previous_gradient

    def checkpoint(self):
        """Serialize state required to resume this component."""
        return [{k: list(v) for k, v in layer.items()} for layer in self.layers]


class RecurrentPPOBrain(PPOBrain):
    """PPO learner with private GRU state and sequence updates."""

    algorithm = "recurrent_ppo"

    def __init__(self, config, actions, base_seed, individual_seed):
        super().__init__(config, actions, base_seed, individual_seed)
        self.hidden = [0.0] * config["recurrent_size"]

    def _new_network(self, config, actions, seed):
        return GRUNetwork(config, actions, seed)

    def reset_memory(self):
        """Reset this animal's recurrent state at the appropriate boundary."""
        self.hidden = [0.0] * self.config["recurrent_size"]

    def action_probabilities(self, observation):
        outputs, _ = self.network.step(observation, self.hidden)
        return self.distribution(outputs, observation)[0]

    def choose(self, observation, explore=True, random_baseline=False):
        before = tuple(self.hidden)
        outputs, self.hidden = self.network.step(observation, before)
        probabilities, logs = self.distribution(outputs, observation)
        if random_baseline:
            return self.rng.choice(self.actions)
        if not explore:
            return self.actions[
                max(range(len(probabilities)), key=probabilities.__getitem__)
            ]
        draw, cumulative = self.rng.random(), 0.0
        action = len(probabilities) - 1
        for i, p in enumerate(probabilities):
            cumulative += p
            if draw < cumulative:
                action = i
                break
        self.pending = (tuple(observation), action, logs[action], outputs[-1], before)
        return self.actions[action]

    def learn(self, experience):

        # Keep independent numeric/compatibility or benchmark paths explicit to
        # preserve their exact contracts.
        # pylint: disable=duplicate-code

        action = self.action_indices[experience.action]
        if self.pending is None or self.pending[:2] != (
            tuple(experience.observation),
            action,
        ):
            raise ValueError("Recurrent PPO requires choose() before learn()")
        obs, action, logp, value, hidden = self.pending
        self.pending = None
        next_value = 0.0
        if not experience.terminated:
            if experience.next_observation is None:
                raise ValueError(
                    "Recurrent PPO requires a nonterminal next observation"
                )
            next_value = self.network.step(
                experience.next_observation, self.hidden, value_only=True
            )[0]
        self.rollout.append(
            RecurrentStep(
                obs,
                action,
                experience.reward,
                logp,
                value,
                next_value,
                experience.terminated,
                experience.truncated,
                hidden,
            )
        )
        self.steps += 1
        if (
            len(self.rollout) >= self.config["rollout_steps"]
            or experience.terminated
            or experience.truncated
        ):
            self._update()
        if experience.terminated or experience.truncated:
            self.reset_memory()

    def _update(self):

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-locals

        # Keep independent numeric/compatibility or benchmark paths explicit to
        # preserve their exact contracts.
        # pylint: disable=duplicate-code

        c = self.config
        advantages, targets = advantages_and_returns(
            self.rollout, c["discount_factor"], c["gae_lambda"]
        )
        if c["normalize_advantages"] and len(advantages) > 1:
            mean = sum(advantages) / len(advantages)
            std = math.sqrt(
                sum((a - mean) ** 2 for a in advantages) / len(advantages) + 1e-8
            )
            advantages = [(a - mean) / std for a in advantages]
        length = c["sequence_length"]
        sequences = [
            list(range(i, min(i + length, len(self.rollout))))
            for i in range(0, len(self.rollout), length)
        ]
        per_batch = max(1, c["batch_size"] // length)
        gradients, totals, samples, stopped = self.network.zeros(), {}, 0, False
        for _ in range(c["epochs"]):
            self.training_rng.shuffle(sequences)
            for offset in range(0, len(sequences), per_batch):
                self.network.clear_gradients(gradients)
                late_gradients = (
                    self.late.network.zeros() if hasattr(self, "late") else None
                )
                batch_metrics, count = {}, 0
                for indices in sequences[offset : offset + per_batch]:
                    hidden = self.rollout[indices[0]].hidden
                    tapes = []
                    for i in indices:
                        step = self.rollout[i]
                        outputs, hidden, tape = self.network.step(
                            step.observation, hidden, tape=True
                        )
                        _, derivative, info = self.objective(
                            outputs, step, advantages[i], targets[i]
                        )
                        if late_gradients is not None:
                            self.late.accumulate(
                                step.observation, derivative, late_gradients
                            )
                        tapes.append((tape, derivative))
                        for key, value in info.items():
                            batch_metrics[key] = batch_metrics.get(key, 0.0) + value
                        count += 1
                    future = [0.0] * len(self.rollout[indices[0]].hidden)
                    for tape, derivative in reversed(tapes):
                        future = self.network.backward(
                            tape, derivative, future, gradients
                        )
                if c.get("target_kl", 0.03) and batch_metrics[
                    "approximate_kl"
                ] / count > c.get("target_kl", 0.03):
                    stopped = True
                    break
                self._adam_step(gradients, count)
                if late_gradients is not None:
                    self.late.apply(late_gradients, count)
                samples += count
                for key, value in batch_metrics.items():
                    totals[key] = totals.get(key, 0.0) + value
            if stopped:
                break
        self.rollout_updates += 1
        self.last_metrics = (
            {k: v / samples for k, v in totals.items()} if samples else {}
        )
        self.last_metrics["early_stopped"] = stopped
        self.rollout.clear()

    def diagnostics(self, observation, include_activations=False):
        if include_activations:
            outputs, current, tape = self.network.step(
                observation, self.hidden, tape=True
            )
        else:
            outputs, _ = self.network.step(observation, self.hidden)
        probabilities, logs, late_info = self._diagnostic_distribution(
            outputs, observation
        )
        info = {
            "algorithm": self.algorithm,
            "features": observation,
            "action_probabilities": dict(zip(self.actions, probabilities)),
            "state_value": outputs[-1],
            "entropy": -sum((p * lp for p, lp in zip(probabilities, logs))),
            "updates": self.updates,
            "rollout_updates": self.rollout_updates,
            "buffer_kind": "sequence",
            "buffer_size": len(self.rollout),
            "recurrent_size": len(self.hidden),
            "memory_norm": math.sqrt(sum((v * v for v in self.hidden))),
            "training_metrics": self.last_metrics.copy(),
        }
        if late_info is not None:
            info["late_consequence"] = late_info
        if include_activations:
            return activation_sample(
                info, [current] + list(tape[-1][1:-1]), self.hidden
            )
        return info

    def checkpoint(self):
        state = super().checkpoint()
        state["hidden"] = self.hidden[:]
        return state

    @classmethod
    def restore(cls, state):
        # Reuse PPO restoration for optimizer/RNG fields, then restore sequence state.

        # Keep independent numeric/compatibility or benchmark paths explicit to
        # preserve their exact contracts.
        # pylint: disable=duplicate-code

        compatible = dict(state, rollout=[], pending=None)
        b = super().restore(compatible)
        b.hidden = list(state["hidden"])
        b.rollout = [
            RecurrentStep(
                tuple(s["observation"]),
                s["action"],
                s["reward"],
                s["log_probability"],
                s["value"],
                s["next_value"],
                s["terminated"],
                s["truncated"],
                tuple(s["hidden"]),
            )
            for s in state["rollout"]
        ]
        pending = state.get("pending")
        b.pending = (
            None
            if pending is None
            else (tuple(pending[0]), *pending[1:4], tuple(pending[4]))
        )
        return b
