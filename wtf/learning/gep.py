"""Non-neural, compact-state case matching with bounded selective memories.

Projection plans are immutable and cached. Animal decisions never mutate memory;
only completed observed return windows teach a case. Shared banks are owned by
an experiment and never serialized into every private brain.
"""

import copy
from collections import Counter
import heapq
from functools import lru_cache
import math
import random
import re

from wtf.simulation.compact_observations import SCENT_PARTS, compact_layout

DEFAULTS = {
    "capacity": 128,
    "shared_capacity": 512,
    "neighbors": 5,
    "metric": "weighted_euclidean",
    "bandwidth": 0.35,
    "merge_distance": 0.08,
    "recency_half_life": 2000,
    "personal_weight": 1.0,
    "species_weight": 1.0,
    "significance_weight": 2.0,
    "novelty_weight": 1.0,
    "evidence_weight": 0.25,
    "recency_weight": 0.25,
    "return_horizon": 16,
    "diagnostics_matches": 3,
}
GROUPS = ("internal", "food", "threat", "mating", "geography", "scent", "neighbors")
TARGET = re.compile(
    r"^(Food|Prey|Predator|Edible animal|Threat) (\d+) (forward|right|present)$"
)


def settings(config):
    """Resolve and validate a detached non-neural policy contract."""
    if config.get("observation_version") not in (7, 8):
        raise ValueError("GEP requires V7 or V8 observations")
    raw = config.get("gep", {})
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS) - {"group_weights"}:
        raise ValueError("Invalid GEP settings")
    weights = raw.get("group_weights", {})
    if not isinstance(weights, dict) or set(weights) - set(GROUPS):
        raise ValueError("Invalid GEP group weights")
    result = {**DEFAULTS, **raw}
    result["group_weights"] = {name: 1.0 for name in GROUPS}
    result["group_weights"].update(weights)
    bounds = {
        "capacity": (1, 4096, True),
        "shared_capacity": (1, 16384, True),
        "neighbors": (1, 64, True),
        "return_horizon": (1, 128, True),
        "diagnostics_matches": (0, 5, True),
        "bandwidth": (0.000001, 10, False),
        "merge_distance": (0, 2, False),
        "recency_half_life": (1, 1000000000, False),
        **{
            key: (0, 100, False)
            for key in (
                "personal_weight",
                "species_weight",
                "significance_weight",
                "novelty_weight",
                "evidence_weight",
                "recency_weight",
            )
        },
    }
    for key, (low, high, integer) in bounds.items():
        value = result[key]
        if (
            type(value) not in ((int,) if integer else (int, float))
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError("Invalid GEP " + key)
    if result["metric"] not in ("weighted_euclidean", "cosine", "hybrid"):
        raise ValueError("Invalid GEP metric")
    if any(
        type(value) not in (int, float)
        or not math.isfinite(value)
        or not 0 <= value <= 100
        for value in weights.values()
    ) or not any(result["group_weights"].values()):
        raise ValueError("Invalid GEP group weights")
    if result["personal_weight"] + result["species_weight"] <= 0:
        raise ValueError("GEP requires a personal or species weight")
    return result


# Explicit groups keep model feature ownership inspectable.
# pylint: disable-next=too-many-return-statements
def _group(name):
    if name.startswith(("Species ", "Peer ")):
        return "neighbors"
    if name.startswith("Scent "):
        return "scent"
    if name in ("Energy", "Hunger", "Health"):
        return "internal"
    if name.startswith(("Food ", "Prey ", "Edible animal ", "Eat ", "Attack ")):
        return "food"
    if name.startswith(("Predator ", "Threat ")):
        return "threat"
    if name.startswith(("Mate ", "Pair ", "Self ", "Consenting ")) or name in (
        "Sex",
        "Maturity",
        "Cooldown",
    ):
        return "mating"
    return "geography"


def _plan(config):
    if "gep_scene" in config:
        # Import only on the opt-in direct-scene path, keeping legacy plans exact.
        # pylint: disable-next=import-outside-toplevel
        from wtf.simulation.gep_scene import scene_names

        names = tuple(scene_names(config))
        return names, tuple(("copy", (i,)) for i in range(len(names)))
    layout = compact_layout(config)
    return _compiled_plan(layout.names[: layout.physical_width])


@lru_cache(maxsize=128)
def _compiled_plan(raw_names):
    names, operations, seen = [], [], set()
    targets = {}
    scent = []
    for i, name in enumerate(raw_names):
        match = TARGET.match(name)
        if match:
            category, slot, part = match.groups()
            targets.setdefault(category, {}).setdefault(int(slot), {})[part] = i
        elif name.startswith("Scent "):
            scent.append(i)
    for i, name in enumerate(raw_names):
        if name in ("Heading x", "Heading y") or " track " in name:
            continue
        match = TARGET.match(name)
        if match:
            category = match[1]
            if category not in seen:
                seen.add(category)
                slots = tuple(
                    tuple(parts[p] for p in ("forward", "right", "present"))
                    for _, parts in sorted(targets[category].items())
                )
                names.extend(
                    f"{category} {part}"
                    for part in ("direction forward", "direction right", "pressure")
                )
                operations.append(("target", slots))
        elif name.startswith("Scent "):
            if "scent" not in seen:
                seen.add("scent")
                names.extend(f"Scent {part}" for part in SCENT_PARTS)
                operations.append(("scent", tuple(scent)))
        else:
            names.append("Hunger" if name == "Energy" else name)
            operations.append(("hunger" if name == "Energy" else "copy", (i,)))
    return tuple(names), tuple(operations)


def compact_feature_names(config):
    """Return fixed labels for the actual compact matching coordinates."""
    return _plan(config)[0]


def compact_state(observation, config):
    """Use direct soft scenes or compress archived V7/V8 sensed observations."""
    names, operations = _plan(config)
    width = len(names) if "gep_scene" in config else compact_layout(config).width
    return _compact_values(observation, width, operations)


# The projection reductions share intermediate totals; splitting them adds passes.
# pylint: disable-next=too-many-locals
def _compact_values(observation, width, operations):
    if len(observation) != width or any(not math.isfinite(v) for v in observation):
        raise ValueError("Invalid GEP observation width or non-finite value")
    result = []
    for kind, indices in operations:
        if kind in ("copy", "hunger"):
            value = float(observation[indices[0]])
            result.append(1.0 - value if kind == "hunger" else value)
        elif kind == "target":
            forward = right = total = 0.0
            absent = 1.0
            for fi, ri, pi in indices:
                f, r, present = observation[fi], observation[ri], observation[pi]
                distance = math.sqrt(f * f + r * r)
                pressure = max(0.0, min(1.0, present)) / (1.0 + distance)
                absent *= 1.0 - pressure
                if distance:
                    forward += pressure * f / distance
                    right += pressure * r / distance
                total += pressure
            result.extend(
                (
                    forward / total if total else 0.0,
                    right / total if total else 0.0,
                    1.0 - absent,
                )
            )
        else:
            forward = right = freshness = total = strength = 0.0
            for start in range(0, len(indices), 4):
                fi, ri, si, ai = indices[start : start + 4]
                value = max(0.0, min(1.0, observation[si]))
                forward += observation[fi] * value
                right += observation[ri] * value
                freshness += observation[ai] * value
                strength = max(strength, value)
                total += value
            result.extend(
                (
                    forward / total if total else 0.0,
                    right / total if total else 0.0,
                    strength,
                    freshness / total if total else 0.0,
                )
            )
    return result


# Keep bounded memory state and its immutable matching plan under one owner.
# pylint: disable-next=too-many-instance-attributes
class GEPMemory:
    """Bounded prototypes; owner tags prevent private/shared evidence duplication."""

    # Strict JSON numeric types intentionally reject bool as an integer.
    # pylint: disable=unidiomatic-typecheck
    def __init__(self, config, capacity=None, state=None):
        self.config = copy.deepcopy(config)
        self.rules = settings(config)
        self.capacity = self.rules["capacity"] if capacity is None else capacity
        self.names, self.operations = _plan(config)
        self.input_width = (
            len(self.names) if "gep_scene" in config else compact_layout(config).width
        )
        if type(self.capacity) is not int or not 1 <= self.capacity <= 16384:
            raise ValueError("Invalid GEP memory capacity")
        groups = tuple(_group(name) for name in self.names)
        counts = Counter(groups)
        # A larger configurable block must not gain influence just by adding axes.
        self.weights = tuple(
            self.rules["group_weights"][group] / counts[group] for group in groups
        )
        if not any(self.weights):
            raise ValueError("GEP needs a positive weight on an available feature")
        self.rows = []
        self.clock = 0
        if state is not None:
            self._restore(state)

    # Numeric type checks prevent booleans from entering evidence counters.
    # pylint: disable-next=unidiomatic-typecheck
    def _restore(self, state):
        if not isinstance(state, dict) or set(state) != {"clock", "rows"}:
            raise ValueError("Invalid GEP memory envelope")
        if (
            type(state["clock"]) is not int
            or not 0 <= state["clock"] <= 2**52
            or not isinstance(state["rows"], list)
            or len(state["rows"]) > self.capacity
        ):
            raise ValueError("Invalid GEP memory capacity or clock")
        expected = {
            "state",
            "action",
            "count",
            "mean_return",
            "m2",
            "last_seen",
            "significance",
            "owner",
        }
        allowed = self.config.get("observation_actions")
        for row in state["rows"]:
            if not isinstance(row, dict) or set(row) != expected:
                raise ValueError("Invalid GEP prototype")
            if (
                not isinstance(row["state"], list)
                or len(row["state"]) != len(self.names)
                or any(
                    type(v) not in (int, float) or not math.isfinite(v)
                    for v in row["state"]
                )
            ):
                raise ValueError("Invalid GEP compact state")
            if (
                not isinstance(row["action"], str)
                or allowed is not None
                and row["action"] not in allowed
                or not isinstance(row["owner"], str)
            ):
                raise ValueError("Invalid GEP action or owner")
            if (
                type(row["count"]) is not int
                or not 1 <= row["count"] <= 2**52
                or type(row["last_seen"]) is not int
                or not 0 <= row["last_seen"] <= state["clock"]
            ):
                raise ValueError("Invalid GEP evidence count or timestamp")
            for key in ("mean_return", "m2", "significance"):
                if (
                    type(row[key]) not in (int, float)
                    or not math.isfinite(row[key])
                    or key != "mean_return"
                    and row[key] < 0
                ):
                    raise ValueError("Invalid GEP return statistics")
        self.rows, self.clock = copy.deepcopy(state["rows"]), state["clock"]

    def compact(self, observation):
        """Use the bank's immutable compiled projection without JSON/layout rebuilding."""
        return _compact_values(observation, self.input_width, self.operations)

    def checkpoint(self):
        """Detach the bank for checkpoint/export; transient query results are absent."""
        return {"clock": self.clock, "rows": copy.deepcopy(self.rows)}

    def distance(self, first, second):
        """Match scalars and/or angular patterns without unused moment arithmetic."""
        metric = self.rules["metric"]
        squared = dot = aa = bb = total = 0.0
        if metric == "weighted_euclidean":
            for a, b, weight in zip(first, second, self.weights):
                squared += weight * (a - b) * (a - b)
                total += weight
            return math.sqrt(squared / total) if total else 0.0
        for a, b, weight in zip(first, second, self.weights):
            if metric == "hybrid":
                squared += weight * (a - b) * (a - b)
                total += weight
            dot += weight * a * b
            aa += weight * a * a
            bb += weight * b * b
        cosine = (
            0.0
            if aa == bb == 0
            else (
                1.0
                if not aa or not bb
                else 1.0 - max(-1.0, min(1.0, dot / math.sqrt(aa * bb)))
            )
        )
        if metric == "cosine":
            return cosine
        euclidean = math.sqrt(squared / total) if total else 0.0
        return (euclidean + cosine) * 0.5

    def _retention(self, row, novelty):
        age = max(0, self.clock - row["last_seen"])
        recent = math.exp2(-min(1024.0, age / self.rules["recency_half_life"]))
        return (
            self.rules["significance_weight"] * math.log1p(row["significance"])
            + self.rules["novelty_weight"] * novelty
            + self.rules["evidence_weight"] * math.log1p(row["count"])
            + self.rules["recency_weight"] * recent
        )

    def _trim(self):
        if len(self.rows) <= self.capacity:
            return
        # Eviction is rare (only a novel insertion); query/merge hot paths stay O(CD).
        scores = []
        incoming = self.rows[-1]
        distances = [
            (
                self.distance(row["state"], incoming["state"])
                if row["action"] == incoming["action"]
                else 1.0
            )
            for row in self.rows[:-1]
        ]
        novelty = min(
            (
                distance
                for row, distance in zip(self.rows[:-1], distances)
                if row["action"] == incoming["action"]
            ),
            default=1.0,
        )
        for row, distance in zip(self.rows, [*distances, novelty]):
            scores.append(self._retention(row, distance))
        counts = Counter(row["action"] for row in self.rows)
        preserve_actions = len(counts) <= self.capacity
        candidates = (
            i
            for i, row in enumerate(self.rows)
            if not preserve_actions or counts[row["action"]] > 1
        )
        # Preserve one known case per action when the configured bank can fit it.
        # Significance/novelty/recency still choose among redundant candidates.
        victim = min(
            candidates, key=lambda i: (scores[i], self.rows[i]["last_seen"], i)
        )
        self.rows.pop(victim)

    def add(self, state, action, outcome, owner="", importance=None):
        """Merge a nearby same-origin case or selectively replace a weaker case."""
        if (
            len(state) != len(self.names)
            or not all(math.isfinite(v) for v in state)
            or not math.isfinite(outcome)
        ):
            raise ValueError("Invalid GEP sample")
        magnitude = float(abs(outcome) if importance is None else importance)
        if not math.isfinite(magnitude) or magnitude < 0:
            raise ValueError("Invalid GEP sample importance")
        self.clock += 1
        candidates = [
            (self.distance(state, row["state"]), i)
            for i, row in enumerate(self.rows)
            if row["action"] == action and row["owner"] == owner
        ]
        nearest = min(candidates, default=(math.inf, -1))
        if nearest[0] <= self.rules["merge_distance"]:
            row = self.rows[nearest[1]]
            row["count"] += 1
            delta = outcome - row["mean_return"]
            row["mean_return"] += delta / row["count"]
            row["m2"] += delta * (outcome - row["mean_return"])
            for i, value in enumerate(state):
                row["state"][i] += (value - row["state"][i]) / row["count"]
            row["last_seen"] = self.clock
            row["significance"] = max(row["significance"], magnitude)
        else:
            self.rows.append(
                {
                    "state": list(state),
                    "action": action,
                    "count": 1,
                    "mean_return": float(outcome),
                    "m2": 0.0,
                    "last_seen": self.clock,
                    "significance": magnitude,
                    "owner": owner,
                }
            )
            self._trim()

    def merge(self, other):
        """Combine inherited prototypes without expanding them into fake samples."""
        if other is self:
            return
        common_clock = max(self.clock, other.clock)
        own_shift = common_clock - self.clock
        other_shift = common_clock - other.clock
        for row in self.rows:
            row["last_seen"] += own_shift
        for incoming in other.rows:
            if any(
                all(
                    row[key] == incoming[key]
                    for key in (
                        "state",
                        "action",
                        "count",
                        "mean_return",
                        "m2",
                        "significance",
                        "owner",
                    )
                )
                for row in self.rows
            ):
                continue
            row = copy.deepcopy(incoming)
            row["last_seen"] += other_shift
            self.rows.append(row)
        self.clock = common_clock
        while len(self.rows) > self.capacity:
            self._trim()

    def neighbors(self, state, action, exclude_owners=()):
        """Borrow nearest rows for exactly one action; never mutate them."""
        candidates = (
            (self.distance(state, row["state"]), i, row)
            for i, row in enumerate(self.rows)
            if row["action"] == action and row["owner"] not in exclude_owners
        )
        nearest = heapq.nsmallest(
            self.rules["neighbors"], candidates, key=lambda item: (item[0], item[1])
        )
        result = []
        for distance, _, row in nearest:
            similarity = math.exp(-0.5 * (distance / self.rules["bandwidth"]) ** 2)
            age = max(0, self.clock - row["last_seen"])
            recency = 0.1 + 0.9 * math.exp2(
                -min(1024.0, age / self.rules["recency_half_life"])
            )
            result.append(
                {
                    "row": row,
                    "distance": distance,
                    "similarity": similarity,
                    "weight": similarity * recency * row["count"],
                }
            )
        return result


# Independent controller ownership includes bounded windows and borrowed context.
# pylint: disable-next=too-many-instance-attributes
class GEPBrain:
    """Private return memory and borrowed species knowledge, without neural weights."""

    algorithm = "gep"

    def __init__(self, config, actions, base_seed, individual_seed):
        del base_seed
        self.config = copy.deepcopy(config)
        self.actions = list(actions)
        self.rules = settings(config)
        self.memory = GEPMemory(config)
        self.rng = random.Random(individual_seed)
        self.steps = self.updates = 0
        self.epsilon = config["exploration"]["initial"]
        self.pending = []
        self.shared_updates = []
        self.owner = ""
        self.shared = None
        if not actions or len(set(actions)) != len(actions):
            raise ValueError("Invalid GEP actions")
        self.mask = [True] * len(actions)
        self.last_metrics = {}

    def set_shared(self, bank, owner):
        """Borrow one experiment-owned species bank and a stable provenance tag."""
        self.shared, self.owner = bank, owner

    def set_context(self, context):
        """Set current physical action availability and borrowed published evidence."""
        if "mask" in context:
            if len(context["mask"]) != len(self.actions):
                raise ValueError("Invalid GEP action mask")
            self.mask = list(context["mask"])
        if "owner" in context:
            self.owner = context["owner"]
        if "shared" in context:
            shared = context["shared"]
            self.shared = (
                shared
                if isinstance(shared, GEPMemory)
                else GEPMemory(self.config, self.rules["shared_capacity"], shared)
            )

    # Source weighting, evidence counts and diagnostics use the same matching pass.
    # pylint: disable-next=too-many-locals
    def _scores(self, state, explain=False):
        scores, details = {}, []
        excluded = {row["owner"] for row in self.memory.rows}
        excluded.add(self.owner)
        for action in self.actions:
            numerator = denominator = 0.0
            counts = {"personal": 0, "species": 0}
            cases = []
            for source, bank, factor in (
                ("personal", self.memory, self.rules["personal_weight"]),
                ("species", self.shared, self.rules["species_weight"]),
            ):
                if bank is None or factor <= 0:
                    continue
                matches = bank.neighbors(
                    state, action, excluded if source == "species" else ()
                )
                for match in matches:
                    row = match["row"]
                    weight = factor * match["weight"]
                    numerator += weight * row["mean_return"]
                    denominator += weight
                    counts[source] += row["count"]
                if explain:
                    for match in matches[: self.rules["diagnostics_matches"]]:
                        row = match["row"]
                        cases.append(
                            {
                                "source": source,
                                "similarity": match["similarity"],
                                "count": row["count"],
                                "mean_return": row["mean_return"],
                                "importance": row["significance"],
                            }
                        )
            scores[action] = numerator / denominator if denominator else 0.0
            if explain:
                details.append(
                    {
                        "action": action,
                        "score": scores[action],
                        "personal_count": counts["personal"],
                        "shared_count": counts["species"],
                        "cases": cases,
                    }
                )
        return scores, details

    def predict(self, observation):
        """Return read-only expected returns, never probabilities."""
        return self._scores(self.memory.compact(observation))[0]

    def explain(self, observation):
        """Return a bounded explanation of the actual case-matching computation."""
        state = self.memory.compact(observation)
        _, rows = self._scores(state, True)
        return self._explanation(state, rows)

    def _explanation(self, state, rows, include_features=True):
        result = {
            "version": 1,
            "matching": self.rules["metric"],
            "memory_size": len(self.memory.rows),
            "shared_memory_size": len(self.shared.rows) if self.shared else 0,
            "matches": rows,
        }
        if include_features:
            result["compact_features"] = [
                {"label": name, "value": value}
                for name, value in zip(self.memory.names, state)
            ]
        return result

    def choose(self, observation, explore=True, random_baseline=False):
        """Choose from physical actions with occasional independent exploration."""
        valid = [i for i, value in enumerate(self.mask) if value]
        if not valid:
            raise ValueError("Experience policy has no available action")
        if random_baseline or explore and self.rng.random() < self.epsilon:
            return self.actions[valid[self.rng.randrange(len(valid))]]
        scores = self.predict(observation)
        return self.actions[max(valid, key=lambda i: scores[self.actions[i]])]

    def trial_action(self, observation, rng, mask):
        """Use a caller-owned RNG/mask for frozen GRPO worlds without live writes."""
        valid = [i for i, value in enumerate(mask) if value]
        if not valid:
            raise ValueError("GEP trial has no available action")
        if rng.random() < self.epsilon:
            return self.actions[valid[rng.randrange(len(valid))]]
        scores = self.predict(observation)
        return self.actions[max(valid, key=lambda i: scores[self.actions[i]])]

    def learn(self, experience):
        """Accumulate observed bounded-horizon returns; memory has no expiry window."""
        if experience.action not in self.actions or not math.isfinite(
            experience.reward
        ):
            raise ValueError("Invalid GEP learning sample")
        state = self.memory.compact(experience.observation)
        self.pending.append(
            {
                "state": state,
                "action": experience.action,
                "return": 0.0,
                "discount": 1.0,
                "age": 0,
                "owner": self.owner,
            }
        )
        self.steps += 1
        self.epsilon = max(
            self.config["exploration"]["minimum"],
            self.epsilon * self.config["exploration"]["decay_per_decision"],
        )
        waiting = []
        for item in self.pending:
            item["return"] += item["discount"] * experience.reward
            item["discount"] *= self.config["discount_factor"]
            item["age"] += 1
            if (
                item["age"] >= self.rules["return_horizon"]
                or experience.terminated
                or experience.truncated
            ):
                self.memory.add(
                    item["state"], item["action"], item["return"], item["owner"]
                )
                self.shared_updates.append(
                    {
                        key: copy.deepcopy(item[key])
                        for key in ("state", "action", "return", "owner")
                    }
                )
                self.updates += 1
            else:
                waiting.append(item)
        self.pending = waiting
        self.shared_updates = self.shared_updates[-self.rules["return_horizon"] :]
        self.last_metrics = {"memory_size": len(self.memory.rows)}

    def take_shared_updates(self):
        """Transfer completed evidence to orchestration once, after private learning."""
        result, self.shared_updates = self.shared_updates, []
        return result

    def diagnostics(self, observation, include_activations=False):
        """Actual compact cues, scores and bounded matches; no fabricated network."""
        del include_activations
        state = self.memory.compact(observation)
        scores, matches = self._scores(state, True)
        return {
            "algorithm": self.algorithm,
            "features": list(observation),
            "action_values": scores,
            "action_mask": dict(zip(self.actions, self.mask)),
            "updates": self.updates,
            "steps": self.steps,
            "exploration": self.epsilon,
            "gep": self._explanation(state, matches, "gep_scene" not in self.config),
        }

    def model_parameters(self):
        """Export the learned case bank, not lifetime pending transitions or RNGs."""
        return {"memory": self.memory.checkpoint()}

    def load_parameters(self, parameters):
        """Validate an entire bank before replacing any live private evidence."""
        if not isinstance(parameters, dict) or set(parameters) != {"memory"}:
            raise ValueError("Invalid GEP parameters")
        prepared = GEPMemory(self.config, state=parameters["memory"])
        if any(row["action"] not in self.actions for row in prepared.rows):
            raise ValueError("Invalid GEP action in saved memory")
        self.memory = prepared

    def inherit_parameters(self, other):
        """Retain significant cases from both parents without sharing mutable rows."""
        self.memory.merge(other.memory)

    def reset_birth_training(self):
        """Keep inherited knowledge while resetting newborn temporal training state."""
        self.pending, self.shared_updates = [], []
        self.steps = self.updates = 0
        self.epsilon = self.config["exploration"]["initial"]
        self.owner = ""
        self.last_metrics = {}

    def checkpoint(self):
        """Exact private continuation; species bank is checkpointed only by its owner."""
        return {
            "config": copy.deepcopy(self.config),
            "actions": list(self.actions),
            "memory": self.memory.checkpoint(),
            "steps": self.steps,
            "updates": self.updates,
            "epsilon": self.epsilon,
            "rng_state": self.rng.getstate(),
            "pending": copy.deepcopy(self.pending),
            "shared_updates": copy.deepcopy(self.shared_updates),
            "owner": self.owner,
            "precision": "float64",
        }

    @classmethod
    # Keep explicit complete-record checks atomic before committing restored state.
    # pylint: disable=too-many-boolean-expressions,unidiomatic-typecheck
    def restore(cls, state):
        """Restore exact private state after validating all temporal/counter fields."""
        result = cls(state["config"], state["actions"], 0, 0)
        result.load_parameters({"memory": state["memory"]})
        for key in ("steps", "updates"):
            if type(state[key]) is not int or not 0 <= state[key] <= 2**52:
                raise ValueError("Invalid GEP counter")
        if (
            state["updates"] > state["steps"]
            or type(state["epsilon"]) not in (int, float)
            or not math.isfinite(state["epsilon"])
            or not 0 <= state["epsilon"] <= 1
            or not isinstance(state["owner"], str)
        ):
            raise ValueError("Invalid GEP continuation")
        for key, expected in (
            ("pending", {"state", "action", "return", "discount", "age", "owner"}),
            ("shared_updates", {"state", "action", "return", "owner"}),
        ):
            rows = state[key]
            limit = result.rules["return_horizon"] - (key == "pending")
            if not isinstance(rows, list) or len(rows) > limit:
                raise ValueError("Invalid GEP pending capacity")
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or set(row) != expected
                    or not isinstance(row["state"], list)
                    or len(row["state"]) != len(result.memory.names)
                    or any(
                        type(v) not in (int, float) or not math.isfinite(v)
                        for v in row["state"]
                    )
                    or row["action"] not in result.actions
                    or not isinstance(row["owner"], str)
                    or type(row["return"]) not in (int, float)
                    or not math.isfinite(row["return"])
                ):
                    raise ValueError("Invalid GEP pending sample")
                if key == "pending" and (
                    type(row["age"]) is not int
                    or not 1 <= row["age"] < result.rules["return_horizon"]
                    or type(row["discount"]) not in (int, float)
                    or not math.isfinite(row["discount"])
                    or not 0 <= row["discount"] <= 1
                ):
                    raise ValueError("Invalid GEP pending return")
        result.steps, result.updates = state["steps"], state["updates"]
        result.epsilon = state["epsilon"]
        result.rng.setstate(_tuples(state["rng_state"]))
        result.pending = copy.deepcopy(state["pending"])
        result.shared_updates = copy.deepcopy(state["shared_updates"])
        result.owner = state["owner"]
        return result


def _tuples(value):
    return (
        tuple(_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
    )
