"""Bounded offline feature evidence; never restore a world or infer with a model."""

from collections import Counter, defaultdict
import math

from wtf.inspection.explainability import feature_names
from wtf.simulation.reproductive_drive import drive
from wtf.simulation.aging import health_loss, onset_age
from wtf.simulation.day_night import sunlight


GROUPS = (
    "movement_history",
    "scent",
    "local_witnesses",
    "general_consequences",
    "context_consequences",
)


def ratio(numerator, denominator):
    """Keep unavailable evidence distinct from a measured zero."""
    return numerator / denominator if denominator else None


def group_for(name):
    """Route versioned input labels without decoding hidden world state."""
    if " track " in name:
        return "movement_history"
    for prefix, group in (
        ("Scent ", "scent"),
        ("Collective ", "local_witnesses"),
        ("Species action ", "general_consequences"),
        ("Consequence ", "context_consequences"),
    ):
        if name.startswith(prefix):
            return group
    return None


class FeatureChecks:
    """Aggregate lifecycle, sensed inputs and prediction checks for one species/window."""

    # One accumulator owns related bounded scalar counters and immutable layout indices.
    # pylint: disable=too-many-instance-attributes

    def __init__(self, config, species, seed=None):
        self.config = config
        self.species = species
        self.spec = config["species"][species]
        self.template = config.get("brains", {}).get(self.spec["brain"], {})
        self.seed = seed
        self.counts = Counter()
        self.sex_steps = Counter()
        self.generation_steps = Counter()
        self.deaths = defaultdict(Counter)
        self.damage = Counter()
        self.blocked = Counter()
        self.conditions = defaultdict(Counter)
        self.phases = defaultdict(Counter)
        self.phase = "all"
        self.inputs = {group: Counter() for group in GROUPS}
        self.metrics = defaultdict(Counter)
        self.onsets = {}
        try:
            self.names = tuple(feature_names(self.template))
        except (ValueError, KeyError):
            self.names = ()
        self.groups = {
            group: tuple(
                i for i, name in enumerate(self.names) if group_for(name) == group
            )
            for group in GROUPS
        }
        self.confidence_indices = {
            group: tuple(
                i
                for i in indices
                if self.names[i].endswith((" confidence", " freshness"))
            )
            for group, indices in self.groups.items()
        }
        self.strength_indices = tuple(
            i for i in self.groups["scent"] if self.names[i].endswith(" strength")
        )
        self.flags = {
            name: i
            for i, name in enumerate(self.names)
            if name in ("Pair opportunity", "Attack possible now")
            or name.startswith(("Predator ", "Threat "))
            and name.endswith(" present")
        }

    def _onset(self, animal):
        rules = self.spec.get("aging", {})
        if not rules.get("enabled", False) or self.seed is None:
            return None
        key = animal["id"]
        if key not in self.onsets:
            self.onsets[key] = onset_age(self.seed, key, rules)
        return self.onsets[key]

    def observe(self, animal):
        """Include zero-age newborns and terminal-frame generations without exposure."""
        if "generation" in animal:
            self.counts["generation_samples"] += 1
            self.counts["max_generation"] = max(
                self.counts["max_generation"], animal["generation"]
            )

    def expose(self, animal, tick):
        """Count animal-time, nominal readiness and true recorded body generations."""
        c = self.counts
        c["agent_steps"] += 1
        rules = self.spec.get("reproduction", {})
        if "youth_drive" in rules:
            c["youth_drive_sum"] += drive(
                rules, animal["age"], animal["health"], self.spec["body"]["max_health"]
            )
        self.sex_steps[animal.get("sex", "unknown")] += 1
        if "generation" in animal:
            self.generation_steps[str(animal["generation"])] += 1
        c["health_fraction_sum"] += animal["health"] / self.spec["body"]["max_health"]
        rules = self.spec.get("reproduction", {})
        if rules.get("enabled", False):
            c["nominal_mature_steps"] += animal["age"] >= rules["min_age_steps"]
            c["healthy_for_mating_steps"] += (
                animal["health"] > rules["health_threshold"]
            )
        onset = self._onset(animal)
        if onset is not None:
            c["senescent_steps"] += animal["age"] >= onset
        cycle = self.config.get("day_night", {})
        light = sunlight(cycle, tick)
        self.phase = (
            ("night" if light == 0 else "low_light" if light < 0.5 else "bright")
            if cycle.get("enabled", False)
            else "all"
        )
        self.phases[self.phase]["agent_steps"] += 1

    def check_aging(self, animal, harm):
        """Compare adjacent-frame harm events with the configured senescence law."""
        onset = self._onset(animal)
        if onset is None:
            return
        expected = health_loss(
            max(0.0, animal["health"] - harm["other"]),
            animal["age"] + 1,
            onset,
            self.spec["aging"]["health_decay_increment"],
        )
        self.counts["aging_checked_steps"] += 1
        self.counts["aging_mismatches"] += not math.isclose(
            expected, harm["aging"], rel_tol=1e-9, abs_tol=1e-9
        )

    def action(self, action):
        """Stratify observed choices by saved sunlight phase."""
        self.phases[self.phase]["action:" + action] += 1

    def event(self, event, animal):
        """Keep cause and founder/descendant distinctions from actual events."""
        kind, amount = event["kind"], event.get("amount", 0)
        if kind == "damage_taken":
            self.damage[event.get("cause") or "unknown"] += amount
        if kind == "died":
            cohort = (
                "unknown"
                if "parent_id" not in animal
                else "descendants" if animal["parent_id"] >= 0 else "founders"
            )
            self.deaths[cohort][event.get("cause") or "unknown"] += 1
        if kind in ("movement_blocked", "drift_blocked"):
            self.blocked[event.get("cause") or "unspecified"] += 1
        if kind in ("born", "kill", "died"):
            self.phases[self.phase][kind] += 1
        if kind == "energy_gained":
            self.phases[self.phase]["energy_gained"] += amount
        if kind == "born":
            self.counts["successful_parent_choices"] += (
                2 if event.get("mate", -1) >= 0 else 1
            )

    def prune(self, alive):
        """Release derived schedules after deaths; old windows discard this cache."""
        for key in self.onsets.keys() - alive:
            del self.onsets[key]

    def _input_samples(self, values):
        for group, indices in self.groups.items():
            if not indices:
                continue
            counts = self.inputs[group]
            counts["samples"] += 1
            counts["nonzero_samples"] += any(values[i] != 0 for i in indices)
            confidence = self.confidence_indices[group]
            if confidence:
                counts["confidence_samples"] += 1
                counts["positive_confidence_samples"] += any(
                    values[i] > 0 for i in confidence
                )
            if group == "scent":
                strengths = [values[i] for i in self.strength_indices]
                if strengths:
                    counts["strength_samples"] += 1
                    counts["strength_sum"] += max(strengths)

    def _predictions(self, diagnostic, animal, values):
        probabilities = diagnostic.get("action_probabilities")
        if not isinstance(probabilities, dict) or not probabilities:
            return
        if (
            set(probabilities) != set(self.spec["allowed_actions"])
            or any(
                not isinstance(v, (int, float))
                or not math.isfinite(v)
                or not 0 <= v <= 1
                for v in probabilities.values()
            )
            or not math.isclose(
                sum(probabilities.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6
            )
        ):
            self.counts["invalid_policy_samples"] += 1
            return
        self.counts["valid_policy_samples"] += 1
        conditions = [
            "all",
            (
                "low_energy"
                if animal["energy"] <= 0.3 * self.spec["body"]["max_energy"]
                else "adequate_energy"
            ),
        ]
        if values is not None:
            if any(
                values[i] > 0
                for name, i in self.flags.items()
                if name.startswith(("Predator ", "Threat "))
            ):
                conditions.append(
                    "visible_threat"
                    if self.template.get("observation_version", 1) >= 8
                    or self.spec["diet"] == "resource"
                    else "visible_hunter"
                )
            for name, label in (
                ("Pair opportunity", "mate_opportunity"),
                ("Attack possible now", "attack_opportunity"),
            ):
                if name in self.flags and values[self.flags[name]] > 0:
                    conditions.append(label)
        onset = self._onset(animal)
        if onset is not None and animal["age"] >= onset:
            conditions.append("senescent")
        for condition in conditions:
            counts = self.conditions[condition]
            counts["samples"] += 1
            for action, probability in probabilities.items():
                counts["probability:" + action] += probability
        mask = diagnostic.get("action_mask")
        if (
            isinstance(mask, dict)
            and set(mask) == set(probabilities)
            and all(isinstance(v, bool) for v in mask.values())
        ):
            invalid_mass = sum(
                p for action, p in probabilities.items() if not mask[action]
            )
            self.counts["mask_samples"] += 1
            self.counts["invalid_probability_sum"] += invalid_mass
            self.counts["invalid_probability_max"] = max(
                self.counts["invalid_probability_max"], invalid_mass
            )
            self.counts["mask_violation_samples"] += invalid_mass > 1e-12

    def diagnostic(self, diagnostic, previous, animal, tick):
        """Summarize saved inputs/outputs, never rerun a model or copy its arrays."""
        if diagnostic.get("tick", tick) != tick:
            self.counts["stale_diagnostic_samples"] += 1
            return
        self.counts["diagnostic_samples"] += 1
        values = diagnostic.get("features")
        if values is not None:
            self.counts["feature_samples"] += 1
            if (
                isinstance(values, (list, tuple))
                and len(values) == len(self.names)
                and self.names
                and all(
                    isinstance(v, (int, float)) and math.isfinite(v) for v in values
                )
            ):
                self.counts["valid_feature_samples"] += 1
                self._input_samples(values)
            else:
                self.counts["invalid_feature_samples"] += 1
                values = None
        self._predictions(diagnostic, animal, values)
        if isinstance(diagnostic.get("activations"), dict):
            layers = diagnostic["activations"].get("layers", [])
            self.counts["activation_samples"] += bool(layers)
            self.counts["maximum_recorded_layers"] = max(
                self.counts["maximum_recorded_layers"], len(layers)
            )
        late = diagnostic.get("late_consequence", {}).get("adjustments")
        if (
            isinstance(late, list)
            and late
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in late)
        ):
            self.counts["late_samples"] += 1
            self.counts["late_nonzero_samples"] += any(late)
            self.counts["late_abs_sum"] += sum(abs(v) for v in late) / len(late)
        # Training metrics describe the latest update, not every stored prediction.
        if previous is not None and diagnostic.get("updates", 0) > previous.get(
            "updates", 0
        ):
            for name, value in diagnostic.get("training_metrics", {}).items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                ):
                    self.metrics[name]["samples"] += 1
                    self.metrics[name]["sum"] += value

    def report(self):
        """Expose configuration and bounded evidence with explicit denominators."""
        c = self.counts
        enabled_aging = self.spec.get("aging", {}).get("enabled", False)
        return {
            "configured": {
                "policy": self.template.get("type"),
                "observation_version": self.template.get("observation_version", 1),
                "observation_top_k": self.template.get("observation_top_k", 1),
                "field_of_view_degrees": self.spec["body"].get(
                    "field_of_view_degrees", 360
                ),
                "aging": enabled_aging,
                "reproduction": self.spec.get("reproduction", {}).get("enabled", False),
                "youth_drive": dict(
                    self.spec.get("reproduction", {}).get("youth_drive", {})
                ),
                "intent_persistence": self.spec.get("reproduction", {}).get(
                    "intent_persistence", "rest_only"
                ),
                "mate_radius": self.spec.get("reproduction", {}).get("mate_radius"),
                "terrain": "terrain" in self.config,
                "day_night": self.config.get("day_night", {}).get("enabled", False),
                "competition": self.spec.get("competition", {}).get("enabled", False),
                "movement_history_steps": self.template.get(
                    "movement_history_steps", 0
                ),
                "scent": self.template.get("scent_observation"),
                "local_witnesses": self.template.get("social_observation") is not None,
                "consequence_scope": (
                    self.template.get("consequence_scope", "context")
                    if self.template.get("consequence_observation")
                    else None
                ),
                "consequence_publication": (
                    self.config.get("consequence_learning", {}).get(
                        "update_schedule", "continuous"
                    )
                    if self.config.get("consequence_learning", {}).get("enabled")
                    else None
                ),
                "auxiliary": "auxiliary_consequence" in self.template,
                "late_adapter": "late_consequence" in self.template,
            },
            "lifecycle": {
                "sex_animal_steps": dict(self.sex_steps),
                "body_generation_animal_steps": dict(self.generation_steps),
                "maximum_body_generation": (
                    c["max_generation"] if c["generation_samples"] else None
                ),
                "nominal_mature_fraction": (
                    ratio(c["nominal_mature_steps"], c["agent_steps"])
                    if self.spec.get("reproduction", {}).get("enabled")
                    else None
                ),
                "healthy_for_mating_fraction": (
                    ratio(c["healthy_for_mating_steps"], c["agent_steps"])
                    if self.spec.get("reproduction", {}).get("enabled")
                    else None
                ),
                "successful_parent_choices": c["successful_parent_choices"],
                "deaths_by_cohort_and_cause": {
                    k: dict(v) for k, v in self.deaths.items()
                },
                "mean_youth_drive": (
                    ratio(c["youth_drive_sum"], c["agent_steps"])
                    if "youth_drive" in self.spec.get("reproduction", {})
                    else None
                ),
                "mean_health_fraction": ratio(
                    c["health_fraction_sum"], c["agent_steps"]
                ),
            },
            "aging": {
                "status": (
                    "disabled"
                    if not enabled_aging
                    else "observed" if c["aging_checked_steps"] else "unavailable"
                ),
                "senescent_fraction": (
                    ratio(c["senescent_steps"], c["agent_steps"])
                    if enabled_aging and self.seed is not None
                    else None
                ),
                "checked_animal_steps": c["aging_checked_steps"],
                "mismatched_animal_steps": c["aging_mismatches"],
                "damage_by_cause": dict(self.damage),
                "lifespan_selection_confounded_by_random_onset": enabled_aging
                and int(
                    self.spec["aging"]["onset_age_steps"]
                    * self.spec["aging"]["onset_deviation_pct"]
                    / 100
                    + 0.5
                )
                > 0,
            },
            "sensed_inputs": {
                "diagnostic_samples": c["diagnostic_samples"],
                "stale_samples_skipped": c["stale_diagnostic_samples"],
                "expected_width": len(self.names) or None,
                "feature_samples": c["feature_samples"],
                "valid_samples": c["valid_feature_samples"],
                "invalid_samples": c["invalid_feature_samples"],
                "groups": {
                    group: {
                        "configured": bool(indices),
                        "samples": self.inputs[group]["samples"],
                        "nonzero_fraction": ratio(
                            self.inputs[group]["nonzero_samples"],
                            self.inputs[group]["samples"],
                        ),
                        "positive_confidence_fraction": ratio(
                            self.inputs[group]["positive_confidence_samples"],
                            self.inputs[group]["confidence_samples"],
                        ),
                        "mean_peak_scent_strength": ratio(
                            self.inputs[group]["strength_sum"],
                            self.inputs[group]["strength_samples"],
                        ),
                    }
                    for group, indices in self.groups.items()
                },
            },
            "prediction_conditions": {
                name: {
                    "samples": values["samples"],
                    "mean_action_probabilities": {
                        key.removeprefix("probability:"): value / values["samples"]
                        for key, value in values.items()
                        if key.startswith("probability:")
                    },
                }
                for name, values in self.conditions.items()
            },
            "policy_validation": {
                "valid_samples": c["valid_policy_samples"],
                "invalid_samples": c["invalid_policy_samples"],
            },
            "masks": {
                "samples": c["mask_samples"],
                "violation_samples": c["mask_violation_samples"],
                "mean_invalid_probability": ratio(
                    c["invalid_probability_sum"], c["mask_samples"]
                ),
                "maximum_invalid_probability": (
                    c["invalid_probability_max"] if c["mask_samples"] else None
                ),
            },
            "xai": {
                "activation_samples": c["activation_samples"],
                "maximum_recorded_hidden_layers": c["maximum_recorded_layers"],
            },
            "late_adapter": {
                "samples": c["late_samples"],
                "nonzero_fraction": ratio(c["late_nonzero_samples"], c["late_samples"]),
                "mean_absolute_adjustment": ratio(c["late_abs_sum"], c["late_samples"]),
            },
            "training_metric_samples": {
                name: {"samples": v["samples"], "mean": v["sum"] / v["samples"]}
                for name, v in self.metrics.items()
            },
            "movement_block_reasons": dict(self.blocked),
            "light_phases": {
                name: dict(values) for name, values in self.phases.items()
            },
        }
