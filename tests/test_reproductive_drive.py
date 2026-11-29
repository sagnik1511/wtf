"""Core per-species lifecycle defaults preserve brain shapes and captured legacy rules."""

# Controlled fixtures inspect physical state, RNGs and private native boundaries.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,c-extension-no-member

import copy
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_cpp_controller_lifecycle import configuration
from tests.test_reproduction import breeding_world
from tests.reproduction_support import force_reproduction
from tests.test_simulation import config, animal
from wtf.config import fresh_config, load, validate
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment, _engine_module
from wtf.inspection.analyze import analyze_run
from wtf.learning.brains import model_signature, model_snapshot, load_model_weights
from wtf.simulation.reproductive_drive import drive, birth_reward, intent_duration
from wtf.simulation.world import World


def world():
    """A physically eligible pair, with explicit core youth/persistence settings."""
    result = breeding_world()
    spec = result.config["species"]["prey"]
    spec["allowed_actions"].extend(
        a
        for a in ("move_backward", "strafe_left", "strafe_right")
        if a not in spec["allowed_actions"]
    )
    spec["reproduction"].update(
        mate_radius=2,
        intent_steps=5,
        intent_persistence="safe_movement",
        youth_drive={
            "rise_steps": 2,
            "peak_steps": 2,
            "fall_steps": 2,
            "birth_reward_multiplier": 2,
            "intent_steps": 15,
        },
    )
    spec["rewards"].update(per_offspring=1, per_energy_cost=-0.01)
    return result


def choose(w, **actions):
    """Unspecified animals rest; no test policy bypasses eligibility or consent."""
    return w.step({i: actions.get(str(i), "rest") for i in w.animals})


class ReproductiveDriveTests(unittest.TestCase):
    def test_common_defaults_are_per_species_and_do_not_mutate_input(self):
        case = config()
        for spec in case["species"].values():
            spec.pop("aging", None)
            spec["reproduction"].pop("youth_drive", None)
            spec["reproduction"].pop("intent_persistence", None)
            spec["reproduction"].pop("mate_radius", None)
        original = copy.deepcopy(case)
        fresh = fresh_config(case)
        self.assertEqual(case, original)
        self.assertEqual(fresh["species"]["prey"]["aging"]["onset_age_steps"], 650)
        self.assertEqual(fresh["species"]["predator"]["aging"]["onset_age_steps"], 900)
        self.assertEqual(fresh["species"]["predator"]["reproduction"]["mate_radius"], 3)
        fresh["species"]["prey"]["reproduction"]["youth_drive"]["intent_steps"] = 30
        self.assertEqual(
            fresh["species"]["predator"]["reproduction"]["youth_drive"]["intent_steps"],
            15,
        )
        fresh["species"]["prey"]["aging"]["health_decay_increment"] = 0.001
        self.assertEqual(
            fresh["species"]["predator"]["aging"]["health_decay_increment"], 0.0002
        )

    def test_every_shipped_preset_has_common_lifecycle_and_proximal_predators(self):
        assets = json.loads(Path("packaging_assets.json").read_text(encoding="utf-8"))
        for asset in assets:
            if not asset.startswith("environments/"):
                continue
            case = load(asset)
            for spec in case["species"].values():
                with self.subTest(preset=asset):
                    self.assertTrue(spec["aging"]["enabled"])
                    self.assertEqual(
                        spec["reproduction"]["intent_persistence"], "safe_movement"
                    )
                    self.assertIn("youth_drive", spec["reproduction"])
                    if spec["diet"] == "prey":
                        self.assertEqual(spec["reproduction"]["mate_radius"], 3)

    def test_explicit_species_overrides_survive_default_resolution(self):
        case = config()
        case["species"]["prey"]["aging"].update(enabled=True, onset_age_steps=123)
        case["species"]["prey"]["reproduction"].update(
            intent_persistence="rest_only", youth_drive={"intent_steps": 25}
        )
        fresh = fresh_config(case)
        self.assertEqual(fresh["species"]["prey"]["aging"]["onset_age_steps"], 123)
        self.assertEqual(
            fresh["species"]["prey"]["reproduction"]["intent_persistence"], "rest_only"
        )
        self.assertEqual(
            fresh["species"]["prey"]["reproduction"]["youth_drive"]["intent_steps"], 25
        )
        self.assertEqual(
            fresh["species"]["prey"]["reproduction"]["youth_drive"]["rise_steps"], 50
        )

    def test_age_envelope_health_scaling_and_parent_reward(self):
        w = world()
        spec = w.config["species"]["prey"]
        r = spec["reproduction"]
        self.assertEqual(
            [drive(r, a, 30, 30) for a in (0, 1, 2, 3, 5, 6, 7)],
            [0, 0, 0.5, 1, 1, 0.5, 0],
        )
        self.assertEqual(drive(r, 3, 15, 30), 0.5)
        self.assertEqual(birth_reward(spec, 3, 30), 2)
        self.assertEqual(birth_reward(spec, 7, 30), 1)
        self.assertEqual(intent_duration(r, 3, 30, 30), 15)
        self.assertEqual(intent_duration(r, 1, 30, 30), 5)

    def test_safe_turn_and_successful_dry_walk_keep_chosen_consent(self):
        for action in (
            "turn_left",
            "turn_right",
            "move_forward",
            "strafe_left",
            "move_backward",
        ):
            w = world()
            w.animals[0].heading = 1
            w.animals[1].x = 4
            choose(w, **{"0": "reproduce"})
            choose(w, **{"0": action, "1": "reproduce"})
            with self.subTest(action=action):
                # Backward movement leaves the radius; consent remains but no remote birth.
                if action == "move_backward":
                    self.assertEqual(w.births.get("prey", 0), 0)
                    self.assertGreaterEqual(
                        w.animals[0].mating_intent_until_tick, w.tick - 1
                    )
                elif action == "strafe_left":
                    self.assertEqual(w.births.get("prey", 0), 0)
                    self.assertGreaterEqual(
                        w.animals[0].mating_intent_until_tick, w.tick - 1
                    )
                else:
                    self.assertEqual(w.births["prey"], 1)

    def test_blocked_walk_and_acute_harm_interrupt_moving_consent(self):
        w = world()
        w.animals[0].heading = 1
        choose(w, **{"0": "reproduce"})
        choose(w, **{"0": "move_forward", "1": "reproduce"})
        self.assertEqual(w.births.get("prey", 0), 0)
        self.assertEqual(w.animals[0].mating_intent_until_tick, -1)
        w = world()
        choose(w, **{"0": "reproduce"})
        w.animals[2] = animal(2, "predator", 2, 1, heading=2)
        w.config["species"]["predator"]["body"]["attack_damage"] = 1
        choose(w, **{"0": "turn_left", "1": "reproduce", "2": "attack"})
        self.assertEqual(w.births.get("prey", 0), 0)
        self.assertEqual(w.animals[0].mating_intent_until_tick, -1)

    def test_gradual_aging_does_not_interrupt_safe_eligible_turning(self):
        w = world()
        w.config["species"]["prey"]["aging"].update(
            enabled=True,
            onset_age_steps=1,
            onset_deviation_pct=0,
            health_decay_increment=0.001,
        )
        w = World.restore(w.checkpoint())
        choose(w, **{"0": "reproduce"})
        choose(w, **{"0": "turn_left", "1": "reproduce"})
        self.assertEqual(w.births["prey"], 1)

    def test_safely_moving_does_not_renew_or_create_consent(self):
        w = world()
        choose(w, **{"0": "reproduce"})
        deadline = w.animals[0].mating_intent_until_tick
        for _ in range(5):
            choose(w, **{"0": "turn_left"})
            self.assertEqual(w.animals[0].mating_intent_until_tick, deadline)
        choose(w, **{"1": "reproduce"})
        self.assertEqual(w.births.get("prey", 0), 0)
        w = world()
        for _ in range(5):
            choose(w, **{"0": "reproduce", "1": "turn_left"})
        self.assertEqual(w.births.get("prey", 0), 0)

    def test_each_parent_gets_its_own_youth_reward_and_analysis_agrees(self):
        w = world()
        w.animals[0].age, w.animals[1].age = 2, 5
        before = w.snapshot()
        result = choose(w, **{"0": "reproduce", "1": "reproduce"})
        self.assertAlmostEqual(result.rewards[0], 1.95)
        self.assertAlmostEqual(result.rewards[1], 1.45)
        self.assertEqual((w.animals[2].age, w.animals[2].health), (0, 30))
        stats = analyze_run(w.config, [before, w.snapshot()])["species"]["prey"]
        self.assertAlmostEqual(
            stats["reward_per_agent_step"] * stats["agent_steps"],
            sum(result.rewards.values()),
        )
        self.assertIsNotNone(stats["feature_checks"]["lifecycle"]["mean_youth_drive"])

    def test_exact_resume_retains_pending_window_and_legacy_config_absence(self):
        w = world()
        w.animals[0].age = 2
        choose(w, **{"0": "reproduce"})
        clone = World.restore(copy.deepcopy(w.checkpoint()))
        self.assertEqual(
            choose(w, **{"0": "turn_right", "1": "reproduce"}),
            choose(clone, **{"0": "turn_right", "1": "reproduce"}),
        )
        self.assertEqual(encoded(w.checkpoint()), encoded(clone.checkpoint()))
        old = Experiment(config())
        state = copy.deepcopy(old.checkpoint())
        for key in ("config",):
            for spec in state[key]["species"].values():
                spec.pop("aging", None)
                spec["reproduction"].pop("youth_drive", None)
                spec["reproduction"].pop("intent_persistence", None)
        state["world"]["config"] = copy.deepcopy(state["config"])
        restored = Experiment.restore(state)
        self.assertNotIn("aging", restored.config["species"]["prey"])
        self.assertNotIn(
            "youth_drive", restored.config["species"]["prey"]["reproduction"]
        )
        self.assertIsNone(restored.world._aging)

    def test_existing_brain_weights_and_signatures_are_unchanged(self):
        case = config()
        original = Experiment(case)
        promoted = copy.deepcopy(case)
        for spec in promoted["species"].values():
            spec.pop("aging", None)
            spec["reproduction"].pop("youth_drive", None)
            spec["reproduction"].pop("intent_persistence", None)
        new = Experiment(promoted)
        for i, brain in original.brains.items():
            target = new.brains[i]
            self.assertEqual(
                model_signature(brain.config, brain.actions),
                model_signature(target.config, target.actions),
            )
            saved = model_snapshot(brain)
            load_model_weights(target, saved)
            self.assertEqual(model_snapshot(target), saved)

    def test_stale_native_binary_requires_rebuild_instead_of_ignoring_core_rules(self):
        old = SimpleNamespace(
            **dict.fromkeys(
                "create bootstrap next_run run checkpoint observations snapshot".split(),
                object(),
            )
        )

        with (
            patch("wtf.experiment.native.importlib.import_module", return_value=old),
            self.assertRaisesRegex(RuntimeError, "outdated"),
        ):
            _engine_module()

    def test_invalid_species_lifecycle_configuration_is_rejected(self):
        for key, value in (
            ("rise_steps", 0),
            ("fall_steps", 0),
            ("peak_steps", -1),
            ("birth_reward_multiplier", 0.9),
            ("intent_steps", 129),
        ):
            case = config()
            case["species"]["prey"]["reproduction"]["youth_drive"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate(case)


@unittest.skipUnless(_engine is not None, "Build the optional native engine")
class NativeReproductiveDriveTests(unittest.TestCase):
    def test_native_physics_sensing_and_reward_match_sustained_intent(self):
        w = world()
        for actions in (
            {"0": "reproduce"},
            {"0": "move_backward"},
            {"0": "turn_left", "1": "reproduce"},
            {"0": "rest", "1": "reproduce"},
        ):
            before = copy.deepcopy(w.checkpoint())
            choices = {i: actions.get(str(i), "rest") for i in w.animals}
            expected = w.step(choices)
            actual = _engine.world_step(before, choices, True)
            self.assertEqual(encoded(w.checkpoint()), encoded(actual["world"]))
            self.assertEqual(
                encoded([vars(e) for e in expected.events]), encoded(actual["events"])
            )
            self.assertEqual(
                encoded({str(i): r for i, r in expected.rewards.items()}),
                encoded(actual["rewards"]),
            )
            self.assertEqual(
                encoded(
                    {
                        str(i): [float(v) for v in o]
                        for i, o in expected.observations.items()
                    }
                ),
                encoded(actual["observations"]),
            )

    def test_v4_through_v7_consent_inputs_keep_their_legacy_scale(self):
        for version in (4, 5, 6, 7):
            w = world()
            for template in w.config["brains"].values():
                template["observation_version"] = version
            w.animals[0].age = 2
            for actions in ({"0": "reproduce"}, {"0": "turn_left"}, {"1": "reproduce"}):
                state = copy.deepcopy(w.checkpoint())
                choices = {i: actions.get(str(i), "rest") for i in w.animals}
                expected = w.step(choices)
                actual = _engine.world_step(state, choices, True)
                with self.subTest(version=version):
                    self.assertEqual(encoded(w.checkpoint()), encoded(actual["world"]))
                    self.assertEqual(
                        encoded(
                            {
                                str(i): [float(v) for v in o]
                                for i, o in expected.observations.items()
                            }
                        ),
                        encoded(actual["observations"]),
                    )

    def test_all_14_learners_preserve_exact_native_results_with_births(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                case = configuration(kind)
                case["obstacles"].update(generation="explicit", explicit_cells=[])
                for spec in case["species"].values():
                    spec["initial_population"] = 2
                    spec["rewards"].update(per_offspring=3, per_energy_cost=-0.01)
                    spec["body"].update(living_cost=0, movement_cost=0)
                    spec["reproduction"].update(
                        enabled=True,
                        min_age_steps=1,
                        cooldown_steps=2,
                        age_deviation_pct=0,
                        cooldown_deviation_pct=0,
                        min_energy=2,
                        energy_cost=1,
                        health_threshold=1,
                        max_population=12,
                        mate_radius=3 if spec["diet"] == "prey" else 2,
                        intent_persistence="safe_movement",
                        youth_drive={
                            "rise_steps": 1,
                            "peak_steps": 20,
                            "fall_steps": 20,
                            "birth_reward_multiplier": 2,
                            "intent_steps": 15,
                        },
                    )
                reference = Experiment(case)
                for i, a in reference.world.animals.items():
                    a.x, a.y = (2 + i % 2, 2 if a.species == "prey" else 5)
                    a.sex = "female" if i % 2 == 0 else "male"
                    a.age = 3
                    a.health = reference.world.body(a)["max_health"] * 0.9
                reference.observations = reference.world.observe_all()
                force_reproduction(reference)
                native = NativeExperiment.from_experiment(reference)
                while not reference.done:
                    reference.step()
                native.run()
                self.assertGreater(sum(reference.world.births.values()), 0)
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint())
                )
