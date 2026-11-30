"""Mutual current perception gates mating independently of top-k and consent."""

# Controlled fixtures inspect private gates to verify masks, physics and recovery.
# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring
# Optional compiled probes are intentionally outside the Python type surface.
# pylint: disable=c-extension-no-member
import copy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from wtf.config import load, validate
from wtf.experiment.native import _engine_module
from wtf.simulation.world import World
from wtf.simulation.mate_seeking import mating_visible, personally_visible
from wtf.learning.contextual_ppo import action_mask
from tests.test_reproduction import breeding_world
from tests.test_simulation import animal
from tests.test_geography import configuration
from tests.native_core_support import _engine, encoded

ROOT = Path(__file__).resolve().parents[1]


def scene():
    w = breeding_world()
    spec = w.config["species"]["prey"]
    spec["body"].update(vision_radius=6, field_of_view_degrees=150)
    spec["reproduction"].update(
        require_mutual_visibility=True,
        mate_radius=5,
        mate_observation="eligible",
        intent_steps=5,
    )
    w.animals[0].age = w.animals[1].age = 50
    w.animals[0].heading = 1
    w.animals[1].heading = 3
    w.animals[1].x = 6
    return w


def flags(w, identity=0):
    w._observation_context()
    w._prepare_mating_context()
    return w._mating_features(w.animals[identity], True)


class MutualVisibilityTests(unittest.TestCase):
    def test_reciprocal_heading_range_observations_and_masks(self):
        w = scene()
        a, b = w.animals.values()
        before = encoded(w.checkpoint())
        self.assertTrue(mating_visible(w, a, b))
        self.assertEqual(flags(w)[7:10], [1.0, 1.0, 1.0])
        self.assertTrue(w.reproduction_available(a))
        self.assertEqual(encoded(w.checkpoint()), before)
        # A can see B, but B looks away; neither has a mating opportunity.
        b.heading = 1
        self.assertTrue(personally_visible(w, a, b))
        self.assertFalse(personally_visible(w, b, a))
        for identity in [0, 1]:
            self.assertFalse(w.reproduction_available(w.animals[identity]))
            self.assertEqual(flags(w, identity)[7:10], [0.0, 0.0, 0.0])
        b.heading = 3
        self.assertTrue(w.reproduction_available(a))
        w.config["species"]["prey"]["body"]["vision_radius"] = 3
        self.assertFalse(w.reproduction_available(a))
        self.assertEqual(flags(w)[9], 0)

    def test_distance_and_top_k_are_separate_constraints(self):
        w = scene()
        a = w.animals[0]
        w.animals[2] = animal(2, "prey", 3, 2, energy=60)
        w.animals[2].sex = "female"
        self.assertEqual(w.config["brains"]["small_q"].get("observation_top_k", 1), 1)
        self.assertTrue(w.reproduction_available(a))
        self.assertEqual(flags(w)[7], 1)
        w.config["species"]["prey"]["reproduction"]["mate_radius"] = 3
        self.assertFalse(w.reproduction_available(a))
        # Still a mutually visible mate, outside physical radius.
        self.assertEqual(flags(w)[7], 1)
        self.assertEqual(flags(w)[9], 0)

    def test_birth_resolution_rechecks_facing_and_reports_failure(self):
        w = scene()
        w.animals[1].heading = 1
        result = w.step({0: "reproduce", 1: "reproduce"})
        self.assertFalse(any(e.kind == "born" for e in result.events))
        self.assertEqual(
            {e.cause for e in result.events if e.kind == "mating_failed"},
            {"mate_not_visible"},
        )
        # Safe turning can preserve consent, but does not create it.
        w.animals[1].heading = 3
        result = w.step({0: "rest", 1: "rest"})
        self.assertEqual(sum(e.kind == "born" for e in result.events), 1)

    def test_mutual_sight_never_substitutes_for_consent(self):
        w = scene()
        result = w.step({0: "reproduce", 1: "rest"})
        self.assertFalse(any(e.kind == "born" for e in result.events))
        self.assertEqual(w.animals[0].last_mating_failure, "awaiting_consent")

    def test_obstacles_and_current_night_range(self):
        w = scene()
        a = w.animals[0]
        w.obstacles.add((4, 2))
        self.assertFalse(w.reproduction_available(a))
        w.obstacles.clear()
        self.assertTrue(w.reproduction_available(a))
        w.config["day_night"] = {"enabled": True, "cycle_steps": 100, "start_phase": 0}
        w.config["species"]["prey"]["circadian"] = {
            "night_vision_radius_multiplier": 0.5
        }
        self.assertFalse(w.reproduction_available(a))
        self.assertEqual(flags(w)[9], 0)
        w.tick = 50
        self.assertTrue(w.reproduction_available(a))
        self.assertEqual(flags(w)[9], 1)

    def test_directional_water_bonus_and_dry_route_are_both_required(self):
        rows = [".........."] * 8
        rows[3] = "...~~~...."
        c = configuration(rows=rows)
        c["species"]["prey"]["body"].update(
            vision_radius=2, water_vision_bonus=3, field_of_view_degrees=150
        )
        c["species"]["prey"]["reproduction"].update(
            enabled=True,
            require_mutual_visibility=True,
            mate_radius=5,
            min_age_steps=1,
            min_energy=10,
            health_threshold=24,
            energy_cost=5,
            max_population=10,
        )
        w = World(validate(c), 100)
        a = animal(0, "prey", 2, 3, energy=60)
        b = animal(1, "prey", 7, 3, energy=60)
        a.sex = "female"
        b.sex = "male"
        a.heading = 1
        b.heading = 3
        a.age = b.age = 50
        w.animals = {0: a, 1: b}
        w.next_animal_id = 2
        self.assertTrue(mating_visible(w, a, b))
        self.assertTrue(w.reproduction_available(a))
        w.config["species"]["prey"]["body"]["water_vision_bonus"] = 0
        self.assertFalse(w.reproduction_available(a))

    def test_reflex_field_boundaries_and_arbitrary_species(self):
        for degrees, expected in [(150, False), (180, False), (210, True), (360, True)]:
            w = scene()
            spec = w.config["species"].pop("prey")
            w.config["species"]["grazer"] = spec
            spec["body"]["field_of_view_degrees"] = degrees
            for a in w.animals.values():
                a.species = "grazer"
            w.animals[0].heading = 0
            w.animals[1].x, w.animals[1].y = 6, 3
            self.assertEqual(w.reproduction_available(w.animals[0]), expected)

    def test_stale_native_extension_is_rejected(self):
        with patch(
            "wtf.experiment.native.importlib.import_module",
            return_value=Mock(lifecycle_version=7),
        ):
            with self.assertRaisesRegex(RuntimeError, "outdated"):
                _engine_module()

    def test_fresh_defaults_legacy_restore_and_validation(self):
        fresh = load(ROOT / "environments/baseline.json")
        self.assertTrue(
            all(
                s["reproduction"]["require_mutual_visibility"]
                for s in fresh["species"].values()
            )
        )
        w = scene()
        w.animals[1].heading = 1
        del w.config["species"]["prey"]["reproduction"]["require_mutual_visibility"]
        old = World.restore(w.checkpoint())
        self.assertTrue(old.reproduction_available(old.animals[0]))
        self.assertNotIn(
            "require_mutual_visibility", old.config["species"]["prey"]["reproduction"]
        )
        for value in [0, 1, "true", None]:
            bad = copy.deepcopy(fresh)
            bad["species"]["prey"]["reproduction"]["require_mutual_visibility"] = value
            with self.assertRaises(ValueError):
                validate(bad)
        w = scene()
        state = w.checkpoint()
        restored = World.restore(state)
        for actions in [{0: "reproduce", 1: "rest"}, {0: "rest", 1: "reproduce"}]:
            self.assertEqual(w.step(actions), restored.step(actions))
            self.assertEqual(encoded(w.checkpoint()), encoded(restored.checkpoint()))


@unittest.skipUnless(_engine is not None, "Build optional C++ engine")
class NativeMutualVisibilityTests(unittest.TestCase):
    def same(self, w, actions):
        state = copy.deepcopy(w.checkpoint())
        reference = World.restore(state)
        expected = reference.observe_all()
        actual = _engine.observe(state)
        self.assertEqual(
            expected, {int(k): tuple(v) for k, v in actual["observations"].items()}
        )
        masks = {
            str(a.id): list(
                action_mask(w, a, w.config["species"][a.species]["allowed_actions"])
            )
            for a in w.animals.values()
        }
        self.assertEqual(masks, _engine.world_masks(state, None))
        expected_result = w.step(actions)
        actual_result = _engine.world_step(state, actions, False)
        self.assertEqual(encoded(w.checkpoint()), encoded(actual_result["world"]))
        self.assertEqual(
            encoded([vars(e) for e in expected_result.events]),
            encoded(actual_result["events"]),
        )

    def test_world_masks_and_v3_to_v7_observations_match(self):
        for version in range(3, 8):
            for heading in [1, 3]:
                with self.subTest(version=version, heading=heading):
                    w = scene()
                    w.animals[1].heading = heading
                    w.config["brains"]["small_q"]["observation_version"] = version
                    self.same(w, {0: "reproduce", 1: "reproduce"})

    def test_direct_fresh_genesis_defaults_and_invalid_flag(self):
        cfg = load(ROOT / "environments/baseline.json")
        cfg["experiment"]["world_seed_policy"] = "fixed"
        for spec in cfg["species"].values():
            spec["reproduction"].pop("require_mutual_visibility")
        original = copy.deepcopy(cfg)
        payload = _engine.start_native_run(
            {"config": cfg, "mode": "train", "initial_models": {}}
        )
        self.assertTrue(
            all(
                s["reproduction"]["require_mutual_visibility"]
                for s in payload["checkpoint"]["config"]["species"].values()
            )
        )
        self.assertEqual(cfg, original)
        cfg["species"]["prey"]["reproduction"]["require_mutual_visibility"] = 1
        with self.assertRaisesRegex((RuntimeError, ValueError), "must be boolean"):
            _engine.start_native_run(
                {"config": cfg, "mode": "train", "initial_models": {}}
            )

    def test_night_and_legacy_modes_match(self):
        for mutual in [True, False]:
            w = scene()
            w.config["species"]["prey"]["reproduction"][
                "require_mutual_visibility"
            ] = mutual
            w.config["day_night"] = {
                "enabled": True,
                "cycle_steps": 100,
                "start_phase": 0,
            }
            w.config["species"]["prey"]["circadian"] = {
                "night_vision_radius_multiplier": 0.5
            }
            self.same(w, {0: "reproduce", 1: "reproduce"})
