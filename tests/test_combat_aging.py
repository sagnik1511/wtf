"""Age-scaled damage preserves old worlds, private brains and native continuation."""

# Fixtures exercise private world/cache ownership and optional native leaf APIs.
# pylint: disable=protected-access,c-extension-no-member,missing-class-docstring,missing-function-docstring
import copy
import unittest

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_competition import arena
from tests.test_cpp_controller_lifecycle import configuration
from tests.test_gep_integration import settings as gep_settings
from tests.test_simulation import animal, config, empty_world
from wtf.config import validate
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment
from wtf.simulation.aging import combat_multiplier, create_aging, onset_age
from wtf.simulation.world import World


def configure_combat(settings, maturity=10, onset=30):
    """Explicit independent maturity and negligible unrelated senescent harm."""
    for spec in settings["species"].values():
        spec["aging"] = {
            "enabled": True,
            "onset_age_steps": onset,
            "onset_deviation_pct": 0,
            "health_decay_increment": 1e-9,
            "combat": {
                "maturity_age_steps": maturity,
                "birth_damage_multiplier": 0.25,
                "senescent_decline_per_step": 0.02,
                "minimum_damage_multiplier": 0.4,
            },
        }
    return settings


def hunting_world(age=0):
    world = empty_world()
    configure_combat(world.config)
    for spec in world.config["species"].values():
        spec["body"].update(living_cost=0, movement_cost=0)
    world._aging = create_aging(world.config, world.seed)
    world.animals = {
        0: animal(0, "predator", 2, 2, heading=1),
        1: animal(1, "prey", 3, 2, health=30),
    }
    world.animals[0].age = age
    world.next_animal_id = 2
    return world


class CombatAgingTests(unittest.TestCase):
    def test_juvenile_prime_senescence_and_positive_floor(self):
        rules = configure_combat(config())["species"]["predator"]["aging"]["combat"]
        expected = {0: 0.25, 5: 0.625, 10: 1, 30: 1, 40: 0.8, 60: 0.4, 100000: 0.4}
        for age, factor in expected.items():
            self.assertEqual(combat_multiplier(age, 30, rules), factor)
        rules["senescent_decline_per_step"] = 0
        self.assertEqual(combat_multiplier(100000, 30, rules), 1)

    def test_separate_maturity_and_overlapping_schedules_are_explicit(self):
        world = hunting_world(5)
        before = world.combat_damage(world.animals[0], 10)
        world.config["species"]["predator"]["reproduction"]["min_age_steps"] = 999
        self.assertEqual(world.combat_damage(world.animals[0], 10), before)
        rules = world.config["species"]["predator"]["aging"]["combat"]
        rules["maturity_age_steps"] = 100
        self.assertEqual(combat_multiplier(50, 30, rules), 0.625 * 0.6)

    def test_hunting_uses_action_start_age(self):
        for age, expected in ((0, 2.5), (5, 6.25), (10, 10), (40, 8), (100, 4)):
            world = hunting_world(age)
            result = world.step({0: "attack", 1: "rest"})
            hit = next(e for e in result.events if e.kind == "damage_dealt")
            self.assertEqual(hit.amount, expected)

    def test_simultaneous_overkill_credits_effective_contributions(self):
        world = hunting_world()
        world.animals[1].health = 5
        world.animals[2] = animal(2, "predator", 3, 3, heading=0)
        world.animals[2].age = 10
        world.next_animal_id = 3
        result = world.step({0: "attack", 1: "rest", 2: "attack"})
        amounts = {e.actor: e.amount for e in result.events if e.kind == "damage_dealt"}
        self.assertEqual(amounts, {0: 1, 2: 4})
        self.assertEqual(sum(e.kind == "kill" for e in result.events), 1)

    def test_representable_positive_settings_can_underflow_without_dividing_by_zero(
        self,
    ):
        world = hunting_world(2)
        spec = world.config["species"]["predator"]
        spec["body"]["attack_damage"] = 1e-320
        spec["aging"].update(onset_age_steps=1)
        spec["aging"]["combat"].update(
            maturity_age_steps=10000000,
            birth_damage_multiplier=1e-6,
            minimum_damage_multiplier=1e-6,
            senescent_decline_per_step=1,
        )
        self.assertEqual(world.combat_damage(world.animals[0], 1e-320), 0)
        result = world.step({0: "attack", 1: "rest"})
        self.assertFalse(any(e.kind == "damage_dealt" for e in result.events))

    def test_contest_winner_damage_scales_in_both_modes(self):
        for mode in ("challenge", "preference"):
            for age, expected in ((0, 1.25), (10, 5), (40, 4), (100, 2)):
                with self.subTest(mode=mode, age=age):
                    world = arena()
                    configure_combat(world.config)
                    world._aging = create_aging(world.config, world.seed)
                    world.animals[0].age = age
                    if mode == "preference":
                        for spec in world.config["species"].values():
                            spec["allowed_actions"].remove("challenge")
                            spec["competition"].update(mode=mode, aggression=False)
                        result = world.step(
                            {0: "move_forward", 1: "rest"}, preferences={0: 0.9, 1: 0.8}
                        )
                    else:
                        result = world.step({0: "challenge", 1: "rest"})
                    win = next(e for e in result.events if e.kind == "contest_won")
                    self.assertEqual((win.actor, win.amount), (0, expected))

    def test_shared_onset_and_restore_do_not_advance_rng(self):
        world = hunting_world(50)
        spec = world.config["species"]["predator"]
        spec["aging"]["onset_deviation_pct"] = 20
        world._aging = create_aging(world.config, world.seed)
        rng = world.rng.getstate()
        value = world.combat_damage(world.animals[0], 10)
        self.assertEqual(world.rng.getstate(), rng)
        self.assertEqual(
            world._aging.onsets[0], onset_age(world.seed, 0, spec["aging"])
        )
        restored = World.restore(copy.deepcopy(world.checkpoint()))
        self.assertEqual(restored.combat_damage(restored.animals[0], 10), value)
        self.assertEqual(encoded(world.checkpoint()), encoded(restored.checkpoint()))
        world.seed += 1
        world.combat_damage(world.animals[0], 10)
        self.assertEqual(world._aging.seed, world.seed)

    def test_absent_feature_retains_numeric_type_and_shape(self):
        world = hunting_world()
        for spec in world.config["species"].values():
            spec["aging"].pop("combat")
        world._aging = create_aging(world.config, world.seed)
        self.assertIs(type(world.combat_damage(world.animals[0], 10)), int)
        self.assertEqual(world.combat_damage(world.animals[0], 10), 10)
        self.assertFalse(any("combat" in key for key in vars(world.animals[0])))

    def test_schema_validation_rejects_missing_maturity_bad_types_and_bounds(self):
        invalid = [
            ("maturity_age_steps", None),
            ("maturity_age_steps", True),
            ("maturity_age_steps", 1.5),
            ("maturity_age_steps", 0),
            ("birth_damage_multiplier", 0),
            ("birth_damage_multiplier", 1.1),
            ("minimum_damage_multiplier", False),
            ("minimum_damage_multiplier", float("nan")),
            ("senescent_decline_per_step", -0.1),
            ("senescent_decline_per_step", float("inf")),
            ("unknown", 1),
        ]
        for key, value in invalid:
            settings = configure_combat(config())
            rules = settings["species"]["predator"]["aging"]["combat"]
            if value is None:
                rules.pop(key)
            else:
                rules[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(settings)
        settings = configure_combat(config())
        settings["species"]["predator"]["aging"]["enabled"] = False
        with self.assertRaises(ValueError):
            validate(settings)


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 20,
    "Build age-combat engine",
)
class NativeCombatAgingTests(unittest.TestCase):
    def test_mixed_age_damage_and_restore_match_reference_exactly(self):
        world = hunting_world(5)
        state = copy.deepcopy(world.checkpoint())
        for _ in range(6):
            actions = {
                i: "attack" if a.species == "predator" else "rest"
                for i, a in world.animals.items()
            }
            result = world.step(actions)
            native = _engine.world_step(state, actions, False)
            self.assertEqual(encoded(world.checkpoint()), encoded(native["world"]))
            self.assertEqual(
                encoded([vars(e) for e in result.events]), encoded(native["events"])
            )
            self.assertEqual(encoded(result.rewards), encoded(native["rewards"]))
            state = native["world"]

    def test_both_contest_modes_and_mixed_attacker_attribution_match_native(self):
        for mode in ("challenge", "preference"):
            for age in (0, 5, 10, 30, 40, 100):
                world = arena()
                configure_combat(world.config)
                world._aging = create_aging(world.config, world.seed)
                world.animals[0].age = age
                actions = {0: "challenge", 1: "rest"}
                scores = {}
                if mode == "preference":
                    actions[0] = "move_forward"
                    scores = {0: 0.9, 1: 0.8}
                    for spec in world.config["species"].values():
                        spec["allowed_actions"].remove("challenge")
                        spec["competition"].update(mode=mode, aggression=False)
                checkpoint = copy.deepcopy(world.checkpoint())
                result = world.step(actions, preferences=scores or None)
                actual = _engine.world_step(
                    checkpoint, actions, False, {str(k): v for k, v in scores.items()}
                )
                self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))
                self.assertEqual(
                    encoded([vars(e) for e in result.events]), encoded(actual["events"])
                )
        world = hunting_world()
        world.animals[1].health = 5
        world.animals[2] = animal(2, "predator", 3, 3, heading=0)
        world.animals[2].age = 10
        world.next_animal_id = 3
        checkpoint = copy.deepcopy(world.checkpoint())
        result = world.step({0: "attack", 1: "rest", 2: "attack"})
        actual = _engine.world_step(
            checkpoint, {0: "attack", 1: "rest", 2: "attack"}, False
        )
        self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))
        self.assertEqual(
            encoded([vars(e) for e in result.events]), encoded(actual["events"])
        )

    def test_native_rejects_boolean_combat_parameters(self):
        for field in (
            "maturity_age_steps",
            "birth_damage_multiplier",
            "minimum_damage_multiplier",
            "senescent_decline_per_step",
        ):
            world = hunting_world()
            world.config["species"]["predator"]["aging"]["combat"][field] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                _engine.world_step(world.checkpoint(), {0: "rest", 1: "rest"}, False)

    def test_all_learners_keep_shapes_and_exact_continuation(self):
        for kind in (*NATIVE_KINDS, "gep"):
            with self.subTest(kind=kind):
                settings = gep_settings() if kind == "gep" else configuration(kind)
                settings["world"]["max_steps"] = 12
                configure_combat(settings, maturity=3, onset=4)
                reference = Experiment(settings)
                native = NativeExperiment(settings)
                for _ in range(10):
                    self.assertEqual(
                        encoded(reference.checkpoint()),
                        encoded(native.checkpoint()),
                        kind,
                    )
                    reference.step()
                    native.run(1)
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint()), kind
                )
