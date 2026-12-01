"""Directed food permissions and learned, food-specific feeding feedback."""

# These fixtures intentionally place bodies and compare private continuation state.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
# Optional native probes are checked by the extension's parity suites.
# pylint: disable=c-extension-no-member

import copy
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_mutation import environment, KINDS
from wtf.config import load, validate
from wtf.inspection.telemetry import summarize
from wtf.learning.consequences import Consequences
from wtf.learning.contextual_ppo import action_mask
from wtf.experiment.runner import Experiment
from wtf.simulation.feeding import (
    can_hunt,
    eats_resources,
    is_threat,
    resource_allowed,
    resource_conversion,
)
from wtf.simulation.observations import opportunities
from wtf.simulation.world import Animal, Resource, World


def food_config(kind="a2c"):
    """Small explicit food web with an omnivore that hunts another predator."""
    config = environment(kind, 0)
    source = copy.deepcopy(config["brains"][config["species"]["prey"]["brain"]])
    config["brains"] = {}
    config["species"]["forager"] = copy.deepcopy(config["species"]["predator"])
    eater = config["species"]["forager"]
    eater["diet"] = "omnivore"
    eater["allowed_actions"].insert(-1, "eat")
    eater["body"].update(bite_size=2, energy_per_food_unit=2, attack_damage=10)
    eater["rewards"].update(per_energy_gained=0.25, per_damage_dealt=0)
    eater["feeding"] = {
        "resources": True,
        "prey": {"predator": {"energy_per_kill": 7, "reward_multiplier": 2}},
        "resource_energy_per_unit": 3,
        "resource_reward_multiplier": 4,
        "threats": ["predator"],
    }
    for name, spec in config["species"].items():
        spec["initial_population"] = 1
        spec["reproduction"]["enabled"] = False
        spec["brain"] = name
        config["brains"][name] = copy.deepcopy(source)
    config["resources"].update(patch_count=0, growth_per_step=0)
    return config


def food_world():
    world = World(validate(food_config()), 100)
    world.animals = {
        0: Animal(0, "forager", 1, 1, 1, 10, 30),
        1: Animal(1, "predator", 2, 1, 0, 10, 5),
        2: Animal(2, "prey", 4, 4, 0, 10, 30),
    }
    world.resources = {}
    world.next_animal_id = 3
    return world


class FoodWebTests(unittest.TestCase):
    def test_permissions_are_directed_and_threats_are_independent(self):
        config = food_config()
        self.assertTrue(can_hunt(config, "forager", "predator"))
        self.assertFalse(can_hunt(config, "forager", "prey"))
        self.assertFalse(can_hunt(config, "forager", "forager"))
        self.assertTrue(is_threat(config, "forager", "predator"))
        self.assertFalse(is_threat(config, "forager", "prey"))
        self.assertTrue(eats_resources(config, "forager"))
        config["species"]["forager"]["feeding"]["threats"] = []
        self.assertTrue(can_hunt(config, "forager", "predator"))
        self.assertFalse(is_threat(config, "forager", "predator"))

    def test_target_species_energy_and_feedback_do_not_force_actions(self):
        world = food_world()
        result = world.step({0: "attack", 1: "rest", 2: "rest"})
        self.assertNotIn(1, world.animals)
        self.assertEqual(17, world.animals[0].energy)
        self.assertEqual(3.5, result.rewards[0])
        self.assertEqual(1, world.animals[0].kills)
        world = food_world()
        world.step({0: "rest", 1: "rest", 2: "rest"})
        self.assertEqual(5, world.animals[1].health)
        self.assertEqual(10, world.animals[0].energy)

    def test_non_edible_targets_have_no_damage_or_attack_affordance(self):
        world = food_world()
        world.animals[1].species = "prey"
        actor = world.animals[0]
        actions = ["rest", "attack", "eat"]
        occupied = {animal.position: animal for animal in world.animals.values()}
        self.assertEqual(
            (True, False, False), action_mask(world, actor, actions, occupied)
        )
        self.assertEqual(0, opportunities(world, actor, occupied, world.body(actor))[0])
        result = world.step({0: "attack", 1: "rest", 2: "rest"})
        self.assertEqual(5, world.animals[1].health)
        self.assertFalse(any(event.kind == "damage_dealt" for event in result.events))

    def test_resource_values_and_patch_habitat_permissions(self):
        world = food_world()
        world.resources[(1, 1)] = Resource(1, 1, 5)
        result = world.step({0: "eat", 1: "rest", 2: "rest"})
        self.assertEqual(16, world.animals[0].energy)
        self.assertEqual(6, result.rewards[0])
        self.assertEqual(3, world.resources[(1, 1)].quantity)
        self.assertEqual(3, resource_conversion(world, world.animals[0]))
        world.config["species"]["forager"]["feeding"]["resources"] = False
        self.assertFalse(resource_allowed(world, world.animals[0], (1, 1)))
        world.step({0: "eat", 1: "rest", 2: "rest"})
        self.assertEqual(16, world.animals[0].energy)

    def test_validation_rejects_unknown_targets_self_hunting_and_bad_values(self):
        for key, value in (
            ("prey", {"missing": {}}),
            ("prey", {"forager": {}}),
            ("prey", {"predator": {"energy_per_kill": -1}}),
            ("prey", {"predator": {"reward_multiplier": True}}),
            ("threats", ["missing"]),
            ("threats", ["predator", "predator"]),
            ("resources", 1),
        ):
            with self.subTest(key=key, value=value):
                config = food_config()
                config["species"]["forager"]["feeding"][key] = value
                with self.assertRaises(ValueError):
                    validate(config)
        config = food_config()
        del config["species"]["forager"]["feeding"]
        with self.assertRaisesRegex(ValueError, "omnivores require"):
            validate(config)

    def test_legacy_rules_and_consequence_contracts_remain_unchanged(self):
        config = environment("a2c", 0)
        self.assertTrue(can_hunt(config, "predator", "prey"))
        self.assertFalse(can_hunt(config, "prey", "prey"))
        self.assertTrue(can_hunt(config, "prey", "prey", physical=True))
        self.assertFalse(can_hunt(config, "predator", "predator"))
        for brain in config["brains"].values():
            brain["consequence_observation"] = True
        legacy = Consequences(config)
        self.assertNotIn("feeding", legacy.contracts["prey"])
        config["species"]["prey"]["feeding"] = {"resources": True, "threats": []}
        self.assertIn("feeding", Consequences(config).contracts["prey"])

    def test_omnivore_telemetry_combines_feeding_and_hunting(self):
        world = food_world()
        before = world.snapshot()
        world.step({0: "eat", 1: "rest", 2: "rest"})
        report = summarize(world.config, world.snapshot(), before)["species"]["forager"]
        self.assertEqual(1, report["attempts"])
        self.assertEqual(0, report["successes"])

    def test_new_preset_has_configured_food_values(self):
        config = load("coastal_watershed")
        self.assertEqual(4, len(config["species"]))
        self.assertTrue(can_hunt(config, "forager", "bird"))
        self.assertFalse(can_hunt(config, "bird", "forager"))

    def test_all_algorithms_accept_private_v8_food_web_brains(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = food_config(kind)
                for template in config["brains"].values():
                    template["observation_version"] = 8
                experiment = Experiment(validate(config))
                self.assertEqual(3, len(experiment.brains))
                for _ in range(2):
                    experiment.step()
                brains = list(experiment.brains.values())
                self.assertIsNot(brains[0], brains[1])


@unittest.skipUnless(_engine is not None, "Optional native engine unavailable")
class NativeFoodWebTests(unittest.TestCase):
    def test_food_specific_gains_rewards_events_and_checkpoint_match(self):
        for action, target_species in (
            ("attack", "predator"),
            ("attack", "prey"),
            ("eat", "predator"),
        ):
            with self.subTest(action=action, target=target_species):
                world = food_world()
                world.animals[1].species = target_species
                world.resources[(1, 1)] = Resource(1, 1, 5)
                before = copy.deepcopy(world.checkpoint())
                actions = {0: action, 1: "rest", 2: "rest"}
                result = world.step(actions)
                native = _engine.world_step(before, actions, False)
                self.assertEqual(encoded(world.checkpoint()), encoded(native["world"]))
                self.assertEqual(
                    encoded({str(key): value for key, value in result.rewards.items()}),
                    encoded(native["rewards"]),
                )
                self.assertEqual(
                    encoded([vars(event) for event in result.events]),
                    encoded(native["events"]),
                )

    def test_food_masks_match_native(self):
        world = food_world()
        world.resources[(1, 1)] = Resource(1, 1, 5)
        expected = {
            str(animal.id): list(
                action_mask(
                    world,
                    animal,
                    world.config["species"][animal.species]["allowed_actions"],
                )
            )
            for animal in world.animals.values()
        }
        self.assertEqual(expected, _engine.world_masks(world.checkpoint(), None))
