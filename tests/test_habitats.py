"""Shared-grid habitats preserve legacy state while permitting aquatic lifecycles."""

# Tests deliberately place bodies and compare private native continuation state.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
# The optional extension exposes regression-only leaf probes.
# pylint: disable=c-extension-no-member

import copy
import unittest
from unittest.mock import patch

from tests import test_cpp_sensing as sensing_reference
from tests.native_core_support import _engine, encoded
from wtf.config import load, validate
from wtf.simulation.geography import Geography
from wtf.simulation.compact_observations import compact_layout
from wtf.simulation.habitats import suitable
from wtf.simulation.world import World


def habitat_config():
    """Use the public four-species contract with cheap physical-only observers."""
    config = copy.deepcopy(load("coastal_watershed"))
    config.pop("scent_trails", None)
    config.pop("consequence_learning", None)
    for template in config["brains"].values():
        for key in tuple(template):
            if key.startswith(
                ("social_", "consequence_", "scent_", "auxiliary_", "late_")
            ):
                template.pop(key)
        template["movement_history_steps"] = 0
    for spec in config["species"].values():
        spec["initial_population"] = 2
        spec.pop("aging", None)
        spec["body"]["living_cost"] = 0
        spec["competition"]["enabled"] = False
    config.pop("day_night", None)
    return config


def isolated_pair(world, species):
    """Retain exactly one same-species opposite-sex pair for physical probes."""
    world.animals = {i: a for i, a in world.animals.items() if a.species == species}
    animals = list(world.animals.values())
    if len(animals) != 2:
        raise AssertionError("Expected exactly two same-species founders")
    return animals[0], animals[1]


def full_habitat_config():
    """Reserve every wet/dry cell while placing unrestricted fliers first."""
    config = habitat_config()
    config["world"].update(width=10, height=8)
    config["resources"].update(patch_count=0, aquatic_patch_count=0)
    config["terrain"] = {
        "map_version": 1,
        "name": "Full habitat reservation regression",
        "width": 10,
        "height": 8,
        "rows": ["..........", *["~~~~~~~~~~"] * 7],
        "legend": {".": {"elevation": 0}, "~": {"water_depth": 1, "flow": [0, 0]}},
    }
    config["species"] = {
        "bird": config["species"]["bird"],
        **{name: spec for name, spec in config["species"].items() if name != "bird"},
    }
    populations = {"bird": 6, "grazer": 2, "forager": 2, "fish": 70}
    for name, spec in config["species"].items():
        spec.pop("spawn", None)
        spec["initial_population"] = populations[name]
        spec["reproduction"]["max_population"] = 100
    return config


class HabitatTests(unittest.TestCase):
    def test_mixed_founder_depth_queries_do_not_rescan_the_grid_per_animal(self):
        config = habitat_config()
        for spec in config["species"].values():
            spec.pop("spawn", None)
            spec["initial_population"] = 16
        count = 0
        original = Geography.depth

        def measured(geography, position):
            nonlocal count
            count += 1
            return original(geography, position)

        with patch.object(Geography, "depth", measured):
            world = World(config, 101)
        # One pool count plus a bounded number of setup/candidate passes; the
        # previous per-founder recount exceeded 140,000 calls in this fixture.
        self.assertLess(count, 8 * world.width * world.height + 16 * len(world.animals))

    def test_flying_first_founders_preserve_fully_reserved_water_and_land_capacity(
        self,
    ):
        config = full_habitat_config()
        for seed in (0, 31, 100):
            world = World(config, seed)
            self.assertEqual(len(world.animals), 80)
            self.assertEqual(len({a.position for a in world.animals.values()}), 80)
            for animal in world.animals.values():
                self.assertTrue(
                    suitable(
                        config["species"][animal.species],
                        world.geography.depth(animal.position),
                    )
                )

    def test_founders_and_resources_use_their_configured_habitat(self):
        config = habitat_config()
        world = World(config, 100)
        positions = [a.position for a in world.animals.values()]
        self.assertEqual(len(set(positions)), len(positions))
        for animal in world.animals.values():
            self.assertTrue(
                suitable(
                    config["species"][animal.species],
                    world.geography.depth(animal.position),
                )
            )
        self.assertEqual(len(world.resources), config["resources"]["patch_count"])
        self.assertEqual(
            sum(bool(world.geography.depth(p)) for p in world.resources),
            config["resources"]["aquatic_patch_count"],
        )
        for name in config["species"]:
            pair = [a for a in world.animals.values() if a.species == name]
            self.assertEqual(
                sum(abs(x - y) for x, y in zip(pair[0].position, pair[1].position)), 1
            )

    def test_dry_aquatic_damage_increases_and_water_resets_private_counter(self):
        world = World(habitat_config(), 101)
        animal, other = isolated_pair(world, "fish")
        dry = next(
            p
            for p in ((x, y) for y in range(world.height) for x in range(world.width))
            if not world.blocked(p) and not world.geography.depth(p)
        )
        animal.x, animal.y = dry
        other.health = 0
        old_health = animal.health
        world.step({i: "rest" for i in world.animals})
        self.assertEqual(world._habitat_state[str(animal.id)], 1)
        self.assertAlmostEqual(old_health - animal.health, 1)
        old_health = animal.health
        world.step({i: "rest" for i in world.animals})
        self.assertAlmostEqual(old_health - animal.health, 1.05)
        saved = world.checkpoint()
        self.assertEqual(saved["habitat_state"], {str(animal.id): 2})
        self.assertNotIn("dry_steps", saved["snapshot"]["animals"][0])
        restored = World.restore(saved)
        self.assertEqual(restored._habitat_state, world._habitat_state)
        wet = next(iter(world.geography.water))
        animal.x, animal.y = wet
        world.step({i: "rest" for i in world.animals})
        self.assertNotIn("habitat_state", world.checkpoint())

    def test_flight_ignores_water_current_and_elevation_but_costs_more(self):
        world = World(habitat_config(), 102)
        animal, other = isolated_pair(world, "bird")
        other.health = 0
        p = next(
            p for p in world.geography.water if not world.blocked((p[0] + 1, p[1]))
        )
        animal.x, animal.y = p
        animal.heading = 1
        original_energy, original_health = animal.energy, animal.health
        spec = world.config["species"]["bird"]
        self.assertEqual(
            world.terrain_move_cost(animal, (p[0] + 1, p[1]), "move_forward"), 0
        )
        self.assertEqual(
            world.movement_block_reason(animal, (p[0] + 1, p[1]), "move_forward"), ""
        )
        world.step(
            {i: "move_forward" if i == animal.id else "rest" for i in world.animals}
        )
        self.assertEqual(animal.position, (p[0] + 1, p[1]))
        self.assertEqual(animal.health, original_health)
        self.assertAlmostEqual(
            original_energy - animal.energy,
            spec["body"]["movement_cost"]
            * spec["habitat"]["movement_energy_multiplier"],
        )
        self.assertEqual(
            world.movement_block_reason(animal, (-1, 0), "move_forward"), "obstacle"
        )

    def test_aquatic_mates_and_children_remain_in_water(self):
        world = World(habitat_config(), 103)
        first, second = isolated_pair(world, "fish")
        first.sex, second.sex = "female", "male"
        # The founder adjacency allocator already guarantees an aquatic edge.
        first.heading = next(
            h
            for h, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0)))
            if (first.x + dx, first.y + dy) == second.position
        )
        second.heading = (first.heading + 2) % 4
        for animal in (first, second):
            animal.age = 1000
            animal.reproduction_due_age = 0
            animal.energy = world.body(animal)["max_energy"]
            animal.health = world.body(animal)["max_health"]
        rules = world.config["species"]["fish"]["reproduction"]
        rules.update(
            health_threshold=1,
            min_energy=1,
            energy_cost=0.5,
            min_age_steps=1,
            cooldown_steps=1,
        )
        self.assertTrue(world.reproduction_available(first))
        result = world.step({i: "reproduce" for i in world.animals})
        births = [event for event in result.events if event.kind == "born"]
        self.assertEqual(len(births), 1)
        child = world.animals[births[0].target]
        self.assertGreater(world.geography.depth(child.position), 0)
        self.assertNotIn("habitat_state", world.checkpoint())

    def test_capacity_checks_reject_incompatible_habitat_allocations(self):
        config = habitat_config()
        config["resources"]["aquatic_patch_count"] = (
            config["resources"]["patch_count"] + 1
        )
        with self.assertRaises(ValueError):
            validate(config)
        config = habitat_config()
        config["species"]["fish"]["initial_population"] = 10000
        with self.assertRaises(ValueError):
            validate(config)


@unittest.skipUnless(_engine is not None, "Build the optional native episode engine")
class NativeHabitatTests(unittest.TestCase):
    def step_equal(self, world, actions):
        before = copy.deepcopy(world.checkpoint())
        result = world.step(actions)
        native = _engine.world_step(before, actions, False)
        self.assertEqual(encoded(world.checkpoint()), encoded(native["world"]))
        self.assertEqual(
            encoded([vars(e) for e in result.events]), encoded(native["events"])
        )
        self.assertEqual(
            encoded({str(k): v for k, v in result.rewards.items()}),
            encoded(native["rewards"]),
        )

    def test_birth_space_uses_the_current_phase_occupancy(self):
        world = World(habitat_config(), 105)
        first, second = isolated_pair(world, "fish")
        first.sex, second.sex = "female", "male"
        first.heading = next(
            h
            for h, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0)))
            if (first.x + dx, first.y + dy) == second.position
        )
        second.heading = (first.heading + 2) % 4
        for animal in (first, second):
            animal.age = 1000
            animal.reproduction_due_age = 0
            animal.energy = world.body(animal)["max_energy"]
        places = world._birth_cells(first, second, {first.position, second.position})
        self.assertTrue(places)
        for identity, position in enumerate(places, start=20):
            blocker = copy.copy(first)
            blocker.id, blocker.x, blocker.y = identity, *position
            blocker.health = 0
            world.animals[identity] = blocker
        layout = compact_layout(
            world.config["brains"][world.config["species"]["fish"]["brain"]]
        )
        opportunity = layout.names.index("Pair opportunity")
        _, blocked = sensing_reference.NativeSensingTests.assert_observations(
            self, world.checkpoint()
        )
        self.assertEqual(blocked[first.id][opportunity], 0)
        del world.animals[20]
        _, open_space = sensing_reference.NativeSensingTests.assert_observations(
            self, world.checkpoint()
        )
        self.assertEqual(open_space[first.id][opportunity], 1)

    def test_full_habitat_reservations_match_reference_exactly(self):
        config = full_habitat_config()
        for seed in (0, 31, 100):
            self.assertEqual(
                encoded(World(config, seed).checkpoint()),
                encoded(_engine.world_create(config, seed)),
            )

    def test_mixed_habitat_genesis_matches_reference_exactly(self):
        config = habitat_config()
        for seed in (0, 100, 101):
            with self.subTest(seed=seed):
                expected = World(config, seed).checkpoint()
                actual = _engine.world_create(config, seed)
                self.assertEqual(encoded(expected), encoded(actual))

    def test_habitat_metabolism_and_checkpoint_continue_exactly(self):
        world = World(habitat_config(), 104)
        dry = next(
            (x, y)
            for y in range(world.height)
            for x in range(world.width)
            if not world.blocked((x, y)) and not world.geography.depth((x, y))
        )
        fish = next(a for a in world.animals.values() if a.species == "fish")
        fish.x, fish.y = dry
        for _ in range(4):
            self.step_equal(world, {i: "rest" for i in world.animals})
        fish.x, fish.y = next(iter(world.geography.water))
        self.step_equal(world, {i: "rest" for i in world.animals})

    def test_aquatic_birth_matches_reference_exactly(self):
        world = World(habitat_config(), 105)
        first, second = isolated_pair(world, "fish")
        first.sex, second.sex = "female", "male"
        first.heading = next(
            h
            for h, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0)))
            if (first.x + dx, first.y + dy) == second.position
        )
        second.heading = (first.heading + 2) % 4
        for animal in world.animals.values():
            animal.age = 1000
            animal.reproduction_due_age = 0
            animal.energy = world.body(animal)["max_energy"]
        self.step_equal(world, {i: "reproduce" for i in world.animals})
        self.assertEqual(len(world.animals), 3)
