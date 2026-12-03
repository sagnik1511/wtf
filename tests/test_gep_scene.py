"""Fuzzy scene inputs preserve visible relationships without revealing hidden bodies."""

# Tests intentionally arrange bodies and inspect phase-private cached state.
# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring
# Optional native leaf probes are compiled and not statically discoverable.
# pylint: disable=c-extension-no-member

import copy
import math
import unittest

from tests.native_core_support import _engine, encoded
from wtf.config import load
from wtf.learning.brain import observation_inputs
from wtf.simulation.geography import Geography
from wtf.simulation.gep_scene import band_memberships, scene_names
from wtf.simulation.world import World


def scene_world():
    """Use ordinary construction, then arrange a read-only flat sensory fixture."""
    config = load("gep")
    config.pop("day_night", None)
    config.pop("scent_trails", None)
    for template in config["brains"].values():
        template.pop("scent_observation", None)
    for spec in config["species"].values():
        spec["initial_population"] = 2
        spec["body"]["field_of_view_degrees"] = 360
    world = World(config, 100)
    actor = copy.deepcopy(
        next(a for a in world.animals.values() if a.species == "grazer")
    )
    actor.id, actor.x, actor.y, actor.heading = 0, 8, 8, 0
    actor.sex = "female"
    actor.age = 10000
    actor.health = config["species"][actor.species]["body"]["max_health"]
    actor.energy = config["species"][actor.species]["body"]["max_energy"]
    world.animals = {0: actor}
    world.resources.clear()
    world.obstacles.clear()
    terrain = {
        "map_version": 1,
        "name": "Scene sensory fixture",
        "width": world.width,
        "height": world.height,
        "rows": ["." * world.width] * world.height,
        "legend": {".": {"elevation": 0}},
    }
    world.config["terrain"] = terrain
    world.geography = Geography(terrain, world.width, world.height)
    return world, actor


# A body fixture names identity, location and relationship attributes explicitly.
# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def add_body(world, observer, identity, position, species=None, sex="male"):
    """Add an ordinary visible body; no anonymous proxy enters observations."""
    target = copy.deepcopy(observer)
    target.id, target.x, target.y, target.sex = identity, *position, sex
    target.species = species or observer.species
    target.health = world.config["species"][target.species]["body"]["max_health"]
    target.energy = world.config["species"][target.species]["body"]["max_energy"]
    world.animals[identity] = target
    return target


def named(world, actor):
    """Read actual observation values in their frozen configured order."""
    template = world.config["brains"][world.config["species"][actor.species]["brain"]]
    return dict(zip(scene_names(template), world.observe_all()[actor.id]))


class GEPSceneTests(unittest.TestCase):
    def test_configured_block_sizes_and_species_order_are_fixed(self):
        config = load("gep")
        template = next(iter(config["brains"].values()))
        for directions in (4, 8):
            for bands in (1, 2, 4):
                template["gep_scene"].update(
                    movement_directions=directions, distance_bands=bands
                )
                expected = 9 + 6 * directions + 18 + 4 * bands + 4
                self.assertEqual(len(scene_names(template)), expected)
                self.assertEqual(observation_inputs(template), expected)
        species = template["gep_scene"]["species"]
        density = [
            name for name in scene_names(template) if name.startswith("Species ")
        ]
        self.assertTrue(density[0].startswith("Species " + species[0] + " "))

    def test_distance_memberships_overlap_without_hard_boundaries(self):
        for bands in (1, 2, 3, 4):
            for step in range(101):
                values = band_memberships(step / 100, bands)
                self.assertAlmostEqual(sum(values), 1)
                self.assertTrue(all(0 <= v <= 1 for v in values))
        self.assertLess(
            abs(band_memberships(0.499, 2)[0] - band_memberships(0.501, 2)[0]), 0.003
        )

    def test_all_visible_bodies_contribute_and_roles_overlap(self):
        world, actor = scene_world()
        for identity, position in enumerate(
            ((8, 7), (7, 7), (9, 7), (8, 6), (7, 6)), 1
        ):
            add_body(world, actor, identity, position)
        values = named(world, actor)
        near = values["Species grazer band 1 density"]
        self.assertGreater(near, 0.5)
        self.assertGreater(values["Peer role pressure"], 0)
        self.assertGreater(values["Mate role pressure"], 0)
        self.assertGreater(values["Competition role pressure"], 0)
        self.assertEqual(values["Move front passable"], 0)
        self.assertEqual(values["Move front peer blocker"], 1)
        self.assertTrue(all(math.isfinite(value) for value in values.values()))

    def test_occluded_and_out_of_field_species_do_not_leak(self):
        world, actor = scene_world()
        spec = world.config["species"][actor.species]
        spec["body"]["field_of_view_degrees"] = 150
        add_body(world, actor, 1, (8, 9))
        values = named(world, actor)
        self.assertEqual(values["Peer role pressure"], 0)
        self.assertEqual(values["Move back peer blocker"], 0)
        self.assertEqual(values["Move back passable"], 0)
        world.animals[1].x, world.animals[1].y = 8, 5
        world.obstacles.add((8, 6))
        values = named(world, actor)
        self.assertEqual(values["Species grazer band 1 density"], 0)
        self.assertEqual(values["Species grazer band 2 density"], 0)

    def test_edible_and_threat_relationships_can_overlap(self):
        world, actor = scene_world()
        actor.species = "forager"
        spec = world.config["species"][actor.species]
        spec["feeding"]["prey"]["bird"] = {"energy_per_kill": 10}
        spec["feeding"]["threats"] = ["bird"]
        add_body(world, actor, 1, (8, 7), "bird")
        values = named(world, actor)
        self.assertGreater(values["Edible animal role pressure"], 0)
        self.assertGreater(values["Threat role pressure"], 0)
        self.assertEqual(values["Move front edible blocker"], 1)
        self.assertEqual(values["Move front threat blocker"], 1)

    def test_scene_does_not_run_discarded_top_k_queries(self):
        world, actor = scene_world()
        world._observation_context()
        # The existing phase still supplies terrain/self/scent but scene roles use all bodies.
        for indexes in world._relationship_perception.values():
            for index in indexes:
                index.nearest_many = lambda *args, **kwargs: (_ for _ in ()).throw(
                    AssertionError("Unneeded nearest query")
                )
        self.assertTrue(named(world, actor))


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 14,
    "Rebuild native engine for GEP scene encoding",
)
class NativeGEPSceneTests(unittest.TestCase):
    def test_scene_values_match_python_exactly_for_all_sizes_and_fields(self):
        for directions, bands, field in ((4, 1, 150), (4, 2, 210), (8, 4, 360)):
            world, actor = scene_world()
            for template in world.config["brains"].values():
                template["gep_scene"].update(
                    movement_directions=directions, distance_bands=bands
                )
            world.config["species"][actor.species]["body"][
                "field_of_view_degrees"
            ] = field
            add_body(world, actor, 1, (8, 7))
            add_body(world, actor, 2, (9, 6), "forager")
            add_body(world, actor, 3, (7, 8), "bird")
            expected = world.observe_all()
            actual = _engine.observe(world.checkpoint())["observations"]
            with self.subTest(directions=directions, bands=bands, field=field):
                self.assertEqual(
                    encoded({str(i): list(v) for i, v in expected.items()}),
                    encoded(actual),
                )

    def test_blocker_identity_survives_sparse_and_reordered_animals(self):
        """Phase slots never stand in for persistent animal identities."""
        for actor_id, target_id in ((0, 7), (1, 0), (11, 42)):
            with self.subTest(actor=actor_id, target=target_id):
                world, actor = scene_world()
                actor.id = actor_id
                world.animals = {actor_id: actor}
                add_body(world, actor, target_id, (8, 7), species="forager")
                expected = world.observe_all()
                actual = _engine.observe(world.checkpoint())["observations"]
                self.assertEqual(
                    encoded({str(i): list(v) for i, v in expected.items()}),
                    encoded(actual),
                )
                values = named(world, actor)
                self.assertEqual(values["Move front peer blocker"], 0)
                self.assertEqual(values["Move front threat blocker"], 1)

    def test_shipped_water_flow_scent_scene_matches_python(self):
        config = load("gep")
        for spec in config["species"].values():
            spec["initial_population"] = 2
        world = World(config, 100)
        expected = world.observe_all()
        actual = _engine.observe(world.checkpoint())["observations"]
        self.assertEqual(
            encoded({str(i): list(v) for i, v in expected.items()}), encoded(actual)
        )
