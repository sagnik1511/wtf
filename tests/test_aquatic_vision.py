"""Aquatic sight filters target habitat without imposing movement barriers."""

# Fixtures deliberately arrange private perception/phase state.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
# The optional native module exposes regression probes dynamically.
# pylint: disable=c-extension-no-member
import copy
import unittest
from unittest.mock import patch

from tests.test_habitats import habitat_config
from tests.native_core_support import _engine, encoded
from wtf.config import validate, load
from wtf.simulation.gep_scene import scene_names
from wtf.simulation.compact_observations import compact_layout
from wtf.simulation.habitats import observed_animals
from wtf.learning.brain import observation_inputs
from wtf.simulation.world import World, Resource
from wtf.simulation.geography import Geography
from wtf.simulation.mate_seeking import personally_visible, mating_visible
from wtf.simulation.social import _can_see, _sight, SocialState
from wtf.simulation.vision import vision_defaults


def fixture(k=3, history=0):
    config = habitat_config()
    config["species"]["fish"]["habitat"].pop("vision", None)
    config["species"]["fish"]["habitat"]["water_only_vision"] = True
    body = config["species"]["fish"]["body"]
    body.update(vision_radius=8, water_vision_bonus=0, field_of_view_degrees=360)
    config["brains"][config["species"]["fish"]["brain"]]["observation_top_k"] = k
    config["brains"][config["species"]["fish"]["brain"]][
        "movement_history_steps"
    ] = history
    world = World(config, 100)
    fish = copy.deepcopy(next(a for a in world.animals.values() if a.species == "fish"))
    fish.x, fish.y, fish.heading = 3, 3, 1
    fish.sex, fish.age, fish.reproduction_due_age = "female", 500, 1
    fish.health = body["max_health"]
    fish.energy = body["max_energy"]
    mate = copy.deepcopy(fish)
    mate.id, mate.x, mate.y, mate.sex = 1001, 4, 3, "male"
    threat = copy.deepcopy(fish)
    threat.id, threat.x, threat.y, threat.species = 1002, 2, 3, "forager"
    world.animals = {a.id: a for a in (fish, mate, threat)}
    world.obstacles.clear()
    world.resources.clear()
    terrain = {
        "map_version": 1,
        "name": "Water-only sight",
        "width": world.width,
        "height": world.height,
        "rows": ["...~~" + "." * (world.width - 5)] * world.height,
        "legend": {".": {"elevation": 0}, "~": {"water_depth": 1}},
    }
    world.config["terrain"] = terrain
    world.geography = Geography(terrain, world.width, world.height)
    return world, fish, mate, threat


class AquaticVisionTests(unittest.TestCase):
    def test_water_targets_remain_visible_while_stranded(self):
        world, fish, mate, threat = fixture()
        for position in ((3, 3), (1, 3)):
            fish.x, fish.y = position
            self.assertTrue(personally_visible(world, fish, mate))
            self.assertFalse(personally_visible(world, fish, threat))
            self.assertTrue(_can_see(world, _sight(world, fish), mate.position))
            self.assertFalse(_can_see(world, _sight(world, fish), threat.position))
        world.obstacles.add((3, 3))
        self.assertFalse(personally_visible(world, fish, mate))

    def test_legacy_omission_and_explicit_false_keep_cross_shore_sight(self):
        world, fish, _, threat = fixture()
        habitat = world.config["species"]["fish"]["habitat"]
        for missing in (False, True):
            habitat.pop("water_only_vision", None)
            if not missing:
                habitat["water_only_vision"] = False
            self.assertTrue(personally_visible(world, fish, threat))
        vision_defaults(world.config)
        self.assertTrue(habitat is not world.config["species"]["fish"]["habitat"])
        self.assertEqual(
            world.config["species"]["fish"]["habitat"]["vision"],
            {"land_radius": 2, "stranded_radius": 2, "stranded_animal_limit": 1},
        )

    def test_nearest_slots_and_native_phase_agree_without_losing_water_mates(self):
        for k in (1, 3):
            for stranded in (False, True):
                world, fish, mate, threat = fixture(k)
                if stranded:
                    fish.x = 1
                expected = world.observe_all()
                with patch(
                    "wtf.simulation.perception.kernels.available", return_value=False
                ):
                    fallback = World.restore(world.checkpoint()).observe_all()
                self.assertEqual(expected[fish.id], fallback[fish.id])
                # Captured false changes the actual sensory vector, not just the inspector.
                world.config["species"]["fish"]["habitat"]["water_only_vision"] = False
                self.assertNotEqual(expected[fish.id], world.observe_all()[fish.id])
                world.config["species"]["fish"]["habitat"]["water_only_vision"] = True
                if _engine is not None:
                    actual = _engine.observe(world.checkpoint())["observations"]
                    self.assertEqual(
                        tuple(expected[fish.id]), tuple(actual[str(fish.id)])
                    )
                self.assertTrue(personally_visible(world, fish, mate))
                threat.x = 3
                self.assertTrue(personally_visible(world, fish, threat))

    def test_mating_requires_visible_water_target_and_heading_still_applies(self):
        world, fish, mate, _ = fixture()
        self.assertTrue(mating_visible(world, fish, mate))
        mate.x = 2
        self.assertFalse(mating_visible(world, fish, mate))
        mate.x = 4
        world.config["species"]["fish"]["body"]["field_of_view_degrees"] = 150
        fish.heading = 3
        self.assertFalse(personally_visible(world, fish, mate))

    def test_water_only_vision_requires_boolean(self):
        for value in (0, 1, None, "true"):
            config = habitat_config()
            config["species"]["fish"]["habitat"]["water_only_vision"] = value
            with self.assertRaisesRegex(ValueError, "water_only_vision"):
                validate(config)

    def test_gep_scene_suppresses_land_counts_but_keeps_habitat_danger(self):
        world, fish, _, threat = fixture()
        config = load("gep")
        template = copy.deepcopy(config["brains"][config["species"]["fish"]["brain"]])
        template.pop("scent_observation", None)
        world.config["brains"][world.config["species"]["fish"]["brain"]] = template
        values = dict(zip(scene_names(template), world.observe_all()[fish.id]))
        self.assertEqual(values["Species forager band 1 density"], 0)
        self.assertEqual(values["Threat role pressure"], 0)
        self.assertGreater(values["Move back habitat danger"], 0)
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values.values()), tuple(actual))
        threat.x = 4
        threat.y = 4
        values = dict(zip(scene_names(template), world.observe_all()[fish.id]))
        self.assertGreater(values["Threat role pressure"], 0)


def stranded_fixture(k=3, history=0):
    world, fish, mate, threat = fixture(k, history)
    habitat = world.config["species"]["fish"]["habitat"]
    habitat.pop("water_only_vision", None)
    habitat["vision"] = {"stranded_radius": 2, "stranded_animal_limit": 1}
    return world, fish, mate, threat


def neural_values(world, fish):
    template = world.config["brains"][world.config["species"][fish.species]["brain"]]
    return dict(zip(compact_layout(template).names, world.observe_all()[fish.id]))


class StrandedVisionTests(unittest.TestCase):
    def test_normal_in_water_and_radius_two_on_ground_without_bonus_escape(self):
        world, fish, mate, threat = stranded_fixture()
        self.assertTrue(personally_visible(world, fish, threat))
        self.assertIsNone(observed_animals(world, fish))
        fish.x = 1
        self.assertFalse(personally_visible(world, fish, mate))
        self.assertTrue(personally_visible(world, fish, threat))
        mate.x = 3
        self.assertTrue(personally_visible(world, fish, mate))
        mate.y = 4
        self.assertFalse(
            personally_visible(world, fish, mate)
        )  # sqrt(5), not square radius.
        world.body(fish)["water_vision_bonus"] = 20
        mate.x, mate.y = 4, 3
        self.assertFalse(personally_visible(world, fish, mate))

    def test_nearest_one_is_global_and_does_not_hide_separate_food_slots(self):
        for k in (1, 3):
            world, fish, mate, threat = stranded_fixture(k)
            fish.x, mate.x = 1, 3
            world.resources[(3, 3)] = Resource(3, 3, 5)
            self.assertEqual(observed_animals(world, fish), {threat.id})
            values = neural_values(world, fish)
            self.assertEqual(values["Mate present"], 0)
            self.assertEqual(values["Threat 1 present"], 1)
            self.assertEqual(
                values["Threat 1 forward"], 1 / world.body(fish)["vision_radius"]
            )
            self.assertEqual(values["Food 1 present"], 1)
            if k > 1:
                self.assertEqual(values["Threat 2 present"], 0)
            template = world.config["brains"][
                world.config["species"][fish.species]["brain"]
            ]
            self.assertEqual(len(values), observation_inputs(template))
            if _engine is not None:
                actual = _engine.observe(world.checkpoint())["observations"][
                    str(fish.id)
                ]
                self.assertEqual(tuple(values.values()), tuple(actual))

    def test_ties_use_animal_id_and_physical_visibility_is_not_an_input_cap(self):
        world, fish, mate, threat = stranded_fixture()
        fish.x, mate.x = 1, 1
        mate.y = 2
        threat.x, threat.y = 2, 3
        self.assertLess(mate.id, threat.id)
        self.assertEqual(observed_animals(world, fish), {mate.id})
        self.assertTrue(personally_visible(world, fish, threat))
        threat.id = 0
        world.animals = {a.id: a for a in (fish, mate, threat)}
        self.assertEqual(observed_animals(world, fish), {threat.id})
        values = neural_values(world, fish)
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values.values()), tuple(actual))
        world.obstacles.add(threat.position)
        self.assertEqual(observed_animals(world, fish), {mate.id})

    def test_gep_summary_obeys_one_global_identity_and_resources_stay_separate(self):
        world, fish, mate, _ = stranded_fixture()
        fish.x, mate.x = 1, 3
        config = load("gep")
        template = copy.deepcopy(config["brains"][config["species"]["fish"]["brain"]])
        template.pop("scent_observation", None)
        world.config["brains"][world.config["species"]["fish"]["brain"]] = template
        world.resources[(3, 3)] = Resource(3, 3, 5)
        values = dict(zip(scene_names(template), world.observe_all()[fish.id]))
        self.assertEqual(values["Species fish band 1 density"], 0)
        self.assertGreater(values["Species forager band 1 density"], 0)
        self.assertGreater(values["Food role pressure"], 0)
        self.assertEqual(values["Mate role pressure"], 0)
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values.values()), tuple(actual))

    def test_control_validation_and_fresh_defaults_preserve_explicit_legacy_modes(self):
        config = habitat_config()
        habitat = config["species"]["fish"]["habitat"]
        self.assertEqual(
            habitat["vision"],
            {"land_radius": 2, "stranded_radius": 2, "stranded_animal_limit": 1},
        )
        for bad in (True, 0, -1, 1.5, "2"):
            for key in ("land_radius", "stranded_radius", "stranded_animal_limit"):
                changed = copy.deepcopy(config)
                changed["species"]["fish"]["habitat"]["vision"][key] = bad
                with self.assertRaisesRegex(ValueError, "habitat.vision"):
                    validate(changed)
        habitat["water_only_vision"] = False
        with self.assertRaisesRegex(ValueError, "cannot combine"):
            validate(config)
        habitat.pop("vision")
        vision_defaults(config)
        self.assertNotIn("vision", config["species"]["fish"]["habitat"])

    def test_stale_tracking_is_hidden_without_deleting_private_memory(self):
        world, fish, mate, _ = stranded_fixture(history=2)
        world.observe_all()
        fish.x, mate.x = 1, 3
        values = neural_values(world, fish)
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values.values()), tuple(actual))
        fish.x = 3
        self.assertIsNone(observed_animals(world, fish))
        self.assertTrue(world._tracking.visual.frames[fish.id])

    def test_overlapping_import_filters_id_before_top_k_and_native_selection(self):
        world, fish, mate, threat = stranded_fixture(k=1)
        fish.x = 1
        mate.x, mate.y = 2, 3
        threat.x, threat.y = 2, 3
        # The lower ID appears after the higher ID in input iteration order.
        threat.id = 0
        world.animals = {a.id: a for a in (fish, mate, threat)}
        self.assertEqual(observed_animals(world, fish), {threat.id})
        values = neural_values(world, fish)
        self.assertEqual(values["Mate present"], 0)
        self.assertEqual(values["Threat 1 present"], 1)
        with patch("wtf.simulation.perception.kernels.available", return_value=False):
            fallback_world = World.restore(world.checkpoint())
            fallback = neural_values(fallback_world, fallback_world.animals[fish.id])
        self.assertEqual(values, fallback)
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values.values()), tuple(actual))

    def test_social_selects_globally_before_species_and_retains_selected_deaths(self):
        world, fish, mate, _ = stranded_fixture()
        fish.x = 1
        mate.x, mate.y = 2, 2
        template = world.config["brains"][
            world.config["species"][fish.species]["brain"]
        ]
        template["social_observation"] = {"history_steps": 4, "max_neighbors": 8}
        world._social = SocialState(world.config)
        actions = {a.id: "rest" for a in world.animals.values()}
        world._social.begin(world, actions)
        self.assertEqual(world._social.before[2][fish.id], [])
        world._social.before = None
        # A selected peer can die during the step without disappearing from its witnessed outcome.
        mate.x, mate.y, mate.health = 1, 2, 0.1
        state = copy.deepcopy(world.checkpoint())
        result = world.step(actions)
        self.assertIn(mate.id, result.dead_ids)
        counts = world._social.sightings[fish.id][-1][1]
        self.assertEqual(counts[20:24], [1, 1, 0, 0])
        if _engine is not None:
            actual = _engine.world_step(state, actions, False)
            self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))


class AquaticLandSightTests(unittest.TestCase):
    def land_fixture(self):
        world, fish, mate, threat = stranded_fixture()
        world.config["species"][fish.species]["habitat"]["vision"]["land_radius"] = 2
        return world, fish, mate, threat

    def assert_native(self, world, fish):
        values = world.observe_all()[fish.id]
        with patch("wtf.simulation.perception.kernels.available", return_value=False):
            fallback_world = World.restore(world.checkpoint())
            self.assertEqual(values, fallback_world.observe_all()[fish.id])
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"][str(fish.id)]
            self.assertEqual(tuple(values), tuple(actual))
        return values

    def test_land_targets_are_close_from_water_but_water_targets_keep_normal_range(
        self,
    ):
        world, fish, mate, threat = self.land_fixture()
        threat.x = 6
        mate.x, mate.y = 3, 6
        self.assertTrue(personally_visible(world, fish, mate))
        self.assertFalse(personally_visible(world, fish, threat))
        self.assertFalse(_can_see(world, _sight(world, fish), threat.position))
        self.assert_native(world, fish)
        threat.x = 1
        self.assertTrue(personally_visible(world, fish, threat))
        self.assertTrue(_can_see(world, _sight(world, fish), threat.position))
        self.assert_native(world, fish)
        threat.y = 4
        self.assertFalse(
            personally_visible(world, fish, threat)
        )  # sqrt(5) exceeds land radius.

    def test_water_observer_has_no_global_animal_cap_and_geometry_keeps_old_scale(self):
        world, fish, _, threat = self.land_fixture()
        bird = copy.deepcopy(threat)
        bird.id, bird.species, bird.x, bird.y = 3000, "bird", 2, 4
        world.animals[bird.id] = bird
        self.assertIsNone(observed_animals(world, fish))
        values = neural_values(world, fish)
        self.assertEqual(values["Mate present"], 1)
        self.assertEqual(sum(values[f"Threat {i} present"] for i in range(1, 4)), 2)
        self.assertEqual(
            values["Threat 1 forward"], -1 / world.body(fish)["vision_radius"]
        )
        self.assert_native(world, fish)

    def test_ground_observer_intersects_both_caps_and_water_bonus_cannot_bypass_them(
        self,
    ):
        world, fish, mate, threat = self.land_fixture()
        fish.x, mate.x = 1, 3
        self.assertTrue(personally_visible(world, fish, mate))
        self.assertTrue(personally_visible(world, fish, threat))
        vision = world.config["species"][fish.species]["habitat"]["vision"]
        vision["land_radius"] = 1
        threat.x, threat.y = 1, 1
        self.assertFalse(personally_visible(world, fish, threat))
        self.assertTrue(personally_visible(world, fish, mate))
        world.body(fish)["water_vision_bonus"] = 20
        mate.x = 4
        self.assertFalse(personally_visible(world, fish, mate))
        self.assert_native(world, fish)

    def test_captured_missing_land_radius_and_legacy_flags_remain_exact(self):
        world, fish, _, threat = stranded_fixture()
        threat.x = 6
        self.assertNotIn(
            "land_radius", world.config["species"][fish.species]["habitat"]["vision"]
        )
        self.assertTrue(personally_visible(world, fish, threat))
        before = world.observe_all()[fish.id]
        restored = World.restore(copy.deepcopy(world.checkpoint()))
        self.assertNotIn(
            "land_radius", restored.config["species"][fish.species]["habitat"]["vision"]
        )
        self.assertEqual(before, restored.observe_all()[fish.id])
        self.assert_native(restored, restored.animals[fish.id])
        for flag in (False, True):
            habitat = world.config["species"][fish.species]["habitat"]
            habitat.pop("vision", None)
            habitat["water_only_vision"] = flag
            vision_defaults(world.config)
            self.assertNotIn("vision", world.config["species"][fish.species]["habitat"])
            self.assertEqual(personally_visible(world, fish, threat), not flag)

    def test_fresh_explicit_vision_fills_land_radius_without_mutating_capture_or_overrides(
        self,
    ):
        world, fish, _, _ = stranded_fixture()
        config = copy.deepcopy(world.config)
        old = config["species"][fish.species]["habitat"]["vision"]
        vision_defaults(config)
        current = config["species"][fish.species]["habitat"]["vision"]
        self.assertEqual(current["land_radius"], 2)
        self.assertNotIn("land_radius", old)
        self.assertNotIn(
            "land_radius", world.config["species"][fish.species]["habitat"]["vision"]
        )
        current["land_radius"] = 3
        vision_defaults(config)
        self.assertEqual(
            config["species"][fish.species]["habitat"]["vision"]["land_radius"], 3
        )

    def test_gep_land_roles_and_species_counts_obey_target_cell_radius(self):
        world, fish, _, threat = self.land_fixture()
        config = load("gep")
        template = copy.deepcopy(config["brains"][config["species"]["fish"]["brain"]])
        template.pop("scent_observation", None)
        world.config["brains"][
            world.config["species"][fish.species]["brain"]
        ] = template
        threat.x = 6
        values = dict(zip(scene_names(template), self.assert_native(world, fish)))
        self.assertEqual(values["Threat role pressure"], 0)
        self.assertEqual(values["Species forager band 1 density"], 0)
        self.assertGreater(values["Mate role pressure"], 0)
        threat.x = 1
        values = dict(zip(scene_names(template), self.assert_native(world, fish)))
        self.assertGreater(values["Threat role pressure"], 0)
        self.assertGreater(values["Species forager band 1 density"], 0)


class AquaticSelectionOptimizationTests(unittest.TestCase):
    def assert_selection_and_native(self, world, fish):
        spec = world.config["species"][fish.species]
        rules = spec["habitat"]["vision"]
        if world.geography.depth(fish.position):
            expected = None
        else:
            candidates = sorted(
                ((other.x - fish.x) ** 2 + (other.y - fish.y) ** 2, other.id)
                for other in world.animals.values()
                if other.id != fish.id and personally_visible(world, fish, other)
            )
            expected = frozenset(
                identity for _, identity in candidates[: rules["stranded_animal_limit"]]
            )
        self.assertEqual(observed_animals(world, fish), expected)
        values = world.observe_all()
        if _engine is not None:
            actual = _engine.observe(world.checkpoint())["observations"]
            for identity, observation in values.items():
                self.assertEqual(
                    tuple(observation), tuple(actual[str(identity)]), identity
                )

    def test_bounded_selection_matches_full_sort_after_moves_deaths_and_births(self):
        world, fish, _, _ = stranded_fixture(k=3)
        fish.x = 1
        rules = world.config["species"][fish.species]["habitat"]["vision"]
        rules.update(land_radius=3, stranded_radius=5)
        species = ("fish", "forager", "bird", "grazer")
        targets = []
        for index, position in enumerate(
            (
                (0, 0),
                (1, 0),
                (2, 0),
                (3, 0),
                (4, 0),
                (5, 0),
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (0, 2),
                (1, 2),
                (2, 2),
                (3, 2),
                (4, 2),
                (5, 2),
            )
        ):
            target = copy.deepcopy(fish)
            target.id = 40 + index * 11
            target.x, target.y = position
            target.species = species[index % len(species)]
            target.sex = "male" if index % 2 else "female"
            targets.append(target)
        # Reversed insertion order makes distance ties depend on the ID contract.
        world.animals = {a.id: a for a in (fish, *reversed(targets))}
        targets[0].health = (
            0  # Inactive imported slots retain canonical current-world semantics.
        )
        for limit in (1, 2, 4, 64):
            rules["stranded_animal_limit"] = limit
            with self.subTest(limit=limit):
                self.assert_selection_and_native(world, fish)
        rules["stranded_animal_limit"] = 1
        # Stationary observer must immediately see a moved neighbor, removal, and child replacement.
        targets[-1].x, targets[-1].y = 1, 4
        self.assert_selection_and_native(world, fish)
        world.animals.pop(targets[-1].id)
        child = copy.deepcopy(fish)
        child.id, child.x, child.y, child.age = 9999, 1, 4, 0
        world.animals[child.id] = child
        self.assert_selection_and_native(world, fish)
        # Phase-scoped constants must be refreshed when the same body enters/leaves water.
        fish.x = 3
        self.assert_selection_and_native(world, fish)
        fish.x = 1
        self.assert_selection_and_native(world, fish)
        # No eligible targets is still an empty set, never unrestricted sight.
        world.animals = {fish.id: fish}
        self.assert_selection_and_native(world, fish)


class AquaticSelectionFlowTests(unittest.TestCase):
    def test_observe_reuses_one_current_selection_for_mate_and_gep_inputs(self):
        for gep in (False, True):
            for empty in (False, True):
                with self.subTest(gep=gep, empty=empty):
                    world, fish, _, _ = stranded_fixture()
                    fish.x = 1
                    if empty:
                        world.animals = {fish.id: fish}
                    if gep:
                        config = load("gep")
                        template = copy.deepcopy(
                            config["brains"][config["species"]["fish"]["brain"]]
                        )
                        template.pop("scent_observation", None)
                        world.config["brains"][
                            world.config["species"][fish.species]["brain"]
                        ] = template
                    with (
                        patch(
                            "wtf.simulation.world.observed_animals",
                            wraps=observed_animals,
                        ) as primary,
                        patch(
                            "wtf.simulation.mate_seeking.observed_animals",
                            wraps=observed_animals,
                        ) as mating,
                        patch(
                            "wtf.simulation.gep_scene.observed_animals",
                            wraps=observed_animals,
                        ) as scene,
                    ):
                        values = world.observe(fish)
                    self.assertEqual(primary.call_count, 1)
                    self.assertEqual(mating.call_count, 0)
                    self.assertEqual(scene.call_count, 0)
                    if _engine is not None:
                        actual = _engine.observe(world.checkpoint())["observations"][
                            str(fish.id)
                        ]
                        self.assertEqual(tuple(values), tuple(actual))

    def test_old_signature_mating_override_still_works_with_phase_selection(self):
        world, fish, _, _ = stranded_fixture()
        fish.x = 1
        expected = world.observe(fish)
        original = World._mating_features

        def old_signature(instance, animal, include_intent=False):
            return original(instance, animal, include_intent)

        with patch.object(World, "_mating_features", old_signature):
            self.assertEqual(tuple(expected), tuple(world.observe(fish)))
