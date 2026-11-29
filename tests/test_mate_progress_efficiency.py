"""Mating-only scratch preserves complete physical and saved-state contracts."""

# Scenarios deliberately inspect private context construction and recovery state.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
import copy
import random
import unittest
from unittest.mock import patch

from tests.native_core_support import encoded
from tests.test_mate_seeking import ready_world
from tests.test_simulation import animal
from wtf.config import load
from wtf.simulation import mate_seeking
from wtf.simulation.world import Resource, World


def full_progress_context(world):
    """Previous progress preparation included unrelated full sensory context."""
    world._observation_context()
    if world._mate_context is None:
        world._prepare_mating_context()
    return world._mate_context


class MateProgressEfficiencyTests(unittest.TestCase):
    def test_ready_progress_does_not_build_extra_observation_contexts(self):
        w = ready_world()
        with patch.object(
            w, "_observation_context", wraps=w._observation_context
        ) as build:
            result = w.step({0: "move_forward", 1: "rest"})
        self.assertEqual(build.call_count, 1)  # Only normal post-step observations.
        self.assertTrue(any(e.kind == "mate_progress" for e in result.events))

    def test_mating_only_matches_full_context_across_terrain_and_collective_features(
        self,
    ):
        for name in (
            "baseline",
            "rolling_hills",
            "river_crossing",
            "land_bridge_collective",
        ):
            with self.subTest(preset=name):
                c = copy.deepcopy(load(name))
                # An arbitrary third species must not leak into another mating group.
                extra = copy.deepcopy(next(iter(c["species"].values())))
                extra["initial_population"] = 2
                c["species"]["vole"] = extra
                w = World(c, 100)
                for a in w.animals.values():
                    a.age = 350
                reference = World.restore(w.checkpoint())
                rng = random.Random(24)
                for tick in range(24):
                    if tick == 8:
                        # Public world edits must invalidate static sight, even if
                        # an observer is stationary and no full context ran first.
                        p = (0, 0)
                        w.obstacles.add(p)
                        reference.obstacles.add(p)
                    actions = {
                        a.id: rng.choice(c["species"][a.species]["allowed_actions"])
                        for a in w.animals.values()
                    }
                    with patch.object(
                        mate_seeking, "progress_context", full_progress_context
                    ):
                        expected = reference.step(actions)
                    actual = w.step(actions)
                    self.assertEqual(actual, expected)
                    self.assertEqual(
                        encoded(w.checkpoint()), encoded(reference.checkpoint())
                    )

    def test_mating_geometry_refresh_does_not_consume_nearest_cache_invalidation(self):
        w = ready_world()
        w.resources = {(5, 2): Resource(5, 2, 10)}
        original = w.observe_all()
        self.assertEqual(original[0][11], 1)
        w.obstacles.add((3, 2))
        mate_seeking.begin_progress(w, {0: "move_forward", 1: "rest"})
        expected = World.restore(w.checkpoint()).observe_all()
        actual = w.observe_all()
        self.assertEqual(actual, expected)
        self.assertEqual(actual[0][11], 0)

    def test_finished_target_check_skips_unrelated_visibility_rays(self):
        w = ready_world()
        w._prepare_sight_context()
        w._prepare_mating_context()

        for i in range(2, 7):
            other = animal(i, "prey", i, 3, energy=60)
            other.sex, other.age = "male", 10
            w.animals[i] = other
        w._prepare_mating_context()
        with patch.object(
            w, "_perception_visible", wraps=w._perception_visible
        ) as rays:
            result = list(mate_seeking.visible_mates(w, w.animals[0], 1))
        self.assertEqual([a.id for _, a in result], [1])
        self.assertEqual(rays.call_count, 1)
