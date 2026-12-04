"""Automatic contests require shared objectives, private preferences and safe exits."""

# Deliberate numerical and native-boundary fixtures.
# pylint: disable=missing-function-docstring,protected-access,c-extension-no-member
import copy
import math
import unittest
from tests.test_competition import arena
from tests.test_gep_integration import settings as gep_config
from tests.test_cpp_controller_lifecycle import configuration as small_config
from tests.test_observation_v8 import configuration
from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from wtf.learning.contextual_ppo import action_mask
from wtf.simulation.geography import Geography
from wtf.config import validate
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.simulation.world import Resource
from wtf.simulation.preference_contests import convert_scores, decision_preferences


def setting(kind="ppo"):
    config = configuration(kind)
    for spec in config["species"].values():
        spec["competition"].update(
            mode="preference",
            aggression=False,
            preference_threshold=0.5,
            score_temperature=1.0,
        )
        spec["allowed_actions"] = [
            a for a in spec["allowed_actions"] if a != "challenge"
        ]
        config["brains"][spec["brain"]]["observation_actions"] = spec["allowed_actions"]
    return validate(config)


def preference_arena():
    world = arena()
    for spec in world.config["species"].values():
        spec["competition"].update(
            mode="preference",
            aggression=False,
            preference_threshold=0.5,
            score_temperature=1.0,
        )
        spec["allowed_actions"] = [
            a for a in spec["allowed_actions"] if a != "challenge"
        ]
    return world


class PreferenceContestTests(unittest.TestCase):
    """Priority is distinct from fighting and never forces an unsafe retreat."""

    def test_probability_temperature_and_value_shift_invariance(self):
        self.assertEqual(convert_scores([0.1, 0.9], True), [0.1, 0.9])
        a = convert_scores([0, 1, 2], False, 0.7)
        b = convert_scores([7, 8, 9], False, 0.7)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y)
        self.assertEqual(
            convert_scores([3.0, 4.0], False, mask=[True, False]), [1.0, 0.0]
        )
        self.assertGreater(convert_scores([0.1, 0.9], True, 0.5)[1], 0.9)
        for values in ([], [math.nan], [math.inf]):
            with self.assertRaises(ValueError):
                convert_scores(values, False)

    def test_peaceful_resident_yields_without_contest_damage(self):
        world = preference_arena()
        initial = world.animals[1].health
        result = world.step(
            {0: "move_forward", 1: "rest"}, preferences={0: 0.8, 1: 0.2}
        )
        self.assertEqual(world.animals[0].position, (3, 2))
        self.assertEqual(world.animals[1].position, (4, 2))
        self.assertEqual(world.animals[1].health, initial)
        self.assertFalse(any(e.kind.startswith("contest_") for e in result.events))
        self.assertTrue(
            any(e.kind == "displaced" and e.cause == "yield" for e in result.events)
        )

    def test_masks_admit_contested_moves_but_not_terrain_impossibilities(self):
        world = preference_arena()
        self.assertTrue(
            action_mask(world, world.animals[0], ["move_forward", "rest"])[0]
        )
        rows = ["." * world.width for _ in range(world.height)]
        row = list(rows[2])
        row[3] = "h"
        rows[2] = "".join(row)
        terrain = {
            "map_version": 1,
            "name": "Slope",
            "width": world.width,
            "height": world.height,
            "rows": rows,
            "legend": {".": {"elevation": 0}, "h": {"elevation": 2}},
        }
        world.config["terrain"] = terrain
        world.geography = Geography(terrain, world.width, world.height)
        self.assertFalse(
            action_mask(world, world.animals[0], ["move_forward", "rest"])[0]
        )
        result = world.step(
            {0: "move_forward", 1: "rest"}, preferences={0: 0.9, 1: 0.8}
        )
        self.assertFalse(any(e.kind == "contest_won" for e in result.events))

    def test_no_safe_exit_means_no_forced_displacement(self):
        world = preference_arena()
        world.obstacles.update({(4, 2), (3, 1), (3, 3)})
        world.step({0: "move_forward", 1: "rest"}, preferences={0: 0.8, 1: 0.2})
        self.assertEqual(world.animals[0].position, (2, 2))
        self.assertEqual(world.animals[1].position, (3, 2))

    def test_both_must_strictly_exceed_threshold(self):
        for second, expected in ((0.5, False), (0.51, True)):
            world = preference_arena()
            result = world.step(
                {0: "move_forward", 1: "rest"}, preferences={0: 0.9, 1: second}
            )
            self.assertEqual(
                any(e.kind == "contest_won" for e in result.events), expected
            )

    def test_free_cell_claims_and_scarce_food_have_priority(self):
        world = preference_arena()
        world.animals[1].x = 4
        result = world.step(
            {0: "move_forward", 1: "move_forward"}, preferences={0: 0.8, 1: 0.2}
        )
        self.assertEqual(world.animals[0].position, (3, 2))
        self.assertFalse(any(e.kind == "contest_won" for e in result.events))
        world = preference_arena()
        world.resources = {(3, 2): Resource(3, 2, 1.0)}
        before = world.animals[0].energy
        result = world.step({0: "eat", 1: "eat"}, preferences={0: 0.8, 1: 0.2})
        self.assertGreater(world.animals[0].energy, before)
        self.assertEqual(
            [e.actor for e in result.events if e.kind == "energy_gained"], [0]
        )

    def test_no_aggression_when_both_rest_and_no_scoring_rng(self):
        world = preference_arena()
        result = world.step({0: "rest", 1: "rest"}, preferences={0: 0.99, 1: 0.99})
        self.assertFalse(any(e.kind.startswith("contest_") for e in result.events))
        world = preference_arena()
        before = encoded(world.checkpoint())
        with self.assertRaises(ValueError):
            world.step({0: "rest", 1: "rest"})
        self.assertEqual(before, encoded(world.checkpoint()))

    def test_all_policy_score_queries_are_read_only(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                experiment = Experiment(setting(kind))
                before = encoded(experiment.checkpoint())
                scores = decision_preferences(
                    experiment.world, experiment.brains, experiment.observations
                )
                self.assertEqual(before, encoded(experiment.checkpoint()))
                for values in scores.values():
                    self.assertAlmostEqual(sum(values.values()), 1.0)
                    self.assertTrue(all(0 <= p <= 1 for p in values.values()))

    def test_validation_rejects_dead_challenge_logits_and_bad_parameters(self):
        for field, value in (
            ("preference_threshold", True),
            ("preference_threshold", 1.1),
            ("score_temperature", 0),
            ("aggression", True),
        ):
            config = setting()
            next(iter(config["species"].values()))["competition"][field] = value
            with self.assertRaises(ValueError):
                validate(config)
        config = setting()
        next(iter(config["species"].values()))["allowed_actions"].append("challenge")
        with self.assertRaises(ValueError):
            validate(config)


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 19,
    "Build preference contest engine",
)
class NativePreferenceTests(unittest.TestCase):
    """Private learners, trial worlds and physical outcomes agree exactly."""

    def test_raw_native_genesis_rejects_boolean_score_parameters(self):
        for field, value in (
            ("preference_threshold", True),
            ("preference_threshold", False),
            ("score_temperature", True),
        ):
            with self.subTest(field=field, value=value):
                config = setting()
                spec = next(iter(config["species"].values()))
                spec["competition"][field] = value
                with self.assertRaises(ValueError):
                    validate(config)
                with self.assertRaises(ValueError):
                    _engine.start_native_run(
                        {"config": config, "mode": "train", "initial_models": {}}
                    )

    def test_masked_contested_neighbor_context_matches_native(self):
        config = setting("maskable_ppo")
        reference = Experiment(config)
        peers = [a for a in reference.world.animals.values() if a.species == "forager"]
        occupied = {
            a.position
            for a in reference.world.animals.values()
            if a.species != "forager"
        }
        first = next(
            (x, y)
            for y in range(1, reference.world.height - 1)
            for x in range(1, reference.world.width - 2)
            if (x, y) not in occupied
            and (x + 1, y) not in occupied
            and not reference.world.geography.depth((x, y))
            and not reference.world.geography.depth((x + 1, y))
        )
        peers[0].x, peers[0].y, peers[0].heading = *first, 1
        peers[1].x, peers[1].y, peers[1].heading = first[0] + 1, first[1], 3
        reference.world.obstacles.clear()
        reference.observations = reference.world.observe_all()
        reference._refresh_context(mating_context=reference.world._mate_context)
        brain = reference.brains[peers[0].id]
        self.assertTrue(brain.mask[brain.actions.index("move_forward")])
        native = NativeExperiment.from_experiment(reference)
        for _ in range(4):
            self.assertEqual(
                encoded(reference.checkpoint()), encoded(native.checkpoint())
            )
            reference.step()
            native.run(1)

    # Keep this feature-specific restore scenario independent of association fixtures.
    # pylint: disable=duplicate-code
    def test_all_neural_models_continue_and_restore_exactly(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                config = setting(kind)
                reference, native = Experiment(config), NativeExperiment(config)
                for step in range(8):
                    self.assertEqual(
                        encoded(reference.checkpoint()),
                        encoded(native.checkpoint()),
                        (kind, step),
                    )
                    reference.step()
                    native.run(1)
                    if step == 3:
                        reference = Experiment.restore(reference.checkpoint())
                        native = NativeExperiment.restore(native.checkpoint())
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint()), kind
                )

    # pylint: enable=duplicate-code

    def test_physical_priority_fights_and_food_events_match_reference(self):
        for scenario in ("yield", "fight", "free", "food", "corner"):
            with self.subTest(scenario=scenario):
                world = preference_arena()
                actions = {0: "move_forward", 1: "rest"}
                scores = {0: 0.8, 1: 0.2}
                if scenario == "fight":
                    scores[1] = 0.7
                if scenario == "free":
                    world.animals[1].x = 4
                    actions[1] = "move_forward"
                if scenario == "food":
                    actions = {0: "eat", 1: "eat"}
                    world.resources = {(3, 2): Resource(3, 2, 1.0)}
                if scenario == "corner":
                    world.obstacles.update({(4, 2), (3, 1), (3, 3)})
                before = copy.deepcopy(world.checkpoint())
                result = world.step(actions, preferences=scores)
                actual = _engine.world_step(
                    before, actions, False, {str(i): v for i, v in scores.items()}
                )
                self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))
                self.assertEqual(
                    encoded([vars(e) for e in result.events]), encoded(actual["events"])
                )
                self.assertEqual(
                    encoded({str(i): v for i, v in result.rewards.items()}),
                    encoded(actual["rewards"]),
                )

    def test_gep_and_mixed_grpo_trial_state_are_private_and_exact(self):

        cases = [gep_config()]
        for kind in (
            "q_network",
            "dqn",
            "maskable_ppo",
            "mappo",
            "lstm_ppo",
            "discrete_sac",
        ):
            config = small_config(kind)
            config["brains"]["focal"] = small_config("grpo")["brains"]["learner"]
            config["species"]["prey"]["brain"] = "focal"
            cases.append(config)
        for config in cases:
            for spec in config["species"].values():
                spec["competition"].update(
                    mode="preference",
                    aggression=False,
                    preference_threshold=0.15,
                    score_temperature=0.5,
                )
                spec["allowed_actions"] = [
                    a for a in spec["allowed_actions"] if a != "challenge"
                ]
                brain = config["brains"][spec["brain"]]
                if brain.get("observation_version", 1) >= 7:
                    brain["observation_actions"] = spec["allowed_actions"]
            config["world"]["max_steps"] = 8
            config = validate(config)
            reference, native = Experiment(config), NativeExperiment(config)
            for step in range(8):
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint()), step
                )
                reference.step()
                native.run(1)
            self.assertEqual(
                encoded(reference.checkpoint()), encoded(native.checkpoint())
            )
