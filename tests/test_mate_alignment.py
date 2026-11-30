"""Consent-aware targets and voluntary alignment preserve independent mating gates."""

# Fixtures inspect exact phase boundaries and saved ledgers for Python/native parity.
# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring
# Optional native probes expose compiled members only at runtime.
# pylint: disable=c-extension-no-member
import copy
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_mate_seeking import ready_world, step
from tests.test_simulation import animal, config
from wtf.config import validate
from wtf.simulation.mate_seeking import begin_progress, finish_progress
from wtf.simulation.world import World, Event


def scene():
    w = ready_world()
    rules = w.config["species"]["prey"]["reproduction"]
    rules.update(
        mate_observation="consenting",
        mate_progress_mode="aligned",
        require_mutual_visibility=True,
        intent_steps=5,
    )
    w.config["species"]["prey"]["body"]["field_of_view_degrees"] = 150
    w.animals[0].heading = 0
    w.animals[1].heading = 3
    w.animals[1].y = 0
    return w


def cues(w):
    w._observation_context()
    w._prepare_mating_context()
    return w._mating_features(w.animals[0], True)


class MateAlignmentTests(unittest.TestCase):
    def test_turn_toward_mate_is_rewarded_without_consent_or_birth(self):
        w = scene()
        result = step(w, "turn_right")
        progress = [e for e in result.events if e.kind == "mate_progress"]
        self.assertEqual(len(progress), 1)
        self.assertGreater(progress[0].amount, 0)
        self.assertEqual(progress[0].cause, "ready_alignment")
        self.assertFalse(any(e.kind == "born" for e in result.events))
        self.assertLess(w.animals[0].mating_intent_until_tick, w.tick)

    def test_distance_mode_turning_and_oscillation_receive_no_credit(self):
        w = scene()
        w.config["species"]["prey"]["reproduction"]["mate_progress_mode"] = "distance"
        self.assertFalse(
            any(e.kind == "mate_progress" for e in step(w, "turn_right").events)
        )
        w = scene()
        step(w, "turn_right")
        spent = copy.deepcopy(w._mate_progress)
        for action in ("turn_left", "turn_right") * 8:
            self.assertFalse(
                any(e.kind == "mate_progress" for e in step(w, action).events)
            )
        self.assertEqual(spent, w._mate_progress)

    def test_willing_target_priority_matches_observation_and_approach(self):
        w = scene()
        w.animals[0].heading = 1
        near = animal(2, "prey", 3, 2, energy=60)
        near.sex, near.age, near.heading = "male", 10, 3
        w.animals[2] = near
        self.assertEqual(
            begin_progress(w, {0: "move_forward", 1: "rest", 2: "rest"})[0][0], 2
        )
        w.animals[1].mating_intent_until_tick = 4
        values = cues(w)
        self.assertEqual(values[11], 1)
        self.assertEqual(
            begin_progress(w, {0: "move_forward", 1: "rest", 2: "rest"})[0][0], 1
        )
        w.animals[1].energy = 0
        self.assertEqual(cues(w)[11], 0)
        self.assertEqual(
            begin_progress(w, {0: "move_forward", 1: "rest", 2: "rest"})[0][0], 2
        )

    def test_pending_partner_action_never_becomes_visible_consent(self):
        w = scene()
        w.animals[0].heading = 1
        before = encoded(w.checkpoint())
        self.assertEqual(cues(w)[11], 0)
        begin_progress(w, {0: "move_forward", 1: "reproduce"})
        self.assertEqual(cues(w)[11], 0)
        self.assertEqual(encoded(w.checkpoint()), before)

    def test_partner_movement_and_displacement_do_not_earn_turn_credit(self):
        for displaced in (False, True):
            w = scene()
            before = begin_progress(w, {0: "turn_right", 1: "rest"})
            w.animals[0].last_action = "turn_right"
            if displaced:
                w.animals[0].x += 1
                w.animals[0].heading = 1
            else:
                w.animals[1].x -= 1
            events = []
            finish_progress(w, before, {0: 0, 1: 0}, events, Event)
            self.assertEqual(events, [])

    def test_successful_walk_followed_by_contest_displacement_gets_no_aligned_credit(
        self,
    ):
        w = scene()
        w.animals[0].heading = 1
        w.animals[0].health = 25
        spec = w.config["species"]["prey"]
        spec["allowed_actions"].append("challenge")
        spec["competition"] = {
            "enabled": True,
            "damage": 0,
            "energy_cost": 0,
            "food": False,
            "blocked_path": True,
            "aggression": False,
        }
        # Animal 0 walks east, then a stronger challenger pushes it north,
        # supplying extra involuntary progress toward the mate at (6, 0).
        w.animals[2] = animal(2, "prey", 3, 3, heading=0, energy=80, health=30)
        w.animals[2].sex = "female"
        w.next_animal_id = 3
        state = w.checkpoint()
        actions = {0: "move_forward", 1: "rest", 2: "challenge"}
        result = w.step(actions)
        self.assertTrue(any(e.kind == "moved" and e.actor == 0 for e in result.events))
        self.assertTrue(
            any(e.kind == "displaced" and e.actor == 0 for e in result.events)
        )
        self.assertFalse(
            any(e.kind == "mate_progress" and e.actor == 0 for e in result.events)
        )
        self.assertNotIn("0", w._mate_progress)
        if _engine is not None:
            native = _engine.world_step(state, actions)
            self.assertEqual(encoded(w.checkpoint()), encoded(native["world"]))
            self.assertEqual(
                encoded([vars(e) for e in result.events]), encoded(native["events"])
            )

    def test_lifetime_budget_and_checkpoint_continuation(self):
        w = scene()
        w._mate_progress["0"] = [99, 8.0, 0.999]
        result = step(w, "turn_right")
        self.assertAlmostEqual(
            sum(e.amount for e in result.events if e.kind == "mate_progress"), 0.0005
        )
        self.assertEqual(w._mate_progress["0"][2], 1)
        restored = World.restore(copy.deepcopy(w.checkpoint()))
        for action in ("turn_left", "turn_right", "move_forward"):
            self.assertEqual(step(w, action), step(restored, action))
            self.assertEqual(encoded(w.checkpoint()), encoded(restored.checkpoint()))
        self.assertNotIn("mate_progress", w.snapshot())

    def test_arbitrary_species_and_both_diets_get_private_feedback(self):
        for diet in ("resource", "prey"):
            w = scene()
            spec = w.config["species"].pop("prey")
            spec["diet"] = diet
            w.config["species"]["custom_species"] = spec
            for a in w.animals.values():
                a.species = "custom_species"
            before = w.checkpoint()
            result = step(w, "turn_right")
            self.assertGreater(
                sum(e.amount for e in result.events if e.kind == "mate_progress"), 0
            )
            self.assertNotIn("1", w._mate_progress)
            if _engine is not None:
                actual = _engine.world_step(before, {0: "turn_right", 1: "rest"})
                self.assertEqual(encoded(w.checkpoint()), encoded(actual["world"]))

    def test_mode_validation_and_legacy_default_equivalence(self):
        for key, value in (
            ("mate_progress_mode", "cycle"),
            ("mate_observation", "omniscient"),
        ):
            c = config()
            c["species"]["prey"]["reproduction"][key] = value
            with self.assertRaises(ValueError):
                validate(c)
        w = ready_world()
        restored = World.restore(copy.deepcopy(w.checkpoint()))
        restored.config["species"]["prey"]["reproduction"][
            "mate_progress_mode"
        ] = "distance"
        for action in ("turn_right", "turn_left", "move_forward"):
            self.assertEqual(step(w, action), step(restored, action))
            left, right = copy.deepcopy(w.checkpoint()), copy.deepcopy(
                restored.checkpoint()
            )
            right["config"]["species"]["prey"]["reproduction"].pop("mate_progress_mode")
            self.assertEqual(encoded(left), encoded(right))

    @unittest.skipUnless(_engine is not None, "Build optional native engine")
    def test_native_observations_target_priority_and_steps_match(self):
        for version in range(3, 8):
            w = scene()
            near = animal(2, "prey", 3, 2, energy=60)
            near.sex, near.age, near.heading = "male", 10, 3
            w.animals[2] = near
            w.next_animal_id = 3
            w.animals[1].mating_intent_until_tick = 4
            for template in w.config["brains"].values():
                template["observation_version"] = version
            for action in (
                "turn_right",
                "turn_left",
                "turn_right",
                "move_forward",
                "move_backward",
            ):
                with self.subTest(version=version, action=action):
                    state = w.checkpoint()
                    self.assertEqual(
                        {str(i): list(v) for i, v in w.observe_all().items()},
                        _engine.observe(state)["observations"],
                    )
                    actions = {i: action if i == 0 else "rest" for i in w.animals}
                    result = w.step(actions)
                    actual = _engine.world_step(state, actions)
                    self.assertEqual(encoded(w.checkpoint()), encoded(actual["world"]))
                    self.assertEqual(
                        encoded([vars(e) for e in result.events]),
                        encoded(actual["events"]),
                    )
                    self.assertEqual(
                        encoded({str(i): r for i, r in result.rewards.items()}),
                        encoded(actual["rewards"]),
                    )
