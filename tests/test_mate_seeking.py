"""Ready-mate targeting, bounded approach feedback and old-brain compatibility."""

# Scenarios inspect exact saved world boundaries and private sensory contracts.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
# Optional compiled boundary members are validated by the native parity tests.
# pylint: disable=c-extension-no-member
import copy
import json
from pathlib import Path
import unittest

from tests.native_core_support import _engine, encoded
from tests.test_reproduction import breeding_world
from tests.test_simulation import animal, config
from wtf.config import fresh_config, validate
from wtf.experiment.lineage import lineage_policy
from wtf.learning.brains import model_signature
from wtf.simulation.world import World
from wtf.storage.replay_codec import encode_chunk, decode_chunk


def ready_world():
    w = breeding_world()
    w.config["species"]["prey"]["allowed_actions"].append("move_backward")
    w.config["species"]["prey"]["body"].update(vision_radius=10, movement_cost=0)
    w.config["species"]["prey"]["reproduction"].update(
        mate_observation="eligible",
        mate_progress_reward=0.5,
        min_age_steps=5,
        age_deviation_pct=0,
        cooldown_deviation_pct=0,
        mate_radius=2,
    )
    w.animals[0].age = w.animals[1].age = 10
    w.animals[0].heading = 1
    w.animals[1].x = 6
    return w


def step(w, action="move_forward"):
    return w.step({i: action if i == 0 else "rest" for i in w.animals})


class MateSeekingTests(unittest.TestCase):
    def test_eligible_target_skips_nearer_immature_but_keeps_existing_slots(self):
        w = ready_world()
        w.animals[2] = animal(2, "prey", 3, 2, energy=60)
        w.animals[2].sex = "male"
        w._observation_context()
        w._prepare_mating_context()
        values = w._mating_features(w.animals[0], True)
        self.assertEqual(len(values), 13)
        self.assertEqual(values[4], 0.4)
        self.assertEqual(values[8], 1)
        self.assertEqual(values[9], 0)  # Ready target still outside physical radius.
        w.config["species"]["prey"]["reproduction"]["mate_observation"] = "nearest"
        legacy = w._mating_features(w.animals[0], True)
        self.assertEqual(legacy[4], 0.1)
        self.assertEqual(legacy[8], 0)

    def test_approach_reward_and_exact_recovery_do_not_enter_frames(self):
        w = ready_world()
        result = step(w)
        progress = [e for e in result.events if e.kind == "mate_progress"]
        self.assertEqual(len(progress), 1)
        self.assertAlmostEqual(progress[0].amount, 0.05)
        saved = w.checkpoint()
        self.assertIn("mate_progress", saved)
        self.assertNotIn("mate_progress", w.snapshot())
        restored = World.restore(saved)
        for action in ("move_backward", "move_forward", "move_forward"):
            self.assertEqual(step(w, action), step(restored, action))
            self.assertEqual(encoded(w.checkpoint()), encoded(restored.checkpoint()))
        self.assertEqual(saved["mate_progress"]["0"][2], 0.1)

    def test_repeated_approach_cannot_farm_same_distance(self):
        w = ready_world()
        step(w)
        for action in ("move_backward", "move_forward") * 6:
            result = step(w, action)
            self.assertFalse(any(e.kind == "mate_progress" for e in result.events))
        self.assertAlmostEqual(w._mate_progress["0"][2], 0.1)

    def test_lifetime_budget_survives_target_switch_and_dead_records_are_removed(self):
        w = ready_world()
        w._mate_progress["0"] = [99, 8.0, 0.99]
        result = step(w)
        self.assertAlmostEqual(
            sum(e.amount for e in result.events if e.kind == "mate_progress"), 0.005
        )
        self.assertEqual(w._mate_progress["0"][2], 1)
        step(w)
        w.animals[0].health = 0
        step(w, "rest")
        self.assertNotIn("0", w._mate_progress)

    def test_readiness_visibility_and_real_movement_gate_rewards(self):
        for condition in (
            "immature",
            "hungry",
            "unhealthy",
            "cooldown",
            "hidden",
            "blocked",
            "capped",
            "no_consent",
        ):
            with self.subTest(condition=condition):
                w = ready_world()
                if condition == "immature":
                    w.animals[0].age = 0
                if condition == "hungry":
                    w.animals[0].energy = 1
                if condition == "unhealthy":
                    w.animals[1].health = 20
                if condition == "cooldown":
                    w.animals[1].last_reproduced_age = 10
                if condition == "hidden":
                    w.config["species"]["prey"]["body"]["field_of_view_degrees"] = 150
                    w.animals[0].heading = 3
                if condition == "blocked":
                    w.obstacles.add((3, 2))
                if condition == "capped":
                    w.config["species"]["prey"]["reproduction"]["max_population"] = 2
                result = step(w)
                self.assertEqual(
                    any(e.kind == "mate_progress" for e in result.events),
                    condition == "no_consent",
                )
                self.assertFalse(any(e.kind == "born" for e in result.events))

    def test_legacy_omission_equals_explicit_opt_out_with_unchanged_brain_signature(
        self,
    ):
        w = ready_world()
        rules = w.config["species"]["prey"]["reproduction"]
        rules.pop("mate_observation")
        rules.pop("mate_progress_reward")
        explicit = World.restore(w.checkpoint())
        explicit.config["species"]["prey"]["reproduction"].update(
            mate_observation="nearest", mate_progress_reward=0
        )
        self.assertEqual(step(w), step(explicit))
        self.assertNotIn("mate_progress", w.checkpoint())
        old = config()
        new = copy.deepcopy(old)
        for spec in new["species"].values():
            spec["reproduction"].pop("mate_observation")
            spec["reproduction"].pop("mate_progress_reward")
            spec.pop("champion_selection")
        resolved = fresh_config(new)
        for name, spec in resolved["species"].items():
            self.assertEqual(lineage_policy(resolved, name)["version"], 2)
            template = old["brains"][spec["brain"]]
            self.assertEqual(
                model_signature(template, spec["allowed_actions"]),
                model_signature(
                    resolved["brains"][spec["brain"]], spec["allowed_actions"]
                ),
            )
        self.assertEqual(
            resolved["species"]["predator"]["reproduction"]["mate_radius"], 2
        )  # Explicit legacy override remains.

    def test_shipped_species_use_offspring_success_and_predator_radius_three(self):
        for name in json.loads(
            Path("packaging_assets.json").read_text(encoding="utf-8")
        ):
            if not name.startswith("environments/"):
                continue
            c = json.loads(Path(name).read_text(encoding="utf-8"))
            for spec in c["species"].values():
                self.assertEqual(
                    spec["champion_selection"]["criterion"], "lineage", name
                )
                self.assertEqual(
                    spec["champion_selection"]["lineage_qualification"],
                    "self_sufficient",
                    name,
                )
                self.assertEqual(
                    spec["reproduction"]["mate_observation"], "eligible", name
                )
                if spec["diet"] == "prey":
                    self.assertEqual(spec["reproduction"]["mate_radius"], 3, name)

    def test_validation_rejects_invalid_configuration(self):
        for key, value in (
            ("mate_progress_reward", -1),
            ("mate_progress_reward", True),
            ("mate_progress_reward", 11),
            ("mate_observation", "hidden"),
        ):
            c = config()
            c["species"]["prey"]["reproduction"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate(c)

    @unittest.skipUnless(_engine is not None, "Build optional native engine")
    def test_native_world_matches_observations_rewards_ledger_and_continuation(self):
        w = ready_world()
        for action in (
            "move_forward",
            "move_backward",
            "move_forward",
            "move_forward",
            "rest",
        ):
            before = w.checkpoint()
            actions = {i: action if i == 0 else "rest" for i in w.animals}
            result = w.step(actions)
            actual = _engine.world_step(before, actions)
            self.assertEqual(encoded(w.checkpoint()), encoded(actual["world"]))
            self.assertEqual(
                encoded({str(i): v for i, v in result.rewards.items()}),
                encoded(actual["rewards"]),
            )
            self.assertEqual(
                encoded([vars(e) for e in result.events]), encoded(actual["events"])
            )
            w = World.restore(w.checkpoint())

    @unittest.skipUnless(_engine is not None, "Build optional native engine")
    def test_eligible_observations_match_native_in_all_mating_layouts(self):
        for version in range(3, 8):
            with self.subTest(version=version):
                w = ready_world()
                w.animals[2] = animal(2, "prey", 3, 2, energy=60)
                w.animals[2].sex = "male"
                for template in w.config["brains"].values():
                    template["observation_version"] = version
                state = w.checkpoint()
                expected = w.observe_all()
                actual = _engine.observe(state)
                self.assertEqual(
                    {str(i): list(v) for i, v in expected.items()},
                    actual["observations"],
                )

    def test_replay_preserves_progress_event_without_adding_animal_fields(self):
        w = ready_world()
        first = w.snapshot()
        step(w)
        second = w.snapshot()
        self.assertEqual(decode_chunk(encode_chunk([first, second])), [first, second])
