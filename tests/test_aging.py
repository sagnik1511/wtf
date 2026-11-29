"""Optional senescence preserves legacy worlds, private RNGs and exact recovery."""

# The optional native leaf probe is resolved only when the extension is built.
# pylint: disable=c-extension-no-member

# Regression names describe each case; fixtures inspect private RNG/cache ownership.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.test_simulation import animal, config
from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_cpp_controller_lifecycle import configuration
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.config import load, validate
from wtf.cli import run_experiment
from wtf.storage.recording import Recorder
from wtf.storage.replay_io import load_chunk, chunk_path
from wtf.inspection.telemetry import summarize
from wtf.simulation.aging import health_loss, onset_age
from wtf.simulation.world import World
from wtf.storage.replay_codec import encode_chunk, decode_chunk


def aging_config(**overrides):
    """Keep unrelated physical causes out of the senescence checks."""
    result = config()
    result["obstacles"].update(generation="explicit", explicit_cells=[])
    for spec in result["species"].values():
        spec["body"].update(living_cost=0, movement_cost=0)
        if spec["diet"] == "resource":
            spec["body"]["max_health"] = 40
        spec["aging"] = {
            "enabled": True,
            "onset_age_steps": 3,
            "onset_deviation_pct": 0,
            "health_decay_increment": 1,
        }
        spec["aging"].update(overrides)
    return result


def aging_world():
    """One well-fed animal starts at full adult health, without juvenile growth."""
    world = World(aging_config(), 100)
    world.animals = {0: animal(0, "prey", 2, 2, health=40, energy=60)}
    world.resources = {}
    world.next_animal_id = 1
    return world


class AgingTests(unittest.TestCase):
    def test_preset_and_invalid_configuration(self):
        validate(load("life_cycle"))
        for key, value in [
            ("enabled", 1),
            ("onset_age_steps", 0),
            ("onset_age_steps", 2.5),
            ("onset_deviation_pct", 101),
            ("health_decay_increment", 0),
            ("health_decay_increment", float("nan")),
        ]:
            case = aging_config()
            case["species"]["prey"]["aging"][key] = value
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, key),
            ):
                validate(case)
        case = aging_config()
        case["species"]["prey"]["aging"]["max_age_steps"] = 100
        with self.assertRaisesRegex(ValueError, "max_age_steps"):
            validate(case)

    def test_health_loss_increases_without_a_terminal_age(self):
        self.assertEqual(health_loss(40, 2, 3, 1), 0)
        self.assertEqual(
            [health_loss(40, age, 3, 1) for age in range(3, 7)], [1, 2, 3, 4]
        )
        self.assertEqual(health_loss(0.5, 100000, 3, 0.001), 0.5)
        self.assertEqual(health_loss(40, 1000, 3, 1e-9), 0.000000998)

    def test_onset_draws_are_bounded_individual_and_reproducible(self):
        rules = {"onset_age_steps": 100, "onset_deviation_pct": 20}
        starts = [onset_age(100, i, rules) for i in range(100)]
        self.assertTrue(all(80 <= age <= 120 for age in starts))
        self.assertGreater(len(set(starts)), 20)
        self.assertEqual(starts, [onset_age(100, i, rules) for i in range(100)])
        self.assertNotEqual(starts, [onset_age(101, i, rules) for i in range(100)])
        self.assertTrue(
            all(
                onset_age(1, i, {"onset_age_steps": 1, "onset_deviation_pct": 100}) >= 1
                for i in range(100)
            )
        )

    def test_healthy_animal_eventually_dies_without_starvation_or_age_cutoff(self):
        world = aging_world()
        before_rng = world.rng.getstate()
        losses = []
        for _ in range(20):
            if not world.animals:
                break
            step = world.step({0: "rest"})
            losses.extend(e.amount for e in step.events if e.kind == "damage_taken")
        self.assertEqual(world.tick, 11)
        self.assertEqual(losses, [1, 2, 3, 4, 5, 6, 7, 8, 4])
        self.assertEqual(world.deaths, {"aging": 1})
        self.assertEqual(world.rng.getstate(), before_rng)
        self.assertEqual(world.lifespans[0]["cause"], "aging")
        self.assertEqual(
            next(e.position for e in step.events if e.kind == "died"), [2, 2]
        )
        self.assertEqual(world._aging.onsets, {})
        self.assertLess(step.rewards[0], 0)

    def test_disabled_feature_is_exactly_the_legacy_physics(self):
        legacy_config = config()
        explicit = copy.deepcopy(legacy_config)
        for spec in explicit["species"].values():
            spec["aging"] = {
                "enabled": False,
                "onset_age_steps": 1,
                "onset_deviation_pct": 100,
                "health_decay_increment": 100,
            }
        legacy, disabled = World(legacy_config, 42), World(explicit, 42)
        for _ in range(15):
            actions = {i: "rest" for i in legacy.animals}
            self.assertEqual(legacy.step(actions), disabled.step(actions))
            self.assertEqual(encoded(legacy.snapshot()), encoded(disabled.snapshot()))
            self.assertEqual(legacy.rng.getstate(), disabled.rng.getstate())
        self.assertIsNone(disabled._aging)

    def test_unsigned_seed_change_before_first_step_matches_checkpoint_restore(self):
        world = aging_world()
        world.seed = 2**63 + 12345
        world.animals[0].age = 5
        restored = World.restore(copy.deepcopy(world.checkpoint()))
        self.assertEqual(world.step({0: "rest"}), restored.step({0: "rest"}))
        self.assertEqual(encoded(world.checkpoint()), encoded(restored.checkpoint()))

    def test_reference_and_native_metabolism_paths_match(self):
        accelerated = aging_world()
        reference = World.restore(accelerated.checkpoint())
        for _ in range(11):
            actions = {i: "rest" for i in accelerated.animals}
            actual = accelerated.step(actions)
            with patch("wtf.simulation.world.kernels.available", return_value=False):
                expected = reference.step(actions)
            self.assertEqual(actual, expected)
            self.assertEqual(
                encoded(accelerated.checkpoint()), encoded(reference.checkpoint())
            )

    def test_restore_retains_individual_schedule_without_storing_extra_body_fields(
        self,
    ):
        world = aging_world()
        world.step({0: "rest"})
        world.step({0: "rest"})
        world.step({0: "rest"})
        saved = world.checkpoint()
        self.assertFalse(any("aging" in key for key in saved["snapshot"]["animals"][0]))
        restored = World.restore(saved)
        for _ in range(8):
            actions = {i: "rest" for i in world.animals}
            self.assertEqual(world.step(actions), restored.step(actions))
            self.assertEqual(
                encoded(world.checkpoint()), encoded(restored.checkpoint())
            )

    def test_existing_damage_keeps_its_death_cause(self):
        world = aging_world()
        world.animals[0].energy = 0
        world.animals[0].health = 1
        world.animals[0].age = 100
        result = world.step({0: "rest"})
        self.assertEqual(world.deaths, {"starvation": 1})
        self.assertFalse(any(e.cause == "aging" for e in result.events))

    def test_birth_retains_full_health_and_gets_a_fresh_age_schedule(self):
        world = aging_world()
        world.config["species"]["prey"]["reproduction"].update(
            enabled=True,
            min_age_steps=1,
            age_deviation_pct=0,
            cooldown_deviation_pct=0,
            health_threshold=1,
            min_energy=1,
            energy_cost=1,
            mate_radius=2,
        )
        world.animals[1] = animal(1, "prey", 3, 2, health=40, energy=60)
        world.animals[1].sex = "male"
        world.next_animal_id = 2
        world.step({0: "reproduce", 1: "reproduce"})
        child = world.animals[2]
        self.assertEqual((child.age, child.health), (0, 40))
        self.assertNotIn(child.id, world._aging.onsets)
        for _ in range(2):
            world.step({i: "rest" for i in world.animals})
        self.assertEqual(child.health, 40)
        world.step({i: "rest" for i in world.animals})
        self.assertEqual(child.health, 39)

    def test_cli_metrics_and_binary_playback_retain_aging_deaths(self):
        case = aging_config(health_decay_increment=100)
        case["experiment"].update(runs=1, record_metrics_every_steps=1)
        case["recording"].update(encoding="binary", compression="xz")
        experiment = Experiment(case)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "checkpoints").mkdir()
            recorder = Recorder(folder, experiment.config, experiment.mode)

            def save(name, data):
                (folder / name).write_text(json.dumps(data), encoding="utf-8")

            run_experiment(experiment, folder, save, recorder, save_brains=False)
            recorder.close()
            with (folder / "metrics.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(int(rows[-1]["aging"]), 4)
            frames = load_chunk(chunk_path(folder / "playback", 1, 0))
            self.assertEqual(frames[-1]["metrics"]["deaths"]["aging"], 4)
            self.assertEqual(
                sum(
                    e["kind"] == "died" and e["cause"] == "aging"
                    for frame in frames
                    for e in frame["events"]
                ),
                4,
            )

    def test_replay_and_per_species_aging_death_telemetry(self):
        world = aging_world()
        world.animals[0].age = 10
        world.animals[0].health = 1
        before = world.snapshot()
        world.step({0: "rest"})
        after = world.snapshot()
        frames = [before, after]
        self.assertEqual(decode_chunk(encode_chunk(frames)), frames)
        stats = summarize(world.config, after, before)
        self.assertEqual(stats["species"]["prey"]["aging_deaths"], 1)


@unittest.skipUnless(_engine is not None, "Build the optional native episode engine")
class NativeAgingTests(unittest.TestCase):
    def test_exact_world_events_rewards_and_continuation(self):
        for jitter in (0, 20, 100):
            world = World(aging_config(onset_deviation_pct=jitter), 100)
            for _ in range(20):
                actions = {i: "rest" for i in world.animals}
                checkpoint = copy.deepcopy(world.checkpoint())
                expected = world.step(actions)
                actual = _engine.world_step(checkpoint, actions, False)
                self.assertEqual(encoded(world.checkpoint()), encoded(actual["world"]))
                self.assertEqual(
                    encoded([vars(e) for e in expected.events]),
                    encoded(actual["events"]),
                )
                self.assertEqual(
                    encoded({str(k): v for k, v in expected.rewards.items()}),
                    encoded(actual["rewards"]),
                )

    def test_all_policy_families_keep_exact_learning_and_aging_results(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                case = configuration(kind)
                for spec in case["species"].values():
                    spec["aging"] = {
                        "enabled": True,
                        "onset_age_steps": 3,
                        "onset_deviation_pct": 50,
                        "health_decay_increment": 1,
                    }
                python = Experiment(case)
                cpp = NativeExperiment.from_experiment(python)
                while not python.done:
                    python.step()
                cpp.run()
                self.assertEqual(
                    encoded(python.checkpoint()), encoded(cpp.checkpoint())
                )
