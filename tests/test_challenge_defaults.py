"""Fresh contest defaults, exact old contracts and native action parity."""

# Tests inspect exact stored ownership/contracts without expanding runtime APIs.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
import copy
import json
from pathlib import Path
import unittest

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_mutation import environment
from tests.test_simulation import config
from wtf.config import fresh_config, load
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.learning.brains import model_signature, load_model_weights, model_snapshot


def old_settings(kind="ppo"):
    value = environment(kind)
    for spec in value["species"].values():
        spec["competition"] = {"enabled": False}
        spec["allowed_actions"] = [
            a for a in spec["allowed_actions"] if a != "challenge"
        ]
    for brain in value["brains"].values():
        if "observation_actions" in brain:
            brain["observation_actions"] = [
                a for a in brain["observation_actions"] if a != "challenge"
            ]
    return value


class ChallengeDefaultTests(unittest.TestCase):
    def test_all_shipped_presets_enable_the_action_and_matching_v7_contract(self):
        root = Path(__file__).resolve().parents[1]
        for name in json.loads((root / "packaging_assets.json").read_text()):
            if not name.startswith("environments/"):
                continue
            c = load(root / name)
            for spec in c["species"].values():
                self.assertTrue(spec["competition"]["enabled"], name)
                self.assertEqual(spec["allowed_actions"].count("challenge"), 1)
                brain = c["brains"][spec["brain"]]
                if brain.get("observation_version") == 7:
                    self.assertEqual(
                        brain["observation_actions"], spec["allowed_actions"]
                    )

    def test_defaults_are_private_and_preserve_explicit_tuning(self):
        c = config()
        for spec in c["species"].values():
            spec.pop("competition")
        original = copy.deepcopy(c)
        result = fresh_config(c)
        self.assertEqual(c, original)
        for spec in result["species"].values():
            self.assertTrue(spec["competition"]["enabled"])
            self.assertEqual(spec["competition"]["damage"], 5)
            self.assertIn("challenge", spec["allowed_actions"])
        self.assertIsNot(
            result["species"]["prey"]["competition"],
            result["species"]["predator"]["competition"],
        )
        c["species"]["prey"]["competition"] = {"damage": 2.5, "aggression": False}
        tuned = fresh_config(c)["species"]["prey"]["competition"]
        self.assertEqual(tuned["damage"], 2.5)
        self.assertFalse(tuned["aggression"])
        self.assertTrue(tuned["enabled"])

    def test_explicit_enable_adds_action_and_updates_only_matching_v7_menu(self):
        c = old_settings()
        for name, spec in c["species"].items():
            spec["competition"] = {"enabled": True}
            template = name + "_v7"
            c["brains"][template] = copy.deepcopy(c["brains"][spec["brain"]])
            spec["brain"] = template
            brain = c["brains"][template]
            brain["observation_version"] = 7
            brain["observation_actions"] = spec["allowed_actions"][:]
        result = fresh_config(c)
        self.assertEqual(fresh_config(result), result)
        for spec in result["species"].values():
            self.assertEqual(
                result["brains"][spec["brain"]]["observation_actions"],
                spec["allowed_actions"],
            )
        c["brains"]["prey_v7"]["observation_actions"] = ["rest"]
        with self.assertRaises(ValueError):
            fresh_config(c)

    def test_disabled_actions_and_old_signatures_are_unchanged(self):
        c = old_settings()
        before = Experiment(c)
        after = Experiment(copy.deepcopy(c))
        for animal_id, brain in before.brains.items():
            self.assertEqual(
                model_signature(brain.config, brain.actions),
                model_signature(
                    after.brains[animal_id].config, after.brains[animal_id].actions
                ),
            )
        for spec in after.config["species"].values():
            self.assertEqual(spec["competition"], {"enabled": False})
            self.assertNotIn("challenge", spec["allowed_actions"])
        for i, brain in before.brains.items():
            load_model_weights(after.brains[i], model_snapshot(brain))

    def test_exact_restore_and_next_episode_do_not_inject_defaults(self):
        e = Experiment(old_settings())
        state = e.checkpoint()
        for spec in state["config"]["species"].values():
            spec.pop("competition")
        state["world"]["config"] = copy.deepcopy(state["config"])
        restored = Experiment.restore(state)
        for spec in restored.config["species"].values():
            self.assertNotIn("competition", spec)
            self.assertNotIn("challenge", spec["allowed_actions"])
        native = NativeExperiment.restore(state) if _engine is not None else None
        while not restored.finished_run:
            restored.step()
        if native is not None:
            native.run()
            self.assertEqual(
                encoded(restored.checkpoint()), encoded(native.checkpoint())
            )
        if not restored.done:
            restored.next_run()
            if native is not None:
                native.next_run()
                self.assertEqual(
                    encoded(restored.checkpoint()), encoded(native.checkpoint())
                )
        for spec in restored.config["species"].values():
            self.assertNotIn("competition", spec)

    def test_invalid_containers_and_flags_still_raise_validation_errors(self):
        for bad in (None, [], True, "yes"):
            c = config()
            c["species"]["prey"]["competition"] = bad
            with self.subTest(value=bad), self.assertRaises(ValueError):
                fresh_config(c)
        c = config()
        c["species"]["prey"]["competition"] = {"enabled": 1}
        with self.assertRaises(ValueError):
            fresh_config(c)

    def test_shared_action_lists_do_not_leak_into_disabled_species(self):
        c = config()
        shared = c["species"]["prey"]["allowed_actions"][:]
        # Diet-specific feeding rules remain different; use two resource eaters.
        c["species"] = {
            "one": copy.deepcopy(c["species"]["prey"]),
            "two": copy.deepcopy(c["species"]["prey"]),
        }
        for spec in c["species"].values():
            spec["allowed_actions"] = shared
        c["species"]["one"].pop("competition")
        result = fresh_config(c)
        self.assertIn("challenge", result["species"]["one"]["allowed_actions"])
        self.assertNotIn("challenge", result["species"]["two"]["allowed_actions"])
        self.assertNotIn("challenge", shared)

    def test_shared_v7_template_cannot_hide_a_different_disabled_menu(self):
        c = config()
        spec = copy.deepcopy(c["species"]["prey"])
        c["species"] = {"first": copy.deepcopy(spec), "second": copy.deepcopy(spec)}
        c["species"]["first"].pop("competition")
        brain = c["brains"][spec["brain"]]
        brain["observation_version"] = 7
        brain["observation_actions"] = spec["allowed_actions"][:]
        with self.assertRaisesRegex(ValueError, "identical ordered allowed_actions"):
            fresh_config(c)

    @unittest.skipUnless(_engine is not None, "Build the optional C++ engine")
    def test_native_raw_v7_genesis_resolves_the_same_action_contract(self):
        root = Path(__file__).resolve().parents[1]
        c = json.loads((root / "environments/ppo.json").read_text())
        for spec in c["species"].values():
            spec.pop("competition")
            spec["allowed_actions"].remove("challenge")
        for brain in c["brains"].values():
            if "observation_actions" in brain:
                brain["observation_actions"].remove("challenge")
        c["experiment"]["world_seed_policy"] = "increment"
        reference = Experiment(c)
        result = getattr(_engine, "start_native_run")(
            {"config": c, "mode": "train", "initial_models": {}}
        )
        self.assertEqual(encoded(reference.checkpoint()), encoded(result["checkpoint"]))

    @unittest.skipUnless(_engine is not None, "Build the optional C++ engine")
    def test_raw_native_omitted_v7_menu_and_invalid_competition_reject_consistently(
        self,
    ):
        root = Path(__file__).resolve().parents[1]
        c = json.loads((root / "environments/ppo.json").read_text())
        c["experiment"]["world_seed_policy"] = "increment"
        for spec in c["species"].values():
            spec.pop("competition")
            spec["allowed_actions"].remove("challenge")
        for brain in c["brains"].values():
            brain.pop("observation_actions", None)
        start = getattr(_engine, "start_native_run")
        result = start({"config": c, "mode": "train", "initial_models": {}})
        self.assertEqual(
            encoded(Experiment(c).checkpoint()), encoded(result["checkpoint"])
        )
        unused = copy.deepcopy(c)
        unused["brains"]["unused_v7"] = copy.deepcopy(unused["brains"]["prey_ppo"])
        result = start({"config": unused, "mode": "train", "initial_models": {}})
        self.assertEqual(
            encoded(Experiment(unused).checkpoint()), encoded(result["checkpoint"])
        )
        for value in (
            None,
            {"enabled": None},
            {"enabled": 1},
            {"food": None},
            {"damage": True},
            {"damage": -1},
            {"energy_cost": float("nan")},
            {"unknown": True},
        ):
            invalid = copy.deepcopy(c)
            invalid["species"]["prey"]["competition"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                start({"config": invalid, "mode": "train", "initial_models": {}})
            with self.assertRaises(ValueError):
                fresh_config(invalid)
        invalid = copy.deepcopy(c)
        invalid["brains"]["prey_ppo"]["observation_actions"] = ["rest"]
        with self.assertRaisesRegex(ValueError, "observation_actions"):
            start({"config": invalid, "mode": "train", "initial_models": {}})

    @unittest.skipUnless(_engine is not None, "Build the optional C++ engine")
    def test_all_14_native_learners_match_new_defaults_and_legacy_restore(self):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                c = old_settings(kind)
                for spec in c["species"].values():
                    spec.pop("competition")
                c["experiment"]["runs"] = 1
                reference = Experiment(c)
                native = NativeExperiment(c)
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint())
                )
                while not reference.done:
                    reference.step()
                native.run()
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint())
                )
                legacy = Experiment(old_settings(kind)).checkpoint()
                for spec in legacy["config"]["species"].values():
                    spec.pop("competition")
                legacy["world"]["config"] = copy.deepcopy(legacy["config"])
                native_legacy = NativeExperiment.restore(legacy)
                self.assertEqual(
                    encoded(Experiment.restore(legacy).checkpoint()),
                    encoded(native_legacy.checkpoint()),
                )
