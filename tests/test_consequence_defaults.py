"""General consequence defaults belong to fresh construction, never exact restore."""

# Scenarios inspect explicit captured contracts and optional compiled boundaries.
# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring
# Native probes expose C-extension members outside the Python static surface.
# pylint: disable=c-extension-no-member
import copy
import json
from pathlib import Path
import unittest
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_simulation import config
from tests.test_mutation import environment
from wtf.config import fresh_config, load
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.learning.brains import model_signature
from wtf.learning.consequences import Consequences
from wtf.simulation.world import World
from work.compare_collective_learning import worker


def unspecified(kind=None):
    c = environment(kind) if kind else config()
    c.pop("consequence_learning", None)
    for brain in c["brains"].values():
        brain.pop("consequence_observation", None)
        brain.pop("consequence_scope", None)
        brain.pop("late_consequence", None)
        brain.pop("consequence_integration", None)
    c["experiment"]["world_seed_policy"] = "fixed"
    return c


class ConsequenceDefaultTests(unittest.TestCase):
    def test_fresh_general_defaults_are_private_idempotent_and_not_extra_features(self):
        c = unspecified()
        before = copy.deepcopy(c)
        actual = fresh_config(c)
        self.assertEqual(c, before)
        self.assertEqual(fresh_config(actual), actual)
        self.assertEqual(
            actual["consequence_learning"],
            {
                "enabled": True,
                "max_contexts": 512,
                "horizon_steps": 16,
                "update_schedule": "continuous",
                "persistent_action_totals": True,
            },
        )
        for brain in actual["brains"].values():
            self.assertTrue(brain["consequence_observation"])
            self.assertEqual(brain["consequence_scope"], "species_action")
            for optional in (
                "social_observation",
                "auxiliary_consequence",
            ):
                self.assertNotIn(optional, brain)
            self.assertEqual(
                "late_consequence" in brain, brain.get("observation_version", 1) == 7
            )

    def test_explicit_global_and_per_brain_opt_out_and_context_controls(self):
        c = unspecified()
        c["consequence_learning"] = {"enabled": False}
        off = fresh_config(c)
        self.assertEqual(off["consequence_learning"], {"enabled": False})
        self.assertTrue(
            all("consequence_observation" not in b for b in off["brains"].values())
        )
        for b in c["brains"].values():
            b["consequence_observation"] = True
        with self.assertRaises(ValueError):
            fresh_config(c)
        c = unspecified()
        first = next(iter(c["brains"].values()))
        second = c["brains"]["other"] = copy.deepcopy(first)
        c["species"]["predator"]["brain"] = "other"
        first["consequence_observation"] = False
        second.update(consequence_observation=True, consequence_scope="both")
        c["consequence_learning"] = {
            "enabled": True,
            "persistent_action_totals": False,
            "update_schedule": "episode",
            "horizon_steps": 3,
        }
        actual = fresh_config(c)
        self.assertFalse(
            next(iter(actual["brains"].values()))["consequence_observation"]
        )
        self.assertEqual(
            list(actual["brains"].values())[1]["consequence_scope"], "both"
        )
        self.assertEqual(actual["consequence_learning"]["update_schedule"], "episode")
        self.assertFalse(actual["consequence_learning"]["persistent_action_totals"])
        c = unspecified()
        for brain in c["brains"].values():
            brain["consequence_observation"] = False
        self.assertNotIn("consequence_learning", fresh_config(c))

    def test_invalid_default_controls_are_rejected_instead_of_normalized(self):
        for value in (None, [], {"enabled": None}, {"enabled": 1}):
            with self.subTest(value=value):
                c = unspecified()
                c["consequence_learning"] = value
                with self.assertRaises(ValueError):
                    fresh_config(c)
                if _engine is not None:
                    with self.assertRaises((RuntimeError, ValueError)):
                        _engine.start_native_run(
                            {"config": c, "mode": "train", "initial_models": {}}
                        )

    @unittest.skipUnless(_engine is not None, "Build native engine")
    def test_native_fresh_scope_validation_matches_python_for_all_enable_combinations(
        self,
    ):
        missing = object()
        for root_flag in (missing, False, True):
            for brain_flag in (missing, False, True):
                for scope in (
                    missing,
                    "context",
                    "species_action",
                    "both",
                    "unknown",
                    None,
                    1,
                ):
                    with self.subTest(root=root_flag, brain=brain_flag, scope=scope):
                        c = unspecified()
                        if root_flag is not missing:
                            c["consequence_learning"] = {"enabled": root_flag}
                        for brain in c["brains"].values():
                            if brain_flag is not missing:
                                brain["consequence_observation"] = brain_flag
                            if scope is not missing:
                                brain["consequence_scope"] = scope
                        try:
                            expected = fresh_config(c)
                        except ValueError:
                            with self.assertRaises((RuntimeError, ValueError)):
                                _engine.start_native_run(
                                    {"config": c, "mode": "train", "initial_models": {}}
                                )
                        else:
                            actual = _engine.start_native_run(
                                {"config": c, "mode": "train", "initial_models": {}}
                            )
                            self.assertEqual(
                                encoded(expected),
                                encoded(actual["checkpoint"]["config"]),
                            )

    def test_new_inputs_are_signed_and_legacy_restore_keeps_old_contract(self):
        legacy = unspecified()
        old = World(copy.deepcopy(legacy), 42)
        old_state = old.checkpoint()
        restored = World.restore(copy.deepcopy(old_state))
        self.assertEqual(restored.checkpoint(), old_state)
        self.assertIsNone(restored._social)
        self.assertNotIn("social_state", old_state)
        fresh = fresh_config(legacy)
        for sp, spec in legacy["species"].items():
            previous = model_signature(
                legacy["brains"][spec["brain"]], spec["allowed_actions"]
            )
            current = model_signature(
                fresh["brains"][spec["brain"]], spec["allowed_actions"]
            )
            self.assertEqual(current["inputs"], previous["inputs"] + 48, sp)
            self.assertNotEqual(current, previous)
        if _engine is not None:
            actions = {i: "rest" for i in old.animals}
            expected = old.step(actions)
            native = _engine.world_step(old_state, actions)
            self.assertEqual(encoded(old.checkpoint()), encoded(native["world"]))
            self.assertEqual(
                encoded([vars(e) for e in expected.events]), encoded(native["events"])
            )

    def test_exact_legacy_experiment_import_and_next_episode_stay_disabled(self):
        c = unspecified()
        c["consequence_learning"] = {"enabled": False}
        c["world"]["max_steps"] = 3
        original = Experiment(c)
        state = original.checkpoint()
        state["config"].pop("consequence_learning", None)
        state["world"]["config"].pop("consequence_learning", None)
        restored = Experiment.restore(copy.deepcopy(state))
        self.assertEqual(encoded(restored.checkpoint()), encoded(state))
        self.assertIsNone(restored.world._social)
        if _engine is not None:
            native = NativeExperiment.from_experiment(restored)
            self.assertEqual(encoded(native.checkpoint()), encoded(state))
        while not restored.finished_run:
            restored.step()
        self.assertTrue(restored.next_run())
        self.assertIsNone(restored.world._social)
        self.assertNotIn("consequence_learning", restored.config)

    def test_comparison_arms_preserve_captured_inputs_and_nonconsumer_opt_out(self):
        c = unspecified("ppo")
        c["consequence_learning"] = {"enabled": True}
        used = {spec["brain"] for spec in c["species"].values()}
        for name, brain in c["brains"].items():
            brain["consequence_observation"] = name in used
        c["brains"]["unused_legacy"] = copy.deepcopy(c["brains"][next(iter(used))])
        c["brains"]["unused_legacy"].pop("consequence_observation")
        captured = []

        def finished_experiment(settings):
            normalized = fresh_config(settings)
            captured.append(normalized)
            return SimpleNamespace(
                done=True,
                total_updates=0,
                summaries=[],
                world=SimpleNamespace(
                    _social=SimpleNamespace(knowledge=Consequences(normalized))
                ),
            )

        with tempfile.TemporaryDirectory() as folder:
            environment_path = Path(folder) / "environment.json"
            environment_path.write_text(json.dumps(c), encoding="utf-8")
            for arm in ("legacy", "persistent", "auxiliary"):
                args = SimpleNamespace(
                    source=Path(__file__).resolve().parents[1],
                    environment=environment_path,
                    seed=100,
                    steps=1,
                    episodes=1,
                    arm=arm,
                    evaluation_seeds=[],
                    coefficient=0.1,
                )
                with patch(
                    "wtf.experiment.runner.Experiment", side_effect=finished_experiment
                ):
                    with patch.object(sys, "path", list(sys.path)):
                        worker(args)
                resolved = captured[-1]
                self.assertEqual(
                    resolved["consequence_learning"]["persistent_action_totals"],
                    arm != "legacy",
                )
                for name, brain in resolved["brains"].items():
                    if name in used:
                        self.assertTrue(brain["consequence_observation"])
                        self.assertEqual(brain["consequence_scope"], "context")
                        self.assertEqual(
                            "auxiliary_consequence" in brain, arm == "auxiliary"
                        )
                    else:
                        self.assertFalse(brain["consequence_observation"])
                        self.assertNotIn("consequence_scope", brain)
                        self.assertNotIn("auxiliary_consequence", brain)

    def test_all_maintained_presets_expose_their_enabled_general_contract(self):
        for name in json.loads(
            Path("packaging_assets.json").read_text(encoding="utf-8")
        ):
            if not name.startswith("environments/"):
                continue
            raw = json.loads(Path(name).read_text(encoding="utf-8"))
            actual = load(name)
            if not raw.get("consequence_learning", {}).get("enabled", True):
                continue
            for brain in actual["brains"].values():
                if brain.get("consequence_observation"):
                    self.assertIn(
                        brain["consequence_scope"],
                        ("species_action", "context", "both"),
                    )
                    self.assertTrue(actual["consequence_learning"]["enabled"])
                else:
                    self.assertIs(brain.get("consequence_observation"), False)

    def test_history_is_optional_and_explicit_enabled_checkpoints_keep_their_shape(
        self,
    ):
        c = load("tracking")
        self.assertTrue(
            all(b["movement_history_steps"] == 0 for b in c["brains"].values())
        )
        enabled = copy.deepcopy(c)
        for brain in enabled["brains"].values():
            brain["movement_history_steps"] = 3
        enabled = fresh_config(enabled)
        for name, spec in c["species"].items():
            base = model_signature(c["brains"][spec["brain"]], spec["allowed_actions"])
            full = model_signature(
                enabled["brains"][spec["brain"]], spec["allowed_actions"]
            )
            self.assertEqual(
                full["inputs"] - base["inputs"],
                14 * c["brains"][spec["brain"]]["observation_top_k"],
                name,
            )
        enabled["world"]["max_steps"] = 2
        enabled["experiment"]["runs"] = 1
        for spec in enabled["species"].values():
            spec["initial_population"] = 2
        original = Experiment(enabled)
        original.step()
        resumed = Experiment.restore(copy.deepcopy(original.checkpoint()))
        self.assertEqual(encoded(original.checkpoint()), encoded(resumed.checkpoint()))
        self.assertTrue(
            all(
                b["movement_history_steps"] == 3
                for b in resumed.config["brains"].values()
            )
        )

    @unittest.skipUnless(_engine is not None, "Build native engine")
    def test_direct_native_fresh_genesis_matches_all_policy_models_and_private_learning(
        self,
    ):
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                c = unspecified(kind)
                c["consequence_learning"] = {"enabled": True, "horizon_steps": 1}
                c["world"]["max_steps"] = 4
                c["experiment"]["runs"] = 1
                python = Experiment(c)
                fresh = _engine.start_native_run(
                    {"config": c, "mode": "train", "initial_models": {}}
                )
                self.assertEqual(
                    encoded(python.checkpoint()), encoded(fresh["checkpoint"])
                )
                native = NativeExperiment.from_experiment(python)
                while not python.done:
                    python.step()
                native.run()
                self.assertEqual(
                    encoded(python.checkpoint()), encoded(native.checkpoint())
                )
                self.assertTrue(
                    python.config["consequence_learning"]["persistent_action_totals"]
                )
                self.assertGreater(python.world._social.knowledge.updates, 0)
                if python.observations:
                    self.assertTrue(
                        any(any(v[-48:]) for v in python.observations.values())
                    )
