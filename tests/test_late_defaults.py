"""Fresh late-routing defaults, captured input contracts and private lifecycles."""

# Keep the paired Python/native phases explicit, matching the existing harness.
# pylint: disable=duplicate-code

import copy
import json
import math
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from tests.native_core_support import _engine, encoded
from tests.test_mutation import KINDS, environment
from wtf.config import fresh_config, load, validate
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.learning.brain import Experience, observation_inputs
from wtf.learning.brains import (
    create_brain,
    load_model_weights,
    mix_parent_brains,
    model_signature,
    model_snapshot,
    restore_brain,
)
from wtf.learning.mutation import mutate_weights
from wtf.learning.policy_gradients import PolicyStep
from wtf.simulation.compact_observations import compact_layout
from work.compare_collective_learning import preserve_captured_inputs


def v7_environment(kind):
    """Use distinct species templates so their ordered action contracts stay exact."""
    config = environment(kind, 0)
    templates = {}
    for name, species in config["species"].items():
        template = copy.deepcopy(config["brains"][species["brain"]])
        for key in (
            "late_consequence",
            "consequence_integration",
            "social_observation",
            "scent_observation",
            "auxiliary_consequence",
            "soft_categories",
        ):
            template.pop(key, None)
        template.update(
            observation_version=7,
            observation_top_k=1,
            observation_actions=list(species["allowed_actions"]),
            movement_history_steps=0,
            consequence_observation=True,
            consequence_scope="species_action",
        )
        species["brain"] = name
        templates[name] = template
    config["brains"] = templates
    config["consequence_learning"] = {"enabled": True, "horizon_steps": 1}
    config["world"]["max_steps"] = 4
    config["experiment"]["runs"] = 1
    config["recording"]["enabled"] = False
    return config


def train_private(brain, steps=6):
    """A bounded private trajectory with published evidence and nonconstant returns."""
    observation = tuple([0.4] * observation_inputs(brain.config))
    if brain.config["type"] == "grpo":
        probabilities = brain.action_probabilities(observation)
        trajectories = [
            [
                PolicyStep(
                    observation, 0, reward, math.log(probabilities[0]), True, False
                )
            ]
            for reward in (0.0, 2.0)
        ]
        brain.update_group(trajectories)
        return
    for step in range(steps):
        action = brain.choose(observation)
        terminated = step + 1 == steps
        brain.learn(
            Experience(
                observation,
                action,
                2.0 if step % 2 else -0.25,
                None if terminated else observation,
                terminated,
            )
        )


class LateDefaultTests(unittest.TestCase):
    """Defaults never reinterpret a captured private model or its parameters."""

    def test_fresh_all_learner_defaults_are_private_and_use_physical_trunks(self):
        """All fourteen fresh consumers learn the same explicit late architecture."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                original = v7_environment(kind)
                before = copy.deepcopy(original)
                config = fresh_config(original)
                self.assertEqual(original, before)
                self.assertEqual(fresh_config(config), config)
                for template in config["brains"].values():
                    self.assertEqual(template["late_consequence"], {})
                species = config["species"]["prey"]
                template = config["brains"][species["brain"]]
                brain = create_brain(template, species["allowed_actions"], 42, 123)
                other = create_brain(template, species["allowed_actions"], 42, 124)
                signature = model_signature(template, brain.actions)
                layout = compact_layout(template)
                self.assertEqual(signature["policy_inputs"], layout.physical_width)
                self.assertEqual(signature["inputs"], layout.width)
                self.assertLess(signature["policy_inputs"], signature["inputs"])
                self.assertIsNot(
                    brain.late.network.layers[0]["weights"],
                    other.late.network.layers[0]["weights"],
                )
                initial = brain.late.network.checkpoint()
                train_private(brain)
                self.assertNotEqual(initial, brain.late.network.checkpoint())
                self.assertEqual(initial, other.late.network.checkpoint())

    def test_raw_and_captured_input_models_stay_early_and_remain_loadable(self):
        """Fresh defaults cannot silently reshape legacy V7 inputs or weights."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                raw = validate(v7_environment(kind))
                species = raw["species"]["prey"]
                template = raw["brains"][species["brain"]]
                self.assertNotIn("late_consequence", template)
                old = create_brain(template, species["allowed_actions"], 42, 123)
                train_private(old)
                state = copy.deepcopy(old.checkpoint())
                restored = restore_brain(copy.deepcopy(state))
                self.assertEqual(restored.checkpoint(), state)
                self.assertFalse(hasattr(restored, "late"))
                model = model_snapshot(old)
                self.assertNotIn("late_consequence_version", model["signature"])

                early_config = copy.deepcopy(raw)
                for brain in early_config["brains"].values():
                    brain["consequence_integration"] = "input"
                early_config = fresh_config(early_config)
                early = create_brain(
                    early_config["brains"][species["brain"]], old.actions, 42, 456
                )
                load_model_weights(early, model)
                self.assertEqual(model_snapshot(early), model)

                late_config = fresh_config(raw)
                late = create_brain(
                    late_config["brains"][species["brain"]], old.actions, 42, 456
                )
                unchanged = copy.deepcopy(late.checkpoint())
                with self.assertRaises(ValueError):
                    load_model_weights(late, model)
                self.assertEqual(late.checkpoint(), unchanged)

    def test_routing_controls_do_not_enable_disabled_consumers(self):
        """Explicit input routing and disabled consumers keep their own contracts."""
        config = v7_environment("a2c")
        config["brains"]["prey"]["consequence_integration"] = "input"
        config["brains"]["predator"].pop("consequence_scope")
        config["brains"]["predator"]["consequence_observation"] = False
        resolved = fresh_config(config)
        for template in resolved["brains"].values():
            self.assertNotIn("late_consequence", template)
        config = v7_environment("a2c")
        config["consequence_learning"] = {"enabled": False}
        for template in config["brains"].values():
            template.pop("consequence_observation")
            template.pop("consequence_scope")
        resolved = fresh_config(config)
        self.assertTrue(
            all("late_consequence" not in t for t in resolved["brains"].values())
        )

    def test_exact_experiment_restore_and_chaining_keep_captured_early_routing(self):
        """Legacy whole-experiment recovery does not enter fresh normalization."""
        config = v7_environment("a2c")
        config["experiment"]["runs"] = 2
        config["world"]["max_steps"] = 2
        for template in config["brains"].values():
            template["consequence_integration"] = "input"
        captured = Experiment(config).checkpoint()

        def remove_new_control(value):
            if isinstance(value, dict):
                value.pop("consequence_integration", None)
                for child in value.values():
                    remove_new_control(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    remove_new_control(child)

        remove_new_control(captured)
        restored = Experiment.restore(copy.deepcopy(captured))
        self.assertEqual(restored.checkpoint(), captured)
        self.assertTrue(all(not hasattr(b, "late") for b in restored.brains.values()))
        while not restored.finished_run:
            restored.step()
        self.assertTrue(restored.next_run())
        self.assertTrue(all(not hasattr(b, "late") for b in restored.brains.values()))

    def test_invalid_or_conflicting_routing_is_rejected(self):
        """Conflicts never quietly prefer one model architecture over another."""
        for update in (
            {"consequence_integration": "input", "late_consequence": {}},
            {"consequence_integration": "unknown"},
            {"consequence_integration": None},
            {"consequence_integration": True},
            {"late_consequence": False},
            {"late_consequence": {"max_adjustment": 0}},
        ):
            with self.subTest(update=update):
                config = v7_environment("a2c")
                config["brains"]["prey"].update(update)
                with self.assertRaises(ValueError):
                    fresh_config(config)
        config = v7_environment("a2c")
        config["brains"]["prey"]["consequence_integration"] = "late"
        with self.assertRaises(ValueError):
            validate(config)
        self.assertIn("late_consequence", fresh_config(config)["brains"]["prey"])

    def test_all_maintained_presets_resolve_v7_late_consumers(self):
        """Installed presets expose late routing without altering historical versions."""
        assets = json.loads(Path("packaging_assets.json").read_text(encoding="utf-8"))
        for path in assets:
            if not path.startswith("environments/"):
                continue
            config = load(path)
            for name, template in config["brains"].items():
                with self.subTest(path=path, template=name):
                    enabled = template.get("consequence_observation", False)
                    if template.get("observation_version", 1) in (7, 8) and enabled:
                        self.assertIn("late_consequence", template)
                    else:
                        self.assertNotIn("late_consequence", template)

    def test_captured_comparison_inputs_are_not_promoted_to_late(self):
        """A comparison arm changes learning treatment, not captured network width."""
        config = v7_environment("ppo")
        preserve_captured_inputs(config)
        resolved = fresh_config(config)
        self.assertTrue(
            all("late_consequence" not in t for t in resolved["brains"].values())
        )
        config = fresh_config(v7_environment("ppo"))
        before = copy.deepcopy(config)
        preserve_captured_inputs(config)
        self.assertEqual(config, before)

    # Keep the related checkpoint, parents, child and target assertions together.
    # pylint: disable-next=too-many-locals
    def test_checkpoint_warm_start_and_birth_preserve_private_late_state(self):
        """Models, targets, reference policies and newborns retain independent arrays."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = fresh_config(v7_environment(kind))
                template = config["brains"]["prey"]
                actions = config["species"]["prey"]["allowed_actions"]
                mother = create_brain(template, actions, 42, 123)
                train_private(mother)
                state = copy.deepcopy(mother.checkpoint())
                restored = restore_brain(copy.deepcopy(state))
                self.assertEqual(restored.checkpoint(), state)
                train_private(mother)
                train_private(restored)
                self.assertEqual(restored.checkpoint(), mother.checkpoint())

                father = create_brain(template, actions, 43, 456)
                load_model_weights(father, model_snapshot(mother))
                self.assertEqual(model_snapshot(father), model_snapshot(mother))
                for field in ("target_late", "reference_late"):
                    if hasattr(father, field):
                        target = getattr(father, field)
                        self.assertEqual(
                            target.network.checkpoint(),
                            father.late.network.checkpoint(),
                        )
                        self.assertIsNot(
                            target.network.layers[0]["weights"],
                            father.late.network.layers[0]["weights"],
                        )
                for i, _ in enumerate(father.late.network.layers[0]["weights"]):
                    father.late.network.layers[0]["weights"][i] = 0.125
                parents = (model_snapshot(mother), model_snapshot(father))
                child = mix_parent_brains(mother, father, 777)
                child_weights = child.late.network.layers[0]["weights"]
                left = mother.late.network.layers[0]["weights"]
                right = father.late.network.layers[0]["weights"]
                self.assertTrue(
                    all(v in (a, b) for v, a, b in zip(child_weights, left, right))
                )
                self.assertIsNot(child_weights, left)
                self.assertIsNot(child_weights, right)
                self.assertEqual(child.late.updates, 0)
                self.assertTrue(all(v == 0 for v in child.late.moments[0]["weights"]))
                before_mutation = child.late.network.checkpoint()
                rng = random.Random(888)
                # Select the final matrix weight: the separately stored late head.
                with patch.object(rng, "randint", return_value=1):
                    with patch.object(
                        rng,
                        "sample",
                        side_effect=lambda population, _: [population[-1]],
                    ):
                        mutate_weights(
                            child,
                            {"max_changed_weights": 3, "noise_std": 0.05},
                            rng,
                        )
                self.assertNotEqual(before_mutation, child.late.network.checkpoint())
                self.assertEqual(
                    parents, (model_snapshot(mother), model_snapshot(father))
                )
                for field in ("target_late", "reference_late"):
                    if hasattr(child, field):
                        self.assertEqual(
                            getattr(child, field).network.checkpoint(),
                            child.late.network.checkpoint(),
                        )

    def test_local_seaside_configuration_uses_late_a2c_and_masked_ppo(self):
        """A bounded real-world smoke uses both current local species contracts."""
        path = Path("environments/local/seaside_prey_radius5_damage7.json")
        if not path.exists():
            self.skipTest("Ignored local configuration is unavailable")
        config = load(path)
        config["world"]["max_steps"] = 2
        config["experiment"]["runs"] = 1
        config["recording"]["enabled"] = False
        for species in config["species"].values():
            species["initial_population"] = 2
        experiment = Experiment(config)
        while not experiment.done:
            experiment.step()
        self.assertTrue(experiment.done)
        self.assertTrue(all(hasattr(b, "late") for b in experiment.brains.values()))
        self.assertEqual(
            {b.config["type"] for b in experiment.brains.values()},
            {"a2c", "maskable_ppo"},
        )

    @unittest.skipUnless(
        _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 11,
        "Build native engine with late-policy capability 11",
    )
    def test_native_fresh_v7_genesis_and_execution_match_every_learner(self):
        """C++ runs the same defaults, private updates and published evidence."""
        # The optional extension exposes these entry points only after a native build.
        # pylint: disable=c-extension-no-member
        for kind in KINDS:
            with self.subTest(kind=kind):
                config = v7_environment(kind)
                python = Experiment(config)
                native_state = _engine.start_native_run(
                    {"config": config, "mode": "train", "initial_models": {}}
                )["checkpoint"]
                self.assertEqual(encoded(python.checkpoint()), encoded(native_state))
                native = NativeExperiment.from_experiment(python)
                while not python.done:
                    python.step()
                native.run()
                self.assertEqual(
                    encoded(python.checkpoint()), encoded(native.checkpoint())
                )

    @unittest.skipUnless(
        _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 11,
        "Build native engine with late-policy capability 11",
    )
    def test_native_routing_validation_matches_disabled_and_explicit_controls(self):
        """Disabled branches cannot bypass fresh routing validation in C++."""
        # Compare direct native genesis, which cannot rely on Python validation.
        # pylint: disable=c-extension-no-member,too-many-locals
        missing = object()
        for root in (False, True):
            for consumer in (False, True):
                for mode in (missing, "input", "late", "unknown", None, True):
                    for explicit_head in (False, True):
                        with self.subTest(
                            root=root,
                            consumer=consumer,
                            mode=mode,
                            explicit_head=explicit_head,
                        ):
                            config = v7_environment("a2c")
                            config["consequence_learning"]["enabled"] = root
                            for template in config["brains"].values():
                                template["consequence_observation"] = consumer
                                if not consumer:
                                    template.pop("consequence_scope")
                                if mode is not missing:
                                    template["consequence_integration"] = mode
                                if explicit_head:
                                    template["late_consequence"] = {}
                            try:
                                expected = fresh_config(config)
                            except ValueError:
                                with self.assertRaises((RuntimeError, ValueError)):
                                    _engine.start_native_run(
                                        {
                                            "config": config,
                                            "mode": "train",
                                            "initial_models": {},
                                        }
                                    )
                            else:
                                actual = _engine.start_native_run(
                                    {
                                        "config": config,
                                        "mode": "train",
                                        "initial_models": {},
                                    }
                                )["checkpoint"]["config"]
                                self.assertEqual(encoded(expected), encoded(actual))
