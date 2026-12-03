"""GEP knowledge ownership, lifecycle, model IO and native continuation contracts."""

# Assertions deliberately inspect bounded private policy/bookkeeping state.
# pylint: disable=protected-access,missing-class-docstring,missing-function-docstring
# Native leaf probes are compiled and unavailable to static member inference.
# pylint: disable=c-extension-no-member

import copy
import io
import random
import unittest

from tests.native_core_support import _engine, encoded
from wtf.config import load
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.learning.brains import (
    create_brain,
    inherit_brain,
    load_model_weights,
    mix_parent_brains,
    model_snapshot,
)
from wtf.learning.grouped_rollouts import collect_group, other_action
from wtf.learning.brain import observation_inputs
from wtf.storage.model_io import encode_model
from wtf.storage.binary_io import records


def settings():
    """Exercise current habitats cheaply without replacing physical observation logic."""
    config = copy.deepcopy(load("gep"))
    config["world"]["max_steps"] = 5
    config["experiment"].update(runs=2, world_seed_policy="increment")
    for spec in config["species"].values():
        spec["initial_population"] = 2
    for template in config["brains"].values():
        template.setdefault("gep", {}).update(
            capacity=8, shared_capacity=12, return_horizon=2
        )
    return config


class GEPIntegrationTests(unittest.TestCase):
    def test_species_knowledge_is_bounded_shared_once_and_private_memory_independent(
        self,
    ):
        experiment = Experiment(settings())
        for _ in range(3):
            experiment.step()
        state = experiment.checkpoint()
        self.assertEqual(set(state["gep_knowledge"]), set(experiment.config["species"]))
        for name, bank in experiment.gep_knowledge.items():
            self.assertLessEqual(len(bank.rows), 12)
            self.assertGreater(bank.clock, 0)
            members = [
                experiment.brains[a.id]
                for a in experiment.world.animals.values()
                if a.species == name
            ]
            if len(members) > 1:
                self.assertIsNot(members[0].memory, members[1].memory)
                self.assertIs(members[0].shared, bank)
                self.assertIs(members[1].shared, bank)
        for brain in state["brains"].values():
            self.assertNotIn("shared", brain)
            self.assertNotIn("network", brain)

    def test_pending_knowledge_and_chaining_restore_exactly(self):
        experiment = Experiment(settings())
        experiment.step()
        self.assertTrue(any(brain.pending for brain in experiment.brains.values()))
        restored = Experiment.restore(experiment.checkpoint())
        self.assertEqual(
            encoded(experiment.checkpoint()), encoded(restored.checkpoint())
        )
        for _ in range(7):
            experiment.step()
            restored.step()
            self.assertEqual(
                encoded(experiment.checkpoint()), encoded(restored.checkpoint())
            )
        self.assertEqual(experiment.run_index, 1)
        # The completed previous episode's bounded knowledge remains available.
        self.assertTrue(
            any(
                "0:" in row["owner"]
                for bank in experiment.gep_knowledge.values()
                for row in bank.rows
            )
        )

    def test_evaluation_diagnostics_and_frozen_trials_do_not_learn(self):
        experiment = Experiment(settings())
        for _ in range(3):
            experiment.step()
        frozen = Experiment.restore(experiment.checkpoint(), mode="evaluate")
        private = {i: brain.model_parameters() for i, brain in frozen.brains.items()}
        shared = {
            name: bank.checkpoint() for name, bank in frozen.gep_knowledge.items()
        }
        animal_id = next(iter(frozen.world.animals))
        brain = frozen.brains[animal_id]
        before = encoded(brain.checkpoint())
        brain.diagnostics(frozen.observations[animal_id], include_activations=True)
        action = other_action(
            brain,
            frozen.observations[animal_id],
            random.Random(5),
            frozen.world,
            animal_id,
        )
        self.assertIn(action, brain.actions)
        self.assertEqual(encoded(brain.checkpoint()), before)
        frozen.step()
        for i, parameters in private.items():
            if i in frozen.brains:
                self.assertEqual(parameters, frozen.brains[i].model_parameters())
        self.assertEqual(
            shared,
            {name: bank.checkpoint() for name, bank in frozen.gep_knowledge.items()},
        )

    def test_birth_and_model_binary_roundtrip_keep_statistics_without_neural_arrays(
        self,
    ):
        experiment = Experiment(settings())
        for _ in range(3):
            experiment.step()
        parents = list(experiment.brains.values())[:2]
        mother = parents[0]
        father = create_brain(mother.config, mother.actions, 0, 22)
        father.load_parameters(mother.model_parameters())
        child = mix_parent_brains(mother, father, 33)
        clone = inherit_brain(mother, 44)
        self.assertEqual(child.steps, 0)
        self.assertFalse(child.pending)
        self.assertIsNone(child.shared)
        self.assertIsNot(clone.memory, mother.memory)
        model = model_snapshot(child)
        self.assertEqual(model["signature"]["algorithm"], "gep")
        self.assertEqual(model["signature"]["hidden_layers"], [])
        self.assertEqual(model["signature"]["inputs"], observation_inputs(child.config))
        payload, _ = encode_model(model)
        decoded = list(records(io.BytesIO(payload)))[0]["model"]
        self.assertEqual(encoded(model), encoded(decoded))
        fresh = create_brain(child.config, child.actions, 0, 55)
        load_model_weights(fresh, decoded)
        self.assertEqual(child.model_parameters(), fresh.model_parameters())
        self.assertEqual(fresh.steps, 0)

    def test_grpo_mixed_species_trials_do_not_modify_gep_models(self):
        config = settings()
        first = next(iter(config["species"]))
        template = copy.deepcopy(
            next(b for b in load("grpo")["brains"].values() if b["type"] == "grpo")
        )
        # Match this species' V8 sensory/action contract, retaining a genuine GRPO learner.
        original = config["brains"][config["species"][first]["brain"]]
        for key in (
            "observation_version",
            "observation_top_k",
            "observation_actions",
            "scent_observation",
        ):
            if key in original:
                template[key] = copy.deepcopy(original[key])
        for key in (
            "late_consequence",
            "consequence_integration",
            "auxiliary_consequence",
            "social_observation",
            "consequence_scope",
        ):
            template.pop(key, None)
        template["consequence_observation"] = False
        template.update(group_size=2, rollout_horizon=2, batch_size=4)
        config["brains"]["mixed_grpo"] = template
        config["species"][first]["brain"] = "mixed_grpo"
        experiment = Experiment(config)
        focal = next(
            a.id for a in experiment.world.animals.values() if a.species == first
        )
        before = {
            i: encoded(brain.checkpoint())
            for i, brain in experiment.brains.items()
            if brain.config["type"] == "gep"
        }
        self.assertEqual(
            len(collect_group(experiment.world, experiment.brains, focal)), 2
        )
        self.assertEqual(
            before, {i: encoded(experiment.brains[i].checkpoint()) for i in before}
        )


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 14,
    "Rebuild capability-14 native GEP engine",
)
class NativeGEPIntegrationTests(unittest.TestCase):
    def test_zero_founder_species_and_actual_birth_keep_native_state_exact(self):
        """Empty banks and newborn inherited cases have identical ownership."""
        # This integration fixture intentionally coordinates complete engine state.
        # pylint: disable=too-many-locals
        config = settings()
        config["world"]["max_steps"] = 10
        for name, spec in config["species"].items():
            spec["initial_population"] = 2 if name == "fish" else 0
            spec.pop("aging", None)
            # Reuse the habitat regression's physical budget as an independent
            # end-to-end parity probe, rather than share its engine setup.
            # pylint: disable=duplicate-code
            spec["reproduction"].update(
                health_threshold=1,
                min_energy=1,
                energy_cost=0.5,
                min_age_steps=1,
                cooldown_steps=1,
            )
            # pylint: enable=duplicate-code
        python = Experiment(config)
        native = NativeExperiment(config)
        self.assertEqual(encoded(python.checkpoint()), encoded(native.checkpoint()))
        self.assertEqual(set(python.gep_knowledge), set(config["species"]))
        for name, bank in python.gep_knowledge.items():
            if name != "fish":
                self.assertFalse(bank.rows)
        first, second = python.world.animals.values()
        first.sex, second.sex = "female", "male"
        first.heading = next(
            heading
            for heading, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0)))
            if (first.x + dx, first.y + dy) == second.position
        )
        second.heading = (first.heading + 2) % 4
        for animal in (first, second):
            animal.age = 10
            animal.reproduction_due_age = 0
            animal.energy = python.world.body(animal)["max_energy"]
            animal.health = python.world.body(animal)["max_health"]
        python.observations = python.world.observe_all()
        python._refresh_context(mating_context=python.world._mate_context)
        for animal in (first, second):
            brain = python.brains[animal.id]
            brain.epsilon = 0.0
            brain.memory.add(
                brain.memory.compact(python.observations[animal.id]),
                "reproduce",
                10.0,
                brain.owner,
            )
        native = NativeExperiment.from_experiment(python)
        python.step()
        native.run(1)
        self.assertEqual(python.world.births["fish"], 1)
        self.assertEqual(encoded(python.checkpoint()), encoded(native.checkpoint()))
        restored = Experiment.restore(python.checkpoint())
        self.assertEqual(encoded(python.checkpoint()), encoded(restored.checkpoint()))

    def test_native_bootstrap_updates_checkpoint_and_next_episode_match_python(self):
        config = settings()
        python = Experiment(config)
        native = NativeExperiment(config)
        self.assertEqual(encoded(python.checkpoint()), encoded(native.checkpoint()))
        for _ in range(8):
            python.step()
            if native.finished_run:
                native.next_run()
            native.run(1)
            self.assertEqual(encoded(python.checkpoint()), encoded(native.checkpoint()))

    def test_import_pending_python_state_and_frozen_evaluation(self):
        python = Experiment(settings())
        python.step()
        native = NativeExperiment.from_experiment(python)
        for _ in range(3):
            python.step()
            if native.finished_run:
                native.next_run()
            native.run(1)
            self.assertEqual(encoded(python.checkpoint()), encoded(native.checkpoint()))


if __name__ == "__main__":
    unittest.main()
