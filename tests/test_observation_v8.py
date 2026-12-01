"""Directed food-web sensing, habitat cues and independent policy continuation."""

# Tests inspect exact numerical contracts and private native boundaries deliberately.
# pylint: disable=missing-function-docstring,protected-access,c-extension-no-member
# Independent cross-engine fixtures retain their own explicit sensing contract.
# pylint: disable=duplicate-code
import copy
import unittest

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_cpp_controller_lifecycle import configuration as learner_config
from wtf.config import load, validate
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment
from wtf.inspection.explainability import feature_names, prepare_model, explain_model
from wtf.learning.brain import observation_inputs
from wtf.learning.brains import model_snapshot, model_signature
from wtf.simulation.compact_observations import compact_layout
from wtf.simulation.world import World


def configuration(kind="a2c"):
    """Small real mixed-habitat world using each maintained policy family."""
    config = load("coastal_watershed")
    template = next(iter(learner_config(kind)["brains"].values()))
    config["world"]["max_steps"] = 8
    config["experiment"].update(runs=1, world_seed_policy="fixed")
    for spec in config["species"].values():
        previous = config["brains"][spec["brain"]]
        brain = copy.deepcopy(template)
        brain.update(
            observation_version=8,
            observation_top_k=2,
            movement_history_steps=2,
            scent_observation={"mode": "blended", "radius": 2},
            social_observation={"history_steps": 2, "max_neighbors": 4},
            consequence_observation=True,
            consequence_scope="both",
            late_consequence={"max_adjustment": 1},
            observation_actions=list(spec["allowed_actions"]),
        )
        if "consequence_integration" in previous:
            brain["consequence_integration"] = "late"
        if kind in ("ppo", "maskable_ppo"):
            brain["auxiliary_consequence"] = {"coefficient": 0.1}
        spec["initial_population"] = 2
        config["brains"][spec["brain"]] = brain
        if kind == "reinforce":
            brain["max_episode_steps"] = max(8, brain["max_episode_steps"])
    return validate(config)


class RelationshipObservationTests(unittest.TestCase):
    """Species permissions define inputs without forcing an action."""

    def test_food_and_threat_may_overlap_and_are_not_inferred_from_diet(self):
        config = load("coastal_watershed")
        config["species"]["forager"]["feeding"]["threats"] = ["fish"]
        world = World(config, 42)
        observer = next(a for a in world.animals.values() if a.species == "forager")
        target = next(a for a in world.animals.values() if a.species == "fish")
        observer.x, observer.y, observer.heading = 8, 5, 1
        target.x, target.y = 9, 5
        world.animals = {observer.id: observer, target.id: target}
        world.obstacles.clear()
        values = world.observe(observer)
        template = world.config["brains"][
            world.config["species"][observer.species]["brain"]
        ]
        layout = compact_layout(template)
        for group in ("Edible animal", "Threat"):
            self.assertEqual(values[layout.names.index(group + " 1 present")], 1)
            self.assertEqual(
                values[layout.names.index(group + " 1 forward")],
                1 / world.body(observer)["vision_radius"],
            )
        # No hidden target location: moving outside sight clears both current slots.
        target.x, target.y = 62, 38
        values = world.observe(observer)
        self.assertEqual(values[layout.names.index("Threat 1 present")], 0)
        self.assertEqual(values[layout.names.index("Edible animal 1 present")], 0)

    def test_layouts_have_four_physical_habitat_cues_before_late_evidence(self):
        experiment = Experiment(configuration())
        for animal_id, brain in experiment.brains.items():
            values = experiment.observations[animal_id]
            layout = compact_layout(brain.config)
            self.assertEqual(len(values), observation_inputs(brain.config))
            self.assertEqual(
                feature_names(model_signature(brain.config, brain.actions)),
                list(layout.names),
            )
            start = layout.names.index("Habitat current water")
            self.assertEqual(start + 4, layout.physical_width)
            self.assertLess(start, layout.consequence_start)
            spec = experiment.world.config["species"][
                experiment.world.animals[animal_id].species
            ]
            self.assertEqual(
                values[start + 2], float(spec["habitat"]["mode"] == "aquatic")
            )
            self.assertEqual(
                values[start + 3], float(spec["habitat"]["mode"] == "flying")
            )
            report = explain_model(prepare_model(model_snapshot(brain)), values)
            self.assertTrue(report)

    def test_v7_and_v8_are_distinct_saved_model_contracts(self):
        config = configuration()
        spec = config["species"]["grazer"]
        v8 = config["brains"][spec["brain"]]
        v7 = dict(v8, observation_version=7)
        self.assertEqual(observation_inputs(v8), observation_inputs(v7) + 4)
        self.assertNotEqual(
            model_signature(v8, spec["allowed_actions"]),
            model_signature(v7, spec["allowed_actions"]),
        )


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 12,
    "Rebuild optional mixed-habitat native engine",
)
class NativeRelationshipObservationTests(unittest.TestCase):
    """Complete state, learner, optimizer and random-state differential checks."""

    def test_all_fourteen_learners_match_python_with_v8_and_restore(self):
        for kind in NATIVE_KINDS:
            with self.subTest(algorithm=kind):
                config = configuration(kind)
                reference = Experiment(config)
                native = NativeExperiment(config)
                for step in range(8):
                    self.assertEqual(
                        encoded(reference.checkpoint()),
                        encoded(native.checkpoint()),
                        (kind, step),
                    )
                    for animal_id, brain in reference.brains.items():
                        self.assertEqual(
                            model_signature(brain.config, brain.actions),
                            _engine.model_signature(brain.config, brain.actions),
                        )
                        if step == 0:
                            explain_model(
                                prepare_model(model_snapshot(brain)),
                                reference.observations[animal_id],
                            )
                    reference.step()
                    native.run(1)
                    if step == 3:
                        reference = Experiment.restore(reference.checkpoint())
                        native = NativeExperiment.restore(native.checkpoint())
                self.assertEqual(
                    encoded(reference.checkpoint()), encoded(native.checkpoint()), kind
                )
