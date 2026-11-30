"""Archived late decisions match private learners and local input derivatives."""

import copy
import unittest

from tests.test_mutation import KINDS, environment
from wtf.inspection.explainability import explain_model, prepare_model
from wtf.learning.brain import observation_inputs
from wtf.learning.brains import create_brain, model_snapshot
from wtf.simulation.compact_observations import compact_layout


def late_brain(kind):
    """Construct a small explicit V7 learner without fresh-default resolution."""
    config = environment(kind, 0)
    species = next(iter(config["species"].values()))
    template = copy.deepcopy(config["brains"][species["brain"]])
    actions = ["rest", "eat", "reproduce"]
    template.update(
        observation_version=7,
        observation_top_k=1,
        observation_actions=actions,
        movement_history_steps=0,
        social_observation={"history_steps": 4, "max_neighbors": 8},
        consequence_observation=True,
        consequence_scope="both",
        late_consequence={"max_adjustment": 2},
    )
    brain = create_brain(template, actions, 42, 123)
    weights = brain.late.network.layers[0]["weights"]
    for i, _ in enumerate(weights):
        weights[i] = ((i % 13) - 6) / 29
    return brain


class LateExplanationTests(unittest.TestCase):
    """Stored physical trunks and late branches form one explained decision."""

    def test_all_algorithms_match_archived_final_predictions(self):
        """Archived scores include the same bounded branch as live inference."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                features = [
                    0.2 + (i % 5) / 10 for i in range(observation_inputs(brain.config))
                ]
                before = copy.deepcopy(brain.checkpoint())
                diagnostic = brain.diagnostics(tuple(features))
                mask = diagnostic.get("action_mask")
                explained = explain_model(
                    prepare_model(model_snapshot(brain)), features, mask=mask
                )
                expected = diagnostic.get(
                    "action_probabilities", diagnostic.get("action_values")
                )
                for row in explained["outputs"]:
                    self.assertAlmostEqual(
                        row["score"], expected[row["action"]], places=11
                    )
                late = explained["late_consequence"]
                self.assertEqual(len(late["base_logits"]), len(brain.actions))
                self.assertEqual(len(late["final_logits"]), len(brain.actions))
                self.assertTrue(any(late["adjustments"]))
                self.assertEqual(before, brain.checkpoint())

    def test_late_evidence_is_not_drawn_as_main_input_neurons(self):
        """All evidence remains inspectable without false trunk nodes or edges."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                width = compact_layout(brain.config).physical_width
                features = [0.4] * observation_inputs(brain.config)
                report = explain_model(prepare_model(model_snapshot(brain)), features)
                self.assertEqual(report["policy_inputs"], width)
                self.assertEqual(report["layers"][0]["size"], width)
                self.assertEqual(len(report["features"]), len(features))
                self.assertTrue(
                    all(node["index"] < width for node in report["layers"][0]["nodes"])
                )
                self.assertTrue(
                    all(
                        edge["source"] < width
                        for edge in report["edges"]
                        if edge["layer"] == 0
                    )
                )
                self.assertTrue(
                    any(row["gradient"] for row in report["features"][width:])
                )

    def test_all_algorithms_include_evidence_and_need_gradients(self):
        """Physical needs and every published source pass finite differences."""
        for kind in KINDS:
            with self.subTest(kind=kind):
                brain = late_brain(kind)
                model = prepare_model(model_snapshot(brain))
                features = [0.4] * observation_inputs(brain.config)
                layout = compact_layout(brain.config)
                result = explain_model(model, features, action="eat")
                # Need conditioning plus local, general and contextual evidence.
                indices = [
                    0,
                    1,
                    layout.names.index("Self ready"),
                    layout.physical_width,
                    layout.physical_width + 9,
                    layout.consequence_start + 4,
                    layout.consequence_start + 5,
                    layout.consequence_start + 4 * len(brain.actions) + 4,
                    layout.consequence_start + 4 * len(brain.actions) + 5,
                ]
                for index in indices:
                    low, high = features[:], features[:]
                    low[index] -= 1e-5
                    high[index] += 1e-5
                    low_score = explain_model(model, low, action="eat")["outputs"][1][
                        "score"
                    ]
                    high_score = explain_model(model, high, action="eat")["outputs"][1][
                        "score"
                    ]
                    self.assertAlmostEqual(
                        (high_score - low_score) / 2e-5,
                        result["features"][index]["gradient"],
                        places=7,
                    )

    def test_invalid_late_archives_are_rejected(self):
        """A saved signature cannot reinterpret incompatible trunk parameters."""
        model = model_snapshot(late_brain("ppo"))
        for key, value in (
            ("policy_inputs", model["signature"]["policy_inputs"] + 1),
            ("late_consequence_version", 2),
            ("late_consequence_version", True),
            ("late_consequence_version", 0),
        ):
            with self.subTest(key=key):
                broken = copy.deepcopy(model)
                broken["signature"][key] = value
                with self.assertRaises(ValueError):
                    prepare_model(broken)
        broken = copy.deepcopy(model)
        broken["late_parameters"][0]["bias"][0] = 0.1
        with self.assertRaises(ValueError):
            prepare_model(broken)
