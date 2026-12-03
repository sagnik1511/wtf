"""Archived GEP memory inference is exact, bounded and read-only."""

# Independent real-recording regressions intentionally repeat archived-query setup.
# pylint: disable=duplicate-code

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wtf.learning.brain import Experience, observation_inputs
from wtf.learning.brains import create_brain, model_snapshot
from wtf.inspection.explainability import explain_model, prepare_model


def template():
    """Small V8 geography-aware non-neural policy."""
    return {
        "type": "gep",
        "observation_version": 8,
        "observation_top_k": 3,
        "observation_actions": ["rest", "turn_left"],
        "discount_factor": 0.95,
        "exploration": {"initial": 0.1, "minimum": 0.01, "decay_per_decision": 0.99},
        "gep": {"capacity": 8, "shared_capacity": 16, "return_horizon": 1},
    }


class GEPExplanationTests(unittest.TestCase):
    """Archive controls must not manufacture gradients or mutate retained cases."""

    def test_predictions_match_private_memory_and_queries_do_not_train(self):
        """The saved bank makes exactly the owning learner's private predictions."""
        config = template()
        brain = create_brain(config, config["observation_actions"], 100, 101)
        features = [0.0] * observation_inputs(config)
        features[0], features[1] = 0.5, 1.0
        brain.learn(Experience(tuple(features), "rest", 3.0, None, True))
        before = copy.deepcopy(brain.checkpoint())
        prepared = prepare_model(model_snapshot(brain))
        with (
            patch.object(
                prepared["gep_brain"], "explain", wraps=prepared["gep_brain"].explain
            ) as matches,
            patch.object(
                prepared["gep_brain"],
                "predict",
                side_effect=AssertionError("Duplicate matching pass"),
            ),
        ):
            report = explain_model(
                prepared, features, mask={"rest": True, "turn_left": False}
            )
            self.assertEqual(matches.call_count, 1)
        self.assertFalse(report["policy"])
        self.assertEqual(report["target"], "rest")
        self.assertEqual(report["layers"], [])
        self.assertEqual(report["edges"], [])
        self.assertEqual(report["top_features"], [])
        self.assertIn("gep", report)
        for row in report["outputs"]:
            self.assertEqual(row["score"], brain.predict(features)[row["action"]])
        changed = features[:]
        changed[0] = 0.9
        explain_model(prepared, changed)
        self.assertEqual(before, brain.checkpoint())
        self.assertEqual(
            report,
            explain_model(prepared, features, mask={"rest": True, "turn_left": False}),
        )
        with self.assertRaises(ValueError):
            explain_model(prepared, features, mask={"rest": False, "turn_left": False})
        with self.assertRaises(ValueError):
            explain_model(prepared, [float("nan")] + features[1:])

    def test_rejects_incompatible_and_nonfinite_archived_cases(self):
        """External memory payloads are validated before inference."""
        config = template()
        brain = create_brain(config, config["observation_actions"], 100, 101)
        features = [0.0] * observation_inputs(config)
        brain.learn(Experience(tuple(features), "rest", 1.0, None, True))
        model = model_snapshot(brain)
        bad = copy.deepcopy(model)
        bad["parameters"]["memory"]["rows"][0]["state"][0] = float("inf")
        with self.assertRaises(ValueError):
            prepare_model(bad)
        bad = copy.deepcopy(model)
        bad["signature"]["inputs"] += 1
        with self.assertRaises(ValueError):
            prepare_model(bad)

    def test_saved_recording_playground_queries_use_private_archive_without_writes(
        self,
    ):
        """The standalone playground can load a real GEP archive and edit inputs."""
        # Keep optional capture machinery off ordinary inference imports.
        # pylint: disable=import-outside-toplevel,too-many-locals
        from wtf.config import load
        from wtf.experiment.runner import Experiment
        from wtf.storage.recording import Recorder, RecordingStore
        from wtf.storage.library import export_champions
        from wtf.inspection.explanations import ExplanationStore

        config = load("gep")
        config["world"]["max_steps"] = 3
        for species in config["species"].values():
            species["initial_population"] = 2
        config["recording"].update(
            encoding="binary",
            compression="xz",
            frames_per_chunk=2,
            diagnostics_every_steps=1,
        )
        experiment = Experiment(config)
        animal = next(iter(experiment.world.animals))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "saved"
            recorder = Recorder(folder, experiment.config, "train")
            recorder.begin_run(experiment)
            while not experiment.finished_run:
                experiment.step()
                recorder.capture(experiment, force=experiment.finished_run)
            recorder.end_run(experiment)
            recorder.close()
            export_champions(experiment, folder / "champions/run_0001.json")
            before = {
                path.relative_to(root): path.read_bytes()
                for path in root.rglob("*")
                if path.is_file()
            }
            store = ExplanationStore(RecordingStore(root))
            baseline = store.explain("saved", 1, 0, animal, criterion="health")
            changed = store.explain(
                "saved",
                1,
                0,
                animal,
                criterion="health",
                overrides=[[0, 0.25], [1, 0.75]],
            )
            self.assertEqual(baseline["algorithm"], "gep")
            self.assertFalse(baseline["policy"])
            self.assertEqual(baseline["gep"]["shared_memory_size"], 0)
            self.assertEqual(changed["features"][0]["value"], 0.25)
            self.assertEqual(changed["features"][1]["value"], 0.75)
            self.assertEqual(baseline["model_revision"], changed["model_revision"])
            self.assertEqual(
                before,
                {
                    path.relative_to(root): path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file()
                },
            )

    def test_scene_diagnostics_store_values_once_and_archive_keeps_named_inputs(self):
        """Static labels are reconstructed for replay; one-off archive reports stay named."""
        # Keep scene-only fixtures local to this scenario.
        # pylint: disable=import-outside-toplevel
        from wtf.config import load
        from wtf.simulation.gep_scene import scene_names

        config = next(iter(load("gep")["brains"].values()))
        self.assertIn("gep_scene", config)
        brain = create_brain(config, config["observation_actions"], 100, 101)
        names = scene_names(config)
        features = [0.0] * len(names)
        sample = brain.diagnostics(features)
        self.assertNotIn("compact_features", sample["gep"])
        self.assertEqual(sample["features"], features)
        report = explain_model(prepare_model(model_snapshot(brain)), features)
        self.assertEqual([row["label"] for row in report["features"]], list(names))
        self.assertEqual(len(report["gep"]["compact_features"]), len(names))
