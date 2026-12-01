"""Fresh forward fields preserve explicit settings and captured circular worlds."""

# Tests inspect persisted engine boundaries and independent model signatures.
# pylint: disable=missing-class-docstring,missing-function-docstring
import copy
import json
from pathlib import Path
import unittest

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_mutation import environment
from tests.test_simulation import config
from wtf.config import fresh_config, load
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment
from wtf.learning.brains import model_signature


class VisionDefaultTests(unittest.TestCase):
    def test_missing_defaults_are_private_and_overrides_are_preserved(self):
        c = config()
        for spec in c["species"].values():
            spec["body"].pop("field_of_view_degrees")
        original = copy.deepcopy(c)
        result = fresh_config(c)
        self.assertEqual(c, original)
        self.assertEqual(fresh_config(result), result)
        for spec in result["species"].values():
            self.assertEqual(
                spec["body"]["field_of_view_degrees"],
                210 if spec["diet"] == "prey" else 150,
            )
        for angle in (150, 180, 210, 360):
            c["species"]["prey"]["body"]["field_of_view_degrees"] = angle
            result = fresh_config(c)
            self.assertEqual(
                result["species"]["prey"]["body"]["field_of_view_degrees"], angle
            )
            self.assertEqual(
                result["species"]["predator"]["body"]["field_of_view_degrees"], 210
            )

    def test_arbitrary_species_names_resolve_defaults_by_diet(self):
        c = config()
        c["species"] = {
            "gazelle": c["species"]["prey"],
            "lynx": c["species"]["predator"],
        }
        for spec in c["species"].values():
            spec["body"].pop("field_of_view_degrees", None)
        resolved = fresh_config(c)
        self.assertEqual(
            resolved["species"]["gazelle"]["body"]["field_of_view_degrees"], 150
        )
        self.assertEqual(
            resolved["species"]["lynx"]["body"]["field_of_view_degrees"], 210
        )

    def test_shipped_presets_are_explicit_and_keep_the_180_comparison(self):
        root = Path(__file__).resolve().parents[1]
        for name in json.loads((root / "packaging_assets.json").read_text()):
            if name.startswith("environments/"):
                c = load(root / name)
                stem = Path(name).stem
                for spec in c["species"].values():
                    wanted = (
                        180
                        if stem == "land_bridge_collective"
                        else (
                            150
                            if stem
                            in {
                                "land_bridge_collective_150",
                                "seaside_150",
                                "seaside_150_v5",
                                "seaside_150_v6",
                                "seaside_150_v7",
                            }
                            else 210 if spec["diet"] in ("prey", "omnivore") else 150
                        )
                    )
                    self.assertEqual(
                        spec["body"]["field_of_view_degrees"], wanted, name
                    )

    def test_circular_and_narrow_fields_keep_brain_shapes(self):
        narrow = config()
        wide = copy.deepcopy(narrow)
        for spec in narrow["species"].values():
            spec["body"].pop("field_of_view_degrees")
        before, after = Experiment(wide), Experiment(narrow)
        for i, brain in before.brains.items():
            self.assertEqual(
                model_signature(brain.config, brain.actions),
                model_signature(after.brains[i].config, after.brains[i].actions),
            )

    def test_exact_old_restore_and_chaining_do_not_gain_a_forward_field(self):
        state = Experiment(config()).checkpoint()
        for spec in state["config"]["species"].values():
            spec["body"].pop("field_of_view_degrees")
        state["world"]["config"] = copy.deepcopy(state["config"])
        reference = Experiment.restore(state)
        native = NativeExperiment.restore(state) if _engine is not None else None
        while not reference.finished_run:
            reference.step()
        if native is not None:
            native.run()
            self.assertEqual(
                encoded(reference.checkpoint()), encoded(native.checkpoint())
            )
        reference.next_run()
        if native is not None:
            native.next_run()
            self.assertEqual(
                encoded(reference.checkpoint()), encoded(native.checkpoint())
            )
        for spec in reference.config["species"].values():
            self.assertNotIn("field_of_view_degrees", spec["body"])

    @unittest.skipUnless(_engine is not None, "Build the optional native engine")
    def test_all_14_native_learners_resolve_and_run_the_same_default(self):
        start = getattr(_engine, "start_native_run")
        for kind in NATIVE_KINDS:
            with self.subTest(kind=kind):
                c = environment(kind)
                c["experiment"].update(runs=1, world_seed_policy="increment")
                for spec in c["species"].values():
                    spec["body"].pop("field_of_view_degrees", None)
                e = Experiment(c)
                raw = start({"config": c, "mode": "train", "initial_models": {}})
                self.assertEqual(encoded(e.checkpoint()), encoded(raw["checkpoint"]))
                native = NativeExperiment(c)
                while not e.done:
                    e.step()
                native.run()
                self.assertEqual(encoded(e.checkpoint()), encoded(native.checkpoint()))
