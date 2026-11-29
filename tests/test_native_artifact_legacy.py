"""Native file recovery preserves historical curation migration contracts."""

# These scenarios intentionally compare complete persisted compatibility boundaries.
# pylint: disable=missing-class-docstring,missing-function-docstring
import copy
import json
from pathlib import Path
import tempfile
import unittest

from tests.native_core_support import encoded
from tests.test_native_artifacts import NATIVE, scenario
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment


@unittest.skipUnless(NATIVE, "Build the native artifact engine")
class NativeArtifactLegacyTests(unittest.TestCase):
    def test_legacy_curation_recovers_like_python_without_fresh_defaults(self):
        for variant in ("missing", "missing_lineage", "legacy_groups"):
            for mode in ("train", "evaluate", "random"):
                with self.subTest(variant=variant, mode=mode):
                    original = Experiment(scenario())
                    original.step()
                    state = original.checkpoint()
                    if variant == "missing":
                        state.pop("champions")
                    if variant in ("missing", "missing_lineage"):
                        state.pop("lineage")
                    if variant == "legacy_groups":
                        state["champions"] = {
                            species: copy.deepcopy(next(iter(groups.values())))
                            for species, groups in state["champions"].items()
                        }
                        # An unsexed historical entry must never establish an
                        # opposite-sex winner by guessing a missing source sex.
                        for entries in state["champions"].values():
                            entries["health"]["source"].pop("sex", None)
                    reference = Experiment.restore(state, mode=mode)
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "legacy.json"
                        path.write_text(json.dumps(state), encoding="utf-8")
                        native = NativeExperiment.restore_file(path, mode=mode)
                    self.assertEqual(
                        encoded(reference.checkpoint()), encoded(native.checkpoint())
                    )
                    while not reference.finished_run:
                        reference.step()
                        native.run(1)
                    self.assertEqual(
                        encoded(reference.checkpoint()), encoded(native.checkpoint())
                    )
                    reference.next_run()
                    native.next_run()
                    self.assertEqual(
                        encoded(reference.checkpoint()), encoded(native.checkpoint())
                    )
