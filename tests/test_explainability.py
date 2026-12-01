"""Archived inference parity, local derivative checks and bounded playback access."""

# Black owns code layout; long literal payloads, URLs and regression names retain
# their exact text.
# pylint: disable=line-too-long


# Test/fixture names and module narratives document the expected behavior.
# pylint: disable=missing-class-docstring,missing-function-docstring

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from wtf.learning.brains import create_brain, model_snapshot
from wtf.config import validate
from wtf.inspection.explainability import prepare_model, explain_model, feature_names
from wtf.inspection.explanations import ExplanationStore
from wtf.storage.library import export_champions
from wtf.storage.recording import Recorder, RecordingStore
from wtf.experiment.runner import Experiment
from tests.test_mutation import KINDS, environment


class InferenceExplanationTests(unittest.TestCase):
    def test_all_algorithms_match_actual_predictions_without_mutation(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                c = validate(environment(kind, 0))
                spec = next(iter(c["species"].values()))
                b = create_brain(
                    c["brains"][spec["brain"]], spec["allowed_actions"], 42, 123
                )
                x = [
                    ((i % 7) - 3) / 7
                    for i in range(
                        b.inputs
                        if kind == "q_network"
                        else (
                            b.network.inputs
                            if hasattr(b.network, "inputs")
                            else b.network.sizes[0]
                        )
                    )
                ]
                before = copy.deepcopy(b.checkpoint())
                expected = b.diagnostics(tuple(x))
                actual = explain_model(
                    prepare_model(model_snapshot(b)),
                    x,
                    mask=expected.get("action_mask"),
                )
                scores = expected.get(
                    "action_probabilities", expected.get("action_values")
                )
                for row in actual["outputs"]:
                    self.assertAlmostEqual(
                        row["score"], scores[row["action"]], places=11
                    )
                self.assertEqual(before, b.checkpoint())
                self.assertLessEqual(
                    len(actual["edges"]), 3 * 32 * len(actual["layers"])
                )
                self.assertTrue(
                    all(len(layer["nodes"]) <= 32 for layer in actual["layers"])
                )
                if kind == "qrdqn":
                    self.assertTrue(
                        all(" q" in n["label"] for n in actual["layers"][-1]["nodes"])
                    )
                    self.assertTrue(
                        any(n["target"] for n in actual["layers"][-1]["nodes"])
                    )
                self.assertEqual(
                    actual["recurrent_reset"], kind in ("recurrent_ppo", "lstm_ppo")
                )
                self.assertEqual(
                    actual["critic_separate"], kind in ("mappo", "trpo", "discrete_sac")
                )

    def test_gradients_match_finite_differences_for_all_algorithms(self):

        # Keep setup, action and assertions together as one regression scenario.
        # pylint: disable=too-many-locals
        # Keep the small synchronous numeric callback adjacent to the expression it
        # parameterizes.
        # pylint: disable=unnecessary-lambda-assignment
        # The callback is consumed synchronously within this iteration; it never
        # escapes the loop.
        # pylint: disable=cell-var-from-loop

        for kind in KINDS:
            with self.subTest(kind=kind):
                e = Experiment(environment(kind, 0))
                i = next(iter(e.brains))
                b = e.brains[i]
                model = prepare_model(model_snapshot(b))
                x = list(e.observations[i])
                r = explain_model(
                    model,
                    x,
                    mask=getattr(b, "mask", None) and dict(zip(b.actions, b.mask)),
                )
                action = r["target"]
                for feature in (0, 1, 7, len(x) - 1):
                    lo = x[:]
                    hi = x[:]
                    lo[feature] -= 1e-5
                    hi[feature] += 1e-5
                    # Mask is held fixed for the derivative, including on masked PPO.
                    mask = dict(zip(b.actions, b.mask)) if hasattr(b, "mask") else None
                    a = explain_model(model, lo, action, mask)
                    z = explain_model(model, hi, action, mask)
                    score = lambda v: next(
                        row["score"] for row in v["outputs"] if row["action"] == action
                    )
                    self.assertAlmostEqual(
                        (score(z) - score(a)) / 2e-5,
                        r["features"][feature]["gradient"],
                        places=7,
                    )

    def test_feature_names_and_masked_action_have_explicit_semantics(self):
        for version, width in ((1, 20), (2, 32), (3, 42), (4, 45), (5, 48)):
            self.assertEqual(
                len(
                    feature_names(
                        {"observation_version": version, "observation_top_k": 3}
                    )
                ),
                width + 24,
            )
        e = Experiment(environment("maskable_ppo", 0))
        b = next(iter(e.brains.values()))
        model = prepare_model(model_snapshot(b))
        x = list(next(iter(e.observations.values())))
        mask = {a: True for a in b.actions}
        mask[b.actions[0]] = False
        result = explain_model(model, x, b.actions[0], mask)
        self.assertEqual(result["outputs"][0]["score"], 0)
        self.assertTrue(all(row["gradient"] == 0 for row in result["features"]))
        x[0] = float("nan")
        with self.assertRaises(ValueError):
            explain_model(model, x)


class ExplanationStoreTests(unittest.TestCase):
    def fixture(self, root):

        # This self-contained regression intentionally repeats reference/setup data.
        # pylint: disable=duplicate-code

        c = environment("ppo", 0)
        c["world"]["max_steps"] = 3
        c["recording"].update(
            encoding="binary",
            compression="xz",
            frames_per_chunk=2,
            diagnostics_every_steps=2,
        )
        e = Experiment(c)
        folder = root / "saved"
        r = Recorder(folder, e.config, "train")
        r.begin_run(e)
        animal = next(iter(e.world.animals))
        while not e.finished_run:
            e.step()
            r.capture(e, force=e.finished_run)
        r.end_run(e)
        r.close()
        export_champions(e, folder / "champions/run_0001.json")
        return e, animal, folder

    def test_bounded_context_and_shared_weight_cache_across_criteria_and_what_if(self):

        # Keep imports lazy so optional tools and training dependencies load only on
        # this path.
        # pylint: disable=import-outside-toplevel

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            e, animal, _ = self.fixture(root)
            files_before = {
                p.relative_to(root): p.read_bytes()
                for p in root.rglob("*")
                if p.is_file()
            }
            store = ExplanationStore(RecordingStore(root))
            from wtf.inspection.explanations import load_chunk, read_model

            with (
                patch(
                    "wtf.inspection.explanations.load_chunk", wraps=load_chunk
                ) as chunks,
                patch(
                    "wtf.inspection.explanations.read_model", wraps=read_model
                ) as models,
            ):
                first = store.explain("saved", 1, 0, animal, criterion="health")
                again = store.explain(
                    "saved", 1, 0, animal, criterion="health", feature=0, value=0.25
                )
                self.assertEqual(chunks.call_count, 1)
                self.assertEqual(models.call_count, 1)
                self.assertEqual(
                    first["features"][0]["value"],
                    e.config["species"][first["species"]]["body"]["initial_energy"]
                    / e.config["species"][first["species"]]["body"]["max_energy"],
                )
                self.assertEqual(again["features"][0]["value"], 0.25)
                self.assertIsNotNone(again["intervention"])
                for frame in (1, 2, 3):
                    store.explain("saved", 1, frame, animal)
            self.assertLessEqual(len(store.contexts), 2)
            self.assertLessEqual(len(store.models), 2)
            self.assertLessEqual(
                sum(m["parameters"] for m in store.models.values()), 1_000_000
            )
            self.assertNotIn("parameters", first["source"])
            json.dumps(first, allow_nan=False)
            self.assertEqual(
                files_before,
                {
                    p.relative_to(root): p.read_bytes()
                    for p in root.rglob("*")
                    if p.is_file()
                },
            )

    def test_multi_input_draft_is_independent_and_validated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, animal, _ = self.fixture(root)
            store = ExplanationStore(RecordingStore(root))
            baseline = store.explain("saved", 1, 0, animal)
            edited = store.explain(
                "saved", 1, 0, animal, overrides=[[0, 0.25], [1, 0.5]]
            )
            self.assertEqual([r["value"] for r in edited["features"][:2]], [0.25, 0.5])
            self.assertEqual(len(edited["intervention"]["overrides"]), 2)
            self.assertEqual(
                edited["recorded_predictions"], baseline["recorded_predictions"]
            )
            self.assertEqual(store.explain("saved", 1, 0, animal), baseline)
            for overrides in (
                {"0": 1},
                [[0, 1], [0, 0]],
                [[True, 0]],
                [[0, True]],
                [[0, float("nan")]],
                [[0, 10**400]],
                [[9999, 0]],
                [[0]],
                [[0, 2]],
            ):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    store.explain("saved", 1, 0, animal, overrides=overrides)
            with self.assertRaises(ValueError):
                store.explain("saved", 1, 0, animal, overrides=[], feature=0, value=0)
            self.assertEqual(
                store.explain("saved", 1, 0, animal, overrides=[]), baseline
            )

    def test_expected_revision_rejects_changed_pooled_and_inline_models(self):
        # Keep artifact publication, guarded inference and legacy recovery together.
        # pylint: disable=too-many-locals,import-outside-toplevel
        from wtf.storage.model_io import (
            read_model,
            write_model,
            publish_models,
            model_path,
        )

        for inline in (False, True):
            with self.subTest(inline=inline), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, animal, run = self.fixture(root)
                store = ExplanationStore(RecordingStore(root))
                first = store.explain("saved", 1, 0, animal, criterion="health")
                path = (
                    run
                    / "champions/run_0001"
                    / first["species"]
                    / first["sex"]
                    / "health.json"
                )
                artifact = json.loads(path.read_text())
                model = read_model(path, artifact["model"])
                pool = model_path(path, artifact["model"]).parent
                if inline:
                    artifact.update(brain_artifact_version=2, model=model)
                    path.write_text(json.dumps(artifact))
                baseline = store.explain("saved", 1, 0, animal, criterion="health")
                revision = baseline["model_revision"]
                self.assertEqual(len(revision), 64)
                # Evidence edits keep the same loaded model and private baseline.
                edited = store.explain(
                    "saved",
                    1,
                    0,
                    animal,
                    criterion="health",
                    overrides=[[0, 0.25]],
                    model_revision=revision,
                )
                self.assertEqual(edited["model_revision"], revision)
                self.assertEqual(
                    store.explain("saved", 1, 0, animal, criterion="health"), baseline
                )
                model["parameters"][-1]["bias"][0] += 0.25
                if inline:
                    artifact["model"] = model
                else:
                    staging = root / "staging"
                    artifact["model"] = write_model(model, staging, pool)
                    publish_models(staging, pool)
                path.write_text(json.dumps(artifact))
                with patch("wtf.inspection.explanations.explain_model") as inference:
                    with self.assertRaisesRegex(ValueError, "Reload brain"):
                        store.explain(
                            "saved",
                            1,
                            0,
                            animal,
                            criterion="health",
                            overrides=[[0, 0.25]],
                            model_revision=revision,
                        )
                    inference.assert_not_called()
                fresh = store.explain("saved", 1, 0, animal, criterion="health")
                self.assertNotEqual(fresh["model_revision"], revision)
                self.assertNotEqual(fresh["outputs"], baseline["outputs"])
                self.assertEqual(
                    fresh["features"][0]["value"], baseline["features"][0]["value"]
                )
                for invalid in (True, "", "invalid", "a" * 63, "A" * 64):
                    with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                        store.explain("saved", 1, 0, animal, model_revision=invalid)

    def test_missing_archives_invalid_queries_paths_and_absent_animals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, animal, run = self.fixture(root)
            store = ExplanationStore(RecordingStore(root))
            for kwargs in (
                {"frame": -1},
                {"animal": 99999},
                {"criterion": "unknown"},
                {"feature": 0, "value": float("nan")},
                {"action": "fly"},
            ):
                args = {"recording_id": "saved", "run": 1, "frame": 0, "animal": animal}
                args.update(kwargs)
                with self.assertRaises(ValueError):
                    store.explain(**args)
            index = run / "champions/run_0001.json"
            data = json.loads(index.read_text())
            data["model_directory"] = "../../../outside"
            index.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                store.explain("saved", 1, 0, animal)
            index.unlink()
            with self.assertRaisesRegex(ValueError, "No saved champions"):
                store.explain("saved", 1, 0, animal)


class ExplanationAPITests(unittest.TestCase):
    def test_http_endpoint_and_read_only_boundary(self):

        # Keep setup, action and assertions together as one regression scenario.
        # pylint: disable=too-many-locals
        # Keep imports lazy so optional tools and training dependencies load only on
        # this path.
        # pylint: disable=import-outside-toplevel
        # The server spans the request/test lifecycle and is closed by the existing
        # teardown/finally path.
        # pylint: disable=consider-using-with

        import threading
        from http.server import ThreadingHTTPServer
        from urllib.error import HTTPError
        from urllib.request import urlopen
        from wtf.server import State, make_handler

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, animal, _ = ExplanationStoreTests().fixture(root)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(State(root)))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}/api/recordings/saved/runs/1/explain/{animal}/0"
            try:
                with urlopen(base) as response:
                    result = json.load(response)
                self.assertEqual(result["animal"], animal)
                self.assertEqual(result["diagnostic_tick"], 0)
                with urlopen(
                    base
                    + "?overrides=[[0,0.25]]&model_revision="
                    + result["model_revision"]
                ) as response:
                    self.assertEqual(
                        json.load(response)["model_revision"], result["model_revision"]
                    )
                with self.assertRaises(HTTPError) as stale:
                    urlopen(base + "?overrides=[[0,0.25]]&model_revision=" + "0" * 64)
                self.assertEqual(stale.exception.code, 400)
                with urlopen(base + "?feature=0&value=0.25") as response:
                    self.assertEqual(json.load(response)["features"][0]["value"], 0.25)
                with urlopen(
                    base + "?overrides=%5B%5B0%2C0.4%5D%2C%5B1%2C0.6%5D%5D"
                ) as response:
                    edited = json.load(response)
                    self.assertEqual(edited["features"][0]["value"], 0.4)
                    self.assertEqual(edited["features"][1]["value"], 0.6)
                with urlopen(
                    base.replace(
                        "/api/recordings/saved/runs/1/explain/" + str(animal) + "/0",
                        "/playground.html",
                    )
                ) as response:
                    self.assertIn(b"Brain playground", response.read())
                for query in (
                    "?overrides=%5B%5B0%2C2%5D%5D",
                    "?overrides=not-json",
                    "?overrides=null",
                    "?overrides=" + "[" * 1100 + "]" * 1100,
                    "?model_revision=invalid",
                    "?overrides=%5B%5D&feature=0&value=0",
                    "?feature=0&value=nan",
                    "?criterion=../../x",
                    "?action=eat&action=rest",
                ):
                    with self.assertRaises(HTTPError) as error:
                        urlopen(base + query)
                    self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)

    def test_large_numeric_draft_fits_read_only_get_transport(self):
        # A bounded local handler proves the URL fits before model lookup occurs.
        # pylint: disable=import-outside-toplevel,consider-using-with
        import threading
        from http.server import ThreadingHTTPServer
        from types import SimpleNamespace
        from urllib.request import urlopen
        from wtf.server import make_handler

        edits = [[i, 0.1234567890123456] for i in range(2048)]
        calls = []

        def explain(*args, overrides=None, **kwargs):
            calls.append((args, overrides, kwargs))
            return {"count": len(overrides)}

        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_handler(
                SimpleNamespace(explanations=SimpleNamespace(explain=explain))
            ),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            path = "/api/recordings/saved/runs/1/explain/0/0?overrides=" + json.dumps(
                edits, separators=(",", ":")
            )
            with urlopen(f"http://127.0.0.1:{server.server_port}" + path) as response:
                self.assertEqual(json.load(response)["count"], 2048)
            self.assertEqual(calls[0][1], edits)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_server_analysis_does_not_import_live_brains_or_world(self):

        # Keep imports lazy so optional tools and training dependencies load only on
        # this path.
        # pylint: disable=import-outside-toplevel

        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable,
                "-c",
                "import wtf.server, sys; assert not {'wtf.experiment.runner','wtf.learning.brains','wtf.learning.brain','wtf.simulation.world','wtf.learning.ppo'} & set(sys.modules)",
            ],
            check=True,
        )


class ExplanationCacheContractTests(unittest.TestCase):
    def test_repeated_drafts_reuse_bounded_headers_without_retaining_inline_weights(
        self,
    ):
        # Keep the cache/reference comparison and its two archive formats together.
        # pylint: disable=too-many-locals,import-outside-toplevel
        from wtf.storage.model_io import read_model

        for inline in (False, True):
            with self.subTest(inline=inline), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                _, animal, run = ExplanationStoreTests().fixture(root)
                store = ExplanationStore(RecordingStore(root))
                first = store.explain("saved", 1, 0, animal, criterion="health")
                path = (
                    run
                    / "champions/run_0001"
                    / first["species"]
                    / first["sex"]
                    / "health.json"
                ).resolve()
                if inline:
                    artifact = json.loads(path.read_text())
                    artifact["model"] = read_model(path, artifact["model"])
                    artifact["brain_artifact_version"] = 2
                    path.write_text(json.dumps(artifact))
                store = ExplanationStore(RecordingStore(root))
                reads = []
                original_read = Path.read_text

                def read(target, *args, **kwargs):
                    # The scoped mock is consumed synchronously within this format.
                    # pylint: disable=cell-var-from-loop
                    if target == path:
                        reads.append(target)
                    return original_read(target, *args, **kwargs)

                with patch.object(Path, "read_text", read):
                    baseline = store.explain("saved", 1, 0, animal, criterion="health")
                    baseline["source"]["species"] = "caller mutation"
                    for value in (0.1, 0.2, 0.3, 0.4):
                        cached = store.explain(
                            "saved",
                            1,
                            0,
                            animal,
                            criterion="health",
                            overrides=[[0, value]],
                        )
                        self.assertEqual(cached["source"]["species"], first["species"])
                    self.assertEqual(len(reads), 1)
                    store.artifacts.clear()
                    reference = store.explain(
                        "saved", 1, 0, animal, criterion="health", overrides=[[0, 0.4]]
                    )
                    self.assertEqual(cached, reference)
                    self.assertEqual(len(reads), 2)
                    # Artifact entries do not keep evicted prepared models alive.
                    store.models.clear()
                    reloaded = store.explain(
                        "saved", 1, 0, animal, criterion="health", overrides=[[0, 0.4]]
                    )
                    self.assertEqual(reloaded, reference)
                    self.assertEqual(len(reads), 3)
                self.assertLessEqual(len(store.artifacts), 2)
                for header, pointer, key in store.artifacts.values():
                    self.assertNotIn("model", header)
                    self.assertIn(key, store.models)
                    self.assertEqual(pointer is None, inline)
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    store.explain("saved", 1, 0, animal, criterion="health")

    def test_header_cache_reloads_metadata_and_skips_large_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, animal, run = ExplanationStoreTests().fixture(root)
            store = ExplanationStore(RecordingStore(root))
            first = store.explain("saved", 1, 0, animal, criterion="health")
            directory = run / "champions/run_0001" / first["species"] / first["sex"]
            path = directory / "health.json"
            artifact = json.loads(path.read_text())
            artifact["model_generation"] = 123
            path.write_text(json.dumps(artifact))
            fresh = store.explain("saved", 1, 0, animal, criterion="health")
            self.assertEqual(fresh["model_generation"], 123)
            self.assertEqual(fresh["outputs"], first["outputs"])
            for criterion in ("food", "kills", "lifespan"):
                store.explain("saved", 1, 0, animal, criterion=criterion)
            self.assertEqual(len(store.artifacts), 2)
            store.artifacts.clear()
            artifact["source"]["description"] = "x" * 65536
            path.write_text(json.dumps(artifact))
            oversized = store.explain("saved", 1, 0, animal, criterion="health")
            self.assertEqual(oversized["source"], artifact["source"])
            self.assertFalse(store.artifacts)

    def test_blob_dedup_freshness_and_legacy_inline_weights(self):

        # Keep setup, action and assertions together as one regression scenario.
        # pylint: disable=too-many-locals
        # Keep imports lazy so optional tools and training dependencies load only on
        # this path.
        # pylint: disable=import-outside-toplevel

        import os
        from wtf.storage.model_io import read_model, model_path

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, animal, run = ExplanationStoreTests().fixture(root)
            store = ExplanationStore(RecordingStore(root))
            first = store.explain("saved", 1, 0, animal, criterion="health")
            directory = run / "champions/run_0001" / first["species"] / first["sex"]
            health = directory / "health.json"
            food = directory / "food.json"
            artifact = json.loads(health.read_text())
            other = json.loads(food.read_text())
            other["model"] = artifact["model"]
            food.write_text(json.dumps(other))
            with patch(
                "wtf.inspection.explanations.read_model", wraps=read_model
            ) as read:
                store.explain("saved", 1, 0, animal, criterion="food")
                self.assertEqual(read.call_count, 0)
                blob = model_path(health, artifact["model"])
                stat = blob.stat()
                os.utime(blob, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
                store.explain("saved", 1, 0, animal, criterion="health")
                self.assertEqual(read.call_count, 1)
            inline = read_model(health, artifact["model"])
            artifact.update(brain_artifact_version=2, model=inline)
            health.write_text(json.dumps(artifact))
            result = store.explain("saved", 1, 1, animal, criterion="health")
            self.assertEqual(result["diagnostic_tick"], 0)
            self.assertEqual(result["outputs"], first["outputs"])
            self.assertEqual(store.explain("saved", 1, 2, animal)["diagnostic_tick"], 2)

    def test_deep_top_k_version_four_archives_match_all_nine_algorithms(self):
        for kind in KINDS:
            with self.subTest(kind=kind):
                c = environment(kind, 0)
                for b in c["brains"].values():
                    b.update(observation_version=4, observation_top_k=3)
                    if b["type"] != "q_network":
                        b.setdefault("network", {})["hidden_layers"] = [8, 4]
                e = Experiment(c)
                i = next(iter(e.brains))
                b = e.brains[i]
                x = tuple(e.observations[i])
                d = b.diagnostics(x)
                result = explain_model(
                    prepare_model(model_snapshot(b)), list(x), mask=d.get("action_mask")
                )
                scores = d.get("action_probabilities", d.get("action_values"))
                for row in result["outputs"]:
                    self.assertAlmostEqual(
                        row["score"], scores[row["action"]], places=11
                    )
