"""Native-owned artifact IO stays compatible without Python projections."""

# Exact persisted state, optional native probes and fixture controls are deliberate.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access,c-extension-no-member
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import sys
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

from tests.native_core_support import _engine, encoded, NATIVE_KINDS
from tests.test_simulation import config
from tests.test_mutation import environment
from wtf.cli import main, run_experiment
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment
from wtf.storage.binary_io import RecordWriter
from wtf.storage.checkpoint_io import read_checkpoint
from wtf.storage.library import load_initial_models, read_artifact
from wtf.storage.recording import Recorder, settings
from wtf.storage.replay_codec import DeltaEncoder
from wtf.storage.replay_io import load_chunk

NATIVE = _engine is not None and hasattr(_engine, "artifact_begin")


def scenario(kind="q_network"):
    c = config() if kind == "q_network" else environment(kind)
    c["world"]["max_steps"] = 14
    c["experiment"].update(
        runs=2, world_seed_policy="increment", checkpoint_every_runs=1
    )
    c["recording"].update(
        encoding="binary",
        compression="xz",
        frames_per_chunk=5,
        diagnostics_every_steps=3,
        record_activations=True,
    )
    return c


# Fixture exposes independent artifact controls for the differential matrix.
# pylint: disable-next=too-many-arguments
def drive(
    native,
    folder,
    *,
    recording=None,
    checkpoint_format="binary",
    save_brains=False,
    storage=None,
):
    status = native.begin_artifacts(
        folder,
        recording=recording,
        checkpoint_format=checkpoint_format,
        save_brains=save_brains,
        storage_options=storage,
    )
    while not status["done"]:
        status = native.advance_artifacts(7)
    native.close_artifacts(completed=True)
    return status


def python_artifacts(c, folder, checkpoint_format="binary"):
    folder.mkdir()
    (folder / "checkpoints").mkdir()
    e = Experiment(copy.deepcopy(c))
    options = settings(c)
    recorder = Recorder(folder, e.config, e.mode) if options["enabled"] else None

    def save(name, value):
        (folder / name).write_text(json.dumps(value), encoding="utf-8")

    run_experiment(
        e,
        folder,
        save,
        recorder,
        save_brains=False,
        checkpoint_format=checkpoint_format,
        storage_options=c["experiment"],
    )
    if recorder:
        recorder.close()
    return e


def replay(folder):
    path = folder / "playback/recording.json"
    if not path.exists():
        return None, {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    data = {
        p.name: load_chunk(p)
        for p in (folder / "playback").iterdir()
        if "_chunk_" in p.name
    }
    return manifest, data


@unittest.skipUnless(NATIVE, "Build the native artifact engine")
class NativeArtifactTests(unittest.TestCase):
    def test_all_14_models_write_compatible_final_recovery_without_python_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            for kind in NATIVE_KINDS:
                with self.subTest(kind=kind):
                    c = scenario(kind)
                    reference = Experiment(copy.deepcopy(c))
                    while not reference.done:
                        reference.step()
                    native = NativeExperiment(copy.deepcopy(c))
                    with (
                        patch.object(
                            NativeExperiment,
                            "to_python",
                            side_effect=AssertionError("projection"),
                        ),
                        patch.object(
                            Experiment,
                            "restore",
                            side_effect=AssertionError("Python restore"),
                        ),
                    ):
                        drive(
                            native, Path(temporary) / kind, recording={"enabled": False}
                        )
                    saved = read_checkpoint(
                        Path(temporary) / kind / "checkpoints/final.bin.xz"
                    )
                    self.assertEqual(encoded(reference.checkpoint()), encoded(saved))
                    self.assertEqual(encoded(native.checkpoint()), encoded(saved))

    def test_replay_and_metrics_equal_reference_across_formats_profiles_and_last_episodes(
        self,
    ):
        cases = [
            ("binary", "xz", "full", -1),
            ("delta", "gzip", "full", 1),
            ("snapshot", "none", "compact", -1),
            ("binary", "xz", "training-only", -1),
            ("binary", "xz", "full", 0),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for index, (encoding, compression, profile, last) in enumerate(cases):
                with self.subTest(case=index):
                    c = scenario()
                    c["recording"].update(
                        encoding=encoding,
                        compression=compression,
                        profile=profile,
                        record_last_episodes=last,
                    )
                    root = Path(temporary) / str(index)
                    root.mkdir()
                    expected = python_artifacts(c, root / "python")
                    native = NativeExperiment(copy.deepcopy(c))
                    drive(native, root / "native")
                    self.assertEqual(
                        encoded(expected.checkpoint()),
                        encoded(
                            read_checkpoint(root / "native/checkpoints/final.bin.xz")
                        ),
                    )
                    a, b = replay(root / "python"), replay(root / "native")
                    self.assertEqual(a, b)

                    def metric_rows(path):
                        with path.open(newline="", encoding="utf-8") as stream:
                            return list(csv.DictReader(stream))

                    self.assertEqual(
                        metric_rows(root / "python/metrics.csv"),
                        metric_rows(root / "native/metrics.csv"),
                    )

    def test_checkpoint_formats_shared_metadata_and_native_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            for fmt, suffix, shared in (
                ("json", ".json", False),
                ("compact", ".json.gz", False),
                ("binary", ".bin.xz", False),
                ("binary", ".bin.xz", True),
            ):
                with self.subTest(format=fmt, shared=shared):
                    c = scenario()
                    n = NativeExperiment(c)
                    n.run(5)
                    path = Path(temporary) / f"{fmt}{shared}" / ("saved" + suffix)
                    path.parent.mkdir()
                    n.write_checkpoint(path, shared_metadata=shared)
                    saved = read_checkpoint(path)
                    self.assertEqual(encoded(n.checkpoint()), encoded(saved))
                    restored = NativeExperiment.restore_file(path)
                    python = Experiment.restore(saved)
                    self.assertEqual(
                        encoded(restored.checkpoint()), encoded(python.checkpoint())
                    )
                    restored.run()
                    while not python.finished_run:
                        python.step()
                    self.assertEqual(
                        encoded(restored.checkpoint()), encoded(python.checkpoint())
                    )

    def test_portable_champions_periodic_best_retention_and_native_warm_start(self):
        with tempfile.TemporaryDirectory() as temporary:
            c = scenario()
            c["experiment"].update(
                checkpoint_every_steps=4,
                checkpoint_keep_last=2,
                brain_save_every_steps=4,
                brain_keep_last=2,
            )
            n = NativeExperiment(c)
            folder = Path(temporary) / "native"
            drive(n, folder, recording={"enabled": False}, save_brains=True)
            self.assertEqual(len(list((folder / "checkpoints").glob("*.bin.xz"))), 2)
            self.assertLessEqual(
                len(list((folder / "champions/steps").glob("step_*.json"))), 2
            )
            for index in (folder / "champions").glob("run_*.json"):
                data = json.loads(index.read_text(encoding="utf-8"))
                for entry in data["entries"]:
                    path = index.with_suffix("") / entry["file"]
                    self.assertIn("model", read_artifact(path))
            warm = copy.deepcopy(c)
            for species in warm["species"]:
                warm["species"][species]["initial_brains"] = {
                    sex: {
                        "path": str(
                            folder / f"champions/run_0002/{species}/{sex}/lifespan.json"
                        )
                    }
                    for sex in ("female", "male")
                    if (
                        folder / f"champions/run_0002/{species}/{sex}/lifespan.json"
                    ).exists()
                }
            expected = load_initial_models(warm)
            with patch(
                "wtf.storage.library.load_initial_models",
                side_effect=AssertionError("Python weights"),
            ):
                loaded = NativeExperiment(warm)
            self.assertEqual(
                encoded(loaded.checkpoint()["initial_models"]), encoded(expected)
            )

    def test_file_ownership_and_interrupted_recording(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "out"
            n = NativeExperiment(scenario())
            n.begin_artifacts(folder)
            n.advance_artifacts(3)
            n.close_artifacts(completed=False)
            manifest = json.loads(
                (folder / "playback/recording.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(len(replay(folder)[1]), 1)
            with self.assertRaises(ValueError):
                NativeExperiment(scenario()).begin_artifacts(folder)
            self.assertEqual(
                json.loads(
                    (folder / "playback/recording.json").read_text(encoding="utf-8")
                ),
                manifest,
            )

    def test_binary_and_delta_keep_uint64_counters_and_signed_zeros(self):
        values = [
            {"counter": 2**63 + 17, "values": [0.0, -0.0, 1.0, 1.5], "name": "é🐾"},
            [0, 255, 256, 65536],
            [-(2**63), 2**64 - 1],
        ]
        sink = io.BytesIO()
        writer = RecordWriter(sink)
        for value in values:
            writer.write(value)
        self.assertEqual(_engine.codec_records(values), sink.getvalue())
        self.assertEqual(
            encoded(_engine.codec_decode(sink.getvalue())), encoded(values)
        )
        first = {
            "tick": 0,
            "total_updates": 2**53,
            "animals": [],
            "resources": [],
            "events": [],
        }
        second = {**first, "tick": 1, "total_updates": 2**53 + 1}
        encoder = DeltaEncoder()
        encoder.encode(first)
        self.assertEqual(_engine.delta_frame(first, second), encoder.encode(second))

    def test_cli_fresh_and_resume_never_construct_python_artifact_owners(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            c = scenario("ppo")
            config_path = root / "test.json"
            config_path.write_text(json.dumps(c), encoding="utf-8")
            partial = NativeExperiment(copy.deepcopy(c))
            partial.run(5)
            saved = root / "resume.bin.xz"
            partial.write_checkpoint(saved)
            for arguments in ([str(config_path)], ["--resume", str(saved)]):
                with self.subTest(arguments=arguments):
                    argv = [
                        "wtf",
                        *arguments,
                        "--engine",
                        "cpp",
                        "--no-library",
                        "--output",
                        str(root / "results"),
                    ]
                    with (
                        patch.object(sys, "argv", argv),
                        redirect_stdout(io.StringIO()),
                        patch.object(
                            Experiment,
                            "restore",
                            side_effect=AssertionError("Python restore"),
                        ),
                        patch.object(
                            Recorder,
                            "__init__",
                            side_effect=AssertionError("Python recorder"),
                        ),
                        patch.object(
                            NativeExperiment,
                            "to_python",
                            side_effect=AssertionError("Python projection"),
                        ),
                    ):
                        folder = main()
                    final = read_checkpoint(folder / "checkpoints/final.bin.xz")
                    expected = (
                        Experiment(copy.deepcopy(c))
                        if len(arguments) == 1
                        else Experiment.restore(read_checkpoint(saved))
                    )
                    while not expected.done:
                        expected.step()
                    self.assertEqual(encoded(expected.checkpoint()), encoded(final))
                    self.assertFalse(list(folder.rglob("*.jsonl")))

    def test_early_stop_and_frozen_evaluation_preserve_checkpoint_contract(self):
        # The shared fixture fixes a deterministic plateau across episodes.
        # pylint: disable-next=import-outside-toplevel
        from tests.test_early_stopping import settings as plateau_settings

        with tempfile.TemporaryDirectory() as temporary:
            for mode in ("train", "evaluate", "random"):
                with self.subTest(mode=mode):
                    c = plateau_settings()
                    c["recording"]["enabled"] = False
                    reference = Experiment(copy.deepcopy(c), mode)
                    native = NativeExperiment(
                        copy.deepcopy(c),
                        mode,
                        freeze_evaluation_brains=mode == "evaluate",
                    )
                    reference.freeze_evaluation_brains = mode == "evaluate"
                    while not reference.done:
                        reference.step()
                    folder = Path(temporary) / mode
                    status = drive(native, folder)
                    self.assertTrue(status["done"])
                    self.assertTrue(native.done)
                    self.assertEqual(
                        encoded(reference.checkpoint()),
                        encoded(read_checkpoint(folder / "checkpoints/final.bin.xz")),
                    )
                    if reference.early_stopping.stopped:
                        self.assertTrue((folder / "early_stopping.json").exists())

    def test_active_job_rejects_unrecorded_execution_and_keeps_queries(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "out"
            n = NativeExperiment(scenario())
            n.begin_artifacts(folder, save_brains=False)
            before = encoded(n.checkpoint())
            for steps, path in ((1, None), (None, None), (0, folder / "bad.jsonl")):
                with self.subTest(steps=steps, path=path):
                    with self.assertRaisesRegex(
                        ValueError, "Artifact job owns execution"
                    ):
                        n.run(steps, capture_path=path)
                    self.assertEqual(before, encoded(n.checkpoint()))
            n.run(0)
            status = n.advance_artifacts(7)
            while not status["done"]:
                status = n.advance_artifacts(7)
            n.close_artifacts(completed=True)
            self.assertFalse((folder / "bad.jsonl").exists())
            self.assertEqual(
                sum(len(chunk) for chunk in replay(folder)[1].values()), 30
            )

    def test_compressed_checkpoint_truncation_is_not_silently_restored(self):
        with tempfile.TemporaryDirectory() as temporary:
            n = NativeExperiment(scenario())
            for suffix in (".bin", ".bin.gz", ".bin.xz"):
                with self.subTest(suffix=suffix):
                    path = Path(temporary) / ("checkpoint" + suffix)
                    n.write_checkpoint(path)
                    good = path.read_bytes()
                    for removed in (1, 8, 16):
                        path.write_bytes(good[:-removed])
                        with self.assertRaises(ValueError):
                            NativeExperiment.restore_file(path)
