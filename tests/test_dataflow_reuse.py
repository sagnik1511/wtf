"""Bounded replay aggregates and exact native update workspace reuse."""

# Test names and private cache assertions document the ownership contracts.
# pylint: disable=missing-class-docstring,missing-function-docstring,protected-access
# Keep paired reference/native phases together for exact continuation checks.
# pylint: disable=too-many-locals,duplicate-code

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from _build_support import configure_compiler

from tests import test_movement_prefix as prefixes
from tests import test_cpp_augmented_ppo as augmented
from tests.native_core_support import _engine, encoded
from wtf.config import validate
from wtf.learning.brain import Experience
from wtf.learning.brains import create_brain
from wtf.storage.recording import RecordingStore
from wtf.storage.replay_io import load_chunk
from work.benchmark_dataflow import configuration, benchmark


class BenchmarkMethodTests(unittest.TestCase):
    def test_scalar_and_legacy_q_cases_identify_actual_learners(self):
        for kind in ("dqn", "q_network"):
            args = SimpleNamespace(
                source=Path(__file__).resolve().parents[1], case=kind, seed=100, steps=8
            )
            config = configuration(args)
            validate(config)
            actual = {
                config["brains"][spec["brain"]]["type"]
                for spec in config["species"].values()
            }
            self.assertEqual(actual, {kind})

    def test_coastal_and_founder_benchmarks_keep_distinct_measurement_controls(self):
        for case in ("coastal", "genesis", "python_genesis"):
            args = SimpleNamespace(
                source=Path(__file__).resolve().parents[1], case=case, seed=100, steps=8
            )
            config = validate(configuration(args))
            self.assertEqual(config["experiment"]["world_seed_policy"], "fixed")
            self.assertEqual(len(config["species"]), 4)
            self.assertEqual(
                {
                    config["brains"][s["brain"]]["type"]
                    for s in config["species"].values()
                },
                {"a2c"},
            )
            counts = [s["initial_population"] for s in config["species"].values()]
            self.assertEqual(
                counts, [20, 8, 16, 8] if case == "coastal" else [400, 100, 200, 100]
            )
            if case != "coastal":
                self.assertTrue(
                    all(
                        s["spawn"]["mode"] == "random"
                        for s in config["species"].values()
                    )
                )

    def test_benchmark_rejects_mismatched_optional_kernel_backends(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "fixtures/saved/playback/recording.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}")
            args = SimpleNamespace(
                output=root / "report.json",
                fixtures=root / "fixtures",
                baseline=root,
                source=root,
                repeats=1,
                steps=1,
                seed=100,
                cases=["ppo"],
            )
            row = {
                "algorithms": {"animal": "ppo"},
                "state_sha256": "same",
                "replay_sha256": "same",
                "frames": 0,
                "tick": 1,
                "updates": 1,
                "seconds": 1.0,
                "rss_bytes": 100,
            }
            with patch(
                "work.benchmark_dataflow.invoke",
                side_effect=[
                    dict(row, backends={"cpu_kernels": "python"}),
                    dict(row, backends={"cpu_kernels": "native"}),
                ],
            ):
                with self.assertRaisesRegex(AssertionError, "backends mismatch"):
                    benchmark(args)


class AggregateReuseTests(unittest.TestCase):
    def test_shared_prefix_reuses_decodes_and_detaches_both_responses(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = prefixes.MovementPrefixTests().save(
                Path(temporary), prefixes.moving_frames()
            )
            with patch("wtf.storage.recording.load_chunk", wraps=load_chunk) as reader:
                expected = store.movement("example", 1, 3, by_species=True)
                self.assertEqual(reader.call_count, 2)
                events = store.event_counts("example", 1, 3)
                store.movement("example", 1, 3, by_species=True)
                self.assertEqual(reader.call_count, 2)
                expected["counts"][0] = 999
                expected["by_species"]["prey"]["counts"][0] = 999
                events["competitions"] = 999
                actual = store.movement("example", 1, 3, by_species=True)
                self.assertNotEqual(actual["counts"][0], 999)
                self.assertNotEqual(actual["by_species"]["prey"]["counts"][0], 999)
                self.assertEqual(store.event_counts("example", 1, 3)["competitions"], 0)

    def test_earlier_chunk_changes_metadata_and_deletion_invalidate_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = prefixes.MovementPrefixTests().save(root, prefixes.moving_frames())
            store.movement("example", 1, 5)
            first = root / "example/playback/run_0001_chunk_000000.json"
            frames = json.loads(first.read_text())
            frames[1]["events"].append({"kind": "contest_won", "actor": 0, "target": 1})
            first.write_text(json.dumps(frames))
            expected = RecordingStore(root).event_counts("example", 1, 5)
            self.assertEqual(store.event_counts("example", 1, 5), expected)
            store.movement("example", 1, 5)
            manifest = root / "example/playback/recording.json"
            data = json.loads(manifest.read_text())
            data["config"]["world"]["width"] += 1
            manifest.write_text(json.dumps(data))
            self.assertEqual(
                store.movement("example", 1, 5)["width"],
                data["config"]["world"]["width"],
            )
            first.unlink()
            with self.assertRaises(FileNotFoundError):
                store.event_counts("example", 1, 5)

    def test_prefix_payload_entry_caps_and_fixed_size_source_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = prefixes.MovementPrefixTests().save(
                Path(temporary), prefixes.moving_frames()
            )
            for frame in range(6):
                store.movement("example", 1, frame, by_species=True)
                self.assertLessEqual(len(store._prefix_cache), 2)
                self.assertLessEqual(store._prefix_cache_bytes, 256 * 1024)
            before = list(store._prefix_cache)
            with patch("wtf.storage.recording.copy.deepcopy") as copier:
                store._remember_prefix(("large",), {"counts": [0] * 40000}, {})
                copier.assert_not_called()
            self.assertEqual(before, list(store._prefix_cache))
            key = store._prefix_key("example", 1, 5, 2)
            self.assertEqual(len(key), 4)
            self.assertEqual(len(key[-1]), 64)
            self.assertIsInstance(key[-1], str)


@unittest.skipIf(_engine is None, "Optional native engine is not built")
class NativeUpdateReuseTests(unittest.TestCase):
    def test_benchmark_worker_runs_outside_checkout_with_isolated_imports(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(root / "work/benchmark_dataflow.py"),
                    "--worker",
                    "--source",
                    str(root),
                    "--case",
                    "ppo",
                    "--steps",
                    "1",
                ],
                cwd=temporary,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(set(report["algorithms"].values()), {"ppo"})
            self.assertEqual(report["tick"], 1)
            self.assertEqual(len(report["state_sha256"]), 64)

    @unittest.skipUnless(
        sys.platform in ("darwin", "linux"), "AddressSanitizer compiler probe"
    )
    def test_erase_owns_a_key_borrowed_from_the_compacted_object(self):
        with patch.dict(os.environ):
            configure_compiler()
            compiler = shlex.split(os.environ.get("CXX", "c++"))
            if shutil.which(compiler[0]) is None:
                self.skipTest("C++ compiler is unavailable")
            command = compiler + [
                "-std=c++17",
                "-fsanitize=address",
                "-fno-omit-frame-pointer",
                "-I",
                str(Path(__file__).resolve().parents[1]),
            ]
            if sys.platform == "darwin" and os.environ.get("SDKROOT"):
                command += ["-isysroot", os.environ["SDKROOT"]]
            with tempfile.TemporaryDirectory() as temporary:
                source = Path(temporary) / "key.cpp"
                executable = Path(temporary) / "key"
                source.write_text(
                    """#include "wtf/native/core/value.hpp"
#include <cassert>
int main() {
    using namespace wtfcore;
    const std::string a(64, 'a'), b(64, 'b'), c(64, 'c');
    Value value = object({{a, 1}, {b, 2}, {c, 3}});
    value.erase(value.fields().front().first);
    assert(value.fields().size() == 2);
    assert(value.fields()[0].first == b && value.fields()[1].first == c);
}
"""
                )
                compiled = subprocess.run(
                    command + [str(source), "-o", str(executable)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                result = subprocess.run(
                    [str(executable)], capture_output=True, text=True, check=False
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_long_unicode_object_keys_remain_owned_after_native_construction(self):
        # The optional compiled verification API has no Python stub.
        # pylint: disable=c-extension-no-member
        records = [
            {f"temporary input field {i} α": {f"outcome key {i} β": [i, i + 0.25]}}
            for i in range(128)
        ]
        payload = _engine.codec_records(records)
        self.assertEqual(encoded(records), encoded(_engine.codec_decode(payload)))

    def test_large_evidence_rollout_fallback_preserves_weights_biases_and_rng(self):
        c = augmented.config("maskable_ppo", 7, True, True, "both", True, [4, 3])
        c.update(rollout_steps=128, batch_size=17)
        brain = create_brain(c, augmented.ACTIONS, 17, 901)
        handle = augmented.native.create(brain.checkpoint())
        for step in range(128):
            current = augmented.observation(c, step, zero=step % 7 == 0)
            following = augmented.observation(c, step + 1)
            brain.mask = tuple(
                i == 1 or (i + step) % 3 != 0 for i in range(len(augmented.ACTIONS))
            )
            augmented.native.context(handle, {"mask": brain.mask})
            action = brain.choose(current)
            self.assertEqual(action, augmented.native.choose(handle, current, True))
            brain.learn(Experience(current, action, 0.3, following, False, False))
            augmented.native.learn(
                handle, current, action, 0.3, following, False, False
            )
        self.assertGreater(brain.updates, 0)
        self.assertEqual(
            encoded(brain.checkpoint()), encoded(augmented.native.checkpoint(handle))
        )


if __name__ == "__main__":
    unittest.main()
