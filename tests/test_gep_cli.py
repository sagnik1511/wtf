"""Real CLI GEP recordings and shared knowledge preserve Python/C++ arithmetic."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests.native_core_support import _engine, encoded
from wtf.config import load
from wtf.storage.checkpoint_io import read_checkpoint
from wtf.storage.recording import RecordingStore
from wtf.storage.replay_io import load_chunk

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    _engine is not None and getattr(_engine, "lifecycle_version", 0) >= 14,
    "Rebuild capability-14 native GEP engine",
)
class GEPCLIParityTests(unittest.TestCase):
    """Exercise actual artifact writers after multiple episodes and case updates."""

    def test_two_episode_cli_replays_and_shared_banks_match_exactly(self):
        """Include sampled matching evidence, not merely physical world frames."""
        # One bounded experiment validates both real CLI execution paths together.
        # pylint: disable=too-many-locals
        config = load("gep")
        config["world"]["max_steps"] = 20
        config["experiment"].update(runs=2, world_seed_policy="increment")
        config["seed"] = 100
        config["recording"].update(
            frames_per_chunk=5,
            diagnostics_every_steps=1,
            record_activations=True,
        )
        for species in config["species"].values():
            species["initial_population"] = 2
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "gep.json"
            source.write_text(json.dumps(config), encoding="utf-8")
            saved = {}
            for engine in ("python", "cpp"):
                output = workspace / engine
                command = [sys.executable, "-m", "wtf", "run", str(source)]
                command.extend(
                    [
                        "--engine",
                        engine,
                        "--runs",
                        "2",
                        "--steps",
                        "20",
                        "--seed",
                        "100",
                        "--no-progress",
                        "--no-library",
                        "--output",
                        str(output),
                    ]
                )
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                folders = [path for path in output.iterdir() if path.is_dir()]
                self.assertEqual(len(folders), 1)
                folder = folders[0]
                store = RecordingStore(output)
                metadata = store.metadata(folder.name)
                self.assertEqual([row["run"] for row in metadata["runs"]], [1, 2])
                frames = {
                    row["run"]: [
                        frame
                        for index in range(row["chunk_count"])
                        for frame in load_chunk(
                            store.chunk(folder.name, row["run"], index)
                        )
                    ]
                    for row in metadata["runs"]
                }
                self.assertTrue(
                    any(
                        frame.get("diagnostics")
                        for run in frames.values()
                        for frame in run
                    )
                )
                checkpoint = read_checkpoint(folder / "checkpoints/final.bin.xz")
                saved[engine] = frames, checkpoint
            self.assertEqual(encoded(saved["python"][0]), encoded(saved["cpp"][0]))
            self.assertEqual(
                encoded(saved["python"][1]["gep_knowledge"]),
                encoded(saved["cpp"][1]["gep_knowledge"]),
            )
            self.assertEqual(encoded(saved["python"][1]), encoded(saved["cpp"][1]))
