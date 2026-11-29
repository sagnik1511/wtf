"""Verify installed native PPO execution and Python querying outside a checkout."""

import json
from pathlib import Path
import tempfile

import wtf
from wtf import load_config
from wtf.experiment.runner import Experiment
from wtf.experiment.native import NativeExperiment
from wtf.storage.checkpoint_io import read_checkpoint
from wtf.storage.replay_io import load_chunk


def main():
    """Compare a small matched installed run without creating result artifacts."""
    for name, expected in (
        ("Experiment", Experiment),
        ("NativeExperiment", NativeExperiment),
    ):
        assert getattr(wtf, name) is expected
    config = load_config("ppo")
    config["seed"] = 100
    config["world"]["max_steps"] = 16
    config["experiment"].update(runs=1, world_seed_policy="fixed")
    reference = Experiment(config)
    native = NativeExperiment.from_experiment(reference)
    native.run()
    while not reference.done:
        reference.step()
    expected = json.dumps(reference.checkpoint(), sort_keys=True)
    if json.dumps(native.checkpoint(), sort_keys=True) != expected:
        raise AssertionError("Installed C++ episode diverged from the Python reference")
    if json.dumps(native.query().checkpoint(), sort_keys=True) != expected:
        raise AssertionError(
            "Installed native checkpoint did not restore through Python"
        )
    with tempfile.TemporaryDirectory(prefix="wtf-installed-artifacts-") as temporary:
        folder = Path(temporary) / "run"
        job = NativeExperiment(config)
        report = job.begin_artifacts(folder, save_brains=False)
        completed = False
        try:
            while not report["done"]:
                report = job.advance_artifacts(7)
            completed = True
        finally:
            job.close_artifacts(completed=completed)
        checkpoint = folder / "checkpoints/final.bin.xz"
        if json.dumps(read_checkpoint(checkpoint), sort_keys=True) != expected:
            raise AssertionError("Installed native writer changed checkpoint state")
        restored = NativeExperiment.restore_file(checkpoint)
        if json.dumps(restored.checkpoint(), sort_keys=True) != expected:
            raise AssertionError("Installed native file restore changed state")
        chunks = list((folder / "playback").glob("run_*_chunk_*"))
        if not chunks:
            raise AssertionError("Installed native job did not write playback chunks")
        for chunk in chunks:
            if not load_chunk(chunk):
                raise AssertionError("Installed native writer produced an empty chunk")
    print("Installed C++ loop, native artifacts/file restore and Python queries match.")


if __name__ == "__main__":
    main()
