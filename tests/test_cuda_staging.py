"""Guard before/after native CUDA benchmark evidence without requiring a GPU."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from work import benchmark_cuda_staging as benchmark


class CudaStagingBenchmarkTests(unittest.TestCase):
    """Reject incorrect backends, unmatched states and misleading speed claims."""

    @staticmethod
    def row(abi):
        """Provide independently specified public worker results."""
        return {
            "steps": 40,
            "updates": 12,
            "timed_steps": 32,
            "timed_updates": 8,
            "timed_forward_calls": 8,
            "timed_backward_calls": 8,
            "loop_seconds": 2.0 if abi == 1 else 1.0,
            "checkpoint_sha256": "same logical state",
            "accelerator": {
                "actual_cuda": True,
                "dense_abi_version": abi,
                "profiled": False,
                "contiguous_outputs": abi == 2,
                "pinned_staging": abi == 2,
                "peak_pinned_staging_bytes": 512 if abi == 2 else 0,
                "peak_workspace_bytes": 4096,
                "workspace_budget_bytes": 2**20,
            },
        }

    def test_exact_work_and_state_required(self):
        """Successful comparison and three independently invalid work/state cases."""
        before, after = self.row(1), self.row(2)
        self.assertEqual(benchmark.compare(before, after)["loop_speedup"], 2)
        for key, value in (
            ("checkpoint_sha256", "changed"),
            ("timed_updates", 7),
            ("timed_backward_calls", 0),
            ("timed_forward_calls", 0),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(after)
                changed[key] = value
                self.assertIsNone(benchmark.compare(before, changed)["loop_speedup"])

    def test_invalid_gpu_evidence_is_rejected(self):
        """An oracle or stale library cannot satisfy the new-path requirement."""
        for key, value in (
            ("actual_cuda", False),
            ("dense_abi_version", 1),
            ("profiled", True),
            ("pinned_staging", False),
            ("contiguous_outputs", False),
            ("peak_pinned_staging_bytes", 0),
            ("peak_pinned_staging_bytes", 2**20),
            ("peak_workspace_bytes", 2**21),
        ):
            with self.subTest(key=key):
                after = self.row(2)
                after["accelerator"][key] = value
                with self.assertRaises(ValueError):
                    benchmark.compare(self.row(1), after)
        after = self.row(2)
        after["loop_seconds"] = float("nan")
        with self.assertRaises(ValueError):
            benchmark.compare(self.row(1), after)

    def test_preflight_checks_all_configs_and_real_library_versions(self):
        """Only the isolated metadata probe is mocked; real schema checks execute."""
        with tempfile.TemporaryDirectory() as folder:
            before, after = (Path(folder) / name for name in ("before.so", "after.so"))
            before.write_bytes(b"probe stub")
            after.write_bytes(b"probe stub")
            args = SimpleNamespace(
                before_library=before,
                after_library=after,
                steps=40,
                warmup=8,
                repeats=1,
                workspace_mb=32,
                algorithms=["ppo", "maskable_ppo", "dqn", "ddqn"],
                seeds=[100, 101],
                hidden=[7, 5],
                late="on",
            )
            result = SimpleNamespace(returncode=0, stdout=json.dumps([[1, 1], [2, 1]]))
            original_import = benchmark.importlib.import_module

            def engine_import(name, package=None):
                if name == "wtf.native._engine":
                    return SimpleNamespace(cuda_training_api_version=2)
                return original_import(name, package)

            with (
                patch.object(
                    benchmark.importlib,
                    "import_module",
                    side_effect=engine_import,
                ),
                patch.object(benchmark.subprocess, "run", return_value=result) as probe,
                patch.object(
                    benchmark, "settings", wraps=benchmark.settings
                ) as configs,
            ):
                benchmark.preflight(args)
                self.assertEqual(configs.call_count, 8)
                self.assertEqual(probe.call_count, 1)
                args.hidden = [7] * 5
                probe.reset_mock()
                with self.assertRaises(ValueError):
                    benchmark.preflight(args)
                probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
