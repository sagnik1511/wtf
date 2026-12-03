"""Native session CUDA-boundary tests use an explicit CPU oracle, never a GPU claim."""

# State assertions deliberately inspect private controller/optimizer snapshots.
# pylint: disable=missing-function-docstring,protected-access,c-extension-no-member

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tests.native_core_support import _engine, encoded
from tests.reproduction_support import force_reproduction
from tests.test_native_cuda_transport import build_oracle
from work.benchmark_cpp_cuda import settings
from wtf.config import validate
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment


def configuration(kind="ppo", late=True):
    """Exercise real sensing/late evidence with small independently updated models."""
    config = settings(kind, 40, 100, [7, 5], "on" if late else "off")
    config["experiment"].update(runs=2, world_seed_policy="increment")
    for species in config["species"].values():
        species["initial_population"] = 2
    for brain in config["brains"].values():
        brain["batch_size"] = 4
        if kind in ("ppo", "maskable_ppo"):
            brain.update(rollout_steps=8, epochs=2, target_kl=0)
        else:
            brain.update(
                replay_capacity=64,
                learning_starts_after=4,
                train_every_steps=2,
                target_update_every_training_steps=5,
            )
    return validate(config)


@unittest.skipUnless(
    _engine is not None
    and getattr(_engine, "cuda_training_api_version", 0) >= 1
    and sys.platform in ("linux", "darwin"),
    "Build optional native CUDA-capable engine",
)
class NativeCudaSessionTests(unittest.TestCase):
    """Verify native scheduling/late arithmetic/publication against the existing CPU path."""

    @classmethod
    def setUpClass(cls):
        # Class-level compiler fixture must outlive each individual test context.
        # pylint: disable=consider-using-with
        cls.directory = tempfile.TemporaryDirectory(prefix="wtf-cpp-cuda-oracle-")
        cls.library, _, _ = build_oracle(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def accelerated(self, config):
        experiment = NativeExperiment(config)
        status = experiment.set_training_device(
            "cuda", library=self.library, workspace_mb=4
        )
        self.assertEqual(status["backend"], "cpu_oracle")
        self.assertFalse(status["actual_cuda"])
        return experiment

    def test_dense_abi2_oracle_keeps_private_state_and_budgets_staging(self):
        # This explicit CPU oracle validates ownership/accounting, not CUDA pinning.
        # pylint: disable=import-outside-toplevel
        import ctypes

        library = ctypes.CDLL(str(self.library))
        version = library.wtf_oracle_version
        version.argtypes = [ctypes.c_int]
        version.restype = None
        version(2)
        try:
            for kind in ("ppo", "maskable_ppo", "dqn", "ddqn"):
                with self.subTest(kind=kind):
                    config = configuration(kind, True)
                    cpu, accelerated = NativeExperiment(config), self.accelerated(
                        config
                    )
                    cpu.run()
                    accelerated.run()
                    self.assertEqual(
                        encoded(cpu.checkpoint()), encoded(accelerated.checkpoint())
                    )
                    status = accelerated.training_device_status()
                    self.assertEqual(status["dense_abi_version"], 2)
                    self.assertGreater(status["pinned_staging_bytes"], 0)
                    self.assertLessEqual(
                        status["pinned_staging_bytes"], status["workspace_bytes"]
                    )
        finally:
            version(1)

    def test_four_learners_with_and_without_late_keep_exact_state_and_replay(self):
        for kind in ("ppo", "maskable_ppo", "dqn", "ddqn"):
            for late in (False, True):
                with (
                    self.subTest(kind=kind, late=late),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    config = configuration(kind, late)
                    cpu, device = NativeExperiment(config), self.accelerated(config)
                    paths = [Path(tmp) / "cpu.jsonl", Path(tmp) / "oracle.jsonl"]
                    for experiment, path in zip((cpu, device), paths):
                        experiment.run(
                            capture_path=path,
                            options={
                                "diagnostics_every_steps": 4,
                                "record_activations": True,
                            },
                        )
                    self.assertEqual(
                        encoded(cpu.checkpoint()), encoded(device.checkpoint())
                    )
                    self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())
                    status = device.training_device_status()
                    self.assertGreater(status["forward_calls"], 0)
                    self.assertGreater(status["backward_calls"], 0)
                    self.assertLessEqual(status["peak_workspace_bytes"], 4 * 2**20)
                    self.assertNotIn("accelerator", device.checkpoint())
                    self.assertNotIn("cuda", device.checkpoint())

    def test_resume_and_episode_chaining_keep_portable_cpu_owned_state(self):
        config = configuration("ddqn")
        cpu, device = NativeExperiment(config), self.accelerated(config)
        cpu.run(13)
        device.run(13)
        resumed = NativeExperiment.restore(device.checkpoint())
        self.assertEqual(resumed.training_device_status()["backend"], "cpu")
        resumed.set_training_device("cuda", library=self.library, workspace_mb=4)
        for experiment in (cpu, device, resumed):
            experiment.run()
        self.assertEqual(encoded(cpu.checkpoint()), encoded(resumed.checkpoint()))
        first_calls = device.training_device_status()["forward_calls"]
        for experiment in (cpu, device, resumed):
            self.assertTrue(experiment.next_run())
            experiment.run()
        self.assertGreater(
            device.training_device_status()["forward_calls"], first_calls
        )
        self.assertEqual(encoded(cpu.checkpoint()), encoded(device.checkpoint()))
        self.assertEqual(encoded(cpu.checkpoint()), encoded(resumed.checkpoint()))

    def test_native_artifact_scheduler_transfers_backend_and_keeps_replay_chunks(self):
        config = configuration("ppo")
        config["world"]["max_steps"] = 16
        config["recording"].update(
            enabled=True, diagnostics_every_steps=4, frames_per_chunk=8
        )
        with tempfile.TemporaryDirectory() as tmp:
            folders = []
            for selected in (False, True):
                experiment = (
                    self.accelerated(config) if selected else NativeExperiment(config)
                )
                folder = Path(tmp) / ("oracle" if selected else "cpu")
                folders.append(folder)
                report = experiment.begin_artifacts(folder, save_brains=False)
                while not report["done"]:
                    report = experiment.advance_artifacts(5)
                experiment.close_artifacts(completed=True)
                manifest = json.loads((folder / "manifest.json").read_text())
                if selected:
                    self.assertGreater(
                        manifest["training_accelerator"]["forward_calls"], 0
                    )
                    self.assertFalse(manifest["training_accelerator"]["actual_cuda"])
            left = sorted((folders[0] / "playback").rglob("*.bin.xz"))
            right = sorted((folders[1] / "playback").rglob("*.bin.xz"))
            self.assertTrue(left)
            self.assertEqual(
                [p.relative_to(folders[0]) for p in left],
                [p.relative_to(folders[1]) for p in right],
            )
            self.assertEqual(
                [p.read_bytes() for p in left], [p.read_bytes() for p in right]
            )

    def test_ppo_kl_rejection_discards_actor_and_late_updates_before_gpu_backward(self):
        config = configuration("ppo")
        for brain in config["brains"].values():
            brain["target_kl"] = 1e-12
        prepared = NativeExperiment(config)
        prepared.run(7)
        state = prepared.checkpoint()
        for brain in state["brains"].values():
            for row in brain["rollout"]:
                row["log_probability"] -= 6.0
        cpu = NativeExperiment.restore(state)
        device = NativeExperiment.restore(state)
        device.set_training_device("cuda", library=self.library)
        cpu.run(1)
        device.run(1)
        self.assertEqual(encoded(cpu.checkpoint()), encoded(device.checkpoint()))
        status = device.training_device_status()
        self.assertGreater(status["forward_calls"], 0)
        self.assertEqual(status["backward_calls"], 0)
        for key, brain in device.checkpoint()["brains"].items():
            self.assertEqual(
                encoded(brain["network"]), encoded(state["brains"][key]["network"])
            )
            self.assertEqual(
                encoded(brain["late"]), encoded(state["brains"][key]["late"])
            )

    def test_terminal_single_sample_flush_and_empty_population_keep_exact_state(self):
        config = configuration("ppo")
        for species in config["species"].values():
            species["body"].update(initial_energy=0, starvation_damage=100)
        cpu, device = NativeExperiment(config), self.accelerated(config)
        cpu.run()
        device.run()
        self.assertEqual(encoded(cpu.checkpoint()), encoded(device.checkpoint()))
        self.assertEqual(len(device.snapshot()["animals"]), 0)
        self.assertGreater(device.training_device_status()["backward_calls"], 0)

    def test_newborn_controllers_inherit_updated_private_heads_without_cuda_state(self):
        config = configuration("ppo")
        for species in config["species"].values():
            species["spawn"] = {"mode": "adjacent_pairs"}
            species["body"]["field_of_view_degrees"] = 360
            species["reproduction"].update(
                min_age_steps=1,
                cooldown_steps=2,
                health_threshold=0,
                min_energy=1,
                energy_cost=0.1,
                max_population=6,
            )
        original = Experiment(validate(config))
        for animal in original.world.animals.values():
            animal.age = 2
        original.observations = original.world.observe_all()
        force_reproduction(original)
        state = original.checkpoint()
        cpu = NativeExperiment.restore(state)
        device = NativeExperiment.restore(state)
        device.set_training_device("cuda", library=self.library)
        cpu.run(20)
        device.run(20)
        self.assertEqual(encoded(cpu.checkpoint()), encoded(device.checkpoint()))
        self.assertGreater(sum(device.snapshot()["metrics"]["births"].values()), 0)
        self.assertTrue(any(a["generation"] > 0 for a in device.snapshot()["animals"]))
        self.assertGreater(device.training_device_status()["backward_calls"], 0)

    def test_mixed_auxiliary_population_keeps_cpu_fallback_independent(self):
        config = configuration("ppo")
        name = next(iter(config["species"].values()))["brain"]
        config["brains"][name]["auxiliary_consequence"] = {"coefficient": 0.1}
        cpu, device = NativeExperiment(validate(config)), self.accelerated(config)
        self.assertEqual(device.training_device_status()["cpu_only_controllers"], 2)
        self.assertEqual(device.training_device_status()["eligible_controllers"], 2)
        cpu.run()
        device.run()
        self.assertEqual(encoded(cpu.checkpoint()), encoded(device.checkpoint()))
        self.assertGreater(device.training_device_status()["backward_calls"], 0)

    def test_benchmark_rejects_cpu_oracle_as_gpu_performance_evidence(self):
        # These imports belong only to this command-boundary regression.
        # pylint: disable=import-outside-toplevel
        from types import SimpleNamespace
        from work.benchmark_cpp_cuda import worker

        args = SimpleNamespace(
            algorithm="ppo",
            steps=16,
            seed=100,
            hidden=[7, 5],
            late="on",
            worker="cuda",
            cuda_precision="fp64",
            workspace_mb=4,
            cuda_profile=False,
            warmup=8,
        )
        with patch.dict(os.environ, WTF_CUDA_LIBRARY=str(self.library)):
            with self.assertRaisesRegex(RuntimeError, "No real CUDA"):
                worker(args)

    def test_invalid_controls_and_ineligible_population_do_not_fake_acceleration(self):
        experiment = self.accelerated(configuration())
        for control in (
            {"optimizer": "cuda"},
            {"inference": "cuda"},
            {"workspace_mb": True},
            {"precision": "fp16"},
        ):
            with self.subTest(control=control), self.assertRaises(ValueError):
                experiment.set_training_device("cuda", library=self.library, **control)
            self.assertEqual(
                experiment.training_device_status()["backend"], "cpu_oracle"
            )
        with self.assertRaises((ValueError, RuntimeError)):
            experiment.set_training_device(
                "cuda", library=Path(self.directory.name) / "absent.so"
            )
        self.assertEqual(experiment.training_device_status()["backend"], "cpu_oracle")
        experiment.set_training_device("cpu")
        self.assertEqual(experiment.training_device_status()["backend"], "cpu")
        config = configuration()
        for brain in config["brains"].values():
            brain["auxiliary_consequence"] = {"coefficient": 0.1}
        unsupported = NativeExperiment(validate(config))
        with self.assertRaisesRegex((ValueError, RuntimeError), "No CUDA-trainable"):
            unsupported.set_training_device("cuda", library=self.library)


class NativeCudaBenchmarkTests(unittest.TestCase):
    """Benchmark controls cannot accidentally omit the requested learned adapter."""

    def test_benchmark_config_preserves_explicit_late_and_input_routes(self):
        for kind in ("ppo", "maskable_ppo", "dqn", "ddqn"):
            for route in ("on", "off"):
                config = settings(kind, 40, 100, [7, 5], route)
                for brain in config["brains"].values():
                    self.assertEqual("late_consequence" in brain, route == "on")
                    self.assertEqual(
                        brain["consequence_integration"],
                        "late" if route == "on" else "input",
                    )

    def test_paired_order_and_headline_timing_guards(self):
        # These imports belong only to this benchmark command-boundary regression.
        # pylint: disable=import-outside-toplevel
        from types import SimpleNamespace
        from work import benchmark_cpp_cuda

        for profile, forward, speedup in (
            (False, 1, 2.0),
            (True, 1, None),
            (False, 0, None),
        ):
            with (
                self.subTest(profile=profile, forward=forward),
                tempfile.TemporaryDirectory() as folder,
            ):
                devices = []

                def completed(
                    command, *, record_device=devices.append, timed_forward=forward, **_
                ):
                    device = command[command.index("--worker") + 1]
                    record_device(device)
                    row = {
                        "steps": 40,
                        "updates": 20,
                        "timed_steps": 32,
                        "timed_updates": 12,
                        "loop_seconds": 2.0 if device == "cpu" else 1.0,
                        "peak_host_rss_bytes": 1024,
                        "checkpoint_sha256": "matching",
                        "timed_forward_calls": timed_forward,
                        "timed_backward_calls": 1,
                        "accelerator": {
                            "actual_cuda": device == "cuda",
                            "forward_calls": 2,
                            "backward_calls": 2,
                            "peak_workspace_bytes": 1024,
                        },
                    }
                    return SimpleNamespace(
                        returncode=0, stdout=json.dumps(row), stderr=""
                    )

                args = SimpleNamespace(
                    algorithms=["ppo"],
                    seeds=[100, 101],
                    repeats=1,
                    devices=["cpu", "cuda"],
                    steps=40,
                    warmup=8,
                    late="on",
                    cuda_precision="fp64",
                    workspace_mb=32,
                    hidden=[7, 5],
                    cuda_profile=profile,
                    output=Path(folder) / "report.json",
                )
                with (
                    patch.object(
                        benchmark_cpp_cuda.subprocess, "run", side_effect=completed
                    ),
                    patch("builtins.print"),
                ):
                    benchmark_cpp_cuda.benchmark(args)
                self.assertEqual(devices, ["cpu", "cuda", "cuda", "cpu"])
                comparisons = json.loads(args.output.read_text())["comparisons"]
                self.assertEqual(len(comparisons), 2)
                for result in comparisons:
                    self.assertEqual(result["loop_speedup"], speedup)
                    self.assertEqual(result["profiled"], profile)
                    self.assertEqual(
                        result["cuda_exercised_during_timing"], bool(forward)
                    )


@unittest.skipUnless(
    os.environ.get("WTF_TEST_NATIVE_CUDA") == "1",
    "Explicit Linux/NVIDIA native CUDA hardware checks",
)
class NativeCudaHardwareTests(unittest.TestCase):
    """Actual device gate; CPU-oracle tests cannot satisfy this class."""

    def assert_numerically_close(self, expected, actual, path="brain"):
        if isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual), path)
            for key, value in expected.items():
                self.assert_numerically_close(value, actual[key], f"{path}.{key}")
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(expected), len(actual), path)
            for index, value in enumerate(expected):
                self.assert_numerically_close(value, actual[index], f"{path}[{index}]")
        elif isinstance(expected, float):
            self.assertTrue(
                math.isclose(expected, actual, rel_tol=2e-5, abs_tol=1e-6),
                f"{path}: {expected} != {actual}",
            )
        else:
            self.assertEqual(expected, actual, path)

    @unittest.skipUnless(
        os.environ.get("WTF_CUDA_BEFORE_LIBRARY"),
        "Optional legacy CUDA library for exact before/after comparison",
    )
    def test_pinned_cuda_matches_legacy_library_exactly(self):
        before_library = os.environ["WTF_CUDA_BEFORE_LIBRARY"]
        for precision in ("fp64", "fp32"):
            for kind in ("ppo", "maskable_ppo", "dqn", "ddqn"):
                for late in (False, True):
                    with self.subTest(kind=kind, late=late, precision=precision):
                        config = configuration(kind, late)
                        before, after = NativeExperiment(config), NativeExperiment(
                            config
                        )
                        old = before.set_training_device(
                            "cuda",
                            library=before_library,
                            precision=precision,
                            workspace_mb=32,
                        )
                        new = after.set_training_device(
                            "cuda", precision=precision, workspace_mb=32
                        )
                        self.assertTrue(old["actual_cuda"] and new["actual_cuda"])
                        self.assertEqual(old["dense_abi_version"], 1)
                        self.assertEqual(new["dense_abi_version"], 2)
                        before.run()
                        after.run()
                        self.assertEqual(
                            encoded(before.checkpoint()), encoded(after.checkpoint())
                        )
                        status = after.training_device_status()
                        self.assertTrue(
                            status["pinned_staging"] and status["contiguous_outputs"]
                        )
                        self.assertGreater(status["peak_pinned_staging_bytes"], 0)
                        self.assertLessEqual(
                            status["peak_workspace_bytes"],
                            status["workspace_budget_bytes"],
                        )

    def test_real_fp64_device_four_learners_and_late_heads(self):
        self.assertGreaterEqual(
            getattr(_engine, "cuda_training_api_version", 0), 1, "Rebuild native engine"
        )
        for kind in ("ppo", "maskable_ppo", "dqn", "ddqn"):
            for late in (False, True):
                with self.subTest(kind=kind, late=late):
                    config = configuration(kind, late)
                    cpu, device = NativeExperiment(config), NativeExperiment(config)
                    status = device.set_training_device(
                        "cuda", precision="fp64", workspace_mb=32
                    )
                    self.assertTrue(
                        status["actual_cuda"], "CPU oracle is not hardware validation"
                    )
                    cpu.run()
                    device.run()
                    expected, actual = cpu.checkpoint(), device.checkpoint()
                    self.assertEqual(
                        encoded(expected["world"]), encoded(actual["world"])
                    )
                    self.assert_numerically_close(expected["brains"], actual["brains"])
                    self.assertEqual(cpu.total_updates, device.total_updates)
                    self.assertGreater(
                        device.training_device_status()["backward_calls"], 0
                    )
