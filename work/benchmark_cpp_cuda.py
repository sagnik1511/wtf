"""Compare full C++ CPU/CUDA training in isolated, matched fresh processes.

No recording, checkpoint or champion files are written. GPU timings are accepted
only when the real CUDA library reports executed forward and backward work.
"""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from work.benchmark_cuda import configuration, peak_host_rss_bytes
from wtf.config import validate
from wtf.experiment.native import NativeExperiment

ALGORITHMS = ("ppo", "maskable_ppo", "dqn", "ddqn")


def settings(algorithm, steps, seed, hidden, late):
    """Change only the selected consequence route, identically for both devices."""
    config = configuration(algorithm, steps, seed, hidden)
    config["recording"]["enabled"] = False
    for species in config["species"].values():
        species.pop("initial_brain", None)
    for brain in config["brains"].values():
        brain.pop("auxiliary_consequence", None)
        if late == "on":
            brain["late_consequence"] = {}
            brain["consequence_integration"] = "late"
        else:
            brain.pop("late_consequence", None)
            brain["consequence_integration"] = "input"
    return validate(config)


def worker(args):
    """Time only completed native execution after the matched warm-up segment."""
    config = settings(args.algorithm, args.steps, args.seed, args.hidden, args.late)
    started = time.perf_counter()
    experiment = NativeExperiment(config)
    experiment.set_training_device(
        args.worker,
        precision=args.cuda_precision,
        workspace_mb=args.workspace_mb,
        profile=args.cuda_profile,
        optimizer="cpu",
        inference="cpu",
    )
    initialization = time.perf_counter() - started
    started = time.perf_counter()
    warm_report = experiment.run(args.warmup)
    warmup = time.perf_counter() - started
    accelerator_before = experiment.training_device_status()
    updates_before = experiment.total_updates
    started = time.perf_counter()
    report = experiment.run(args.steps - args.warmup)
    elapsed = time.perf_counter() - started
    peak = peak_host_rss_bytes()
    accelerator = experiment.training_device_status()
    if args.worker == "cuda" and (
        not accelerator.get("actual_cuda")
        or accelerator.get("forward_calls", 0) <= 0
        or accelerator.get("backward_calls", 0) <= 0
    ):
        raise RuntimeError(
            "No real CUDA training work executed; refusing a GPU speed claim"
        )
    checkpoint = experiment.checkpoint()
    digest = hashlib.sha256(
        json.dumps(checkpoint, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "algorithm": args.algorithm,
        "engine": "cpp",
        "device": args.worker,
        "seed": args.seed,
        "late": args.late,
        "precision": "fp64" if args.worker == "cpu" else args.cuda_precision,
        "steps": report["tick"],
        "updates": experiment.total_updates,
        "timed_updates": experiment.total_updates - updates_before,
        "warmup_steps": warm_report["tick"],
        "timed_steps": report["tick"] - warm_report["tick"],
        "timed_forward_calls": accelerator.get("forward_calls", 0)
        - accelerator_before.get("forward_calls", 0),
        "timed_backward_calls": accelerator.get("backward_calls", 0)
        - accelerator_before.get("backward_calls", 0),
        "initialization_seconds": initialization,
        "warmup_seconds": warmup,
        "loop_seconds": elapsed,
        "peak_host_rss_bytes": peak,
        "checkpoint_sha256": digest,
        "accelerator": accelerator,
    }


# Keep each paired subprocess result and its validation in the same transaction.
# pylint: disable-next=too-many-locals
def benchmark(args):
    """Alternate paired order; distinguish matched work from exact state equality."""
    records = []
    comparisons = []
    pair_number = 0
    for algorithm in args.algorithms:
        for seed in args.seeds:
            for repeat in range(args.repeats):
                pair = {}
                devices = (
                    args.devices
                    if pair_number % 2 == 0
                    else list(reversed(args.devices))
                )
                pair_number += 1
                for device in devices:
                    command = [
                        sys.executable,
                        "-m",
                        "work.benchmark_cpp_cuda",
                        "--worker",
                        device,
                        "--algorithm",
                        algorithm,
                        "--seed",
                        str(seed),
                        "--steps",
                        str(args.steps),
                        "--warmup",
                        str(args.warmup),
                        "--late",
                        args.late,
                        "--cuda-precision",
                        args.cuda_precision,
                        "--workspace-mb",
                        str(args.workspace_mb),
                        "--hidden",
                        *map(str, args.hidden),
                    ]
                    if args.cuda_profile:
                        command.append("--cuda-profile")
                    print(
                        f"Running {algorithm} / C++ {device} / late={args.late} / "
                        f"seed={seed} / repeat={repeat+1}",
                        flush=True,
                    )
                    completed = subprocess.run(
                        command, capture_output=True, text=True, check=False
                    )
                    if completed.returncode:
                        raise RuntimeError(completed.stderr or completed.stdout)
                    row = json.loads(completed.stdout)
                    row["repeat"] = repeat + 1
                    records.append(row)
                    pair[device] = row
                    accelerator = row["accelerator"]
                    print(
                        f"  Loop {row['loop_seconds']:.3f}s | {row['steps']} total steps | "
                        f"{row['updates']} total updates | "
                        f"host peak {row['peak_host_rss_bytes']/2**20:.1f} MiB",
                        flush=True,
                    )
                    if device == "cuda":
                        print(
                            f"  CUDA forward/backward calls: {accelerator['forward_calls']}/"
                            f"{accelerator['backward_calls']} | "
                            "tracked workspace peak "
                            f"{accelerator['peak_workspace_bytes']/2**20:.1f} MiB",
                            flush=True,
                        )
                if {"cpu", "cuda"} <= pair.keys():
                    cpu, gpu = pair["cpu"], pair["cuda"]
                    matched = (
                        all(
                            cpu[k] == gpu[k]
                            for k in (
                                "steps",
                                "updates",
                                "timed_steps",
                                "timed_updates",
                            )
                        )
                        and cpu["timed_updates"] > 0
                    )
                    exercised = (
                        bool(gpu["accelerator"].get("actual_cuda"))
                        and gpu["timed_forward_calls"] > 0
                        and gpu["timed_backward_calls"] > 0
                    )
                    comparison = {
                        "cuda_exercised_during_timing": exercised,
                        "profiled": args.cuda_profile,
                        "algorithm": algorithm,
                        "seed": seed,
                        "repeat": repeat + 1,
                        "matched_work_counts": matched,
                        "exact_checkpoint_match": cpu["checkpoint_sha256"]
                        == gpu["checkpoint_sha256"],
                        "loop_speedup": (
                            cpu["loop_seconds"] / gpu["loop_seconds"]
                            if matched and exercised and not args.cuda_profile
                            else None
                        ),
                    }
                    comparisons.append(comparison)
                    speedup = comparison["loop_speedup"]
                    print(
                        (
                            f"  CPU/CUDA speedup: {speedup:.3f}x; "
                            f"exact checkpoint: {comparison['exact_checkpoint_match']}"
                            if speedup is not None
                            else "  Profiled timing, unmatched work or no timed CUDA updates; "
                            "no clean speedup claim."
                        ),
                        flush=True,
                    )
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(
                        json.dumps(
                            {"records": records, "comparisons": comparisons}, indent=2
                        )
                        + "\n"
                    )
    for algorithm in args.algorithms:
        ratios = [
            row["loop_speedup"]
            for row in comparisons
            if row["algorithm"] == algorithm and row["loop_speedup"] is not None
        ]
        if ratios:
            print(
                f"{algorithm}: median matched C++ CPU/CUDA speedup "
                f"{statistics.median(ratios):.3f}x ({len(ratios)} pairs)"
            )
    print(
        "FP32 is opt-in. Matching work counts does not establish identical trajectories. "
        "Host RAM excludes GPU memory; tracked workspace excludes driver/context memory. "
        "Artifact IO is not timed."
    )


def main():
    """Use portable CPU runs locally and matched hardware comparisons on Kaggle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS)
    )
    parser.add_argument(
        "--devices", nargs="+", choices=("cpu", "cuda"), default=["cpu", "cuda"]
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 64, 32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--late", choices=("on", "off"), default="on")
    parser.add_argument("--cuda-precision", choices=("fp64", "fp32"), default="fp64")
    parser.add_argument("--workspace-mb", type=int, default=256)
    parser.add_argument("--cuda-profile", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("cpu", "cuda"), help=argparse.SUPPRESS)
    parser.add_argument(
        "--algorithm", choices=ALGORITHMS, default="ppo", help=argparse.SUPPRESS
    )
    parser.add_argument("--seed", type=int, default=100, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.warmup < args.steps or args.repeats < 1:
        parser.error("Require steps > warmup >= 0 and repeats > 0")
    if (
        any(width < 1 or width > 4096 for width in args.hidden)
        or not 1 <= args.workspace_mb <= 4096
    ):
        parser.error("Hidden widths must be 1..4096 and workspace-mb 1..4096")
    if len(set(args.devices)) != len(args.devices):
        parser.error("Devices must be unique")
    if args.worker:
        result = worker(args)
        print(json.dumps(result, allow_nan=False))
        return
    benchmark(args)


if __name__ == "__main__":
    main()
