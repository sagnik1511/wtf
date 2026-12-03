"""Compare legacy and pinned/contiguous native CUDA libraries in fresh workers.

Both arms use the same current C++ engine, model settings and seed. No simulation
artifacts are written; a speedup requires matching work and exact GPU checkpoint
hashes. This measures complete loops, including host staging and synchronization.
"""

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

from work.benchmark_cpp_cuda import ALGORITHMS, settings


def preflight(args):
    """Validate all selected configs and both library ABIs before long workers."""
    if not 0 <= args.warmup < args.steps or args.repeats < 1:
        raise ValueError("Require steps > warmup >= 0 and repeats > 0")
    if not 1 <= args.workspace_mb <= 4096:
        raise ValueError("workspace-mb must be 1..4096")
    if any(not p.is_file() for p in (args.before_library, args.after_library)):
        raise ValueError("Both compiled CUDA library paths must exist")
    if args.before_library.samefile(args.after_library):
        raise ValueError("Before and after libraries must be distinct files")
    errors = []
    for algorithm in args.algorithms:
        for seed in args.seeds:
            try:
                settings(algorithm, args.steps, seed, args.hidden, args.late)
            except ValueError as error:
                errors.append(f"{algorithm}/seed={seed}: {error}")
    if errors:
        raise ValueError("Invalid benchmark configurations:\n" + "\n".join(errors))
    engine = importlib.import_module("wtf.native._engine")
    if getattr(engine, "cuda_training_api_version", 0) < 2:
        raise ValueError("Rebuild work.build_native_engine: host CUDA API 2 required")
    probe = """
import ctypes,json,sys
out=[]
for path in sys.argv[1:]:
    library=ctypes.CDLL(path)
    out.append([library.wtf_cuda_dense_api_version(),library.wtf_cuda_dense_backend_kind()])
print(json.dumps(out))
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
            str(args.before_library),
            str(args.after_library),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise ValueError(completed.stderr or completed.stdout)
    if json.loads(completed.stdout) != [[1, 1], [2, 1]]:
        raise ValueError("Require real CUDA dense ABI 1 before and ABI 2 after")


def run_worker(args, algorithm, seed, precision, library):
    """Select one library in an isolated process without changing repo assets."""
    # Mirror the existing worker CLI verbatim; this is protocol boilerplate.
    # pylint: disable=duplicate-code
    command = [
        sys.executable,
        "-m",
        "work.benchmark_cpp_cuda",
        "--worker",
        "cuda",
        "--algorithm",
        algorithm,
        "--steps",
        str(args.steps),
        "--warmup",
        str(args.warmup),
        "--hidden",
        *map(str, args.hidden),
        "--seed",
        str(seed),
        "--late",
        args.late,
        "--cuda-precision",
        precision,
        "--workspace-mb",
        str(args.workspace_mb),
    ]
    # pylint: enable=duplicate-code
    completed = subprocess.run(
        command,
        env={**os.environ, "WTF_CUDA_LIBRARY": str(library)},
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr or completed.stdout)
    return json.loads(completed.stdout)


def compare(before, after):
    """Accept only actual-GPU, positive-work, exact-state comparisons."""
    for row, abi in ((before, 1), (after, 2)):
        status = row["accelerator"]
        if not status.get("actual_cuda") or status.get("dense_abi_version") != abi:
            raise ValueError(
                "Unexpected CUDA backend/ABI; refusing performance evidence"
            )
        if status.get("profiled"):
            raise ValueError("Profiled workers are not headline timing evidence")
        if not math.isfinite(row["loop_seconds"]) or row["loop_seconds"] <= 0:
            raise ValueError("Invalid loop duration")
        if abi == 2 and (
            not status.get("contiguous_outputs")
            or not status.get("pinned_staging")
            or status.get("peak_pinned_staging_bytes", 0) <= 0
        ):
            raise ValueError("New CUDA path did not exercise pinned staging")
        if status["peak_workspace_bytes"] > status["workspace_budget_bytes"]:
            raise ValueError("Workspace budget exceeded")
        if status.get("peak_pinned_staging_bytes", 0) > status["peak_workspace_bytes"]:
            raise ValueError("Pinned storage exceeds tracked workspace")
    matched = all(
        before[key] == after[key]
        for key in ("steps", "updates", "timed_steps", "timed_updates")
    )
    exact = before["checkpoint_sha256"] == after["checkpoint_sha256"]
    active = all(
        row["timed_updates"] > 0
        and row["timed_forward_calls"] > 0
        and row["timed_backward_calls"] > 0
        for row in (before, after)
    )
    return {
        "matched_work_counts": matched,
        "exact_checkpoint_match": exact,
        "timed_cuda_work": active,
        "loop_speedup": (
            before["loop_seconds"] / after["loop_seconds"]
            if matched and exact and active
            else None
        ),
    }


def print_record(label, row):
    """Print measured runtime and separately bounded host staging footprint."""
    status = row["accelerator"]
    print(
        f"  {label}: {row['loop_seconds']:.4f}s | "
        f"{row['timed_steps']} timed steps | {row['timed_updates']} updates | "
        f"host peak {row['peak_host_rss_bytes']/2**20:.1f} MiB",
        flush=True,
    )
    print(
        f"    workspace peak {status['peak_workspace_bytes']/2**20:.2f} MiB | "
        f"pinned peak {status.get('peak_pinned_staging_bytes',0)/2**20:.2f} MiB | "
        f"evictions {status['workspace_evictions']}",
        flush=True,
    )


def benchmark(args):
    """Alternate arms and print RAM/cache accounting alongside complete-loop time."""
    records, comparisons = [], []
    pair_number = 0
    for algorithm in args.algorithms:
        for precision in args.precisions:
            for seed in args.seeds:
                for repeat in range(args.repeats):
                    pair = {}
                    print(
                        f"\n{algorithm} / {precision} / seed={seed} / repeat={repeat+1}",
                        flush=True,
                    )
                    order = (
                        ("before", "after")
                        if pair_number % 2 == 0
                        else ("after", "before")
                    )
                    pair_number += 1
                    for label in order:
                        row = run_worker(
                            args,
                            algorithm,
                            seed,
                            precision,
                            getattr(args, label + "_library"),
                        )
                        row.update(label=label, repeat=repeat + 1)
                        records.append(row)
                        pair[label] = row
                        print_record(label, row)
                    result = compare(pair["before"], pair["after"])
                    result.update(
                        algorithm=algorithm,
                        precision=precision,
                        seed=seed,
                        repeat=repeat + 1,
                    )
                    comparisons.append(result)
                    print(
                        f"  Exact GPU checkpoint: {result['exact_checkpoint_match']}; "
                        f"matched work: {result['matched_work_counts']}"
                    )
                    ratio = result["loop_speedup"]
                    if ratio is None:
                        print("  No clean behavior-preserving speedup claim.")
                    else:
                        print(
                            f"  Before/after loop speedup: {ratio:.3f}x (>1 favors new path)"
                        )
                    if args.output:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        args.output.write_text(
                            json.dumps(
                                {"records": records, "comparisons": comparisons},
                                indent=2,
                            )
                            + "\n"
                        )
    print("\nMEDIAN PAIRED SPEEDUPS")
    for algorithm in args.algorithms:
        for precision in args.precisions:
            values = [
                r["loop_speedup"]
                for r in comparisons
                if r["algorithm"] == algorithm
                and r["precision"] == precision
                and r["loop_speedup"] is not None
            ]
            if values:
                print(
                    f"{algorithm}/{precision}: {statistics.median(values):.3f}x "
                    f"({len(values)} exact-state pairs)"
                )
    print(
        "Unprofiled native loops; artifact IO excluded. Memory peaks include warm-up. "
        "Pinned staging is host RAM included in the combined workspace budget; "
        "workspace bytes are not total process VRAM. No NVIDIA speedup is assumed."
    )


def main():
    """Use explicit old/new shared libraries with a newly rebuilt native host."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-library", type=Path, required=True)
    parser.add_argument("--after-library", type=Path, required=True)
    parser.add_argument(
        "--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS)
    )
    parser.add_argument(
        "--precisions", nargs="+", choices=("fp64", "fp32"), default=["fp64"]
    )
    # Match the established benchmark defaults for controlled comparisons.
    # pylint: disable=duplicate-code
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=128)
    parser.add_argument("--hidden", nargs="+", type=int, default=[64, 64, 32])
    parser.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--late", choices=("on", "off"), default="on")
    # pylint: enable=duplicate-code
    parser.add_argument("--workspace-mb", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.before_library = args.before_library.expanduser().resolve()
    args.after_library = args.after_library.expanduser().resolve()
    try:
        preflight(args)
    except (ValueError, ImportError) as error:
        parser.error(str(error))
    benchmark(args)


if __name__ == "__main__":
    main()
