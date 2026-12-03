"""Compare isolated native loops and replay queries against a frozen checkout.

No user results are read or converted. Temporary full-capture runs are deleted
after verification; one immutable replay fixture and raw reports stay in cache.
"""

import argparse
import cProfile
import hashlib
import importlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "ppo",
    "maskable_ppo",
    "q_network",
    "dqn",
    "a2c",
    "grpo",
    "coastal",
    "genesis",
    "python_genesis",
    "capture",
    "server",
)


def backends():
    """Record selected extensions so fallback mismatches cannot masquerade as gains."""
    # Worker-only imports must resolve from the chosen frozen/current source.
    # pylint: disable=import-outside-toplevel
    from wtf.native.kernels import status

    kernels = status()
    engine = sys.modules.get("wtf.native._engine")
    return {
        "cpu_kernels": kernels["backend"],
        "native_api_version": kernels["native_api_version"],
        "requested": kernels["requested"],
        "engine_lifecycle": getattr(engine, "lifecycle_version", None),
    }


def configuration(args):
    """Keep world/seed controls identical for each before/after pair."""
    # Worker-only imports must resolve from the selected source snapshot.
    # pylint: disable=import-outside-toplevel
    from wtf.config import load

    preset = (
        "coastal_watershed"
        if args.case in ("coastal", "genesis", "python_genesis")
        else "ppo"
    )
    config = load(args.source / "environments" / (preset + ".json"))
    config["seed"] = args.seed
    config["world"]["max_steps"] = args.steps
    config["experiment"].update(runs=1, world_seed_policy="fixed")
    config["recording"].update(
        diagnostics_every_steps=10, frames_per_chunk=64, record_last_episodes=-1
    )
    if args.case in ("maskable_ppo", "q_network", "dqn", "a2c", "grpo"):
        preset = {"q_network": "dqn", "dqn": "qrdqn"}.get(args.case, args.case)
        prototype = load(args.source / "environments" / f"{preset}.json")
        for name, spec in config["species"].items():
            template = prototype["brains"][prototype["species"][name]["brain"]]
            if args.case == "dqn":
                # The historical dqn preset is the legacy q_network learner.
                # Scalar DQN uses the QR-DQN preset's shared Adam/MLP contract.
                template["type"] = "dqn"
                template.pop("num_quantiles")
            config["brains"][spec["brain"]] = template
            if template.get("observation_version") == 7:
                template["observation_actions"] = spec["allowed_actions"][:]
            if args.case == "grpo":
                spec["initial_population"] = 8 if spec["diet"] == "resource" else 4
                if template["type"] == "grpo":
                    template["train_every_steps"] = 8
    if args.case in ("genesis", "python_genesis"):
        # Founder layout only: bypass pair matching and all learner creation.
        # Both sides get identical controls; this is not a preset promotion.
        for spec, count in zip(config["species"].values(), (400, 100, 200, 100)):
            spec["initial_population"] = count
            spec["spawn"]["mode"] = "random"
            spec["reproduction"]["max_population"] = 2 * count
    return config


def genesis_worker(args):
    """Time 800 habitat-aware founders, excluding learners and hash verification."""
    # Isolate selected sources before importing either implementation.
    # pylint: disable=import-outside-toplevel,c-extension-no-member
    from work.benchmark_native_engine import digest, peak_rss_bytes
    from wtf.simulation.world import World

    # Optional compiled modules are absent in portable lint/build environments.
    # Load at worker runtime, after the selected checkout is on sys.path.
    engine = importlib.import_module("wtf.native._engine")
    config = configuration(args)
    start = time.perf_counter()
    world = (
        World(config, args.seed)
        if args.case == "python_genesis"
        else engine.world_create(config, args.seed)
    )
    seconds = time.perf_counter() - start
    rss = peak_rss_bytes()
    state = world.checkpoint() if args.case == "python_genesis" else world
    return {
        "case": args.case,
        "backends": backends(),
        "algorithms": {},
        "seconds": seconds,
        "rss_bytes": rss,
        "state_sha256": digest(state),
        "frames": 0,
        "tick": 0,
        "updates": 0,
    }


def native_worker(args):
    """Profile a native loop or time actual native-owned artifact production."""
    # Keep worker imports lazy and timed execution separate from verification.
    # pylint: disable=import-outside-toplevel
    # Keep setup, the timed region, peak capture and excluded verification in
    # one auditable measurement transaction.
    # pylint: disable=too-many-locals
    from work.benchmark_native_engine import digest, peak_rss_bytes
    from wtf.experiment.native import NativeExperiment
    from wtf.storage.replay_io import load_chunk

    config = configuration(args)
    algorithms = {
        name: config["brains"][spec["brain"]]["type"]
        for name, spec in config["species"].items()
    }
    experiment = NativeExperiment(config)
    with tempfile.TemporaryDirectory(prefix="wtf-dataflow-") as temporary:
        folder = args.fixtures / "saved" if args.case == "fixture" else Path(temporary)
        start = time.perf_counter()
        if args.case in ("capture", "fixture"):
            report = experiment.begin_artifacts(folder, save_brains=False)
            while not report["done"]:
                report = experiment.advance_artifacts()
            experiment.close_artifacts(completed=True)
        else:
            report = experiment.run(args.steps, options={"profile_native": True})
        seconds = time.perf_counter() - start
        rss = peak_rss_bytes()
        state = experiment.checkpoint()
        replay_hash = hashlib.sha256()
        frames = 0
        for path in sorted((folder / "playback").glob("run_*_chunk_*")):
            for frame in load_chunk(path):
                replay_hash.update(digest(frame).encode())
                frames += 1
        return {
            "case": args.case,
            "backends": backends(),
            "algorithms": algorithms,
            "seconds": seconds,
            "rss_bytes": rss,
            "state_sha256": digest(state),
            "replay_sha256": replay_hash.hexdigest(),
            "frames": frames,
            "tick": report["tick"],
            "updates": report["total_updates"],
            "phases": report.get("profile_native"),
        }


def server_worker(args):
    """Exercise repeated/backward prefixes and telemetry without HTTP overhead."""
    # This controlled worker counts actual decoder calls, not estimated IO.
    # pylint: disable=import-outside-toplevel
    # Keep cache setup, timed queries and excluded response hashing together so
    # adding a diagnostic cannot silently change the measurement boundary.
    # pylint: disable=too-many-locals
    from work.benchmark_native_engine import digest, peak_rss_bytes
    from wtf.storage import recording

    store = recording.RecordingStore(args.fixtures)
    original = recording.load_chunk
    calls = 0

    def counted(path):
        nonlocal calls
        calls += 1
        return original(path)

    recording.load_chunk = counted
    manifest = store.metadata("saved")
    count = manifest["runs"][0]["frame_count"]
    algorithms = {
        name: manifest["config"]["brains"][spec["brain"]]["type"]
        for name, spec in manifest["config"]["species"].items()
    }
    outputs = []
    profiler = cProfile.Profile() if args.profile else None
    if profiler:
        profiler.enable()
    start = time.perf_counter()
    for index in (
        count - 1,
        count - 2,
        count - 1,
        count // 2,
        count // 2 + 1,
        count - 1,
    ):
        outputs.append(store.movement("saved", 1, index, by_species=True))
        outputs.append(store.event_counts("saved", 1, index))
        outputs.append(store.telemetry("saved", 1, index // 128))
    seconds = time.perf_counter() - start
    rss = peak_rss_bytes()
    if profiler:
        profiler.disable()
        profiler.dump_stats(args.profile)
    return {
        "case": args.case,
        "backends": backends(),
        "algorithms": algorithms,
        "seconds": seconds,
        "rss_bytes": rss,
        "state_sha256": digest(outputs),
        "chunk_decodes": calls,
        "retained_prefix_payload_bytes": getattr(store, "_prefix_cache_bytes", 0),
        "frames": count,
    }


def invoke(args, source, case, steps, profile=None):
    """Use a fresh isolated interpreter per sample and preserve worker failures."""
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--case",
        case,
        "--source",
        str(source),
        "--steps",
        str(steps),
        "--seed",
        str(args.seed),
        "--fixtures",
        str(args.fixtures),
    ]
    if profile:
        command += ["--profile", str(profile)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise RuntimeError(completed.stderr or completed.stdout)
    return json.loads(completed.stdout)


def benchmark(args):
    """Alternate pair order and require complete-state/replay equality."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.fixtures.mkdir(parents=True, exist_ok=True)
    if not (args.fixtures / "saved/playback/recording.json").exists():
        invoke(args, args.baseline, "fixture", 768)
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "seed": args.seed,
        "steps": args.steps,
        "repeats": args.repeats,
        "baseline": str(args.baseline),
        "source": str(args.source),
        "cases": [],
    }
    for case in args.cases:
        pairs = []
        for repeat in range(args.repeats):
            pair = {}
            for name in ("before", "after") if repeat % 2 == 0 else ("after", "before"):
                source = args.baseline if name == "before" else args.source
                pair[name] = invoke(
                    args, source, case, 64 if case == "grpo" else args.steps
                )
            for key in (
                "algorithms",
                "backends",
                "state_sha256",
                "replay_sha256",
                "tick",
                "updates",
                "frames",
            ):
                if pair["before"].get(key) != pair["after"].get(key):
                    raise AssertionError(f"{case}: before/after {key} mismatch")
            pairs.append(pair)
        row = {"case": case, "pairs": pairs}
        for name in ("before", "after"):
            row[name] = {
                "seconds": statistics.median(p[name]["seconds"] for p in pairs),
                "rss_bytes": statistics.median(p[name]["rss_bytes"] for p in pairs),
            }
        row["speedup"] = row["before"]["seconds"] / row["after"]["seconds"]
        report["cases"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"{case}: {row['before']['seconds']:.4f}s → {row['after']['seconds']:.4f}s "
            f"({row['speedup']:.3f}x); peak RSS "
            f"{row['before']['rss_bytes']/2**20:.1f} → "
            f"{row['after']['rss_bytes']/2**20:.1f} MiB; exact",
            flush=True,
        )


def main():
    """Parse worker or alternating benchmark controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".cache/dataflow-benchmark/report.json"
    )
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--case", choices=(*CASES, "fixture"), default="ppo", help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--profile", type=Path, help="Worker-only cProfile output for server queries"
    )
    args = parser.parse_args()
    args.source = args.source.resolve()
    args.output = args.output.resolve()
    args.fixtures = (args.fixtures or args.output.parent / "fixtures").resolve()
    if args.steps < 1 or args.repeats < 1:
        parser.error("steps and repeats must be positive")
    if args.worker:
        sys.path.insert(0, str(args.source))
        print(
            json.dumps(
                server_worker(args)
                if args.case == "server"
                else (
                    genesis_worker(args)
                    if args.case in ("genesis", "python_genesis")
                    else native_worker(args)
                )
            )
        )
    else:
        if args.baseline is None:
            parser.error(
                "--baseline must point to a frozen, separately built source tree"
            )
        args.baseline = args.baseline.resolve()
        benchmark(args)


if __name__ == "__main__":
    main()
