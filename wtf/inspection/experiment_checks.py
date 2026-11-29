"""Small persisted summaries and champion metadata complement streamed replay evidence."""

# Compact JSON summary fields intentionally mirror the persisted schema; sharing
# literal keys with independent offline study tools would couple unrelated readers.
# pylint: disable=duplicate-code

from collections import Counter, defaultdict
import json
from pathlib import Path


def ratio(numerator, denominator):
    """Use null for unavailable or empty denominators."""
    return numerator / denominator if denominator else None


def read_optional(path, default):
    """Missing legacy metadata is unavailable; malformed metadata still raises."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def compact_episodes(config, summaries):
    """Keep episode-level counts and exposure, not duplicate individual histories."""
    founders, offset = {}, 0
    for species, spec in config["species"].items():
        founders[species] = range(offset, offset + spec["initial_population"])
        offset += spec["initial_population"]
    rows = []
    for record in summaries:
        row = {
            key: record.get(key)
            for key in (
                "run",
                "seed",
                "tick",
                "populations",
                "births",
                "deaths",
                "kills",
            )
        }
        exposure, descendant_deaths = {}, {}
        for species in config["species"]:
            if "lifespans" not in record or "survivors" not in record:
                exposure[species] = None
                descendant_deaths[species] = None
                continue
            lives = record["lifespans"] + record["survivors"]
            exposure[species] = sum(a["age"] for a in lives if a["species"] == species)
            descendant_deaths[species] = sum(
                a["species"] == species and a["id"] not in founders[species]
                for a in record["lifespans"]
            )
        row["animal_steps"] = exposure
        row["descendant_deaths"] = descendant_deaths
        rows.append(row)
    return rows


def metric_values(rows, key, species):
    """A present empty cumulative counter means zero; absent telemetry is unknown."""
    if not rows or any(not isinstance(row.get(key), dict) for row in rows):
        return None
    if key == "populations" and any(species not in row[key] for row in rows):
        return None
    values = [row[key].get(species, 0) for row in rows]
    return values if all(value is not None for value in values) else None


def aggregate_episodes(config, rows):
    """Pool rates using animal-time, retaining missing legacy outcome fields."""
    count = len(rows)
    species = {}
    for name in config["species"]:
        exposure = [r["animal_steps"][name] for r in rows]
        births = metric_values(rows, "births", name)
        kills = metric_values(rows, "kills", name)
        populations = metric_values(rows, "populations", name)
        total_births = sum(births) if births is not None else None
        total_exposure = (
            sum(exposure) if rows and all(v is not None for v in exposure) else None
        )
        species[name] = {
            "mean_final_population": (
                ratio(sum(populations), count) if populations is not None else None
            ),
            "extinction_episodes": (
                sum(p == 0 for p in populations) if populations is not None else None
            ),
            "births": total_births,
            "mean_births": ratio(total_births, count) if births is not None else None,
            "episodes_with_births": (
                sum(b > 0 for b in births) if births is not None else None
            ),
            "animal_steps": total_exposure,
            "births_per_1000_animal_steps": (
                ratio(1000 * total_births, total_exposure)
                if births is not None
                else None
            ),
            "kills": sum(kills) if kills is not None else None,
        }
    deaths = Counter()
    complete_deaths = bool(rows) and all(
        isinstance(row.get("deaths"), dict) for row in rows
    )
    if complete_deaths:
        for row in rows:
            deaths.update(row["deaths"])
    steps = [r.get("tick") for r in rows]
    return {
        "episodes": count,
        "mean_steps": (
            ratio(sum(steps), count) if all(v is not None for v in steps) else None
        ),
        "deaths_by_cause": dict(deaths) if complete_deaths else None,
        "species": species,
    }


def champion_progression(folder, selected_runs):
    """Read only small champion indexes, never optimizer/weight or recovery blobs."""
    pools = defaultdict(
        lambda: {
            "metadata_exports": 0,
            "classified_exports": 0,
            "promotions": 0,
            "last_improvement_run": None,
        }
    )
    paths = [
        path
        for path in (folder / "champions").glob("run_*.json")
        if path.stem.removeprefix("run_").isdigit()
    ]
    for path in sorted(paths, key=lambda path: int(path.stem.removeprefix("run_"))):
        run = int(path.stem.removeprefix("run_"))
        if run not in selected_runs:
            continue
        library = read_optional(path, {})
        for entry in library.get("entries", []):
            key = (entry.get("species"), entry.get("sex"), entry.get("criterion"))
            pool = pools[key]
            pool["metadata_exports"] += 1
            if isinstance(entry.get("improved"), bool):
                pool["classified_exports"] += 1
                if entry["improved"]:
                    pool["promotions"] += 1
                    pool["last_improvement_run"] = run
            source = entry.get("source", {})
            pool["latest_best"] = {
                k: source.get(k)
                for k in (
                    "run",
                    "seed",
                    "animal_id",
                    "age",
                    "body_generation",
                    "kills",
                    "health",
                )
            }
            pool["latest_best"]["model_generation"] = entry.get("model_generation")
            pool["latest_best"]["rank"] = entry.get("rank")
    return [
        {"species": name, "sex": sex, "criterion": criterion, **pool}
        for (name, sex, criterion), pool in sorted(
            pools.items(), key=lambda item: tuple(str(v) for v in item[0])
        )
    ]


def artifact_sizes(folder):
    """Stat physical stored files without decompressing any model or playback."""
    groups = defaultdict(Counter)
    for path in folder.rglob("*"):
        if not path.is_file() or path.is_symlink() or path.name.startswith("analysis"):
            continue
        relative = path.relative_to(folder)
        group = relative.parts[0] if len(relative.parts) > 1 else "metadata"
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            # Live checkpoint retention can remove a file after the directory scan.
            continue
        groups[group]["files"] += 1
        groups[group]["file_bytes"] += size
    return {name: dict(counts) for name, counts in sorted(groups.items())}


def experiment_checks(folder, config, recording, run=None, *, include_artifacts=False):
    """Summarize complete episodes separately from partial or missing playback."""
    folder = Path(folder)
    manifest = read_optional(folder / "manifest.json", {})
    summaries = read_optional(folder / "summary.json", [])
    if not isinstance(summaries, list):
        raise ValueError(
            "Expected summary.json to contain a list of completed episodes"
        )
    chosen = [row for row in summaries if run is None or row.get("run") == run]
    rows = compact_episodes(config, chosen)
    replay_runs = [
        r["run"]
        for r in recording.get("runs", [])
        if r.get("chunk_count") and (run is None or r["run"] == run)
    ]
    size = min(10, max(1, len(rows) // 3))
    return {
        "recording_status": recording.get("status", "unknown"),
        "engine": manifest.get("engine"),
        "mode": manifest.get("mode", recording.get("mode")),
        "warm_started": (
            bool(manifest["initialized_from"])
            if "initialized_from" in manifest
            else None
        ),
        "resumed_from_checkpoint": (
            bool(manifest["resumed_from"]) if "resumed_from" in manifest else None
        ),
        "world_seed_policy": config.get("experiment", {}).get("world_seed_policy"),
        "configured_episodes": config.get("experiment", {}).get("runs"),
        "summary_available": (folder / "summary.json").is_file(),
        "completed_episodes": (
            len(rows) if (folder / "summary.json").is_file() else None
        ),
        "recorded_episodes": replay_runs,
        "summary_only_episodes": [
            r["run"] for r in rows if r["run"] not in replay_runs
        ],
        "comparison_window_episodes": size if rows else 0,
        "overall": aggregate_episodes(config, rows),
        "early": aggregate_episodes(config, rows[:size]),
        "late": aggregate_episodes(config, rows[-size:]),
        "episodes": rows,
        "champion_pools": champion_progression(
            folder, {r["run"] for r in rows} | set(replay_runs)
        ),
        "storage_policy": manifest.get("storage_policy", {}),
        "capture_policy": {
            key: config.get("recording", {}).get(key)
            for key in (
                "enabled",
                "profile",
                "record_last_episodes",
                "frame_every_steps",
                "diagnostics_every_steps",
                "record_activations",
            )
        },
        "artifact_sizes": artifact_sizes(folder) if include_artifacts else None,
    }
