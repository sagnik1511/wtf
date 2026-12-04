"""Matched PPO association comparison; save summaries, never replay/model artifacts."""

import argparse
import copy
import json
from pathlib import Path
import statistics
import time

from wtf.config import load, validate
from wtf.experiment.native import NativeExperiment
from wtf.experiment.runner import Experiment
from wtf.learning.brains import load_model_weights, model_signature, model_snapshot
from wtf.simulation.compact_observations import compact_layout


def matched_start(config):
    """Add zero peer columns while preserving founder parameters and action RNGs.

    This comparison helper is intentionally PPO-only. It is not a production
    saved-brain migration API. Auxiliary and late heads retain their exact values.
    """
    baseline = Experiment(config)
    extended = copy.deepcopy(config)
    for template in extended["brains"].values():
        template["group_observation"] = {"radius": 6, "max_neighbors": 8}
    treatment = Experiment(validate(extended))
    for identity, original in baseline.brains.items():
        target = treatment.brains[identity]
        model = model_snapshot(original)
        model["signature"] = model_signature(target.config, target.actions)
        first = model["parameters"][0]
        width = len(first["weights"]) // len(first["bias"])
        offset = compact_layout(original.config).physical_width
        first["weights"] = [
            value
            for row in range(len(first["bias"]))
            for value in (
                first["weights"][row * width : row * width + offset]
                + [0.0] * 8
                + first["weights"][row * width + offset : (row + 1) * width]
            )
        ]
        load_model_weights(target, model)
        target.rng.setstate(original.rng.getstate())
        # The added cues start neutral, rather than comparing unrelated networks.
        left = original.diagnostics(baseline.observations[identity])
        right = target.diagnostics(treatment.observations[identity])
        for key in ("action_probabilities", "state_value", "entropy"):
            if left[key] != right[key]:
                raise AssertionError(f"Founder {identity}: unequal initial {key}")
    return baseline, treatment


def summary(row):
    """Separate right-censored survivors from completed lifespans."""
    result = {
        key: row[key]
        for key in ("run", "seed", "tick", "populations", "births", "kills", "deaths")
    }
    species = row["populations"]
    result["survival"] = {}
    for name in species:
        dead = [a["age"] for a in row["lifespans"] if a["species"] == name]
        alive = [a["age"] for a in row["survivors"] if a["species"] == name]
        result["survival"][name] = {
            "animal_steps": sum(dead) + sum(alive),
            "completed_lifespans": len(dead),
            "mean_completed_lifespan": statistics.mean(dead) if dead else None,
            "survivors": len(alive),
            "oldest_survivor": max(alive, default=None),
        }
    return result


def run(experiment):
    """Use the native owner for execution; export state once per episode only."""
    native = NativeExperiment.from_experiment(experiment)
    started = time.perf_counter()
    while True:
        native.run()
        if not native.next_run():
            break
    seconds = time.perf_counter() - started
    checkpoint = native.checkpoint()
    return {
        "seconds": seconds,
        "episodes": [summary(row) for row in checkpoint["summaries"]],
    }


def main():
    """Run controlled pairs sequentially to bound host memory and disk use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", default="seaside_150_v7")
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument(
        "--output", type=Path, default=Path(".cache/association-comparison.json")
    )
    args = parser.parse_args()
    if args.steps < 1 or args.episodes < 1:
        parser.error("Use positive steps/episodes")
    config = load(args.environment)
    if any(
        b["type"] != "ppo"
        or b.get("observation_version") not in (7, 8)
        or "group_observation" in b
        for b in config["brains"].values()
    ):
        parser.error(
            "Comparison requires ordinary PPO V7/V8 with group observations absent"
        )
    config["world"]["max_steps"] = args.steps
    config["experiment"].update(runs=args.episodes, world_seed_policy="increment")
    config["recording"]["enabled"] = False
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        config["seed"] = seed
        baseline, treatment = matched_start(validate(config))
        pair = {"seed": seed, "initial_predictions_equal": True}
        for name, experiment in (("current", baseline), ("groups", treatment)):
            pair[name] = run(experiment)
            print(f"seed={seed} {name}: {pair[name]['seconds']:.2f}s", flush=True)
            for row in pair[name]["episodes"]:
                print(
                    f"  episode={row['run']} steps={row['tick']} "
                    f"population={row['populations']} births={row['births']}",
                    flush=True,
                )
        rows.append(pair)
        args.output.write_text(
            json.dumps(
                {
                    "environment": args.environment,
                    "steps": args.steps,
                    "episodes": args.episodes,
                    "pairs": rows,
                },
                indent=2,
            )
            + "\n"
        )
    print(f"Compact summary: {args.output}")


if __name__ == "__main__":
    main()
