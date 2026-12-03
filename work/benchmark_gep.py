"""Compare bounded GEP top-k lookup with exact full-sort matching; no simulations.

This measures matching only, not complete training-loop speed or total process
RAM. Tracemalloc reports temporary Python allocations during each lookup.
"""

# Independent baseline arithmetic must not reuse the optimized matching path.
# pylint: disable=duplicate-code

import argparse
from functools import partial
import json
import math
import random
import statistics
import time
import tracemalloc

from wtf.config import load
from wtf.learning.gep import GEPMemory, compact_feature_names


# An independent baseline deliberately repeats the exact weighting arithmetic.
# Sharing that path with the optimized implementation would weaken the comparison.
# pylint: disable-next=duplicate-code
def full_sort(memory, state, action):
    """Exact pre-optimization lookup used as a numerical reference."""
    rows = [
        (memory.distance(state, row["state"]), index, row)
        for index, row in enumerate(memory.rows)
        if row["action"] == action
    ]
    rows.sort(key=lambda item: (item[0], item[1]))
    result = []
    for distance, _, row in rows[: memory.rules["neighbors"]]:
        similarity = math.exp(-0.5 * (distance / memory.rules["bandwidth"]) ** 2)
        age = max(0, memory.clock - row["last_seen"])
        recency = 0.1 + 0.9 * math.exp2(
            -min(1024.0, age / memory.rules["recency_half_life"])
        )
        result.append(
            {
                "row": row,
                "distance": distance,
                "similarity": similarity,
                "weight": similarity * recency * row["count"],
            }
        )
    return result


def measure(function, repetitions):
    """Measure repeated lookup separately from allocation instrumentation."""
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repetitions):
            function()
        samples.append((time.perf_counter() - start) / repetitions)
    tracemalloc.start()
    function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return statistics.median(samples), peak


def main(argv=None):
    """Print reproducible exactness, lookup latency and temporary-memory results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, nargs="+", default=[128, 512, 4096])
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args(argv)
    if args.queries < 1 or any(n < 1 or n > 4096 for n in args.cases):
        parser.error("queries must be positive; cases must be between 1 and 4096")
    config = next(iter(load("gep")["brains"].values()))
    rng = random.Random(100)
    width = len(compact_feature_names(config))
    for size in args.cases:
        memory = GEPMemory(config, capacity=size)
        # A populated retained bank avoids timing insertion or prototype eviction.
        memory.rows = [
            {
                "state": [rng.random() for _ in range(width)],
                "action": "move_forward",
                "count": index + 1,
                "mean_return": rng.uniform(-2, 2),
                "m2": 0.0,
                "last_seen": index,
                "significance": 2.0,
                "owner": str(index),
            }
            for index in range(size)
        ]
        memory.clock = size
        query = [rng.random() for _ in range(width)]
        optimized = partial(memory.neighbors, query, "move_forward")
        reference = partial(full_sort, memory, query, "move_forward")
        if optimized() != reference():
            raise AssertionError("GEP bounded lookup differs from exact full sort")
        before, before_peak = measure(reference, args.queries)
        after, after_peak = measure(optimized, args.queries)
        print(
            json.dumps(
                {
                    "cases": size,
                    "compact_width": width,
                    "neighbors": memory.rules["neighbors"],
                    "exact_matches": True,
                    "full_sort_us": round(before * 1e6, 3),
                    "bounded_lookup_us": round(after * 1e6, 3),
                    "speedup": round(before / after, 3),
                    "full_sort_temporary_bytes": before_peak,
                    "bounded_temporary_bytes": after_peak,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
