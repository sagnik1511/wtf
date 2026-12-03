"""Strict JSON decoding for fresh configuration and geography boundaries only."""

import json
import math


def loads(text, source="JSON"):
    """Reject ambiguous keys and non-finite numbers before semantic validation."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate object key {key!r}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"non-finite number {value}")

    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"non-finite number {value}")
        return result

    try:
        return json.loads(
            text, object_pairs_hook=pairs, parse_constant=constant, parse_float=number
        )
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{source}: {error}") from error
