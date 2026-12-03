"""Heading-relative visual field geometry, independent of range and occlusion."""

import math
from wtf.simulation.actions import DIRECTIONS

# cos(75 degrees)**2, using the same closed form in the JavaScript renderer.
HALF_ANGLE_COS2 = {150: (2 - math.sqrt(3)) / 4, 180: 0.0, 210: (2 - math.sqrt(3)) / 4}


def vision_defaults(config):
    """Resolve the fresh-run field; captured legacy bodies keep circular sight."""
    for spec in config["species"].values():
        if spec.get("habitat", {}).get("mode") == "aquatic":
            spec["habitat"] = dict(spec["habitat"])
            if "water_only_vision" not in spec["habitat"]:
                if "vision" not in spec["habitat"]:
                    spec["habitat"]["vision"] = {
                        "stranded_radius": 2,
                        "stranded_animal_limit": 1,
                    }
                if isinstance(spec["habitat"]["vision"], dict):
                    spec["habitat"]["vision"] = dict(spec["habitat"]["vision"])
                    spec["habitat"]["vision"].setdefault("land_radius", 2)
        spec["body"] = dict(spec["body"])
        spec["body"].setdefault(
            "field_of_view_degrees", 210 if spec["diet"] == "prey" else 150
        )


def in_field(start, end, heading, degrees=360):
    """Include the origin and angular boundaries for configured visual fields."""
    if degrees == 360:
        return True
    if degrees not in HALF_ANGLE_COS2:
        raise ValueError("Visual field must be 150, 180, 210 or 360 degrees")
    hx, hy = DIRECTIONS[heading]
    dx, dy = end[0] - start[0], end[1] - start[1]
    dot = dx * hx + dy * hy
    cosine_squared = HALF_ANGLE_COS2[degrees]
    if degrees == 210:
        return dot >= 0 or dot * dot <= (dx * dx + dy * dy) * cosine_squared
    return dot >= 0 and (
        not cosine_squared or dot * dot >= (dx * dx + dy * dy) * cosine_squared
    )
