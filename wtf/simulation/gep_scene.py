"""GEP's fixed-width fuzzy scene: affordances, overlapping roles and species density."""

from functools import lru_cache
import math

from wtf.simulation.actions import DIRECTIONS
from wtf.simulation.compact_observations import SCENT_PARTS, compact_layout
from wtf.simulation.feeding import can_hunt, is_threat, resource_allowed
from wtf.simulation.habitats import (
    mode,
    movement_multiplier,
    visual_cell,
    aquatic_sight_allows,
    observed_animals,
)
from wtf.simulation.vision import in_field
from wtf.simulation.tracking import BODY_SECTOR_NAMES

ROLES = ("Food", "Edible animal", "Threat", "Peer", "Mate", "Competition")
SIDES = ("front", "right", "back", "left")
DIAGONALS = BODY_SECTOR_NAMES[1:]


def scene_names(config):
    """Return the exact fixed order captured in a GEP scene model signature."""
    # Reject malformed archive contracts before allocating their coordinate arrays.
    # pylint: disable=too-many-boolean-expressions,unidiomatic-typecheck
    rules = config["gep_scene"]
    if not isinstance(rules, dict) or set(rules) - {
        "species",
        "distance_bands",
        "movement_directions",
        "abundance_scale",
    }:
        raise ValueError("Invalid GEP scene contract")
    species = rules.get("species")
    bands = rules.get("distance_bands", 2)
    directions = rules.get("movement_directions", 4)
    scale = rules.get("abundance_scale", 2.0)
    if (
        not isinstance(species, list)
        or not species
        or any(not isinstance(name, str) or not name for name in species)
        or len(set(species)) != len(species)
        or type(bands) is not int
        or not 1 <= bands <= 4
        or type(directions) is not int
        or directions not in (4, 8)
        or type(scale) not in (int, float)
        or not math.isfinite(scale)
        or not 0.000001 <= scale <= 1000
        or 9
        + 6 * directions
        + 18
        + len(species) * bands
        + (4 if "scent_observation" in config else 0)
        > 4096
    ):
        raise ValueError("Invalid GEP scene dimensions or abundance scale")
    return _names(
        tuple(rules["species"]),
        rules.get("distance_bands", 2),
        rules.get("movement_directions", 4),
        "scent_observation" in config,
    )


@lru_cache(maxsize=128)
def _names(species, bands, directions, scent):
    names = [
        "Hunger",
        "Health",
        "Maturity",
        "Cooldown",
        "Self ready",
        "Water depth",
        "Flow forward",
        "Flow right",
        "Elevation",
    ]
    for side in SIDES if directions == 4 else DIAGONALS:
        names.extend(
            f"Move {side} {part}"
            for part in (
                "passable",
                "effort",
                "habitat danger",
                "peer blocker",
                "edible blocker",
                "threat blocker",
            )
        )
    for role in ROLES:
        names.extend(f"{role} role {part}" for part in ("forward", "right", "pressure"))
    for name in species:
        names.extend(f"Species {name} band {band + 1} density" for band in range(bands))
    if scent:
        names.extend(f"Scent {part}" for part in SCENT_PARTS)
    return tuple(names)


def band_memberships(distance, bands):
    """Linear adjacent hats partition normalized visible distance into fuzzy bands."""
    if bands == 1:
        return (1.0,)
    position = max(0.0, min(1.0, distance)) * (bands - 1)
    return tuple(max(0.0, 1.0 - abs(position - band)) for band in range(bands))


def _saturation(value, scale):
    return value / (value + scale)


@lru_cache(maxsize=128)
def _basis_plan(names):
    """Cache immutable source offsets only; never retain values or animal state."""
    fields = (
        "Energy",
        "Health",
        "Maturity",
        "Cooldown",
        "Self ready",
        "Water depth",
        "Flow forward",
        "Flow right",
        "Elevation",
    )
    return tuple(names.index(name) for name in fields), tuple(
        i for i, name in enumerate(names) if name.startswith("Scent ")
    )


def encode_scene(world, animal, template, basis, occupied, *, selected=None):
    """Summarize current sensed state, reusing an optional current-phase animal ID set."""
    # One observation phase owns all lookups; never retain moving bodies across steps.
    # pylint: disable=too-many-locals,too-many-branches,too-many-statements,protected-access
    # World state, basis and occupancy belong to one unchanged observation phase.
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    rules = template["gep_scene"]
    names = compact_layout(template).names

    fields, channels = _basis_plan(names)

    body = world.body(animal)
    spec = world.config["species"][animal.species]
    radius = body["vision_radius"]
    bonus = (
        body.get("water_vision_bonus", 0)
        if world.geography and world.geography.water
        else 0
    )
    limit = max(1, radius + bonus)
    scale = rules.get("abundance_scale", 2.0)
    bands = rules.get("distance_bands", 2)
    source_depth = world.geography.depth(animal.position) if world.geography else 0.0
    forward = DIRECTIONS[animal.heading]
    right = DIRECTIONS[(animal.heading + 1) % 4]

    if selected is None:
        selected = observed_animals(world, animal)

    def visible(position):
        if not aquatic_sight_allows(world, animal, position):
            return False
        if not visual_cell(world, spec, position):
            return False
        dx, dy = position[0] - animal.x, position[1] - animal.y
        if dx * dx + dy * dy > limit * limit:
            return False
        if not in_field(
            animal.position,
            position,
            animal.heading,
            body.get("field_of_view_degrees", 360),
        ):
            return False
        reach = (
            radius + min(bonus, world._water_sight_cells(animal.position, position))
            if bonus
            else radius
        )
        return dx * dx + dy * dy <= reach * reach and world._perception_visible(
            animal.position, position
        )

    values = [basis[index] for index in fields]
    result = [1.0 - values[0], *values[1:]]
    offsets = (
        ((1, 0), (0, 1), (-1, 0), (0, -1))
        if rules.get("movement_directions", 4) == 4
        else ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    )
    for f, r in offsets:
        position = (
            animal.x + f * forward[0] + r * right[0],
            animal.y + f * forward[1] + r * right[1],
        )
        wet = world.geography.depth(position) if world.geography else 0.0
        action = (
            "swim"
            if mode(spec) == "land"
            and (source_depth or wet)
            and "swim" in spec["allowed_actions"]
            else "move_forward"
        )
        passable = not world.movement_block_reason(animal, position, action, occupied)
        # Diagonals are route cues; actual action menus remain cardinal.
        if f and r:
            passable = passable and any(
                not world.movement_block_reason(
                    animal,
                    (
                        animal.x + df * forward[0] + dr * right[0],
                        animal.y + df * forward[1] + dr * right[1],
                    ),
                    action,
                    occupied,
                )
                for df, dr in ((f, 0), (0, r))
            )
        effort = body["movement_cost"] * movement_multiplier(
            spec
        ) + world.terrain_move_cost(animal, position, action)
        danger = 0.0
        if mode(spec) == "aquatic" and not wet:
            effort += spec.get("habitat", {}).get("dry_energy_cost", 2.0)
            danger = spec.get("habitat", {}).get("dry_damage", 1.0) / body["max_health"]
        elif mode(spec) == "land" and wet:
            danger = wet / 10.0
        target = occupied.get(position)
        sensed = (
            target is not None
            and (selected is None or target.id in selected)
            and visible(position)
        )
        result.extend(
            (
                float(passable),
                min(1.0, effort / body["max_energy"]),
                min(1.0, danger),
                float(sensed and target.species == animal.species),
                float(
                    sensed and can_hunt(world.config, animal.species, target.species)
                ),
                float(
                    sensed and is_threat(world.config, animal.species, target.species)
                ),
            )
        )

    totals = [[0.0, 0.0, 0.0] for _ in ROLES]
    density = {name: [0.0] * bands for name in rules["species"]}

    def contribute(role, position, amount=1.0):
        dx, dy = position[0] - animal.x, position[1] - animal.y
        distance = math.sqrt(dx * dx + dy * dy)
        weight = amount / (1.0 + distance / limit)
        row = totals[role]
        if distance:
            row[0] += weight * (dx * forward[0] + dy * forward[1]) / distance
            row[1] += weight * (dx * right[0] + dy * right[1]) / distance
        row[2] += weight

    # Reuse the decision phase's spatial buckets; sorting IDs fixes reduction order.
    buckets = world._mate_context[2]
    nearby = []
    for species in rules["species"]:
        for sex in ("female", "male"):
            for by in range((animal.y - limit) // 8, (animal.y + limit) // 8 + 1):
                for bx in range((animal.x - limit) // 8, (animal.x + limit) // 8 + 1):
                    nearby.extend(buckets.get((species, sex, bx, by), ()))
    status = world._mate_context[3]
    for target in sorted(nearby, key=lambda other: other.id):
        if (
            target.id == animal.id
            or (selected is not None and target.id not in selected)
            or not visible(target.position)
        ):
            continue
        dx, dy = target.x - animal.x, target.y - animal.y
        distance = math.sqrt(dx * dx + dy * dy)
        for band, membership in enumerate(band_memberships(distance / limit, bands)):
            density[target.species][band] += membership
        peer = target.species == animal.species
        if can_hunt(world.config, animal.species, target.species):
            contribute(1, target.position)
        if is_threat(world.config, animal.species, target.species):
            contribute(2, target.position)
        if peer:
            contribute(3, target.position)
            if target.sex != animal.sex and status[target.id][2]:
                contribute(4, target.position)
            if spec.get("competition", {}).get("enabled", False):
                contribute(5, target.position)
    for position, resource in world.resources.items():
        if (
            abs(position[0] - animal.x) <= limit
            and abs(position[1] - animal.y) <= limit
            and resource.quantity > 0
            and resource_allowed(world, animal, position)
            and visible(position)
        ):
            capacity = (
                world.config.get("aquatic_resources", world.config["resources"])
                if world.geography and world.geography.depth(position)
                else world.config["resources"]
            )
            contribute(
                0,
                position,
                min(1.0, resource.quantity / capacity["capacity_per_patch"]),
            )
    for f, r, mass in totals:
        result.extend(
            (
                f / mass if mass else 0.0,
                r / mass if mass else 0.0,
                _saturation(mass, scale),
            )
        )
    for name in rules["species"]:
        result.extend(_saturation(count, scale) for count in density[name])
    if "scent_observation" in template:
        f = r = freshness = total = strength = 0.0
        for start in range(0, len(channels), 4):
            fi, ri, si, ai = channels[start : start + 4]
            amount = basis[si]
            f += basis[fi] * amount
            r += basis[ri] * amount
            freshness += basis[ai] * amount
            strength = max(strength, amount)
            total += amount
        result.extend(
            (
                f / total if total else 0.0,
                r / total if total else 0.0,
                strength,
                freshness / total if total else 0.0,
            )
        )
    return tuple(result)
