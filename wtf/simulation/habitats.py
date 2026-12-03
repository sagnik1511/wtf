"""Configured habitat rules; physical suitability never chooses an action."""

from heapq import nsmallest

from wtf.simulation.vision import in_field


def mode(spec):
    """Absent habitat retains the original terrestrial behavior."""
    return spec.get("habitat", {}).get("mode", "land")


def suitable(spec, depth):
    """Founder, resource access, mating and birth suitability for one cell."""
    kind = mode(spec)
    return kind == "flying" or bool(depth) == (kind == "aquatic")


resource_access = suitable


def movement_multiplier(spec):
    """Flying effort is configured independently from terrain elevation."""
    return spec.get("habitat", {}).get(
        "movement_energy_multiplier", 1.5 if mode(spec) == "flying" else 1.0
    )


def habitat_metabolism(world, animal, events, event_type):
    """Apply progressive stranding cost; return whether stranding killed it."""
    spec = world.config["species"][animal.species]
    if mode(spec) != "aquatic":
        return False
    key = str(animal.id)
    if world.geography and world.geography.depth(animal.position):
        world._habitat_state.pop(key, None)  # pylint: disable=protected-access
        return False
    # This private counter is checkpointed once, never repeated in replay frames.
    state = world._habitat_state  # pylint: disable=protected-access
    steps = state.get(key, 0) + 1
    state[key] = steps
    rules = spec.get("habitat", {})
    world._terrain_charge(  # pylint: disable=protected-access
        animal, rules.get("dry_energy_cost", 2.0), events, "stranding"
    )
    damage = min(
        animal.health,
        rules.get("dry_damage", 1.0)
        + rules.get("dry_damage_growth", 0.05) * (steps - 1),
    )
    animal.health -= damage
    if damage:
        events.append(
            event_type("damage_taken", animal.id, amount=damage, cause="stranding")
        )
    return animal.health <= 0


def water_only_vision(spec):
    """Honor the explicit legacy aquatic target-cell filter; omission stays ordinary."""
    return mode(spec) == "aquatic" and spec.get("habitat", {}).get(
        "water_only_vision", False
    )


def visual_cell(world, spec, position):
    """Apply the legacy water-only target filter without changing movement rules."""
    return not water_only_vision(spec) or bool(
        world.geography and world.geography.depth(position)
    )


def stranded_vision(world, animal):
    """Return captured stranding controls only while an aquatic observer is dry."""
    spec = world.config["species"][animal.species]
    if mode(spec) != "aquatic" or (
        world.geography and world.geography.depth(animal.position)
    ):
        return None
    return spec.get("habitat", {}).get("vision")


def aquatic_sight_allows(world, animal, position):
    """Apply captured land-target and stranded caps without changing feature scales."""
    spec = world.config["species"][animal.species]
    if mode(spec) != "aquatic":
        return True
    rules = spec.get("habitat", {}).get("vision")
    if rules is None:
        return True
    squared = (position[0] - animal.x) ** 2 + (position[1] - animal.y) ** 2
    if (
        not (world.geography and world.geography.depth(animal.position))
        and squared > rules.get("stranded_radius", 2) ** 2
    ):
        return False
    # Captured older vision objects omitted this field and keep unrestricted land targets.
    return (
        "land_radius" not in rules
        or bool(world.geography and world.geography.depth(position))
        or squared <= rules["land_radius"] ** 2
    )


def personally_visible(world, observer, target, cached=False):
    """Current range/field/ray check, independent of general top-k target slots."""
    # Static ray caches belong to the world; no animal-dependent result is retained.
    # pylint: disable=protected-access
    if not aquatic_sight_allows(world, observer, target.position) or not visual_cell(
        world, world.config["species"][observer.species], target.position
    ):
        return False
    body = world.body(observer)
    radius = body["vision_radius"]
    bonus = body.get("water_vision_bonus", 0) if world.geography else 0
    dx, dy = target.x - observer.x, target.y - observer.y
    squared = dx * dx + dy * dy
    if squared > (radius + bonus) ** 2 or not in_field(
        observer.position,
        target.position,
        observer.heading,
        body.get("field_of_view_degrees", 360),
    ):
        return False
    if bonus:
        if not hasattr(world, "_water_sight_cache"):
            world._prepare_sight_context()
        radius += min(
            bonus, world._water_sight_cells(observer.position, target.position)
        )
    ray = world._perception_visible if cached else world.visible
    return squared <= radius * radius and ray(observer.position, target.position)


def observed_animals(world, animal):
    """Globally select current visible identities; None means no additional limit."""
    rules = stranded_vision(world, animal)
    if rules is None:
        return None
    radius_squared = rules.get("stranded_radius", 2) ** 2
    limit = rules.get("stranded_animal_limit", 1)

    def candidates():
        for other in world.animals.values():
            if other.id == animal.id:
                continue
            dx, dy = other.x - animal.x, other.y - animal.y
            squared = dx * dx + dy * dy
            if squared <= radius_squared and personally_visible(world, animal, other):
                yield squared, other.id

    if limit == 1:
        best = min(candidates(), default=None)
        return frozenset(() if best is None else (best[1],))
    return frozenset(identity for _, identity in nsmallest(limit, candidates()))
