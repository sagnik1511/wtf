"""Configured habitat rules; physical suitability never chooses an action."""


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
