"""Configured food relationships; eligibility never selects an animal's action."""


def eats_resources(config, species):
    """Whether this species may consume resource patches."""
    spec = config["species"][species]
    return spec.get("feeding", {}).get(
        "resources", spec["diet"] in ("resource", "omnivore")
    )


def can_hunt(config, species, target_species, *, physical=False):
    """Resolve directed edible relationships, preserving old captured physics."""
    spec = config["species"][species]
    if "feeding" in spec:
        return target_species in spec["feeding"].get("prey", {})
    return config["species"][target_species]["diet"] == "resource" and (
        physical or spec["diet"] == "prey"
    )


def is_threat(config, species, target_species):
    """Configured threats are sensory information, never automatic fleeing."""
    spec = config["species"][species]
    if "feeding" in spec:
        return target_species in spec["feeding"].get("threats", ())
    return (
        spec["diet"] == "resource"
        and config["species"][target_species]["diet"] == "prey"
    )


def resource_allowed(world, animal, position):
    """Match terrestrial/aquatic resource patches to a configured habitat."""
    spec = world.config["species"][animal.species]
    if not eats_resources(world.config, animal.species):
        return False
    if "habitat" not in spec:
        return True
    wet = bool(world.geography and world.geography.depth(position))
    mode = spec["habitat"].get("mode", "land")
    return mode == "flying" or wet == (mode == "aquatic")


def resource_conversion(world, animal):
    """Energy per unit of consumed resource, including a species override."""
    spec = world.config["species"][animal.species]
    return spec.get("feeding", {}).get(
        "resource_energy_per_unit", world.body(animal).get("energy_per_food_unit", 0)
    )


def kill_energy(world, animal, target_species):
    """Energy from one kill of the configured edible species."""
    spec = world.config["species"][animal.species]
    return (
        spec.get("feeding", {})
        .get("prey", {})
        .get(target_species, {})
        .get("energy_per_kill", world.body(animal).get("energy_per_kill", 0))
    )


def reward_multiplier(config, species, target_species=None):
    """Scale feeding feedback without altering energy or action logits."""
    rules = config["species"][species].get("feeding", {})
    if target_species is None:
        return rules.get("resource_reward_multiplier", 1)
    return rules.get("prey", {}).get(target_species, {}).get("reward_multiplier", 1)


def validate_feeding(config, name, spec):
    """Validate directed species edges and explicit numerical food values."""
    # Deferred to avoid a configuration/world import cycle.
    # pylint: disable=import-outside-toplevel,cyclic-import
    from wtf.config import obj, num, fail

    path = f"species.{name}.feeding"
    rules = spec["feeding"]
    obj(
        rules,
        path,
        (),
        optional=(
            "resources",
            "prey",
            "resource_energy_per_unit",
            "resource_reward_multiplier",
            "threats",
        ),
    )
    if "resources" in rules and not isinstance(rules["resources"], bool):
        fail(path + ".resources", "must be boolean")
    for key in ("resource_energy_per_unit", "resource_reward_multiplier"):
        if key in rules:
            num(rules[key], path + "." + key, 0, 100000)
    prey = rules.get("prey", {})
    if not isinstance(prey, dict):
        fail(path + ".prey", "must be an object mapping edible species to food values")
    for target, values in prey.items():
        if target not in config["species"] or target == name:
            fail(
                path + ".prey",
                "targets must be other known species; "
                "use challenge for same-species contests",
            )
        obj(
            values,
            path + ".prey." + target,
            (),
            optional=("energy_per_kill", "reward_multiplier"),
        )
        for key, value in values.items():
            num(value, path + ".prey." + target + "." + key, 0, 100000)
    threats = rules.get("threats", [])
    if (
        not isinstance(threats, list)
        or any(
            not isinstance(value, str) or value not in config["species"]
            for value in threats
        )
        or len(set(threats)) != len(threats)
    ):
        fail(path + ".threats", "must be a list of unique known species")
    if not eats_resources(config, name) and not prey:
        fail(path, "must permit resources or at least one edible animal species")
