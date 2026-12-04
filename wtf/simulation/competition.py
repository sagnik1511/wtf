"""Same-species contests and fresh defaults; no learner or viewer dependencies."""

from wtf.simulation.feeding import eats_resources, resource_allowed, resource_conversion
from wtf.simulation.habitats import suitable as habitat_suitable

COMPETITION_DEFAULTS = {
    "enabled": True,
    "damage": 5.0,
    "energy_cost": 1.0,
    "food": True,
    "blocked_path": True,
    "aggression": True,
}


def competition_defaults(config):
    """Resolve fresh action contracts; leave malformed values for validation."""
    if not isinstance(config, dict) or not isinstance(config.get("species"), dict):
        return
    brains = config.get("brains", {})
    for spec in config["species"].values():
        if not isinstance(spec, dict):
            continue
        rules = spec.get("competition", {})
        if not isinstance(rules, dict):
            continue
        rules = dict(rules)
        rules.setdefault("enabled", True)
        spec["competition"] = rules
        if rules["enabled"] is not True:
            continue
        for name, value in COMPETITION_DEFAULTS.items():
            rules.setdefault(
                name,
                (
                    False
                    if name == "aggression" and rules.get("mode") == "preference"
                    else value
                ),
            )
        if rules.get("mode") == "preference":
            continue
        actions = spec.get("allowed_actions")
        if not isinstance(actions, list) or "challenge" in actions:
            continue
        spec["allowed_actions"] = [*actions, "challenge"]
        name = spec.get("brain")
        brain = (
            brains.get(name)
            if isinstance(brains, dict) and isinstance(name, str)
            else None
        )
        if (
            isinstance(brain, dict)
            and brain.get("observation_version", 1) in (7, 8)
            and brain.get("observation_actions") == actions
        ):
            brain["observation_actions"] = list(spec["allowed_actions"])


def food_patch(world, animal):
    """Resolve the local food patch used by contest eligibility."""
    body = world.body(animal)
    if (
        not eats_resources(world.config, animal.species)
        or animal.energy >= body["max_energy"]
        or body["bite_size"] <= 0
        or resource_conversion(world, animal) <= 0
    ):
        return None
    return next(
        (
            p
            for p in (animal.position, world.front(animal))
            if resource_allowed(world, animal, p)
            and p in world.resources
            and world.resources[p].quantity > 0
        ),
        None,
    )


def opportunity(world, animal, positions):
    """Physical opportunity only; do not inspect future actions or consume RNG."""

    # This import is deferred until the operation runs, after both modules have
    # initialized.
    # pylint: disable=cyclic-import

    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel

    rules = world.config["species"][animal.species].get("competition", {})
    if (
        not rules.get("enabled", False)
        or rules.get("mode") == "preference"
        or animal.health <= 0
        or animal.energy <= rules.get("energy_cost", 1.0)
        or not habitat_suitable(
            world.config["species"][animal.species],
            world.geography.depth(animal.position) if world.geography else 0,
        )
    ):
        return None, None

    def eligible(target):
        return (
            target is not None
            and target.id != animal.id
            and target.species == animal.species
            and target.health > 0
            and habitat_suitable(
                world.config["species"][target.species],
                world.geography.depth(target.position) if world.geography else 0,
            )
        )

    target = positions.get(world.front(animal))
    if eligible(target):
        patch = food_patch(world, animal)
        if (
            rules.get("food", True)
            and patch is not None
            and patch == food_patch(world, target)
        ):
            return target, "food"
        if rules.get("blocked_path", True):
            return target, "blocked_path"
        if rules.get("aggression", True):
            return target, "aggression"
    if rules.get("aggression", True):
        from wtf.simulation.world import DIRECTIONS

        nearby = (
            positions.get((animal.x + dx, animal.y + dy)) for dx, dy in DIRECTIONS
        )
        target = min(
            (a for a in nearby if eligible(a)), key=lambda a: a.id, default=None
        )
        if target is not None:
            return target, "aggression"
    return None, None


def _advance(world, winner, loser, events, Event, occupied):
    """Advance only the challenger; never swap or push through terrain/occupants."""

    # This import is deferred until the operation runs, after both modules have
    # initialized.
    # pylint: disable=cyclic-import

    # These callback/keyword names are fixed by the stdlib or injected constructor
    # interface.
    # pylint: disable=invalid-name
    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-arguments
    # pylint: disable=too-many-locals
    # pylint: disable=too-many-positional-arguments
    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel
    # This internal collaborator intentionally inspects the owning component's private
    # state.
    # pylint: disable=protected-access

    destination = loser.position
    # The destination is the opponent's cell; exclude it without copying the set.
    present = destination in occupied
    occupied.discard(destination)
    reason = world.movement_block_reason(winner, destination, "move_forward", occupied)
    if present:
        occupied.add(destination)
    if reason:
        return
    retreat = None
    if loser.health > 0:
        from wtf.simulation.world import DIRECTIONS

        choices = [(loser.x + dx, loser.y + dy) for dx, dy in DIRECTIONS]
        choices.sort(
            key=lambda p: (-((p[0] - winner.x) ** 2 + (p[1] - winner.y) ** 2), p)
        )
        retreat = next(
            (
                p
                for p in choices
                if not world.movement_block_reason(loser, p, "move_forward", occupied)
            ),
            None,
        )
        if retreat is None:
            return
    # Check both destinations before changing either body.
    for animal, target, kind in (
        (loser, retreat, "displaced"),
        (winner, destination, "contest_moved"),
    ):
        if target is None:
            continue
        cost = world.body(animal)["movement_cost"] + world.terrain_move_cost(
            animal, target, "move_forward"
        )
        world._terrain_charge(animal, cost, events, "competition_movement")
        occupied.discard(animal.position)
        animal.x, animal.y = target
        occupied.add(target)
        events.append(
            Event(kind, animal.id, position=list(target), cause="competition")
        )


def resolve(world, actions, events):
    """One contest per participant per step; return food priority, deaths, successes."""

    # This import is deferred until the operation runs, after both modules have
    # initialized.
    # pylint: disable=cyclic-import

    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-branches
    # pylint: disable=too-many-locals
    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel
    # This internal collaborator intentionally inspects the owning component's private
    # state.
    # pylint: disable=protected-access

    from wtf.simulation.world import Event

    positions = {a.position: a for a in world.animals.values()}
    challengers = [a for a in world.animals.values() if actions[a.id] == "challenge"]
    candidates = {}
    # Eligibility is checked before paying attempt cost; failed choices still pay
    # configured challenge effort. Opponent choices are inspected only here.
    for animal in challengers:
        target, kind = opportunity(world, animal, positions)
        rules = world.config["species"][animal.species].get("competition", {})
        if rules.get("enabled", False):
            world._terrain_charge(
                animal, rules.get("energy_cost", 1.0), events, "competition_attempt"
            )
        if kind == "food" and actions[target.id] not in ("eat", "challenge"):
            target, kind = (
                (target, "blocked_path")
                if rules.get("blocked_path", True)
                else (
                    (target, "aggression")
                    if rules.get("aggression", True)
                    else (None, None)
                )
            )
        candidates[animal.id] = target, kind
        events.append(
            Event(
                "challenge_attempt",
                animal.id,
                target.id if target else -1,
                cause=kind or "unavailable",
                position=list(animal.position),
            )
        )
    engaged, successful, deaths, priority = set(), set(), set(), []
    occupied = None
    for animal in challengers:
        target, kind = candidates[animal.id]
        if target is None or animal.id in engaged or target.id in engaged:
            continue
        # Earlier displacements can invalidate a previously considered pairing.
        if (
            animal.health <= 0
            or target.health <= 0
            or (
                abs(animal.x - target.x) + abs(animal.y - target.y) != 1
                if kind == "aggression"
                else world.front(animal) != target.position
            )
        ):
            continue
        engaged.update((animal.id, target.id))
        for challenger, opponent in ((animal, target), (target, animal)):
            if (
                actions[challenger.id] == "challenge"
                and candidates[challenger.id][0] is opponent
            ):
                successful.add(challenger.id)
                events.append(
                    Event("challenge_resolved", challenger.id, opponent.id, cause=kind)
                )

        def strength(a):
            body = world.body(a)
            return a.health / body["max_health"] + a.energy / body["max_energy"]

        left, right = strength(animal), strength(target)
        winner = (
            animal
            if left > right
            else target if right > left else world.rng.choice((animal, target))
        )
        loser = target if winner is animal else animal
        record_contest(world, events, winner, loser, kind)
        if loser.health <= 0:
            deaths.add(loser.id)
            if occupied is not None:
                occupied.discard(loser.position)
        if kind == "food":
            priority.append(winner.id)
        elif kind == "blocked_path" and winner is animal:
            if occupied is None:
                occupied = {a.position for a in world.animals.values() if a.health > 0}
            _advance(world, winner, loser, events, Event, occupied)
    return priority, deaths, successful


def record_contest(world, events, winner, loser, kind):
    """Apply capped age-scaled harm and preserve event order for both contest modes."""
    # Event belongs to World, which imports its physical resolvers lazily.
    # pylint: disable-next=import-outside-toplevel
    from wtf.simulation.world import Event

    rules = world.config["species"][winner.species]["competition"]
    damage = min(loser.health, world.combat_damage(winner, rules.get("damage", 5.0)))
    loser.health -= damage
    events.extend(
        (
            Event(
                "contest_won",
                winner.id,
                loser.id,
                damage,
                kind,
                position=list(winner.position),
            ),
            Event(
                "contest_lost",
                loser.id,
                winner.id,
                damage,
                kind,
                position=list(loser.position),
            ),
        )
    )
    if damage:
        events.extend(
            (
                Event("damage_dealt", winner.id, loser.id, damage, "competition"),
                Event("damage_taken", loser.id, winner.id, damage, "competition"),
            )
        )


def preference_movement(world, animal, destination, action, positions):
    """Masks admit reachable same-species claims, not a predicted winning outcome."""
    rules = world.config["species"][animal.species].get("competition", {})
    if not (
        rules.get("enabled", False)
        and rules.get("mode") == "preference"
        and rules.get("blocked_path", True)
    ):
        return False
    resident = positions.get(destination)
    return (
        resident is not None
        and resident.id != animal.id
        and resident.species == animal.species
        and resident.health > 0
        and not world.movement_block_reason(animal, destination, action)
    )
