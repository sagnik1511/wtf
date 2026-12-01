"""Visible ready-mate targets and bounded, private approach feedback."""

import copy
import math

from wtf.simulation.habitats import suitable as habitat_suitable

from wtf.simulation.actions import WALK_ACTIONS, DIRECTIONS
from wtf.simulation.vision import in_field

TURN_ACTIONS = ("turn_left", "turn_right")


# Keep exact target/range/heading/water/occlusion predicates together in order.
# pylint: disable-next=too-many-locals
def visible_groups(world, animal, groups, target_id=None):
    """Yield personally visible group members using the normal sight predicates."""
    # The world owns the decision-phase index and exact range/occlusion rules.
    # pylint: disable=protected-access
    buckets = world._mate_context[2]
    body = world.body(animal)
    radius = body["vision_radius"]
    bonus = body.get("water_vision_bonus", 0) if world.geography else 0
    limit = radius + bonus
    for by in range((animal.y - limit) // 8, (animal.y + limit) // 8 + 1):
        for bx in range((animal.x - limit) // 8, (animal.x + limit) // 8 + 1):
            for species, sex in groups:
                for mate in buckets.get((species, sex, bx, by), ()):
                    if target_id is not None and mate.id != target_id:
                        continue
                    dx, dy = mate.x - animal.x, mate.y - animal.y
                    squared = dx * dx + dy * dy
                    if squared > limit * limit or not in_field(
                        animal.position,
                        mate.position,
                        animal.heading,
                        body.get("field_of_view_degrees", 360),
                    ):
                        continue
                    allowed = (
                        radius
                        + min(
                            bonus,
                            world._water_sight_cells(animal.position, mate.position),
                        )
                        if bonus
                        else radius
                    )
                    if squared <= allowed * allowed and world._perception_visible(
                        animal.position, mate.position
                    ):
                        yield squared, mate


def personally_visible(world, observer, target, cached=False):
    """Current range/field/ray check, independent of general top-k target slots."""
    # Static ray caches belong to the world; no animal-dependent result is retained.
    # pylint: disable=protected-access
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


def mating_visible(world, first, second):
    """Preserve captured legacy LOS semantics; fresh rules require reciprocal sight."""
    rules = world.config["species"][first.species].get("reproduction", {})
    if not rules.get("require_mutual_visibility", False):
        return world.visible(first.position, second.position)
    return personally_visible(world, first, second) and personally_visible(
        world, second, first
    )


def visible_mates(world, animal, target_id=None):
    """Yield personally visible opposite-sex conspecifics in stable bucket order."""
    opposite = "male" if animal.sex == "female" else "female"
    mutual = (
        world.config["species"][animal.species]
        .get("reproduction", {})
        .get("require_mutual_visibility", False)
    )
    for squared, mate in visible_groups(
        world, animal, ((animal.species, opposite),), target_id
    ):
        if not mutual or personally_visible(world, mate, animal, cached=True):
            yield squared, mate


def mate_key(world, observer, mate, squared):
    """Use only currently observable intent, never a partner's pending action."""
    # Match the consent cue already exposed by the world.
    # pylint: disable=protected-access
    mode = (
        world.config["species"][observer.species]
        .get("reproduction", {})
        .get("mate_observation")
    )
    priority = int(mode == "consenting" and world._intent_fraction(mate) <= 0)
    return priority, squared, mate.id


def approach_score(position, heading, mate, aligned):
    """Distance plus at most two cell-equivalents of heading cost."""
    dx, dy = mate.x - position[0], mate.y - position[1]
    distance = math.sqrt(dx * dx + dy * dy)
    if not aligned or not distance:
        return distance
    hx, hy = DIRECTIONS[heading]
    return distance + (1.0 - (dx * hx + dy * hy) / distance)


def progressing(world, animal, action):
    """Select actions whose configured approach objective can improve."""
    rules = world.config["species"][animal.species].get("reproduction", {})
    return rules.get("mate_progress_reward", 0) > 0 and (
        action in WALK_ACTIONS
        or rules.get("mate_progress_mode", "distance") == "aligned"
        and action in TURN_ACTIONS
    )


def progress_context(world):
    """Build mating-only phase data; dynamic eligibility is never cached across steps."""
    # Reconcile rays independently of unrelated food, tracking and social inputs.
    # pylint: disable=protected-access
    world._prepare_sight_context()
    return world._prepare_mating_context()


def begin_progress(world, actions):
    """Take a read-only pre-action target snapshot, without sampling readiness."""
    # Shared world eligibility/index state is rebuilt at this phase boundary.
    # pylint: disable=protected-access
    candidates = [
        a for a in world.animals.values() if progressing(world, a, actions[a.id])
    ]
    if not candidates:
        return {}
    _, populations, _, status = progress_context(world)
    result = {}
    for a in candidates:
        rules = world.config["species"][a.species]["reproduction"]
        if not status[a.id][2] or populations[a.species] >= rules["max_population"]:
            continue
        best = min(
            (
                (mate_key(world, a, mate, d), mate.id)
                for d, mate in visible_mates(world, a)
                if status[mate.id][2]
            ),
            default=None,
        )
        if best is not None:
            mate = world.animals[best[1]]
            score = approach_score(
                a.position,
                a.heading,
                mate,
                rules.get("mate_progress_mode", "distance") == "aligned",
            )
            result[a.id] = (best[1], a.position, score, a.heading)
    return result


def finish_progress(world, before, rewards, events, event_type):
    """Reward new closest approaches under the lifetime cap."""
    # Private curation state belongs to recovery, never per-frame replay or brains.
    # Keep pre/post eligibility, voluntary effort and reward accounting in phase order.
    # pylint: disable=protected-access,too-many-locals,too-many-branches
    ledger = world._mate_progress
    for key in list(ledger):
        if int(key) not in world.animals:
            del ledger[key]
    if not before:
        return
    status = progress_context(world)[3]
    moved, forced = set(), set()
    for event in events:
        if event.kind == "moved":
            moved.add(event.actor)
        elif event.kind in ("displaced", "contest_moved", "drifted"):
            forced.add(event.actor)
    for animal_id, (target_id, origin, distance, heading) in before.items():
        a, mate = world.animals.get(animal_id), world.animals.get(target_id)
        if a is None or mate is None or not status[a.id][2] or not status[mate.id][2]:
            continue
        rules = world.config["species"][a.species]["reproduction"]
        aligned = rules.get("mate_progress_mode", "distance") == "aligned"
        if aligned:
            if animal_id in forced:
                continue
            if a.last_action in TURN_ACTIONS:
                if a.position != origin or a.heading == heading:
                    continue
            elif animal_id not in moved:
                continue
        elif a.position == origin:
            continue
        if not any(m.id == target_id for _, m in visible_mates(world, a, target_id)):
            continue
        # Attribute progress to the actor's own dry movement, not its partner's move.
        if world.geography and (
            not habitat_suitable(
                world.config["species"][a.species], world.geography.depth(origin)
            )
            or not habitat_suitable(
                world.config["species"][a.species], world.geography.depth(a.position)
            )
        ):
            continue
        current = approach_score(a.position, a.heading, mate, aligned)
        own_before = approach_score(origin, heading, mate, aligned)
        key = str(animal_id)
        row = ledger.get(key, [target_id, distance, 0.0])
        best = min(row[1], distance) if row[0] == target_id else distance
        improvement = min(best - current, own_before - current)
        credit = min(
            max(0.0, improvement) / max(1, world.body(a)["vision_radius"]), 1.0 - row[2]
        )
        ledger[key] = [target_id, min(best, current), row[2] + credit]
        if credit > 0:
            amount = (
                credit
                * world.config["species"][a.species]["reproduction"][
                    "mate_progress_reward"
                ]
            )
            rewards[a.id] += amount
            events.append(
                event_type(
                    "mate_progress",
                    a.id,
                    target_id,
                    amount,
                    (
                        "ready_alignment"
                        if aligned and a.last_action in TURN_ACTIONS
                        else "ready_approach"
                    ),
                )
            )


def restore_progress(state):
    """Own the tiny per-living-animal recovery ledger independently of callers."""
    return copy.deepcopy(state.get("mate_progress", {}))
