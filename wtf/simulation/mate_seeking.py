"""Visible ready-mate targets and bounded, private approach feedback."""

import copy
import math

from wtf.simulation.actions import WALK_ACTIONS
from wtf.simulation.vision import in_field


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


def visible_mates(world, animal, target_id=None):
    """Yield personally visible opposite-sex conspecifics in stable bucket order."""
    opposite = "male" if animal.sex == "female" else "female"
    yield from visible_groups(world, animal, ((animal.species, opposite),), target_id)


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
        a
        for a in world.animals.values()
        if actions[a.id] in WALK_ACTIONS
        and world.config["species"][a.species]
        .get("reproduction", {})
        .get("mate_progress_reward", 0)
        > 0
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
            ((d, mate.id) for d, mate in visible_mates(world, a) if status[mate.id][2]),
            default=None,
        )
        if best is not None:
            result[a.id] = (best[1], a.position, math.sqrt(best[0]))
    return result


def finish_progress(world, before, rewards, events, event_type):
    """Reward new closest approaches under the lifetime cap."""
    # Private curation state belongs to recovery, never per-frame replay or brains.
    # pylint: disable=protected-access,too-many-locals
    ledger = world._mate_progress
    for key in list(ledger):
        if int(key) not in world.animals:
            del ledger[key]
    if not before:
        return
    status = progress_context(world)[3]
    for animal_id, (target_id, origin, distance) in before.items():
        a, mate = world.animals.get(animal_id), world.animals.get(target_id)
        if a is None or mate is None or not status[a.id][2] or not status[mate.id][2]:
            continue
        if a.position == origin or not any(
            m.id == target_id for _, m in visible_mates(world, a, target_id)
        ):
            continue
        # Attribute progress to the actor's own dry movement, not its partner's move.
        if world.geography and (
            world.geography.depth(origin) or world.geography.depth(a.position)
        ):
            continue
        current = math.sqrt((a.x - mate.x) ** 2 + (a.y - mate.y) ** 2)
        own_before = math.sqrt((origin[0] - mate.x) ** 2 + (origin[1] - mate.y) ** 2)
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
                event_type("mate_progress", a.id, target_id, amount, "ready_approach")
            )


def restore_progress(state):
    """Own the tiny per-living-animal recovery ledger independently of callers."""
    return copy.deepcopy(state.get("mate_progress", {}))
