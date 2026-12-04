"""Optional visible peer geometry for learned following with private controllers."""

from heapq import nsmallest
from wtf.simulation.actions import DIRECTIONS
from wtf.simulation.habitats import personally_visible
from wtf.simulation.observations import relative

GROUP_NAMES = tuple(
    "Group " + part
    for part in (
        "density",
        "center forward",
        "center right",
        "heading forward",
        "heading right",
        "nearest forward",
        "nearest right",
        "present",
    )
)


def group_contract(template):
    """Resolve static bounds; absence preserves every earlier observation shape."""
    if "group_observation" not in template:
        return None
    rules = template["group_observation"]
    if not isinstance(rules, dict) or set(rules) - {"radius", "max_neighbors"}:
        raise ValueError("group_observation must contain only radius/max_neighbors")
    result = {
        "radius": rules.get("radius", 6),
        "max_neighbors": rules.get("max_neighbors", 8),
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 32
        for value in result.values()
    ):
        raise ValueError("group radius/max_neighbors must be integers in 1..32")
    if template.get("observation_version", 1) not in (7, 8):
        raise ValueError("group_observation requires observation version 7 or 8")
    if template.get("type") == "gep" or "gep_scene" in template:
        raise ValueError(
            "GEP uses its own peer-role geometry; group_observation requires a neural brain"
        )
    return result


def prepare_groups(world):
    """Build phase-local same-species buckets once, never checkpoint or replay them."""
    buckets = {}
    for animal in world.animals.values():
        buckets.setdefault((animal.species, animal.x // 8, animal.y // 8), []).append(
            animal
        )
    return buckets


# Keep the ordered visible-neighbor reduction together for cross-engine auditability.
# pylint: disable-next=too-many-locals
def group_features(world, animal, template, buckets, selected):
    """Aggregate only current visible peers; bounded count, no identities or rewards."""
    rules = template["group_observation"]
    radius, maximum = rules.get("radius", 6), rules.get("max_neighbors", 8)

    def candidates():
        for by in range((animal.y - radius) // 8, (animal.y + radius) // 8 + 1):
            for bx in range((animal.x - radius) // 8, (animal.x + radius) // 8 + 1):
                for other in buckets.get((animal.species, bx, by), ()):
                    if other.id == animal.id or (
                        selected is not None and other.id not in selected
                    ):
                        continue
                    distance = (other.x - animal.x) ** 2 + (other.y - animal.y) ** 2
                    if distance <= radius * radius and personally_visible(
                        world, animal, other, cached=True
                    ):
                        yield distance, other.id, other

    neighbors = nsmallest(maximum, candidates())
    if not neighbors:
        return (0.0,) * len(GROUP_NAMES)
    dx = dy = hx = hy = 0.0
    for _, _, other in neighbors:
        dx += other.x - animal.x
        dy += other.y - animal.y
        hx += DIRECTIONS[other.heading][0]
        hy += DIRECTIONS[other.heading][1]
    count = len(neighbors)
    center = relative(dx / count / radius, dy / count / radius, animal.heading)
    heading = relative(hx / count, hy / count, animal.heading)
    nearest = neighbors[0][2]
    offset = relative(
        (nearest.x - animal.x) / radius, (nearest.y - animal.y) / radius, animal.heading
    )
    return (count / maximum, *center, *heading, *offset, 1.0)
