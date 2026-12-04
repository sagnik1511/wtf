"""Opt-in same-species intent contests; private scores never become observations."""

# Physics collaborators deliberately share World's energy bookkeeping primitive.
# pylint: disable=protected-access
import math
from collections import defaultdict
from wtf.simulation.actions import MOVE_ACTIONS, DIRECTIONS
from wtf.simulation.competition import food_patch, record_contest
from wtf.simulation.feeding import resource_conversion
from wtf.simulation.habitats import suitable, movement_multiplier


def enabled(spec):
    """Captured omission retains learned-challenge rules."""
    rules = spec.get("competition", {})
    return (
        rules.get("enabled", False) and rules.get("mode", "challenge") == "preference"
    )


def convert_scores(values, probabilities, temperature=1.0, mask=None):
    """Comparable within-animal preferences, not calibrated interpersonal need."""
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Finite nonempty contest scores required")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive contest score temperature required")
    if mask is not None and (len(mask) != len(values) or not any(mask)):
        raise ValueError("At least one valid contest action required")
    if probabilities and temperature == 1.0 and mask is None:
        return list(values)
    if probabilities:
        values = [math.log(v) if v > 0 else -math.inf for v in values]
    if mask is not None:
        values = [v if valid else -math.inf for v, valid in zip(values, mask)]
    peak = max(values)
    if not math.isfinite(peak):
        raise ValueError("At least one contest action must have positive support")
    weights = [math.exp((v - peak) / temperature) for v in values]
    total = sum(weights)
    return [w / total for w in weights]


def decision_preferences(world, brains, observations, random_baseline=False):
    """Read current distributions before choose mutates recurrent decision state."""
    result = {}
    if not any(enabled(spec) for spec in world.config["species"].values()):
        return result
    for identity, observation in observations.items():
        spec = world.config["species"][world.animals[identity].species]
        if not enabled(spec):
            continue
        brain = brains[identity]
        if random_baseline:
            result[identity] = dict.fromkeys(brain.actions, 1 / len(brain.actions))
            continue
        diagnostic = brain.diagnostics(observation)
        probabilities = "action_probabilities" in diagnostic
        values = diagnostic[
            "action_probabilities" if probabilities else "action_values"
        ]
        scores = convert_scores(
            [values[a] for a in brain.actions],
            probabilities,
            spec["competition"].get("score_temperature", 1.0),
            (
                None
                if probabilities or "action_mask" not in diagnostic
                else [diagnostic["action_mask"][a] for a in brain.actions]
            ),
        )
        result[identity] = dict(zip(brain.actions, scores))
    return result


class PreferenceContests:
    """One step's bounded claims and engagement set, never retained in a checkpoint."""

    def __init__(self, world, actions, scores):
        self.world, self.actions = world, actions
        self.scores = scores or {}
        required = {
            i
            for i, a in world.animals.items()
            if enabled(world.config["species"][a.species])
        }
        if set(self.scores) != required or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in self.scores.values()
        ):
            raise ValueError(
                "Preference mode requires one finite selected-action score "
                "in [0,1] per enabled animal"
            )
        self.engaged, self.deaths, self.handled = set(), set(), set()
        self.destinations = {
            i: world.movement_destination(a, actions[i])
            for i, a in world.animals.items()
            if i in required and actions[i] in MOVE_ACTIONS
        }

    # Keep combat gates and ordered numeric updates together for native parity.
    # pylint: disable-next=too-many-locals
    def _fight(self, left, right, events, kind):
        world = self.world
        rules = world.config["species"][left.species]["competition"]
        threshold = rules.get("preference_threshold", 0.5)
        cost = rules.get("energy_cost", 1.0)
        if (
            left.id in self.engaged
            or right.id in self.engaged
            or min(self.scores[left.id], self.scores[right.id]) <= threshold
        ):
            return None
        if (
            min(left.energy, right.energy) <= cost
            or min(left.health, right.health) <= 0
            or any(
                not suitable(
                    world.config["species"][a.species],
                    world.geography.depth(a.position) if world.geography else 0,
                )
                for a in (left, right)
            )
        ):
            return None
        self.engaged.update((left.id, right.id))
        for animal in (left, right):
            world._terrain_charge(animal, cost, events, "competition_attempt")

        def strength(a):
            b = world.body(a)
            return a.health / b["max_health"] + a.energy / b["max_energy"]

        ls, rs = strength(left), strength(right)
        winner = (
            left if ls > rs else right if rs > ls else world.rng.choice((left, right))
        )
        loser = right if winner is left else left
        record_contest(world, events, winner, loser, kind)
        if loser.health <= 0:
            self.deaths.add(loser.id)
        return winner.id

    def winner(self, ids, events, kind):
        """Top two preferences can contest; lower-ranked claimants yield priority."""
        ids = sorted(ids, key=lambda i: (-self.scores[i], i))
        if len(ids) == 1:
            return ids[0]
        left, right = (self.world.animals[i] for i in ids[:2])
        winner = self._fight(left, right, events, kind)
        if winner is not None:
            return winner
        best = [i for i in ids if self.scores[i] == self.scores[ids[0]]]
        return best[0] if len(best) == 1 else self.world.rng.choice(best)

    def claimants(self, ids, events):
        """Resolve same-species contested free cells; retain cross-species lotteries."""
        groups = defaultdict(list)
        for i in ids:
            animal = self.world.animals[i]
            key = (
                animal.species
                if i in self.scores
                and self.world.config["species"][animal.species]["competition"].get(
                    "blocked_path", True
                )
                else ("legacy", i)
            )
            groups[key].append(i)
        output = []
        for group in groups.values():
            if len(group) > 1:
                self.handled.update(group)
                output.append(self.winner(group, events, "blocked_path"))
            else:
                output.extend(group)
        return output

    def _cell_reason(self, mover, destination):
        """Known resident is the only occupancy at this one-cell destination."""
        return self.world.movement_block_reason(
            mover, destination, self.actions[mover.id]
        )

    # Pass the phase's shared indexes rather than allocating them for each claim.
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def _yield(self, mover, resident, destination, events, space):
        # Event is owned by World, which loads this resolver lazily.
        # pylint: disable-next=import-outside-toplevel,cyclic-import
        from wtf.simulation.world import Event

        world = self.world
        positions, occupied = space
        action = self.actions[mover.id]
        if self._cell_reason(mover, destination):
            return False
        retreat = None
        if resident.health > 0:
            choices = [(resident.x + dx, resident.y + dy) for dx, dy in DIRECTIONS]
            choices.sort(
                key=lambda p: (-((p[0] - mover.x) ** 2 + (p[1] - mover.y) ** 2), p)
            )
            for cell in choices:
                if not suitable(
                    world.config["species"][resident.species],
                    world.geography.depth(cell) if world.geography else 0,
                ):
                    continue
                if world.movement_block_reason(
                    resident, cell, "move_forward", occupied
                ):
                    continue
                cost = world.body(resident)["movement_cost"] * movement_multiplier(
                    world.config["species"][resident.species]
                ) + world.terrain_move_cost(resident, cell, "move_forward")
                if cost >= resident.energy:
                    continue
                retreat = (cell, cost)
                break
            if retreat is None:
                return False
        if retreat:
            cell, cost = retreat
            world._terrain_charge(resident, cost, events, "competition_movement")
            positions.pop(resident.position, None)
            occupied.discard(resident.position)
            resident.x, resident.y = cell
            positions[cell] = resident
            occupied.add(cell)
            events.append(
                Event("displaced", resident.id, position=list(cell), cause="yield")
            )
        world._terrain_charge(
            mover,
            world.terrain_move_cost(mover, destination, action),
            events,
            "competition_movement",
        )
        positions.pop(mover.position, None)
        occupied.discard(mover.position)
        mover.x, mover.y = destination
        positions[destination] = mover
        occupied.add(destination)
        events[:] = [
            e
            for e in events
            if not (e.actor == mover.id and e.kind == "movement_blocked")
        ]
        events.append(
            Event("moved", mover.id, cause=action if action != "move_forward" else "")
        )
        return True

    def finish(self, events):
        """Handle blocked residents and scarce food without aggression-only targets."""
        world = self.world
        positions = {a.position: a for a in world.animals.values() if a.health > 0}
        occupied = set(positions)
        moved = {e.actor for e in events if e.kind == "moved"}
        for identity, destination in self.destinations.items():
            if (
                identity in moved
                or identity in self.handled
                or identity in self.engaged
            ):
                continue
            mover = world.animals[identity]
            if (
                mover.health <= 0
                or world.movement_destination(mover, self.actions[identity])
                != destination
            ):
                continue
            rules = world.config["species"][mover.species]["competition"]
            if not rules.get("blocked_path", True):
                continue
            resident = positions.get(destination)
            if (
                resident is None
                or resident.species != mover.species
                or resident.id in self.engaged
            ):
                continue
            if self._cell_reason(mover, destination):
                continue
            winner = self.winner([identity, resident.id], events, "blocked_path")
            self.handled.add(identity)
            for animal in (mover, resident):
                if animal.health <= 0:
                    positions.pop(animal.position, None)
                    occupied.discard(animal.position)
            if winner == identity:
                self._yield(mover, resident, destination, events, (positions, occupied))
        return self._food_priority(events)

    def _food_priority(self, events):
        """Only scarce shared food creates an automatic feeding contest."""
        world = self.world
        groups = defaultdict(list)
        for i, a in world.animals.items():
            if (
                i in self.scores
                and a.health > 0
                and self.actions[i] == "eat"
                and world.config["species"][a.species]["competition"].get("food", True)
            ):
                patch = food_patch(world, a)
                if patch is not None:
                    groups[a.species, patch].append(i)
        priority = []
        for (_, patch), ids in groups.items():
            if len(ids) < 2:
                continue

            demand = sum(
                min(
                    world.body(world.animals[i])["bite_size"],
                    (
                        world.body(world.animals[i])["max_energy"]
                        - world.animals[i].energy
                    )
                    / resource_conversion(world, world.animals[i]),
                )
                for i in ids
            )
            if world.resources[patch].quantity < demand:
                priority.append(self.winner(ids, events, "food"))
        return priority
