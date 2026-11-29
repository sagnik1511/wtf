"""Run-local founder families; retain counters, never deceased controllers."""

import copy


def lineage_policy(config, species):
    """Resolve the configured lineage-ranking rules for a species."""
    spec = config["species"][species]
    policy = {
        "version": 1,
        "family": "founder_descendants",
        "diet": spec["diet"],
        "min_age_steps": spec.get("champion_selection", {}).get(
            "lineage_min_age_steps",
            max(1, spec.get("reproduction", {}).get("min_age_steps", 1)),
        ),
    }
    selection = spec.get("champion_selection", {})
    if selection.get("lineage_qualification", "legacy") == "self_sufficient":
        settings = selection.get("lineage_self_sufficiency", {})
        policy.update(
            version=2,
            qualification="self_sufficient",
            min_health=spec.get("reproduction", {}).get("health_threshold", 0),
            min_energy_gained=settings.get(
                "min_energy_gained", spec["body"]["initial_energy"]
            ),
            min_kills=settings.get("min_kills", 2 if spec["diet"] == "prey" else 0),
            min_energy_coverage=settings.get("min_energy_coverage", 1.0),
            min_offspring=settings.get("min_offspring", 1),
            generation_cap=settings.get("generation_cap", 3),
        )
    return policy


def selection_defaults(config):
    """Choose strong hunter curation only for fresh, unspecified selection rules."""
    for spec in config["species"].values():
        if spec["diet"] == "prey":
            policy = spec.setdefault("champion_selection", {"criterion": "lineage"})
            if policy["criterion"] == "lineage":
                policy.setdefault("lineage_qualification", "self_sufficient")


class LineageBook:
    """A descendant contributes once to each distinct founding ancestor's family.

    Founder membership is cached at birth. Incremental family statistics cost
    O(living animals * distinct founding ancestors), not a full pedigree walk
    per animal per step. Checkpoints retain the compact ledger and aggregates
    to preserve exact floating-point accumulation across continuation.
    """

    def __init__(self, config, state=None):
        self.policies = {s: lineage_policy(config, s) for s in config["species"]}
        self.partial = (state or {}).get("partial", False)
        self.nodes = copy.deepcopy((state or {}).get("nodes", {}))
        self.families = {
            int(key): copy.deepcopy(value)
            for key, value in (state or {}).get("families", {}).items()
        }
        if self.nodes and not self.families:
            for key, node in self.nodes.items():
                self._add(int(key), node, new=True)

    def _feeding(self, animal, node, old):
        """Track realized debits, not starting reserves; credit each child once."""
        policy = self.policies[animal.species]
        if policy["version"] == 1:
            return
        previous = old.get("feeding") if old else None
        if previous is None:
            if animal.age:
                self.partial = True
            previous = {
                "since_age": animal.age,
                "since_energy_gained": animal.energy_gained,
                "since_kills": animal.kills,
                "last_energy": animal.energy,
                "last_energy_gained": animal.energy_gained,
                "spent": 0.0,
                "proven": False,
            }
        feeding = dict(previous)
        gain = animal.energy_gained - previous["last_energy_gained"]
        feeding["spent"] += max(0.0, previous["last_energy"] + gain - animal.energy)
        feeding["last_energy"] = animal.energy
        feeding["last_energy_gained"] = animal.energy_gained
        earned = animal.energy_gained - feeding["since_energy_gained"]
        feeding["proven"] |= (
            animal.age - feeding["since_age"] >= policy["min_age_steps"]
            and animal.health > policy["min_health"]
            and animal.energy > 0
            and earned >= policy["min_energy_gained"]
            and animal.kills - feeding["since_kills"] >= policy["min_kills"]
            and earned >= feeding["spent"] * policy["min_energy_coverage"]
        )
        node["feeding"] = feeding
        node.setdefault("self_sufficient_offspring", 0)
        if "parents" not in node:
            node["parents"] = sorted(
                {
                    p
                    for p in (animal.parent_id, animal.second_parent_id)
                    if str(p) in self.nodes
                    and self.nodes[str(p)]["species"] == animal.species
                }
            )
        if feeding["proven"] and not previous["proven"]:
            for parent in node["parents"]:
                record = self.nodes[str(parent)]
                record["self_sufficient_offspring"] = (
                    record.get("self_sufficient_offspring", 0) + 1
                )

    def _add(self, animal_id, node, previous=None, new=False):
        previous = previous or {}
        for root in node["roots"]:
            family = self.families.get(root)
            if family is None:
                family = self.families[root] = {
                    "members": 0,
                    "viable_descendants": 0,
                    "kills": 0,
                    "energy_gained": 0.0,
                    "animal_steps": 0,
                }
            family["members"] += int(new)
            family["viable_descendants"] += int(
                node["viable"]
                and not previous.get("viable", False)
                and root != animal_id
            )
            if self.policies[node["species"]]["version"] == 2:
                family["self_sufficient_descendants"] = family.get(
                    "self_sufficient_descendants", 0
                ) + int(
                    node.get("feeding", {}).get("proven", False)
                    and not previous.get("feeding", {}).get("proven", False)
                    and root != animal_id
                )
            for field in ("kills", "energy_gained", "animal_steps"):
                family[field] += node[field] - previous.get(field, 0)

    def observe(self, animals):
        # Parents always have lower IDs; sort also supports unordered callers.
        """Accumulate the animal's observed contribution to its founder families."""
        for animal in sorted(animals, key=lambda a: a.id):
            key = str(animal.id)
            old = self.nodes.get(key)
            if old is None:
                parents = [
                    self.nodes[str(p)]
                    for p in (animal.parent_id, animal.second_parent_id)
                    if str(p) in self.nodes
                    and self.nodes[str(p)]["species"] == animal.species
                ]
                roots = sorted({r for p in parents for r in p["roots"]})
                node = {
                    "species": animal.species,
                    "roots": roots or [animal.id],
                    "generation": (
                        max((p["generation"] for p in parents)) + 1 if parents else 0
                    ),
                }
                if len(parents) < 2 and animal.parent_id >= 0:
                    self.partial = True
            else:
                node = dict(old)
            node.update(
                animal_steps=animal.age,
                kills=animal.kills,
                energy_gained=animal.energy_gained,
                viable=animal.age >= self.policies[animal.species]["min_age_steps"],
            )
            self._feeding(animal, node, old)
            self._add(animal.id, node, old, new=old is None)
            self.nodes[key] = node

    def rank(self, animal, *, include_metadata=True):
        """Rank a candidate; materialize detached diagnostics only when requested."""

        # Keyword dict construction deliberately detects duplicate keys in dynamic **
        # expansions; a literal would silently overwrite them.
        # pylint: disable=use-dict-literal

        # Keep this ordered phase and its shared state together; splitting it only to
        # meet a count obscures the contract.
        # pylint: disable=too-many-locals

        node = self.nodes[str(animal.id)]
        predator = self.policies[animal.species]["diet"] == "prey"
        qualified = node["viable"] and (
            animal.kills > 0 if predator else animal.energy_gained > 0
        )
        policy = self.policies[animal.species]
        strong = policy["version"] == 2
        proven = node.get("feeding", {}).get("proven", False)
        offspring = node.get("self_sufficient_offspring", 0)
        if strong:
            qualified = proven and offspring >= policy["min_offspring"]
        own = (
            (animal.kills, animal.age)
            if predator
            else (animal.age, animal.energy_gained)
        )
        best = None
        for root in node["roots"]:
            family = self.families[root]
            time = family["animal_steps"]
            primary = family["kills"] if predator else time
            secondary = time if predator else family["energy_gained"]
            rate = (family["kills"] if predator else family["energy_gained"]) / max(
                1, time
            )
            rank = (
                node["generation"] if qualified else -1,
                primary if qualified else 0,
                family["viable_descendants"] if qualified else 0,
                secondary if qualified else 0,
                rate if qualified else 0,
                *own,
                animal.health,
            )
            if strong:
                rank = (
                    1 if qualified else 0 if proven else -1,
                    offspring if qualified else 0,
                    (
                        min(node["generation"], policy["generation_cap"])
                        if qualified
                        else 0
                    ),
                    family.get("self_sufficient_descendants", 0) if proven else 0,
                    rate if proven else 0,
                    *own,
                    animal.health,
                )
            # Short-circuiting excludes None before indexing the current rank.
            if best is None or rank > best[0]:  # pylint: disable=unsubscriptable-object
                best = rank, root
        rank, root = best
        metadata = None
        if include_metadata:
            family = self.families[root]
            time = family["animal_steps"]
            metadata = dict(
                founder_id=root,
                generation=node["generation"],
                qualified=qualified,
                partial_history=self.partial,
                **family,
                kills_per_1000_animal_steps=1000 * family["kills"] / max(1, time),
                energy_per_animal_step=family["energy_gained"] / max(1, time),
            )
            if strong:
                metadata.update(
                    personally_self_sufficient=proven,
                    self_sufficient_offspring=offspring,
                    feeding=copy.deepcopy(node.get("feeding", {})),
                )
        return rank, metadata

    def checkpoint(self):
        """Serialize state required to resume this component."""
        return {
            "version": max(policy["version"] for policy in self.policies.values()),
            "partial": self.partial,
            "nodes": copy.deepcopy(self.nodes),
            "families": {
                str(key): copy.deepcopy(value) for key, value in self.families.items()
            },
        }
