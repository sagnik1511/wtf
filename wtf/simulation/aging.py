"""Optional senescence, isolated from action/layout RNGs and saved body records."""

_MASK = (1 << 64) - 1


def onset_age(seed, animal_id, rules):
    """Derive a stable private onset from world seed and never-reused animal ID."""
    center = rules["onset_age_steps"]
    deviation = int(center * rules["onset_deviation_pct"] / 100 + 0.5)
    if not deviation:
        return center
    # SplitMix64 gives identical unsigned integer draws in Python and C++.
    value = ((seed & _MASK) ^ ((animal_id + 1) * 0x9E3779B97F4A7C15)) & _MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK
    value ^= value >> 31
    lower = max(1, center - deviation)
    return lower + value % (center + deviation - lower + 1)


def health_loss(health, age, onset, increment):
    """Increase health damage each senescent step, without any age cutoff."""
    elapsed = age - onset + 1
    if health <= 0 or elapsed <= 0:
        return 0.0
    return float(min(health, increment * elapsed))


def combat_multiplier(age, onset, rules):
    """Independent juvenile growth and senescent decline at the action-start age."""
    young = rules.get("birth_damage_multiplier", 0.25)
    growth = young + (1.0 - young) * min(1.0, max(0, age) / rules["maturity_age_steps"])
    decline = max(
        rules.get("minimum_damage_multiplier", 0.25),
        1.0 - rules.get("senescent_decline_per_step", 0.001) * max(0, age - onset),
    )
    return growth * decline


class Aging:
    """Cache deterministic onsets only for living animals of enabled species."""

    def __init__(self, config, seed):
        self.seed = seed
        self.rules = {
            name: spec["aging"]
            for name, spec in config["species"].items()
            if spec.get("aging", {}).get("enabled", False)
        }
        self.combat_rules = {
            name: rules["combat"]
            for name, rules in self.rules.items()
            if "combat" in rules
        }
        self.onsets = {}

    def discard(self, animal_id):
        """Release a dead animal's derived onset; it need not enter checkpoints."""
        self.onsets.pop(animal_id, None)

    def onset(self, world, animal):
        """Reuse the same private onset for physical harm and combat, without RNG draws."""
        if self.seed != world.seed:
            self.seed = world.seed
            self.onsets.clear()
        if animal.id not in self.onsets:
            self.onsets[animal.id] = onset_age(
                self.seed, animal.id, self.rules[animal.species]
            )
        return self.onsets[animal.id]

    def combat_damage(self, world, animal, base):
        """Captured absence is exactly the original numeric value and type."""
        rules = self.combat_rules.get(animal.species)
        if rules is None:
            return base
        multiplier = combat_multiplier(animal.age, self.onset(world, animal), rules)
        return base if multiplier == 1.0 else base * multiplier

    def apply(self, world, events, event_type):
        """Apply health losses after other physical damage and return aging deaths."""
        if self.seed != world.seed:
            self.seed = world.seed
            self.onsets.clear()
        deaths = set()
        for animal in world.animals.values():
            rules = self.rules.get(animal.species)
            if rules is None or animal.health <= 0:
                continue
            damage = health_loss(
                animal.health,
                animal.age,
                self.onset(world, animal),
                rules["health_decay_increment"],
            )
            if damage:
                animal.health -= damage
                events.append(
                    event_type("damage_taken", animal.id, amount=damage, cause="aging")
                )
                if animal.health <= 0:
                    deaths.add(animal.id)
        return deaths


def create_aging(config, seed):
    """Keep the disabled path allocation-free apart from its existing world state."""
    if any(
        s.get("aging", {}).get("enabled", False) for s in config["species"].values()
    ):
        return Aging(config, seed)
    return None
