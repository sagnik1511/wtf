"""Age-scaled reproductive rewards and consent windows; no policy or RNG state."""

YOUTH_DEFAULTS = {
    "rise_steps": 50,
    "peak_steps": 200,
    "fall_steps": 400,
    "birth_reward_multiplier": 2.0,
    "intent_steps": 15,
}


def lifecycle_defaults(config):
    """Resolve common lifecycle rules only on a fresh, privately owned config."""
    for spec in config["species"].values():
        spec.setdefault(
            "aging",
            {
                "enabled": True,
                "onset_age_steps": 650 if spec["diet"] == "resource" else 900,
                "onset_deviation_pct": 20,
                "health_decay_increment": 0.0002,
            },
        )
        rules = spec.get("reproduction")
        if rules is not None:
            rules.setdefault("require_mutual_visibility", True)
            rules.setdefault("mate_observation", "eligible")
            rules.setdefault("mate_progress_reward", 0.5)
            rules.setdefault("intent_steps", 5)
            rules.setdefault("mate_radius", 2 if spec["diet"] == "resource" else 3)
            rules.setdefault("intent_persistence", "safe_movement")
            youth = rules.setdefault("youth_drive", {})
            for name, value in YOUTH_DEFAULTS.items():
                youth.setdefault(name, value)
    return config


def drive(rules, age, health, max_health):
    """Smooth early-adult envelope times current health, without revealing future aging."""
    youth = rules.get("youth_drive")
    if youth is None or not rules.get("enabled", False):
        return 0.0
    elapsed = age - rules["min_age_steps"]
    if elapsed <= 0:
        return 0.0
    rise = youth.get("rise_steps", YOUTH_DEFAULTS["rise_steps"])
    peak = youth.get("peak_steps", YOUTH_DEFAULTS["peak_steps"])
    fall = youth.get("fall_steps", YOUTH_DEFAULTS["fall_steps"])
    if elapsed < rise:
        envelope = elapsed / rise
    elif elapsed <= rise + peak:
        envelope = 1.0
    else:
        envelope = max(0.0, 1.0 - (elapsed - rise - peak) / fall)
    return envelope * max(0.0, min(1.0, health / max_health))


def intent_limit(rules):
    """Maximum configured consent duration; existing inputs retain their base scale."""
    base = rules.get("intent_steps", 1)
    youth = rules.get("youth_drive", {})
    return (
        max(base, youth.get("intent_steps", YOUTH_DEFAULTS["intent_steps"]))
        if "youth_drive" in rules
        else base
    )


def intent_duration(rules, age, health, max_health):
    """Grant an age-scaled duration once per explicit, eligible reproduce choice."""
    base = rules.get("intent_steps", 1)
    return max(
        base,
        int(
            base
            + (intent_limit(rules) - base) * drive(rules, age, health, max_health)
            + 0.5
        ),
    )


def birth_reward(spec, age, health):
    """Scale each successful parent's existing reward, preserving legacy arithmetic."""
    base = spec["rewards"].get("per_offspring", 0)
    rules = spec.get("reproduction", {})
    youth = rules.get("youth_drive")
    if (
        youth is None
        or youth.get(
            "birth_reward_multiplier", YOUTH_DEFAULTS["birth_reward_multiplier"]
        )
        == 1
    ):
        return base
    multiplier = youth.get(
        "birth_reward_multiplier", YOUTH_DEFAULTS["birth_reward_multiplier"]
    )
    return base * (
        1.0 + (multiplier - 1.0) * drive(rules, age, health, spec["body"]["max_health"])
    )
