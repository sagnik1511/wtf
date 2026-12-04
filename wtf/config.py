"""Strict environment validation. No third-party packages required."""

# Black owns code layout; long literal payloads, URLs and regression names retain
# their exact text.
# pylint: disable=line-too-long
# Keep the complete world/schema ownership contract together instead of fragmenting it
# for a line-count limit.
# pylint: disable=too-many-lines


import copy
import math
import re
from pathlib import Path

from wtf.simulation.actions import ACTIONS
from wtf.json_input import loads


def fail(path, message):
    """Raise a configuration error identifying the invalid field."""
    raise ValueError(f"{path}: {message}")


def obj(value, path, fields, optional=()):
    """Validate object fields and reject unknown or missing keys."""
    if not isinstance(value, dict):
        fail(path, "must be an object")
    for key in value:
        if key not in fields and key not in optional:
            fail(f"{path}.{key}", "unknown field")
    for key in fields:
        if key not in value:
            fail(f"{path}.{key}", "required field")


def num(value, path, low=0, high=float("inf"), integer=False):
    """Validate a numeric field with its configured type and range constraints."""

    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-boolean-expressions

    try:
        finite = isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        finite = False
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not finite
        or not low <= value <= high
        or (integer and not isinstance(value, int))
    ):
        fail(
            path,
            f'must be {"an integer" if integer else "a number"} between {low} and {high}',
        )


def reject_retired_feedback(config, state=None):
    """Reject retired reward rules instead of silently changing checkpoint physics."""
    for name, spec in config.get("species", {}).items():
        if not isinstance(spec, dict):
            continue
        reproduction = spec.get("reproduction", {})
        if "pursuit" in spec or (
            isinstance(reproduction, dict) and "mate_progress_scope" in reproduction
        ):
            raise ValueError(
                f"species.{name}: pursuit and mate_progress_scope were removed; "
                "use the earlier implementation for exact continuation, or remove "
                "these settings to start a new experiment with lifetime mating credit"
            )
    if state is not None and (
        "pursuit_progress" in state
        or any(len(row) != 3 for row in state.get("mate_progress", {}).values())
    ):
        raise ValueError(
            "Retired approach-feedback checkpoint state; use the earlier "
            "implementation for exact continuation"
        )


def validate(c):
    """Validate environment fields and cross-component compatibility rules."""

    # Keep this ordered phase and its shared state together; splitting it only to meet
    # a count obscures the contract.
    # pylint: disable=too-many-branches
    # pylint: disable=too-many-locals
    # pylint: disable=too-many-statements
    # Exact types intentionally reject bool/subclass substitutions in persisted
    # numeric contracts.
    # pylint: disable=unidiomatic-typecheck
    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel

    obj(
        c,
        "config",
        (
            "schema_version",
            "name",
            "description",
            "seed",
            "world",
            "obstacles",
            "resources",
            "species",
            "brains",
            "experiment",
        ),
        optional=(
            "recording",
            "terrain",
            "placement",
            "day_night",
            "scent_trails",
            "consequence_learning",
            "aquatic_resources",
        ),
    )
    if "consequence_learning" in c:
        rules = c["consequence_learning"]
        obj(
            rules,
            "consequence_learning",
            ("enabled",),
            optional=(
                "max_contexts",
                "horizon_steps",
                "update_schedule",
                "persistent_action_totals",
            ),
        )
        if rules.get("update_schedule", "continuous") not in ("continuous", "episode"):
            fail(
                "consequence_learning.update_schedule", "must be continuous or episode"
            )
        if type(rules.get("persistent_action_totals", False)) is not bool:
            fail("consequence_learning.persistent_action_totals", "must be boolean")
        if type(rules["enabled"]) is not bool:
            fail("consequence_learning.enabled", "must be boolean")
        num(
            rules.get("max_contexts", 512),
            "consequence_learning.max_contexts",
            16,
            8192,
            True,
        )
        num(
            rules.get("horizon_steps", 16),
            "consequence_learning.horizon_steps",
            1,
            64,
            True,
        )
    if "scent_trails" in c:
        scent = c["scent_trails"]
        obj(scent, "scent_trails", ("enabled", "lifetime_steps"))
        if type(scent["enabled"]) is not bool:
            fail("scent_trails.enabled", "must be boolean")
        num(scent["lifetime_steps"], "scent_trails.lifetime_steps", 2, 256, True)
    if "day_night" in c:
        cycle = c["day_night"]
        obj(cycle, "day_night", ("enabled", "cycle_steps"), optional=("start_phase",))
        if type(cycle["enabled"]) is not bool:
            fail("day_night.enabled", "must be boolean")
        num(cycle["cycle_steps"], "day_night.cycle_steps", 4, 10000000, True)
        num(cycle.get("start_phase", 0.25), "day_night.start_phase", 0, 1)
    if "terrain" in c:
        from wtf.simulation.geography import resolve_map

        resolved = resolve_map(c["terrain"])
        if resolved is not c["terrain"]:
            c = dict(c, terrain=resolved)
    if type(c["schema_version"]) is not int or c["schema_version"] != 1:
        fail("schema_version", "only version 1 is supported")
    if not isinstance(c["name"], str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", c["name"]):
        fail("name", "use letters, digits, underscores or hyphens")
    if not isinstance(c["description"], str):
        fail("description", "must be a string")
    num(c["seed"], "seed", 0, 2**32 - 1, True)
    w = c["world"]
    obj(w, "world", ("width", "height", "boundary", "max_steps"))
    for k in ("width", "height"):
        num(w[k], f"world.{k}", 3, 256, True)
    num(w["max_steps"], "world.max_steps", 1, 10000000, True)
    if w["boundary"] != "closed":
        fail("world.boundary", "must be closed")
    geography = None
    if "terrain" in c:
        from wtf.simulation.geography import Geography

        geography = Geography(c["terrain"], w["width"], w["height"])
    o = c["obstacles"]
    obj(o, "obstacles", ("generation", "occupied_fraction", "explicit_cells"))
    if o["generation"] not in ("scattered", "explicit"):
        fail("obstacles.generation", "must be scattered or explicit")
    num(o["occupied_fraction"], "obstacles.occupied_fraction", 0, 0.8)
    if not isinstance(o["explicit_cells"], list):
        fail("obstacles.explicit_cells", "must be an array")
    cells = set()
    for i, p in enumerate(o["explicit_cells"]):
        if not isinstance(p, list) or len(p) != 2:
            fail(f"obstacles.explicit_cells.{i}", "must be [x, y]")
        num(p[0], f"obstacles.explicit_cells.{i}.x", 0, w["width"] - 1, True)
        num(p[1], f"obstacles.explicit_cells.{i}.y", 0, w["height"] - 1, True)
        if tuple(p) in cells:
            fail("obstacles.explicit_cells", "duplicate cell")
        cells.add(tuple(p))
    if o["generation"] == "scattered" and cells:
        fail("obstacles.explicit_cells", "must be empty for scattered generation")
    r = c["resources"]
    obj(
        r,
        "resources",
        (
            "patch_count",
            "capacity_per_patch",
            "initial_quantity_per_patch",
            "growth_per_step",
        ),
        optional=("aquatic_patch_count",),
    )
    num(r["patch_count"], "resources.patch_count", 0, w["width"] * w["height"], True)
    num(
        r.get("aquatic_patch_count", 0),
        "resources.aquatic_patch_count",
        0,
        r["patch_count"],
        True,
    )
    num(r["capacity_per_patch"], "resources.capacity_per_patch", 0.001)
    num(
        r["initial_quantity_per_patch"],
        "resources.initial_quantity_per_patch",
        0,
        r["capacity_per_patch"],
    )
    num(r["growth_per_step"], "resources.growth_per_step")
    if "aquatic_resources" in c:
        aquatic = c["aquatic_resources"]
        obj(
            aquatic,
            "aquatic_resources",
            ("capacity_per_patch", "initial_quantity_per_patch", "growth_per_step"),
            optional=("appearance",),
        )
        num(
            aquatic["capacity_per_patch"], "aquatic_resources.capacity_per_patch", 0.001
        )
        num(
            aquatic["initial_quantity_per_patch"],
            "aquatic_resources.initial_quantity_per_patch",
            0,
            aquatic["capacity_per_patch"],
        )
        num(aquatic["growth_per_step"], "aquatic_resources.growth_per_step")
        if aquatic.get("appearance", "algae") not in ("plant", "algae"):
            fail("aquatic_resources.appearance", "must be plant or algae")
    if not isinstance(c["brains"], dict) or not c["brains"]:
        fail("brains", "at least one template required")
    for name, b in c["brains"].items():
        p = f"brains.{name}"
        if not isinstance(b, dict) or "type" not in b:
            fail(p + ".type", "required brain type")
        if b["type"] == "gep":
            if b.get("observation_version") not in (7, 8):
                fail(p + ".observation_version", "GEP requires version 7 or 8")
            if b.get("consequence_observation", False) or any(
                key in b
                for key in (
                    "late_consequence",
                    "auxiliary_consequence",
                    "consequence_scope",
                    "consequence_integration",
                    "social_observation",
                )
            ):
                fail(
                    p,
                    "GEP uses its own case memories, not neural consequence or social input blocks",
                )
            if "gep_scene" in b:
                if b.get("observation_version") != 8:
                    fail(p + ".gep_scene", "requires GEP observation_version 8")
                scene = b["gep_scene"]
                obj(
                    scene,
                    p + ".gep_scene",
                    ("species",),
                    optional=(
                        "distance_bands",
                        "movement_directions",
                        "abundance_scale",
                    ),
                )
                names = scene["species"]
                if (
                    not isinstance(names, list)
                    or any(not isinstance(name, str) for name in names)
                    or len(names) != len(set(names))
                    or set(names) != set(c["species"])
                ):
                    fail(
                        p + ".gep_scene.species",
                        "must list every configured species exactly once in stable order",
                    )
                num(
                    scene.get("distance_bands", 2),
                    p + ".gep_scene.distance_bands",
                    1,
                    4,
                    True,
                )
                if type(scene.get("movement_directions", 4)) is not int or scene.get(
                    "movement_directions", 4
                ) not in (4, 8):
                    fail(p + ".gep_scene.movement_directions", "must be 4 or 8")
                num(
                    scene.get("abundance_scale", 2),
                    p + ".gep_scene.abundance_scale",
                    0.000001,
                    1000,
                )
                if "observation_top_k" in b:
                    fail(
                        p + ".observation_top_k",
                        "GEP scenes summarize all visible animals; configure distance_bands instead",
                    )
            if b.get("movement_history_steps", 0):
                fail(
                    p + ".movement_history_steps",
                    "GEP compact projection does not use movement history",
                )
        if b.get("observation_version", 1) in (7, 8):
            if not isinstance(c.get("species"), dict) or not c["species"]:
                fail("species", "at least one species required")
            referenced = [
                spec.get("allowed_actions")
                for spec in c.get("species", {}).values()
                if isinstance(spec, dict) and spec.get("brain") == name
            ]
            if referenced and any(value != referenced[0] for value in referenced):
                fail(
                    p,
                    "V7 templates shared across species require identical ordered allowed_actions",
                )
            actions = b.get(
                "observation_actions", referenced[0] if referenced else list(ACTIONS)
            )
            # Validate the complete ordered action contract before deriving widths.
            if (
                not isinstance(actions, list)
                or not actions
                or any(not isinstance(action, str) for action in actions)
                or len(set(actions)) != len(actions)
                or any(action not in ACTIONS for action in actions)
            ):
                fail(
                    p + ".observation_actions",
                    "must match the species ordered allowed_actions",
                )
            if referenced and actions != referenced[0]:
                fail(
                    p + ".observation_actions",
                    "must match the species ordered allowed_actions",
                )
            c["brains"][name]["observation_actions"] = list(actions)
            b = {**b, "observation_actions": list(actions)}
        if "observation_actions" in b:
            if b.get("observation_version", 1) not in (7, 8):
                fail(p + ".observation_actions", "requires observation_version 7")
            b = {key: value for key, value in b.items() if key != "observation_actions"}
        if "consequence_integration" in b:
            integration = b["consequence_integration"]
            if integration not in ("input", "late"):
                fail(p + ".consequence_integration", "must be input or late")
            if b.get("observation_version", 1) not in (7, 8) or not b.get(
                "consequence_observation"
            ):
                fail(
                    p + ".consequence_integration",
                    "requires V7 consequence observations",
                )
            if (integration == "late") != ("late_consequence" in b):
                fail(
                    p + ".consequence_integration",
                    "late routing requires late_consequence; input routing forbids it",
                )
            b = {
                key: value
                for key, value in b.items()
                if key != "consequence_integration"
            }
        if "late_consequence" in b:
            obj(b["late_consequence"], p + ".late_consequence", (), ("max_adjustment",))
            num(
                b["late_consequence"].get("max_adjustment", 2.0),
                p + ".late_consequence.max_adjustment",
                0.001,
                10,
            )
            if b.get("observation_version", 1) not in (7, 8) or not b.get(
                "consequence_observation"
            ):
                fail(
                    p + ".late_consequence",
                    "requires V7 with consequence observations",
                )
            b = {key: value for key, value in b.items() if key != "late_consequence"}
        if b.get("observation_version", 1) == 6 or "soft_categories" in b:
            from wtf.simulation.soft_observations import soft_contract

            if b.get("observation_version", 1) != 6:
                fail(p + ".soft_categories", "requires observation_version 6")
            try:
                soft_contract(b)
            except ValueError as error:
                fail(p + ".soft_categories", str(error))
            b = {k: v for k, v in b.items() if k != "soft_categories"}
        if "auxiliary_consequence" in b:
            auxiliary = b["auxiliary_consequence"]
            obj(auxiliary, p + ".auxiliary_consequence", ("coefficient",))
            num(
                auxiliary["coefficient"],
                p + ".auxiliary_consequence.coefficient",
                0.000001,
                1,
            )
            if b["type"] not in ("ppo", "maskable_ppo") or not b.get(
                "consequence_observation", False
            ):
                fail(
                    p + ".auxiliary_consequence",
                    "requires PPO/masked PPO and consequence observations",
                )
            b = {k: v for k, v in b.items() if k != "auxiliary_consequence"}
        if "consequence_scope" in b:
            from wtf.simulation.social import consequence_scope

            try:
                consequence_scope(b)
            except ValueError as error:
                fail(p + ".consequence_scope", str(error))
            b = {k: v for k, v in b.items() if k != "consequence_scope"}
        if "group_observation" in b:
            from wtf.simulation.association import group_contract

            try:
                group_contract(b)
            except ValueError as error:
                fail(p + ".group_observation", str(error))
            b = {k: v for k, v in b.items() if k != "group_observation"}
        if "social_observation" in b:
            from wtf.simulation.social import social_contract

            try:
                social_contract(b)
            except ValueError as error:
                fail(p + ".social_observation", str(error))
            b = {k: v for k, v in b.items() if k != "social_observation"}
        if "consequence_observation" in b:
            if type(b["consequence_observation"]) is not bool:
                fail(p + ".consequence_observation", "must be boolean")
            if b["consequence_observation"] and not c.get(
                "consequence_learning", {}
            ).get("enabled", False):
                fail(
                    p + ".consequence_observation",
                    "requires consequence_learning.enabled",
                )
            b = {k: v for k, v in b.items() if k != "consequence_observation"}
        if "movement_history_steps" in b:
            num(b["movement_history_steps"], p + ".movement_history_steps", 0, 16, True)
            b = {k: v for k, v in b.items() if k != "movement_history_steps"}
        if "scent_observation" in b:
            scent = b["scent_observation"]
            sp = p + ".scent_observation"
            mode = scent.get("mode", "separated") if isinstance(scent, dict) else None
            if mode not in ("separated", "blended"):
                fail(sp + ".mode", "must be separated or blended")
            if mode == "blended":
                obj(scent, sp, (), optional=("mode", "radius"))
            else:
                obj(
                    scent,
                    sp,
                    ("species",),
                    optional=("mode", "radius", "separate_sexes"),
                )
                names = scent["species"]
                if (
                    not isinstance(names, list)
                    or not 1 <= len(names) <= 8
                    or any(not isinstance(n, str) for n in names)
                    or len(set(names)) != len(names)
                ):
                    fail(sp + ".species", "must contain 1–8 unique species names")
                if any(n not in c["species"] for n in names):
                    fail(sp + ".species", "unknown species")
                if type(scent.get("separate_sexes", True)) is not bool:
                    fail(sp + ".separate_sexes", "must be boolean")
            num(scent.get("radius", 2), sp + ".radius", 1, 8, True)
            if not c.get("scent_trails", {}).get("enabled", False):
                fail(sp, "requires scent_trails.enabled")
            b = {k: v for k, v in b.items() if k != "scent_observation"}
        if "observation_top_k" in b:
            num(b["observation_top_k"], p + ".observation_top_k", 1, 16, True)
            b = {k: v for k, v in b.items() if k != "observation_top_k"}
        if "observation_version" in b:
            num(b["observation_version"], p + ".observation_version", 1, 8, True)
            b = {k: v for k, v in b.items() if k != "observation_version"}
        if b["type"] == "gep":
            obj(
                b,
                p,
                ("type", "discount_factor", "exploration"),
                optional=("gep", "gep_scene"),
            )
            num(b["discount_factor"], p + ".discount_factor", 0, 1)
            exploration = b["exploration"]
            obj(
                exploration,
                p + ".exploration",
                ("initial", "minimum", "decay_per_decision"),
            )
            for key in exploration:
                num(exploration[key], f"{p}.exploration.{key}", 0, 1)
            if exploration["minimum"] > exploration["initial"]:
                fail(p + ".exploration.minimum", "must not exceed initial")
            settings = b.get("gep", {})
            bounds = {
                "capacity": (1, 4096, True),
                "shared_capacity": (1, 16384, True),
                "neighbors": (1, 64, True),
                "bandwidth": (0.000001, 10, False),
                "merge_distance": (0, 2, False),
                "recency_half_life": (1, 1000000000, False),
                "personal_weight": (0, 100, False),
                "species_weight": (0, 100, False),
                "significance_weight": (0, 100, False),
                "novelty_weight": (0, 100, False),
                "evidence_weight": (0, 100, False),
                "recency_weight": (0, 100, False),
                "return_horizon": (1, 128, True),
                "diagnostics_matches": (0, 5, True),
            }
            obj(settings, p + ".gep", (), optional=(*bounds, "metric", "group_weights"))
            for key, value in settings.items():
                if key in bounds:
                    low, high, integer = bounds[key]
                    num(value, f"{p}.gep.{key}", low, high, integer)
            if settings.get("metric", "weighted_euclidean") not in (
                "weighted_euclidean",
                "cosine",
                "hybrid",
            ):
                fail(p + ".gep.metric", "must be weighted_euclidean, cosine or hybrid")
            if (
                settings.get("personal_weight", 1) + settings.get("species_weight", 1)
                <= 0
            ):
                fail(
                    p + ".gep",
                    "at least one experience source must have positive weight",
                )
            groups = (
                "internal",
                "food",
                "threat",
                "mating",
                "geography",
                "scent",
                "neighbors",
            )
            weights = settings.get("group_weights", {})
            obj(weights, p + ".gep.group_weights", (), optional=groups)
            for key, value in weights.items():
                num(value, f"{p}.gep.group_weights.{key}", 0, 100)
            if not any(weights.get(group, 1) > 0 for group in groups):
                fail(
                    p + ".gep.group_weights",
                    "at least one group must have positive weight",
                )
        elif b["type"] == "q_network":
            obj(
                b,
                p,
                (
                    "type",
                    "hidden_layers",
                    "learning_rate",
                    "discount_factor",
                    "batch_size",
                    "replay_capacity",
                    "learning_starts_after",
                    "train_every_steps",
                    "target_update_every_training_steps",
                    "exploration",
                ),
            )
            if not isinstance(b["hidden_layers"], list) or len(b["hidden_layers"]) != 1:
                fail(
                    p + ".hidden_layers",
                    "exactly one hidden layer required for q_network",
                )
            num(b["hidden_layers"][0], p + ".hidden_layers.0", 1, 256, True)
            num(b["learning_rate"], p + ".learning_rate", 0.000001, 1)
            num(b["discount_factor"], p + ".discount_factor", 0, 1)
            for k in (
                "batch_size",
                "replay_capacity",
                "learning_starts_after",
                "train_every_steps",
                "target_update_every_training_steps",
            ):
                num(b[k], f"{p}.{k}", 1, 1000000, True)
            if max(b["batch_size"], b["learning_starts_after"]) > b["replay_capacity"]:
                fail(p, "batch size and learning start must not exceed replay capacity")
            e = b["exploration"]
            obj(e, p + ".exploration", ("initial", "minimum", "decay_per_decision"))
            for k in e:
                num(e[k], f"{p}.exploration.{k}", 0, 1)
            if e["minimum"] > e["initial"]:
                fail(p + ".exploration.minimum", "must not exceed initial")
        elif b["type"] == "discrete_sac":
            obj(
                b,
                p,
                (
                    "type",
                    "network",
                    "learning_rate",
                    "discount_factor",
                    "batch_size",
                    "replay_capacity",
                    "learning_starts_after",
                    "train_every_steps",
                    "temperature",
                    "target_tau",
                    "max_grad_norm",
                ),
            )
            network = b["network"]
            obj(
                network,
                p + ".network",
                ("type", "hidden_layers"),
                optional=("activation",),
            )
            if network["type"] != "mlp" or network.get("activation", "tanh") != "tanh":
                fail(p + ".network", "must use an mlp with tanh activation")
            layers = network["hidden_layers"]
            if not isinstance(layers, list) or not 1 <= len(layers) <= 4:
                fail(p + ".network.hidden_layers", "one to four hidden layers required")
            for i, size in enumerate(layers):
                num(size, f"{p}.network.hidden_layers.{i}", 1, 256, True)
            num(b["learning_rate"], p + ".learning_rate", 0.000001, 0.1)
            num(b["discount_factor"], p + ".discount_factor", 0, 1)
            num(b["replay_capacity"], p + ".replay_capacity", 1, 1000000, True)
            num(
                b["batch_size"],
                p + ".batch_size",
                1,
                min(4096, b["replay_capacity"]),
                True,
            )
            num(
                b["learning_starts_after"],
                p + ".learning_starts_after",
                1,
                b["replay_capacity"],
                True,
            )
            num(b["train_every_steps"], p + ".train_every_steps", 1, 1000000, True)
            num(b["temperature"], p + ".temperature", 0.000001, 10)
            num(b["target_tau"], p + ".target_tau", 0.000001, 1)
            num(b["max_grad_norm"], p + ".max_grad_norm", 0.00001, 100)
        elif b["type"] in (
            "ppo",
            "recurrent_ppo",
            "maskable_ppo",
            "mappo",
            "lstm_ppo",
            "trpo",
        ):
            obj(
                b,
                p,
                (
                    "type",
                    "network",
                    "learning_rate",
                    "discount_factor",
                    "gae_lambda",
                    *(("clip_ratio",) if b["type"] != "trpo" else ()),
                    "entropy_coefficient",
                    "value_coefficient",
                    "rollout_steps",
                    *(
                        ("epochs",)
                        if b["type"] != "trpo"
                        else (
                            "value_epochs",
                            "max_kl",
                            "cg_iterations",
                            "cg_damping",
                            "cg_tolerance",
                            "backtrack_steps",
                            "backtrack_coefficient",
                            "accept_ratio",
                        )
                    ),
                    "batch_size",
                    "max_grad_norm",
                    "normalize_advantages",
                ),
                optional=(() if b["type"] == "trpo" else ("target_kl",))
                + {
                    "recurrent_ppo": ("recurrent_size", "sequence_length"),
                    "lstm_ppo": ("recurrent_size", "sequence_length"),
                    "mappo": ("critic_hidden_layers",),
                }.get(b["type"], ()),
            )
            network = b["network"]
            obj(
                network,
                p + ".network",
                ("type", "hidden_layers"),
                optional=("activation",),
            )
            if network["type"] != "mlp":
                fail(p + ".network.type", "must be mlp")
            if network.get("activation", "tanh") != "tanh":
                fail(p + ".network.activation", "must be tanh")
            layers = network["hidden_layers"]
            if not isinstance(layers, list) or not 1 <= len(layers) <= 4:
                fail(p + ".network.hidden_layers", "one to four hidden layers required")
            for i, size in enumerate(layers):
                num(size, f"{p}.network.hidden_layers.{i}", 1, 256, True)
            num(b["learning_rate"], p + ".learning_rate", 0.000001, 0.1)
            for key in ("discount_factor", "gae_lambda", "entropy_coefficient"):
                num(b[key], f"{p}.{key}", 0, 1)
            if b["type"] != "trpo":
                num(b["clip_ratio"], p + ".clip_ratio", 0.001, 1)
            num(b["value_coefficient"], p + ".value_coefficient", 0, 10)
            num(b["rollout_steps"], p + ".rollout_steps", 1, 4096, True)
            if b["type"] == "trpo":
                num(b["value_epochs"], p + ".value_epochs", 1, 20, True)
                num(b["max_kl"], p + ".max_kl", 0.000001, 1)
                num(b["cg_iterations"], p + ".cg_iterations", 1, 50, True)
                num(b["cg_damping"], p + ".cg_damping", 0.000001, 10)
                num(b["cg_tolerance"], p + ".cg_tolerance", 1e-16, 1)
                num(b["backtrack_steps"], p + ".backtrack_steps", 1, 30, True)
                num(
                    b["backtrack_coefficient"], p + ".backtrack_coefficient", 0.01, 0.99
                )
                num(b["accept_ratio"], p + ".accept_ratio", 0, 1)
            else:
                num(b["epochs"], p + ".epochs", 1, 20, True)
            num(b["batch_size"], p + ".batch_size", 1, b["rollout_steps"], True)
            num(b["max_grad_norm"], p + ".max_grad_norm", 0.00001, 100)
            if type(b["normalize_advantages"]) is not bool:
                fail(p + ".normalize_advantages", "must be boolean")
            if "target_kl" in b:
                num(b["target_kl"], p + ".target_kl", 0, 1)
            if b["type"] in ("recurrent_ppo", "lstm_ppo"):
                for key in ("recurrent_size", "sequence_length"):
                    if key not in b:
                        fail(f"{p}.{key}", "required field")
                num(b["recurrent_size"], p + ".recurrent_size", 1, 128, True)
                num(
                    b["sequence_length"],
                    p + ".sequence_length",
                    1,
                    min(128, b["rollout_steps"]),
                    True,
                )
                if b["batch_size"] < b["sequence_length"]:
                    fail(
                        p + ".batch_size", "must cover at least one recurrent sequence"
                    )
            elif b["type"] == "mappo":
                layers = b.get("critic_hidden_layers")
                if not isinstance(layers, list) or not 1 <= len(layers) <= 4:
                    fail(
                        p + ".critic_hidden_layers",
                        "one to four critic hidden layers required",
                    )
                for i, size in enumerate(layers):
                    num(size, f"{p}.critic_hidden_layers.{i}", 1, 256, True)
        elif b["type"] in ("qrdqn", "dqn", "ddqn"):
            obj(
                b,
                p,
                (
                    "type",
                    "network",
                    "learning_rate",
                    "discount_factor",
                    "batch_size",
                    "replay_capacity",
                    "learning_starts_after",
                    "train_every_steps",
                    "target_update_every_training_steps",
                    "exploration",
                    *(("num_quantiles",) if b["type"] == "qrdqn" else ()),
                    "huber_threshold",
                    "max_grad_norm",
                ),
            )
            network = b["network"]
            obj(
                network,
                p + ".network",
                ("type", "hidden_layers"),
                optional=("activation",),
            )
            if network["type"] != "mlp" or network.get("activation", "tanh") != "tanh":
                fail(p + ".network", "must use an mlp with tanh activation")
            layers = network["hidden_layers"]
            if not isinstance(layers, list) or not 1 <= len(layers) <= 4:
                fail(p + ".network.hidden_layers", "one to four hidden layers required")
            for i, size in enumerate(layers):
                num(size, f"{p}.network.hidden_layers.{i}", 1, 256, True)
            num(b["learning_rate"], p + ".learning_rate", 0.000001, 0.1)
            num(b["discount_factor"], p + ".discount_factor", 0, 1)
            for key in (
                "batch_size",
                "replay_capacity",
                "learning_starts_after",
                "train_every_steps",
                "target_update_every_training_steps",
            ):
                num(b[key], f"{p}.{key}", 1, 1000000, True)
            if max(b["batch_size"], b["learning_starts_after"]) > b["replay_capacity"]:
                fail(p, "batch size and learning start must not exceed replay capacity")
            if b["type"] == "qrdqn":
                num(b["num_quantiles"], p + ".num_quantiles", 2, 128, True)
            num(b["huber_threshold"], p + ".huber_threshold", 0.00001, 100)
            num(b["max_grad_norm"], p + ".max_grad_norm", 0.00001, 100)
            e = b["exploration"]
            obj(e, p + ".exploration", ("initial", "minimum", "decay_per_decision"))
            for key in e:
                num(e[key], f"{p}.exploration.{key}", 0, 1)
            if e["minimum"] > e["initial"]:
                fail(p + ".exploration.minimum", "must not exceed initial")
        elif b["type"] in ("a2c", "reinforce", "grpo"):
            common = (
                "type",
                "network",
                "learning_rate",
                "discount_factor",
                "entropy_coefficient",
                "max_grad_norm",
            )
            extra = {
                "a2c": (
                    "gae_lambda",
                    "value_coefficient",
                    "rollout_steps",
                    "normalize_advantages",
                ),
                "reinforce": (
                    "max_episode_steps",
                    "baseline_decay",
                    "normalize_advantages",
                ),
                "grpo": (
                    "clip_ratio",
                    "kl_coefficient",
                    "group_size",
                    "rollout_horizon",
                    "train_every_steps",
                    "epochs",
                    "batch_size",
                ),
            }[b["type"]]
            obj(
                b,
                p,
                common + extra,
                optional=("target_kl",) if b["type"] == "grpo" else (),
            )
            network = b["network"]
            obj(
                network,
                p + ".network",
                ("type", "hidden_layers"),
                optional=("activation",),
            )
            if network["type"] != "mlp" or network.get("activation", "tanh") != "tanh":
                fail(p + ".network", "must use an mlp with tanh activation")
            layers = network["hidden_layers"]
            if not isinstance(layers, list) or not 1 <= len(layers) <= 4:
                fail(p + ".network.hidden_layers", "one to four hidden layers required")
            for i, size in enumerate(layers):
                num(size, f"{p}.network.hidden_layers.{i}", 1, 256, True)
            num(b["learning_rate"], p + ".learning_rate", 0.000001, 0.1)
            num(b["discount_factor"], p + ".discount_factor", 0, 1)
            num(b["entropy_coefficient"], p + ".entropy_coefficient", 0, 1)
            num(b["max_grad_norm"], p + ".max_grad_norm", 0.00001, 100)
            if b["type"] == "a2c":
                num(b["gae_lambda"], p + ".gae_lambda", 0, 1)
                num(b["value_coefficient"], p + ".value_coefficient", 0, 10)
                num(b["rollout_steps"], p + ".rollout_steps", 1, 4096, True)
            elif b["type"] == "reinforce":
                num(b["max_episode_steps"], p + ".max_episode_steps", 1, 10000000, True)
                num(b["baseline_decay"], p + ".baseline_decay", 0, 1)
            else:
                num(b["clip_ratio"], p + ".clip_ratio", 0.001, 1)
                num(b["kl_coefficient"], p + ".kl_coefficient", 0, 10)
                num(b["group_size"], p + ".group_size", 2, 8, True)
                num(b["rollout_horizon"], p + ".rollout_horizon", 1, 16, True)
                num(b["train_every_steps"], p + ".train_every_steps", 1, 1000000, True)
                num(b["epochs"], p + ".epochs", 1, 20, True)
                num(
                    b["batch_size"],
                    p + ".batch_size",
                    1,
                    b["group_size"] * b["rollout_horizon"],
                    True,
                )
                if "target_kl" in b:
                    num(b["target_kl"], p + ".target_kl", 0, 1)
            if (
                "normalize_advantages" in b
                and type(b["normalize_advantages"]) is not bool
            ):
                fail(p + ".normalize_advantages", "must be boolean")
        else:
            fail(
                p + ".type",
                "supported types are gep, q_network, dqn, ddqn, ppo, a2c, reinforce, grpo, recurrent_ppo, qrdqn, maskable_ppo, mappo, discrete_sac, trpo and lstm_ppo",
            )
    for name, template in c["brains"].items():
        if template.get("observation_version", 1) in (7, 8):
            from wtf.simulation.compact_observations import compact_layout

            if compact_layout(template).width > 4096:
                fail(f"brains.{name}.observation_version", "V7 exceeds 4096 inputs")
        if template.get("observation_version", 1) == 6:
            from wtf.simulation.soft_observations import soft_layout

            if soft_layout(template).width <= 4096:
                continue
            fail(
                f"brains.{name}.soft_categories",
                "V6 exceeds 4096 inputs; reduce top-k, history or scent channels",
            )
    if not isinstance(c["species"], dict) or not c["species"]:
        fail("species", "at least one species required")
    population = 0
    reject_retired_feedback(c)
    for name, s in c["species"].items():
        p = f"species.{name}"
        if not isinstance(name, str) or not name.strip():
            fail("species", "species names must be nonempty strings")
        obj(
            s,
            p,
            (
                "initial_population",
                "diet",
                "allowed_actions",
                "body",
                "brain",
                "rewards",
            ),
            optional=(
                "aging",
                "reproduction",
                "initial_brain",
                "learning_rate_multiplier",
                "champion_selection",
                "mutation",
                "initial_brains",
                "champion_selection_by_sex",
                "display",
                "locomotion",
                "habitat",
                "circadian",
                "competition",
                "spawn",
                "feeding",
            ),
        )
        if "spawn" in s:
            obj(s["spawn"], p + ".spawn", ("mode",))
            if s["spawn"]["mode"] not in ("random", "adjacent_pairs"):
                fail(p + ".spawn.mode", "must be random or adjacent_pairs")
            if (
                s["spawn"]["mode"] == "adjacent_pairs"
                and isinstance(s["initial_population"], int)
                and s["initial_population"] % 2
            ):
                fail(
                    p + ".initial_population",
                    "adjacent_pairs requires an even population",
                )
        if "competition" in s:
            rules = s["competition"]
            obj(
                rules,
                p + ".competition",
                (),
                optional=(
                    "enabled",
                    "damage",
                    "energy_cost",
                    "food",
                    "blocked_path",
                    "aggression",
                    "mode",
                    "preference_threshold",
                    "score_temperature",
                ),
            )
            for key in ("enabled", "food", "blocked_path", "aggression"):
                if key in rules and type(rules[key]) is not bool:
                    fail(p + ".competition." + key, "must be boolean")
            for key, default in (("damage", 5.0), ("energy_cost", 1.0)):
                num(rules.get(key, default), p + ".competition." + key, 0, 10000)
            mode = rules.get("mode", "challenge")
            if mode not in ("challenge", "preference"):
                fail(p + ".competition.mode", "must be challenge or preference")
            if mode == "preference":
                num(
                    rules.get("preference_threshold", 0.5),
                    p + ".competition.preference_threshold",
                    0,
                    1,
                )
                num(
                    rules.get("score_temperature", 1.0),
                    p + ".competition.score_temperature",
                    0.000001,
                    1000,
                )
                if rules.get("aggression", False):
                    fail(
                        p + ".competition.aggression",
                        "preference mode has no aggression-only fights",
                    )
                if "challenge" in s["allowed_actions"]:
                    fail(
                        p + ".allowed_actions",
                        "preference mode resolves contests automatically; remove challenge and use matching fresh brains",
                    )
            elif "preference_threshold" in rules or "score_temperature" in rules:
                fail(
                    p + ".competition",
                    "preference threshold/temperature require preference mode",
                )
            elif (
                rules.get("enabled", False) and "challenge" not in s["allowed_actions"]
            ):
                fail(p + ".allowed_actions", "enabled competition requires challenge")
        if "habitat" in s:
            habitat = s["habitat"]
            obj(
                habitat,
                p + ".habitat",
                (),
                optional=(
                    "mode",
                    "movement_energy_multiplier",
                    "dry_energy_cost",
                    "dry_damage",
                    "dry_damage_growth",
                    "water_only_vision",
                    "vision",
                ),
            )
            if "vision" in habitat:
                if "water_only_vision" in habitat:
                    fail(p + ".habitat.vision", "cannot combine with water_only_vision")
                vision = habitat["vision"]
                obj(
                    vision,
                    p + ".habitat.vision",
                    (),
                    optional=(
                        "land_radius",
                        "stranded_radius",
                        "stranded_animal_limit",
                    ),
                )
                if "land_radius" in vision:
                    num(
                        vision["land_radius"],
                        p + ".habitat.vision.land_radius",
                        1,
                        128,
                        integer=True,
                    )
                for key, default, upper in (
                    ("stranded_radius", 2, 128),
                    ("stranded_animal_limit", 1, 64),
                ):
                    num(
                        vision.get(key, default),
                        p + ".habitat.vision." + key,
                        1,
                        upper,
                        integer=True,
                    )
            if "water_only_vision" in habitat and not isinstance(
                habitat["water_only_vision"], bool
            ):
                fail(p + ".habitat.water_only_vision", "must be boolean")
            if habitat.get("mode", "land") not in ("land", "aquatic", "flying"):
                fail(p + ".habitat.mode", "must be land, aquatic or flying")
            num(
                habitat.get(
                    "movement_energy_multiplier",
                    1.5 if habitat.get("mode") == "flying" else 1.0,
                ),
                p + ".habitat.movement_energy_multiplier",
                1,
                100,
            )
            for field in ("dry_energy_cost", "dry_damage", "dry_damage_growth"):
                if field in habitat:
                    num(habitat[field], p + ".habitat." + field, 0, 10000)
            if habitat.get("mode") == "aquatic" and geography is None:
                fail(p + ".habitat", "aquatic species require a terrain water body")
        if "circadian" in s:
            fields = tuple(
                "night_" + key + "_multiplier"
                for key in ("vision_radius", "living_cost", "movement_cost")
            )
            obj(s["circadian"], p + ".circadian", (), optional=fields)
            for key, value in s["circadian"].items():
                num(value, p + ".circadian." + key, 0.05, 4)
        if "display" in s:
            obj(s["display"], p + ".display", (), optional=("color", "male_color"))
            for key, color in s["display"].items():
                if not isinstance(color, str) or not re.fullmatch(
                    r"#[0-9A-Fa-f]{6}", color
                ):
                    fail(
                        p + ".display." + key,
                        "must be a six-digit hex color such as #7de2bd",
                    )
        num(s["initial_population"], p + ".initial_population", 0, 10000, True)
        population += s["initial_population"]
        if s["diet"] not in ("resource", "prey", "omnivore"):
            fail(p + ".diet", "must be resource, prey or omnivore")
        if s["diet"] == "omnivore" and "feeding" not in s:
            fail(p + ".feeding", "omnivores require explicit food relationships")
        if "feeding" in s:
            from wtf.simulation.feeding import validate_feeding

            validate_feeding(c, name, s)
        actions = s["allowed_actions"]
        if (
            not isinstance(actions, list)
            or not actions
            or any(not isinstance(a, str) or a not in ACTIONS for a in actions)
            or len(set(actions)) != len(actions)
        ):
            fail(p + ".allowed_actions", "must contain unique supported actions")
        required, forbidden = (
            ("eat", "attack") if s["diet"] == "resource" else ("attack", "eat")
        )
        if "feeding" not in s and (required not in actions or forbidden in actions):
            fail(p + ".allowed_actions", "feeding action incompatible with diet")
        if "feeding" in s:
            from wtf.simulation.feeding import eats_resources

            for action, enabled in (
                ("eat", eats_resources(c, name)),
                ("attack", bool(s["feeding"].get("prey"))),
            ):
                if enabled != (action in actions):
                    fail(
                        p + ".allowed_actions",
                        f"{action} must match configured feeding permissions",
                    )
        if not isinstance(s["brain"], str) or s["brain"] not in c["brains"]:
            fail(p + ".brain", "unknown brain template")
        if c["brains"][s["brain"]]["type"] in ("maskable_ppo", "gep") and not set(
            s["allowed_actions"]
        ).intersection(("rest", "turn_left", "turn_right")):
            fail(
                p + ".allowed_actions",
                "masked policies require rest or turning as an always-available fallback",
            )
        if "mutation" in s:
            m = s["mutation"]
            mp = p + ".mutation"
            obj(
                m,
                mp,
                (
                    "enabled",
                    "probability_per_birth",
                    "max_changed_weights",
                    "noise_std",
                ),
            )
            if type(m["enabled"]) is not bool:
                fail(mp + ".enabled", "must be boolean")
            num(m["probability_per_birth"], mp + ".probability_per_birth", 0, 1)
            num(m["max_changed_weights"], mp + ".max_changed_weights", 1, 1024, True)
            num(m["noise_std"], mp + ".noise_std", 0, 1)

        def validate_initial(initial, ip):
            if isinstance(initial, dict) and "path" in initial:
                obj(initial, ip, ("path",))
                if not isinstance(initial["path"], str) or not initial["path"].strip():
                    fail(ip + ".path", "must be a nonempty saved-brain JSON path")
            else:
                obj(initial, ip, ("selection", "metric"))
                if initial["selection"] not in ("best", "latest"):
                    fail(ip + ".selection", "must be best or latest")
                if initial["metric"] not in (
                    "health",
                    "kills",
                    "lifespan",
                    "food",
                    "balanced",
                    "lineage",
                ):
                    fail(
                        ip + ".metric",
                        "must be health, kills, lifespan, food, balanced or lineage",
                    )

        if "initial_brain" in s:
            validate_initial(s["initial_brain"], p + ".initial_brain")
        if "initial_brains" in s:
            requests = s["initial_brains"]
            obj(requests, p + ".initial_brains", (), optional=("female", "male"))
            for sex, request in requests.items():
                if request is not None:
                    validate_initial(request, p + ".initial_brains." + sex)
        if "champion_selection_by_sex" in s:
            choices = s["champion_selection_by_sex"]
            obj(
                choices,
                p + ".champion_selection_by_sex",
                (),
                optional=("female", "male"),
            )
            for sex, metric in choices.items():
                if metric not in (
                    "health",
                    "kills",
                    "food",
                    "lifespan",
                    "balanced",
                    "lineage",
                ):
                    fail(
                        p + ".champion_selection_by_sex." + sex,
                        "unknown champion criterion",
                    )
                if metric == "balanced" and s["diet"] != "prey":
                    fail(
                        p + ".champion_selection_by_sex." + sex,
                        "balanced selection requires a predator species",
                    )
        if "champion_selection" in s:
            cp = p + ".champion_selection"
            policy = s["champion_selection"]
            obj(
                policy,
                cp,
                ("criterion",),
                optional=(
                    "survival_steps_per_kill",
                    "max_survival_bonus",
                    "lineage_min_age_steps",
                    "lineage_qualification",
                    "lineage_self_sufficiency",
                ),
            )
            if policy["criterion"] not in (
                "health",
                "kills",
                "lifespan",
                "food",
                "balanced",
                "lineage",
            ):
                fail(cp + ".criterion", "unknown champion criterion")
            if policy["criterion"] == "balanced" and s["diet"] != "prey":
                fail(
                    cp + ".criterion", "balanced selection requires a predator species"
                )
            num(
                policy.get("survival_steps_per_kill", 300),
                cp + ".survival_steps_per_kill",
                1,
                10000000,
            )
            num(policy.get("max_survival_bonus", 2), cp + ".max_survival_bonus", 0, 100)
            if "lineage_min_age_steps" in policy:
                num(
                    policy["lineage_min_age_steps"],
                    cp + ".lineage_min_age_steps",
                    1,
                    10000000,
                    True,
                )
            if policy.get("lineage_qualification", "legacy") not in (
                "legacy",
                "self_sufficient",
            ):
                fail(cp + ".lineage_qualification", "must be legacy or self_sufficient")
            if "lineage_self_sufficiency" in policy:
                settings = policy["lineage_self_sufficiency"]
                sp = cp + ".lineage_self_sufficiency"
                obj(
                    settings,
                    sp,
                    (),
                    optional=(
                        "min_energy_gained",
                        "min_kills",
                        "min_energy_coverage",
                        "min_offspring",
                        "generation_cap",
                    ),
                )
                for key, lower, upper, integer in (
                    ("min_energy_gained", 0.000001, 1e12, False),
                    ("min_kills", 0, 10000000, True),
                    ("min_energy_coverage", 0.01, 100, False),
                    ("min_offspring", 1, 10000000, True),
                    ("generation_cap", 0, 10000000, True),
                ):
                    if key in settings:
                        num(settings[key], sp + "." + key, lower, upper, integer)
        if (
            s.get("initial_brain", {}).get("metric") == "balanced"
            and s["diet"] != "prey"
        ):
            fail(
                p + ".initial_brain.metric",
                "balanced selection requires a predator species",
            )
        for request in s.get("initial_brains", {}).values():
            if request and request.get("metric") == "balanced" and s["diet"] != "prey":
                fail(
                    p + ".initial_brains",
                    "balanced selection requires a predator species",
                )
        template = c["brains"][s["brain"]]
        multiplier = s.get("learning_rate_multiplier", 1.0)
        num(multiplier, p + ".learning_rate_multiplier", 0.01, 10)
        if template["type"] == "gep":
            if multiplier != 1:
                fail(
                    p + ".learning_rate_multiplier",
                    "GEP has no neural learning rate; configure its memory instead",
                )
        else:
            num(
                template["learning_rate"] * multiplier,
                p + ".effective_learning_rate",
                0.000001,
                1 if template["type"] == "q_network" else 0.1,
            )
        if (
            template["type"] == "reinforce"
            and template["max_episode_steps"] < w["max_steps"]
        ):
            fail(
                p + ".brain",
                "REINFORCE max_episode_steps must cover world.max_steps to retain complete episodes",
            )
        if geography is not None and template.get("observation_version", 1) not in (
            2,
            3,
            4,
            5,
            6,
            7,
            8,
        ):
            fail(
                p + ".brain",
                "terrain maps require observation_version 2, 3, 4, 5, 6, 7 or 8 on referenced brain templates",
            )
        if "swim" in s["allowed_actions"] and geography is None:
            fail(p + ".allowed_actions", "swim requires a terrain map")
        fields = [
            "initial_energy",
            "max_energy",
            "max_health",
            "vision_radius",
            "living_cost",
            "movement_cost",
            "starvation_damage",
        ]
        if "feeding" in s:
            if eats_resources(c, name):
                fields += ["bite_size", "energy_per_food_unit"]
            if s["feeding"].get("prey"):
                fields += ["attack_damage", "attack_cost", "energy_per_kill"]
        else:
            fields += (
                ["bite_size", "energy_per_food_unit"]
                if s["diet"] == "resource"
                else ["attack_damage", "attack_cost", "energy_per_kill"]
            )
        obj(
            s["body"],
            p + ".body",
            fields,
            optional=("water_vision_bonus", "field_of_view_degrees"),
        )
        for k in fields:
            num(s["body"][k], f"{p}.body.{k}")
        for k in ("max_energy", "max_health"):
            num(s["body"][k], f"{p}.body.{k}", 0.001)
        num(s["body"]["vision_radius"], p + ".body.vision_radius", 1, 256, True)
        if type(s["body"].get("field_of_view_degrees", 360)) is not int or s[
            "body"
        ].get("field_of_view_degrees", 360) not in (150, 180, 210, 360):
            fail(p + ".body.field_of_view_degrees", "must be 150, 180, 210 or 360")
        if "water_vision_bonus" in s["body"]:
            num(
                s["body"]["water_vision_bonus"],
                p + ".body.water_vision_bonus",
                0,
                32,
                True,
            )
        if s["body"]["initial_energy"] > s["body"]["max_energy"]:
            fail(p + ".body.initial_energy", "exceeds maximum")
        if "aging" in s:
            aging = s["aging"]
            ap = p + ".aging"
            obj(
                aging,
                ap,
                (
                    "enabled",
                    "onset_age_steps",
                    "onset_deviation_pct",
                    "health_decay_increment",
                ),
                optional=("combat",),
            )
            if type(aging["enabled"]) is not bool:
                fail(ap + ".enabled", "must be boolean")
            num(aging["onset_age_steps"], ap + ".onset_age_steps", 1, 10000000, True)
            num(
                aging["health_decay_increment"],
                ap + ".health_decay_increment",
                1e-9,
                1000000,
            )
            num(aging["onset_deviation_pct"], ap + ".onset_deviation_pct", 0, 100)
            if "combat" in aging:
                combat = aging["combat"]
                cp = ap + ".combat"
                obj(
                    combat,
                    cp,
                    ("maturity_age_steps",),
                    optional=(
                        "birth_damage_multiplier",
                        "senescent_decline_per_step",
                        "minimum_damage_multiplier",
                    ),
                )
                if not aging["enabled"]:
                    fail(cp, "requires aging.enabled true")
                num(
                    combat["maturity_age_steps"],
                    cp + ".maturity_age_steps",
                    1,
                    10000000,
                    True,
                )
                for key, default in (
                    ("birth_damage_multiplier", 0.25),
                    ("minimum_damage_multiplier", 0.25),
                ):
                    num(combat.get(key, default), cp + "." + key, 0.000001, 1)
                num(
                    combat.get("senescent_decline_per_step", 0.001),
                    cp + ".senescent_decline_per_step",
                    0,
                    1,
                )
        if "locomotion" in s:
            fields_m = (
                "swim_min_health",
                "swim_energy_cost",
                "water_energy_cost",
                "drowning_damage",
                "uphill_energy_cost",
                "max_climb",
            )
            obj(s["locomotion"], p + ".locomotion", (), optional=fields_m)
            for k, value in s["locomotion"].items():
                num(
                    value,
                    p + ".locomotion." + k,
                    0,
                    s["body"]["max_health"] if k == "swim_min_health" else 100,
                )
        if "reproduction" in s:
            r = s["reproduction"]
            rp = p + ".reproduction"
            obj(
                r,
                rp,
                (
                    "enabled",
                    "health_threshold",
                    "min_age_steps",
                    "cooldown_steps",
                    "min_energy",
                    "energy_cost",
                    "max_population",
                ),
                optional=(
                    "age_deviation_pct",
                    "cooldown_deviation_pct",
                    "age_deviation_steps",
                    "cooldown_deviation_steps",
                    "mate_radius",
                    "intent_steps",
                    "intent_persistence",
                    "youth_drive",
                    "mate_observation",
                    "require_mutual_visibility",
                    "mate_progress_reward",
                    "mate_progress_mode",
                ),
            )
            if type(r["enabled"]) is not bool:
                fail(rp + ".enabled", "must be boolean")
            num(
                r["health_threshold"],
                rp + ".health_threshold",
                0,
                s["body"]["max_health"],
            )
            if type(r.get("require_mutual_visibility", False)) is not bool:
                fail(rp + ".require_mutual_visibility", "must be boolean")
            num(r.get("mate_radius", 2), rp + ".mate_radius", 1, 10, True)
            num(r.get("intent_steps", 1), rp + ".intent_steps", 1, 128, True)
            if r.get("intent_persistence", "rest_only") not in (
                "rest_only",
                "safe_movement",
            ):
                fail(rp + ".intent_persistence", "must be rest_only or safe_movement")
            if r.get("mate_observation", "nearest") not in (
                "nearest",
                "eligible",
                "consenting",
            ):
                fail(
                    rp + ".mate_observation", "must be nearest, eligible or consenting"
                )
            if r.get("mate_progress_mode", "distance") not in ("distance", "aligned"):
                fail(rp + ".mate_progress_mode", "must be distance or aligned")
            num(r.get("mate_progress_reward", 0), rp + ".mate_progress_reward", 0, 10)
            if "youth_drive" in r:
                youth = r["youth_drive"]
                yp = rp + ".youth_drive"
                obj(
                    youth,
                    yp,
                    (),
                    optional=(
                        "rise_steps",
                        "peak_steps",
                        "fall_steps",
                        "birth_reward_multiplier",
                        "intent_steps",
                    ),
                )
                for key, default, low in (
                    ("rise_steps", 50, 1),
                    ("peak_steps", 200, 0),
                    ("fall_steps", 400, 1),
                ):
                    num(youth.get(key, default), yp + "." + key, low, 10000000, True)
                num(
                    youth.get("birth_reward_multiplier", 2.0),
                    yp + ".birth_reward_multiplier",
                    1,
                    10,
                )
                num(youth.get("intent_steps", 15), yp + ".intent_steps", 1, 128, True)

            num(r["min_age_steps"], rp + ".min_age_steps", 1, 10000000, True)
            num(r["cooldown_steps"], rp + ".cooldown_steps", 1, 10000000, True)
            for key in ("age_deviation_steps", "cooldown_deviation_steps"):
                num(r.get(key, 0), f"{rp}.{key}", 0, 10000000, True)
            for prefix in ("age", "cooldown"):
                key = prefix + "_deviation_pct"
                num(r.get(key, 0), f"{rp}.{key}", 0, 100)
                if key in r and prefix + "_deviation_steps" in r:
                    fail(
                        f"{rp}.{key}",
                        "cannot combine percentage and legacy step deviations for the same clock",
                    )
            num(r["energy_cost"], rp + ".energy_cost", 0.001, s["body"]["max_energy"])
            num(
                r["min_energy"],
                rp + ".min_energy",
                r["energy_cost"],
                s["body"]["max_energy"],
            )
            num(r["max_population"], rp + ".max_population", 0, 10000, True)
        obj(
            s["rewards"],
            p + ".rewards",
            ("per_energy_gained", "per_damage_taken", "death"),
            optional=(
                "per_damage_dealt",
                "per_energy_cost",
                "failed_action",
                "per_offspring",
            ),
        )
        for k, value in s["rewards"].items():
            num(
                value,
                f"{p}.rewards.{k}",
                0 if k in ("per_damage_dealt", "per_offspring") else -100000,
                0 if k in ("per_energy_cost", "failed_action") else 100000,
            )
    if not population:
        fail("species", "total population must be positive")
    blocked = (
        len(cells)
        if o["generation"] == "explicit"
        else int(w["width"] * w["height"] * o["occupied_fraction"])
    )
    if geography is not None:
        unavailable = geography.obstacles | geography.water.keys()
        blocked = (
            len(unavailable | cells)
            if o["generation"] == "explicit"
            else min(w["width"] * w["height"], len(unavailable) + blocked)
        )
    free = w["width"] * w["height"] - blocked
    habitat_world = any(
        spec.get("habitat", {}).get("mode", "land") != "land"
        for spec in c["species"].values()
    )
    aquatic_patches = c["resources"].get("aquatic_patch_count", 0)
    if habitat_world or aquatic_patches:
        if o["generation"] != "explicit":
            fail(
                "obstacles.generation",
                "habitat-aware placement requires explicit obstacles",
            )
        blocked_cells = set(cells) | (geography.obstacles if geography else set())
        water_cells = (set(geography.water) - blocked_cells) if geography else set()
        dry_capacity = w["width"] * w["height"] - len(blocked_cells) - len(water_cells)
        land_demand = sum(
            spec["initial_population"]
            for spec in c["species"].values()
            if spec.get("habitat", {}).get("mode", "land") == "land"
        )
        water_demand = sum(
            spec["initial_population"]
            for spec in c["species"].values()
            if spec.get("habitat", {}).get("mode", "land") == "aquatic"
        )
        if (
            land_demand > dry_capacity
            or water_demand > len(water_cells)
            or population > dry_capacity + len(water_cells)
        ):
            fail("world", "insufficient habitat-suitable founder cells")
        if (
            aquatic_patches > len(water_cells)
            or c["resources"]["patch_count"] - aquatic_patches > dry_capacity
        ):
            fail(
                "resources",
                "insufficient dry/water cells for requested patch allocation",
            )
        if "placement" in c:
            fail(
                "placement",
                "enclosure placement cannot be combined with mixed habitats or aquatic patches",
            )
    elif max(population, c["resources"]["patch_count"]) > free:
        fail("world", "insufficient free cells for animals or resources")
    if "placement" in c:
        from wtf.simulation.placement import validate_placement

        unavailable = set(cells) | (
            geography.obstacles | geography.water.keys() if geography else set()
        )
        validate_placement(c, unavailable)
    e = c["experiment"]
    obj(
        e,
        "experiment",
        (
            "runs",
            "retain_brains_between_runs",
            "world_seed_policy",
            "record_metrics_every_steps",
            "checkpoint_every_runs",
        ),
        optional=(
            "grpo_updates_per_step",
            "checkpoint_keep_last",
            "checkpoint_every_steps",
            "brain_keep_last",
            "brain_save_every_steps",
            "brain_save_min_score_delta",
            "checkpoint_shared_metadata",
            "chain_best_brains",
            "guard_lineage_chaining",
            "promote_only_improved",
            "early_stopping",
        ),
    )
    for k in ("runs", "record_metrics_every_steps", "checkpoint_every_runs"):
        num(e[k], f"experiment.{k}", 1, 1000000, True)
    for name in (
        "checkpoint_keep_last",
        "checkpoint_every_steps",
        "brain_keep_last",
        "brain_save_every_steps",
    ):
        if name in e:
            num(e[name], "experiment." + name, 0, 1000000, True)
    if "brain_save_min_score_delta" in e:
        num(e["brain_save_min_score_delta"], "experiment.brain_save_min_score_delta", 0)
    if (
        "checkpoint_shared_metadata" in e
        and type(e["checkpoint_shared_metadata"]) is not bool
    ):
        fail("experiment.checkpoint_shared_metadata", "must be boolean")
    if "early_stopping" in e:
        stop = e["early_stopping"]
        obj(
            stop, "experiment.early_stopping", ("patience_runs",), optional=("species",)
        )
        num(
            stop["patience_runs"],
            "experiment.early_stopping.patience_runs",
            0,
            1000000,
            True,
        )
        if "species" in stop:
            watched = stop["species"]
            if (
                not isinstance(watched, list)
                or not watched
                or any(not isinstance(s, str) or s not in c["species"] for s in watched)
                or len(set(watched)) != len(watched)
            ):
                fail(
                    "experiment.early_stopping.species",
                    "must list unique configured species names",
                )
    if "grpo_updates_per_step" in e:
        num(e["grpo_updates_per_step"], "experiment.grpo_updates_per_step", 1, 8, True)
    if "promote_only_improved" in e and type(e["promote_only_improved"]) is not bool:
        fail("experiment.promote_only_improved", "must be boolean")
    if "guard_lineage_chaining" in e and type(e["guard_lineage_chaining"]) is not bool:
        fail("experiment.guard_lineage_chaining", "must be boolean")
    if "chain_best_brains" in e and type(e["chain_best_brains"]) is not bool:
        fail("experiment.chain_best_brains", "must be boolean")
    if type(e["retain_brains_between_runs"]) is not bool:
        fail("experiment.retain_brains_between_runs", "must be boolean")
    if e["world_seed_policy"] not in ("random", "fixed", "increment"):
        fail("experiment.world_seed_policy", "must be random, fixed, or increment")
    if "recording" in c:
        r = c["recording"]
        obj(
            r,
            "recording",
            (
                "enabled",
                "frame_every_steps",
                "frames_per_chunk",
                "diagnostics_every_steps",
            ),
            optional=(
                "compression",
                "compression_level",
                "encoding",
                "record_activations",
                "record_last_episodes",
                "profile",
            ),
        )
        if "record_last_episodes" in r:
            num(
                r["record_last_episodes"],
                "recording.record_last_episodes",
                -1,
                integer=True,
            )
        if r.get("profile", "full") not in ("full", "compact", "training-only"):
            fail("recording.profile", "must be full, compact or training-only")
        if "record_activations" in r and type(r["record_activations"]) is not bool:
            fail("recording.record_activations", "must be boolean")
        if r.get("encoding", "delta") not in ("binary", "delta", "snapshot"):
            fail("recording.encoding", "must be binary, delta or snapshot")
        if r.get("compression", "gzip") not in ("gzip", "none", "xz"):
            fail("recording.compression", "must be gzip, xz or none")
        if "compression_level" in r:
            num(r["compression_level"], "recording.compression_level", 1, 9, True)
        if type(r["enabled"]) is not bool:
            fail("recording.enabled", "must be boolean")
        num(r["frame_every_steps"], "recording.frame_every_steps", 1, 1000000, True)
        num(r["frames_per_chunk"], "recording.frames_per_chunk", 1, 256, True)
        num(
            r["diagnostics_every_steps"],
            "recording.diagnostics_every_steps",
            0,
            1000000,
            True,
        )
    return c


def fresh_config(config):
    """Resolve fresh-run defaults without rewriting captured checkpoint contracts."""
    # Lifecycle defaults have no world/controller dependencies.
    # pylint: disable=import-outside-toplevel
    from wtf.simulation.reproductive_drive import lifecycle_defaults
    from wtf.experiment.lineage import selection_defaults
    from wtf.simulation.competition import competition_defaults
    from wtf.simulation.vision import vision_defaults
    from wtf.simulation.social import consequence_defaults

    if not isinstance(config, dict):
        fail("config", "must be an object")
    try:
        result = copy.deepcopy(config)
    except RecursionError as error:
        raise ValueError("config: nesting is too deep") from error
    competition_defaults(result)
    consequence_defaults(result)
    validate(result)
    vision_defaults(result)
    lifecycle_defaults(result)
    selection_defaults(result)
    return validate(result)


def load(path):
    """Read persisted data and validate its supported contract."""

    # Keep imports lazy so optional tools and training dependencies load only on this
    # path.
    # pylint: disable=import-outside-toplevel

    path = Path(path)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        from wtf.resources import preset_text

        text = preset_text(path.as_posix())
    return fresh_config(loads(text, str(path)))
